"""Worker-owned backing store for explicitly designated private state.

The application declares logical lifetime with :func:`djinn.persist`; this
module owns physical residency.  A state value is held in exactly one tier at a
time: the worker device while active, or bounded host memory while parked.
Parking is an internal session operation, never a client-selectable wire
message.

The implementation deliberately keeps stronger invariants than the legacy KV
swap path:

* parked state has no destructive idle TTL;
* host bytes are reserved before a copy starts and are bounded;
* a failed copy leaves the prior authoritative value intact;
* operations on one entry are linearized by its lock, without holding a
  process-wide lock across a device transfer; and
* reads of parked state stay on the host tier instead of performing a wasteful
  host-to-device-to-host round trip.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, ContextManager, Dict, Iterator, Mapping, Optional

import torch

from djinn.core.owned_artifact import artifact_retained_bytes, clone_owned_artifact

logger = logging.getLogger(__name__)

_DEFAULT_HOST_CAPACITY_GB = 32.0
_HOST_CAPACITY_ENV = "DJINN_PERSISTENT_HOST_CAPACITY_GB"
_DEFAULT_MAX_TRANSITION_RECEIPTS = 4096
_DEFAULT_MAX_TRANSITION_RECEIPT_BYTES = 64 * 1024**2
_DEFAULT_MAX_SESSION_TRANSITION_RECEIPTS = 1024
_DEFAULT_MAX_SESSION_TRANSITION_RECEIPT_BYTES = 16 * 1024**2


class StateNotFound(KeyError):
    """The requested state is not held by this worker."""


class StateOwnershipViolation(PermissionError):
    """The requesting session does not own the requested state."""


class StateVersionConflict(RuntimeError):
    """A conditional state publication observed a different committed version."""

    def __init__(
        self, message: str, *, state_id: str, expected: int, actual: int
    ) -> None:
        super().__init__(message)
        self.state_id = state_id
        self.expected = expected
        self.actual = actual


class StateTransitionCollision(RuntimeError):
    """One transition identifier was reused for different transition bytes."""


class TransitionReceiptCapacityExceeded(RuntimeError):
    """A new unique transition receipt would exceed retained-replay capacity."""


class Residency(str, Enum):
    """Physical tier containing the authoritative tensor value."""

    RESIDENT = "resident"
    PARKED = "parked"


@dataclass
class StateEntry:
    """One designated tensor plus worker-owned residency bookkeeping."""

    state_id: str
    session_id: str
    device_tensor: Optional[torch.Tensor]
    host_tensor: Optional[torch.Tensor]
    residency: Residency
    nbytes_value: int
    name: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)
    writes: int = 0
    reads: int = 0
    parks: int = 0
    restores: int = 0
    borrows: int = 0
    version: int = 0
    active_borrows: int = 0
    draining: bool = False
    pending_borrow_events: list[Any] = field(default_factory=list, repr=False)
    lock: threading.RLock = field(
        default_factory=threading.RLock,
        repr=False,
        compare=False,
    )
    borrow_condition: threading.Condition = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.borrow_condition = threading.Condition(self.lock)

    @property
    def nbytes(self) -> int:
        return self.nbytes_value


def _configured_host_capacity_bytes() -> int:
    raw = os.getenv(_HOST_CAPACITY_ENV, str(_DEFAULT_HOST_CAPACITY_GB))
    try:
        capacity_gb = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{_HOST_CAPACITY_ENV} must be a non-negative number") from exc
    if capacity_gb < 0:
        raise ValueError(f"{_HOST_CAPACITY_ENV} must be non-negative")
    return int(capacity_gb * 1024**3)


def _tensor_storage_key(tensor: torch.Tensor) -> tuple[str, int]:
    """Identify a storage even when its data pointer is zero (for empty tensors)."""
    storage = tensor.untyped_storage()
    return str(tensor.device), int(storage._cdata)


def _detach_receipt_value(
    value: Any,
    memo: Optional[dict[int, Any]] = None,
    storage_memo: Optional[dict[tuple[str, int], torch.UntypedStorage]] = None,
) -> Any:
    """Compatibility wrapper over the closed value-artifact codec."""
    del memo, storage_memo
    return clone_owned_artifact(value)


def _receipt_retained_bytes(value: Any) -> int:
    return artifact_retained_bytes(value)


class PersistentStateStore:
    """Hold designated state until its owner closes or the session is released."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        *,
        host_capacity_bytes: Optional[int] = None,
        session_manager: Optional[Any] = None,
        max_transition_receipts: int = _DEFAULT_MAX_TRANSITION_RECEIPTS,
        max_transition_receipt_bytes: int = _DEFAULT_MAX_TRANSITION_RECEIPT_BYTES,
        max_session_transition_receipts: int = _DEFAULT_MAX_SESSION_TRANSITION_RECEIPTS,
        max_session_transition_receipt_bytes: int = _DEFAULT_MAX_SESSION_TRANSITION_RECEIPT_BYTES,
        publication_failpoint: Optional[Callable[[str], None]] = None,
    ) -> None:
        if device is None:
            device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        self.device = torch.device(device)
        if host_capacity_bytes is None:
            host_capacity_bytes = _configured_host_capacity_bytes()
        if host_capacity_bytes < 0:
            raise ValueError("host_capacity_bytes must be non-negative")
        if max_transition_receipts < 0:
            raise ValueError("max_transition_receipts must be non-negative")
        if max_transition_receipt_bytes < 0:
            raise ValueError("max_transition_receipt_bytes must be non-negative")
        if max_session_transition_receipts < 0:
            raise ValueError("max_session_transition_receipts must be non-negative")
        if max_session_transition_receipt_bytes < 0:
            raise ValueError("max_session_transition_receipt_bytes must be non-negative")
        if publication_failpoint is not None and not callable(publication_failpoint):
            raise TypeError("publication_failpoint must be callable")

        self.host_capacity_bytes = int(host_capacity_bytes)
        self._host_reserved_bytes = 0
        self._max_host_reserved_bytes = 0
        self._entries: Dict[str, StateEntry] = {}
        # Successful imports are immutable receipts keyed by bundle digest.
        # They make acknowledgement-loss retries effect-free.
        self._import_receipts: Dict[str, Dict[str, Any]] = {}
        self._export_bundles: Dict[tuple[str, int], Any] = {}
        self._committed_exports: Dict[str, Dict[str, Any]] = {}
        self._transition_receipts: Dict[tuple[str, str], Dict[str, Any]] = {}
        self._transition_receipt_sizes: Dict[tuple[str, str], int] = {}
        self.max_transition_receipts = int(max_transition_receipts)
        self.max_transition_receipt_bytes = int(max_transition_receipt_bytes)
        self.max_session_transition_receipts = int(max_session_transition_receipts)
        self.max_session_transition_receipt_bytes = int(
            max_session_transition_receipt_bytes
        )
        self._transition_receipt_bytes = 0
        self._prepared_export_sessions: set[str] = set()
        self._publication_failpoint = publication_failpoint
        self._lock = threading.RLock()
        self._session_manager = session_manager
        if self._session_manager is not None:
            self._session_manager.register_cleanup_callback(self.release_session)

        # One dedicated stream lets copies overlap worker compute while the
        # host-side lock keeps enqueue order deterministic across RPC threads.
        self._copy_lock = threading.Lock()
        self._copy_stream: Optional[torch.cuda.Stream] = None

        # Optional observer for the executable reference checker. Default None,
        # so behaviour is identical when nothing is watching -- a checker that
        # changes what it observes is not a checker.
        self.history = None

    def ensure_transition_receipt_capacity(
        self, *, session_id: str, transition_id: str, transition_digest: str
    ) -> None:
        """Refuse obviously full replay storage before a unique operation runs.

        Exact receipt bytes are checked at atomic publication, once known. This
        early check prevents execution when either hard limit is already spent;
        publication rechecks both limits to close concurrency races.
        """
        key = (session_id, transition_id)
        with self._lock:
            prior = self._transition_receipts.get(key)
            if prior is not None:
                if prior["transition_digest"] != transition_digest:
                    raise StateTransitionCollision(
                        f"transition {transition_id} was reused with different bytes"
                    )
                return
            if len(self._transition_receipts) >= self.max_transition_receipts:
                raise TransitionReceiptCapacityExceeded(
                    "transition receipt count limit exceeded; release a session "
                    "before submitting another unique transition"
                )
            if self._transition_receipt_bytes >= self.max_transition_receipt_bytes:
                raise TransitionReceiptCapacityExceeded(
                    "transition receipt byte limit exceeded; release a session "
                    "before submitting another unique transition"
                )
            session_keys = [
                receipt_key
                for receipt_key in self._transition_receipts
                if receipt_key[0] == session_id
            ]
            if len(session_keys) >= self.max_session_transition_receipts:
                raise TransitionReceiptCapacityExceeded(
                    "session transition receipt count limit exceeded"
                )
            session_bytes = sum(
                self._transition_receipt_sizes[receipt_key]
                for receipt_key in session_keys
            )
            if session_bytes >= self.max_session_transition_receipt_bytes:
                raise TransitionReceiptCapacityExceeded(
                    "session transition receipt byte limit exceeded"
                )

    def attach_history(self, recorder) -> None:
        """Attach one recorder to the store and its session manager.

        The model must see a single interleaved history: an epoch fence recorded
        in one log and the publication it guards recorded in another cannot be
        checked against each other.
        """
        self.history = recorder
        if self._session_manager is not None:
            self._session_manager.history = recorder

    def _record(self, op: str, session_id: str, **fields: Any) -> None:
        recorder = self.history
        if recorder is not None:
            recorder.record(op, session_id, **fields)

    def persist(
        self,
        *,
        state_id: str,
        session_id: str,
        tensor: torch.Tensor,
        name: Optional[str] = None,
    ) -> StateEntry:
        """Place a snapshot on the worker device, replacing the owner's value."""
        if not torch.is_tensor(tensor):
            raise TypeError(f"persistent state requires a tensor, got {type(tensor)!r}")
        self._ensure_not_exporting(session_id)
        from djinn.wire.transport.protocol import LEASE_RENEW_STATE_ID

        if state_id == LEASE_RENEW_STATE_ID:
            raise ValueError("state id is reserved for internal lease renewal")

        self._ensure_session_lease(session_id)

        with self._lock:
            existing = self._entries.get(state_id)
            if existing is not None and existing.session_id != session_id:
                raise StateOwnershipViolation(
                    f"state {state_id} belongs to another session"
                )

        resident = self._copy_to_device(tensor)
        entry = StateEntry(
            state_id=state_id,
            session_id=session_id,
            device_tensor=resident,
            host_tensor=None,
            residency=Residency.RESIDENT,
            nbytes_value=_tensor_nbytes(resident),
            name=name,
        )

        # State ids are generated uniquely by the client.  Still preserve the
        # existing replacement semantics for an idempotent/retried owner write.
        released_host_bytes = 0
        if existing is not None:
            with existing.lock:
                self._ensure_not_exporting(session_id)
                if existing.draining:
                    raise StateNotFound(f"state {state_id} is being released")
                entry.version = existing.version + 1
                with self._lock:
                    current = self._entries.get(state_id)
                    if current is not existing:
                        raise RuntimeError(
                            f"state {state_id} changed during persist replacement"
                        )
                    if existing.residency is Residency.PARKED:
                        released_host_bytes = existing.nbytes
                    self._entries[state_id] = entry
                    self._release_host_bytes_locked(released_host_bytes)
        else:
            with self._lock:
                if session_id in self._prepared_export_sessions:
                    raise RuntimeError(
                        f"session {session_id} has a prepared state transfer"
                    )
                raced = self._entries.get(state_id)
                if raced is not None:
                    raise RuntimeError(f"state {state_id} was concurrently persisted")
                self._entries[state_id] = entry

        if existing is None and self._session_manager is not None:
            if not self._session_manager.register_ref(
                session_id,
                state_id,
                size_bytes=entry.nbytes,
            ):
                # A lease can expire between the device copy and publication.
                # Destroy the just-published value rather than orphaning it.
                self.release(state_id=state_id, session_id=session_id)
                raise RuntimeError(
                    f"session {session_id} lease expired while persisting {state_id}"
                )
        self._record("persist", session_id, state_id=state_id, version=entry.version)
        logger.info(
            "Persisted state %s for session %s (%s, %d bytes) on %s",
            state_id,
            session_id,
            tuple(resident.shape),
            entry.nbytes,
            self.device,
        )
        return entry

    def read(self, *, state_id: str, session_id: str) -> torch.Tensor:
        """Return a CPU snapshot without changing the current residency tier."""
        tensor, _version = self.read_versioned(
            state_id=state_id, session_id=session_id
        )
        return tensor

    def read_versioned(
        self, *, state_id: str, session_id: str
    ) -> tuple[torch.Tensor, int]:
        """Return one tensor snapshot and its linearized committed version."""
        self._require_live_session(session_id)
        entry = self._require(state_id, session_id)
        with entry.lock:
            if entry.draining:
                raise StateNotFound(f"state {state_id} is being released")
            tensor = self._backing_tensor(entry)
            source = tensor.detach()
            # A device change already allocates independent storage.  Clone
            # only CPU-backed values so resident CUDA reads do not incur a
            # redundant second host allocation and memcpy.
            result = source.clone() if source.device.type == "cpu" else source.to("cpu")
            entry.reads += 1
            entry.last_access = time.time()
            return result, entry.version

    @contextmanager
    def borrow_for_execution(
        self, *, state_id: str, session_id: str
    ) -> Iterator[torch.Tensor]:
        """Pin and yield the worker-resident tensor for local computation.

        This is the whole point of designating state: a computation can consume
        it in place, with no worker->client->worker round trip and no tensor
        bytes leaving the worker. ``read`` is the client-facing snapshot; this is
        the execution-facing borrow.

        A parked value is restored to the device first, so parking stays
        invisible to the computation. The returned tensor is the live entry, not
        a copy -- callers must treat it as read-only, which the subgraph executor
        does because it only ever reads inputs. The context must cover every
        operation that consumes the tensor. Release waits for all such contexts
        and their queued CUDA work before destroying the backing value.
        """
        self._ensure_not_exporting(session_id)
        self._require_live_session(session_id)
        entry = self._require(state_id, session_id)
        with entry.lock:
            self._ensure_not_exporting(session_id)
            tensor = self._begin_borrow_locked(entry)
        try:
            yield tensor
        finally:
            with entry.lock:
                self._finish_borrow_locked(entry, tensor)

    @contextmanager
    def borrow_many_for_execution(
        self,
        *,
        session_id: str,
        expected_versions: Dict[str, int],
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """Pin one version-consistent multi-state snapshot for computation.

        Every entry lock is acquired in state-id order before any version is
        accepted. A caller therefore never computes from a mixture assembled
        across two committed multi-state transitions. Locks are released during
        compute; the active-borrow pins preserve the captured allocations and a
        later CAS detects any concurrent publication.
        """
        if not expected_versions:
            raise ValueError("a state snapshot requires at least one state")
        self._ensure_not_exporting(session_id)
        self._require_live_session(session_id)
        ordered_ids = sorted(expected_versions)
        entries = [self._require(state_id, session_id) for state_id in ordered_ids]
        tensors: Dict[str, torch.Tensor] = {}
        with ExitStack() as locks:
            for entry in entries:
                locks.enter_context(entry.lock)
            self._ensure_not_exporting(session_id)
            with self._lock:
                if any(self._entries.get(entry.state_id) is not entry for entry in entries):
                    raise StateNotFound("state changed while capturing execution snapshot")
            for entry in entries:
                expected = expected_versions[entry.state_id]
                if isinstance(expected, bool) or not isinstance(expected, int):
                    raise TypeError(
                        f"expected version for {entry.state_id} must be an integer"
                    )
                if entry.version != expected:
                    # A stale snapshot is refused here, before CAS is reached, so
                    # this is where that conflict must be recorded.
                    self._record(
                        "borrow_conflict", session_id, state_id=entry.state_id,
                        expected=expected, actual=entry.version,
                    )
                    raise StateVersionConflict(
                        f"state {entry.state_id} is at version {entry.version}, "
                        f"expected {expected}",
                        state_id=entry.state_id,
                        expected=expected,
                        actual=entry.version,
                    )
            begun: list[StateEntry] = []
            try:
                for entry in entries:
                    tensors[entry.state_id] = self._begin_borrow_locked(entry)
                    begun.append(entry)
                    self._record("borrow_begin", session_id, state_id=entry.state_id)
            except BaseException:
                for entry in begun:
                    self._finish_borrow_locked(entry, tensors[entry.state_id])
                raise
        try:
            yield tensors
        finally:
            for entry in entries:
                with entry.lock:
                    self._finish_borrow_locked(entry, tensors[entry.state_id])
                self._record("borrow_end", session_id, state_id=entry.state_id)

    def _begin_borrow_locked(self, entry: StateEntry) -> torch.Tensor:
        if entry.draining:
            raise StateNotFound(f"state {entry.state_id} is being released")
        if entry.residency is Residency.RESIDENT:
            tensor = entry.device_tensor
            if tensor is None:
                raise StateNotFound(
                    f"state {entry.state_id} is marked resident but has no tensor"
                )
        else:
            source = entry.host_tensor
            if source is None:
                raise StateNotFound(
                    f"state {entry.state_id} is parked but has no tensor"
                )
            tensor = self._copy_to_device(source)
            entry.device_tensor = tensor
            entry.host_tensor = None
            entry.residency = Residency.RESIDENT
            entry.restores += 1
            self._release_host_bytes(entry.nbytes)
        entry.borrows += 1
        entry.active_borrows += 1
        entry.last_access = time.time()
        return tensor

    @staticmethod
    def _finish_borrow_locked(entry: StateEntry, tensor: torch.Tensor) -> None:
        # CUDA kernels are asynchronous. Pin the backing allocation until the
        # current stream reaches this point; close synchronizes these events
        # only on the uncommon destruction path.
        if tensor.device.type == "cuda":
            try:
                entry.pending_borrow_events = [
                    event for event in entry.pending_borrow_events if not event.query()
                ]
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(tensor.device))
                entry.pending_borrow_events.append(event)
            except BaseException:
                torch.cuda.synchronize(tensor.device)
        entry.active_borrows -= 1
        if entry.active_borrows < 0:  # pragma: no cover - defensive
            raise RuntimeError(f"negative borrow count for state {entry.state_id}")
        entry.borrow_condition.notify_all()

    def write(self, *, state_id: str, session_id: str, tensor: torch.Tensor) -> StateEntry:
        """Replace the owner's value while preserving its current tier."""
        if not torch.is_tensor(tensor):
            raise TypeError(f"persistent state requires a tensor, got {type(tensor)!r}")
        self._ensure_not_exporting(session_id)
        self._require_live_session(session_id)
        entry = self._require(state_id, session_id)

        with entry.lock:
            self._ensure_not_exporting(session_id)
            if entry.draining:
                raise StateNotFound(f"state {state_id} is being released")
            old_nbytes = entry.nbytes
            if entry.residency is Residency.RESIDENT:
                replacement = self._copy_to_device(tensor)
                entry.device_tensor = replacement
                entry.host_tensor = None
            else:
                new_nbytes = _tensor_nbytes(tensor)
                # Keep the old value authoritative until the replacement copy
                # completes.  Reserve the whole new buffer, not only its final
                # size delta, so the transient peak is bounded too.
                if new_nbytes and not self._reserve_host_bytes(new_nbytes):
                    raise MemoryError(
                        f"persistent host backing exhausted while replacing state {state_id}: "
                        f"need {new_nbytes} staging bytes"
                    )
                try:
                    replacement = self._copy_to_host(tensor)
                except BaseException:
                    self._release_host_bytes(new_nbytes)
                    raise
                entry.host_tensor = replacement
                entry.device_tensor = None
                self._release_host_bytes(old_nbytes)

            entry.nbytes_value = _tensor_nbytes(replacement)
            entry.writes += 1
            entry.version += 1
            entry.last_access = time.time()
            self._record("write", session_id, state_id=state_id, version=entry.version)
            return entry

    def compare_and_swap_many(
        self,
        *,
        session_id: str,
        updates: Dict[str, tuple[int, torch.Tensor]],
        transition_id: Optional[str] = None,
        transition_digest: Optional[str] = None,
        publication_guard: Optional[Callable[[], ContextManager[Any]]] = None,
        receipt_metadata: Optional[Dict[str, Any]] = None,
        preconditions: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        """Atomically publish one versioned logical transition.

        Every expected version is validated while all entries are locked in
        stable state-id order. Replacement tensors are fully placed before any
        entry is changed, so observers see either every old value or every new
        value. A conflict has no effect.
        """
        if not updates:
            raise ValueError("a state transition requires at least one update")
        preconditions = dict(preconditions or {})
        for state_id, (expected_version, _tensor) in updates.items():
            prior_expected = preconditions.setdefault(state_id, expected_version)
            if prior_expected != expected_version:
                raise ValueError(
                    f"update and precondition versions disagree for {state_id}"
                )
        if (transition_id is None) != (transition_digest is None):
            raise ValueError("transition_id and transition_digest must be supplied together")
        receipt_metadata = dict(receipt_metadata or {})
        reserved_receipt_fields = {
            "status", "session_id", "versions", "updated_states",
            "transition_id", "transition_digest", "replayed",
        }
        if reserved_receipt_fields & set(receipt_metadata):
            raise ValueError("receipt metadata cannot replace core transition fields")
        receipt_key = (session_id, transition_id) if transition_id is not None else None
        if receipt_key is not None:
            with self._lock:
                prior = self._transition_receipts.get(receipt_key)
            if prior is not None:
                if prior["transition_digest"] != transition_digest:
                    raise StateTransitionCollision(
                        f"transition {transition_id} was reused with different bytes"
                    )
                replay = _detach_receipt_value(prior)
                replay["replayed"] = True
                return replay
        self._ensure_not_exporting(session_id)
        self._require_live_session(session_id)
        ordered_ids = sorted(preconditions)
        entries = [self._require(state_id, session_id) for state_id in ordered_ids]
        for state_id in ordered_ids:
            expected_version = preconditions[state_id]
            if isinstance(expected_version, bool) or not isinstance(expected_version, int):
                raise TypeError(f"expected version for {state_id} must be an integer")
            if expected_version < 0:
                raise ValueError(f"expected version for {state_id} must be non-negative")
        for state_id, (_expected_version, tensor) in updates.items():
            if not torch.is_tensor(tensor):
                raise TypeError(
                    f"replacement for {state_id} must be a tensor, got {type(tensor)!r}"
                )

        with ExitStack() as locks:
            for entry in entries:
                locks.enter_context(entry.lock)
            self._ensure_not_exporting(session_id)
            with self._lock:
                if receipt_key is not None:
                    prior = self._transition_receipts.get(receipt_key)
                    if prior is not None:
                        if prior["transition_digest"] != transition_digest:
                            raise StateTransitionCollision(
                                f"transition {transition_id} was reused with different bytes"
                            )
                        replay = _detach_receipt_value(prior)
                        replay["replayed"] = True
                        return replay
                if any(self._entries.get(entry.state_id) is not entry for entry in entries):
                    raise StateNotFound("state changed while preparing conditional publication")
            for entry in entries:
                if entry.draining:
                    raise StateNotFound(f"state {entry.state_id} is being released")
                expected_version = preconditions[entry.state_id]
                if entry.version != expected_version:
                    self._record(
                        "cas_conflict", session_id, state_id=entry.state_id,
                        transition_id=transition_id, expected=expected_version,
                        actual=entry.version,
                    )
                    raise StateVersionConflict(
                        f"state {entry.state_id} is at version {entry.version}, "
                        f"expected {expected_version}",
                        state_id=entry.state_id,
                        expected=expected_version,
                        actual=entry.version,
                    )

            # Stage every replacement before the publication point. Keeping the
            # entry locks held prevents a write/close from invalidating the CAS
            # between validation and publication.
            staging_start_ns = time.perf_counter_ns()
            update_entries = [entry for entry in entries if entry.state_id in updates]
            replacements = {
                entry.state_id: self._copy_to_device(updates[entry.state_id][1])
                for entry in update_entries
            }
            # Same-device staging queues D2D clones asynchronously. Publication
            # must never expose replacements whose bytes are still being
            # produced; synchronize once after all clones rather than once per
            # state. CPU-to-device copies already complete in _copy_to_device.
            if self.device.type == "cuda" and any(
                updates[entry.state_id][1].device == self.device
                for entry in update_entries
            ):
                torch.cuda.current_stream(self.device).synchronize()
                self._record("cuda_sync", session_id, transition_id=transition_id,
                             reason="staging complete before publication")
            staging_ns = time.perf_counter_ns() - staging_start_ns
            released_host_bytes = sum(
                entry.nbytes
                for entry in update_entries
                if entry.residency is Residency.PARKED
            )
            versions = {
                entry.state_id: entry.version + 1 for entry in update_entries
            }
            guard = publication_guard() if publication_guard is not None else nullcontext()
            publication_start_ns = time.perf_counter_ns()
            receipt = {
                "status": "success",
                "session_id": session_id,
                "versions": versions,
                "updated_states": len(update_entries),
                "transition_id": transition_id,
                "transition_digest": transition_digest,
                "replayed": False,
                "state_staging_ns": staging_ns,
                # Use a worst-case ordinary positive int for conservative
                # sizing, then replace it with the measured duration below.
                "state_publication_ns": sys.maxsize,
                **receipt_metadata,
            }
            retained_receipt = _detach_receipt_value(receipt)
            retained_receipt_bytes = _receipt_retained_bytes(retained_receipt)
            with guard:
                with self._lock:
                    if any(self._entries.get(entry.state_id) is not entry for entry in entries):
                        raise StateNotFound("state changed during conditional publication")
                    if receipt_key is not None:
                        prior = self._transition_receipts.get(receipt_key)
                        if prior is not None:
                            if prior["transition_digest"] != transition_digest:
                                raise StateTransitionCollision(
                                    f"transition {transition_id} was reused with different bytes"
                                )
                            replay = _detach_receipt_value(prior)
                            replay["replayed"] = True
                            return replay
                        if len(self._transition_receipts) >= self.max_transition_receipts:
                            raise TransitionReceiptCapacityExceeded(
                                "transition receipt count limit exceeded"
                            )
                        if (
                            self._transition_receipt_bytes + retained_receipt_bytes
                            > self.max_transition_receipt_bytes
                        ):
                            raise TransitionReceiptCapacityExceeded(
                                "transition receipt byte limit exceeded"
                            )
                        session_keys = [
                            key for key in self._transition_receipts
                            if key[0] == session_id
                        ]
                        if len(session_keys) >= self.max_session_transition_receipts:
                            raise TransitionReceiptCapacityExceeded(
                                "session transition receipt count limit exceeded"
                            )
                        session_bytes = sum(
                            self._transition_receipt_sizes[key]
                            for key in session_keys
                        )
                        if (
                            session_bytes + retained_receipt_bytes
                            > self.max_session_transition_receipt_bytes
                        ):
                            raise TransitionReceiptCapacityExceeded(
                                "session transition receipt byte limit exceeded"
                            )
                    retained_receipt["state_publication_ns"] = (
                        time.perf_counter_ns() - publication_start_ns
                    )
                    next_receipts = self._transition_receipts
                    next_sizes = self._transition_receipt_sizes
                    next_receipt_bytes = self._transition_receipt_bytes
                    if receipt_key is not None:
                        # Allocate both replacement tables before touching
                        # authoritative tensors. Their later pointer swaps and
                        # the entry-field updates are rollback protected below.
                        next_receipts = dict(self._transition_receipts)
                        next_receipts[receipt_key] = retained_receipt
                        next_sizes = dict(self._transition_receipt_sizes)
                        next_sizes[receipt_key] = retained_receipt_bytes
                        next_receipt_bytes += retained_receipt_bytes

                    prior_tables = (
                        self._transition_receipts,
                        self._transition_receipt_sizes,
                        self._transition_receipt_bytes,
                        self._host_reserved_bytes,
                    )
                    prior_entries = [
                        (
                            entry,
                            entry.device_tensor,
                            entry.host_tensor,
                            entry.residency,
                            entry.nbytes_value,
                            entry.writes,
                            entry.version,
                            entry.last_access,
                        )
                        for entry in update_entries
                    ]
                    try:
                        self._transition_receipts = next_receipts
                        self._transition_receipt_sizes = next_sizes
                        self._transition_receipt_bytes = next_receipt_bytes
                        if self._publication_failpoint is not None:
                            self._publication_failpoint("after_receipt_pointer")
                        for entry in update_entries:
                            replacement = replacements[entry.state_id]
                            entry.device_tensor = replacement
                            entry.host_tensor = None
                            entry.residency = Residency.RESIDENT
                            entry.nbytes_value = _tensor_nbytes(replacement)
                            entry.writes += 1
                            entry.version += 1
                            entry.last_access = time.time()
                        self._release_host_bytes_locked(released_host_bytes)
                    except BaseException:
                        (
                            self._transition_receipts,
                            self._transition_receipt_sizes,
                            self._transition_receipt_bytes,
                            self._host_reserved_bytes,
                        ) = prior_tables
                        for prior in prior_entries:
                            (
                                entry,
                                entry.device_tensor,
                                entry.host_tensor,
                                entry.residency,
                                entry.nbytes_value,
                                entry.writes,
                                entry.version,
                                entry.last_access,
                            ) = prior
                        raise

            for entry in update_entries:
                self._record(
                    "publish", session_id, state_id=entry.state_id,
                    version=entry.version, transition_id=transition_id,
                    digest=transition_digest, device=self.device.type,
                )

        return _detach_receipt_value(retained_receipt)

    def replay_transition_receipt(
        self, *, session_id: str, transition_id: str, transition_digest: str
    ) -> Optional[Dict[str, Any]]:
        """Return an effect-free retained receipt before expensive re-execution."""
        if not transition_id or not transition_digest:
            raise ValueError("transition_id and transition_digest are required")
        with self._lock:
            prior = self._transition_receipts.get((session_id, transition_id))
        if prior is None:
            return None
        if prior["transition_digest"] != transition_digest:
            raise StateTransitionCollision(
                f"transition {transition_id} was reused with different bytes"
            )
        self._record("replay", session_id, transition_id=transition_id,
                     digest=transition_digest)
        replay = _detach_receipt_value(prior)
        replay["replayed"] = True
        return replay

    def park_session(self, session_id: str) -> Dict[str, Any]:
        """Move this session's resident values to bounded host backing.

        Every failed state remains resident and authoritative.  The result
        reports only completed transitions, so admission code cannot mistake a
        scheduled or failed copy for reclaimed capacity.
        """
        entries = self._session_entries(session_id)
        moved_states = 0
        moved_bytes = 0
        already_states = 0
        failures = []

        for entry in entries:
            with entry.lock:
                if entry.residency is Residency.PARKED:
                    already_states += 1
                    continue
                source = entry.device_tensor
                if source is None:
                    failures.append(
                        {"state_id": entry.state_id, "error": "resident tensor is missing"}
                    )
                    continue
                if not self._reserve_host_bytes(entry.nbytes):
                    failures.append(
                        {
                            "state_id": entry.state_id,
                            "error": (
                                "persistent host backing exhausted: "
                                f"need {entry.nbytes} bytes"
                            ),
                        }
                    )
                    continue
                try:
                    parked = self._copy_to_host(source)
                except BaseException as exc:
                    self._release_host_bytes(entry.nbytes)
                    failures.append({"state_id": entry.state_id, "error": str(exc)})
                    logger.exception("Failed to park persistent state %s", entry.state_id)
                    continue

                # Publish the host value only after its copy has completed.
                entry.host_tensor = parked
                entry.device_tensor = None
                entry.residency = Residency.PARKED
                entry.parks += 1
                entry.last_access = time.time()
                moved_states += 1
                moved_bytes += entry.nbytes

        result = self._transfer_result(
            session_id=session_id,
            moved_states=moved_states,
            moved_bytes=moved_bytes,
            already_states=already_states,
            failures=failures,
        )
        logger.info("Persistent-state park result: %s", result)
        self._record("park_session", session_id)
        return result

    def restore_session(self, session_id: str) -> Dict[str, Any]:
        """Move this session's parked values back to the worker device."""
        entries = self._session_entries(session_id)
        moved_states = 0
        moved_bytes = 0
        already_states = 0
        failures = []

        for entry in entries:
            with entry.lock:
                if entry.residency is Residency.RESIDENT:
                    already_states += 1
                    continue
                source = entry.host_tensor
                if source is None:
                    failures.append(
                        {"state_id": entry.state_id, "error": "parked tensor is missing"}
                    )
                    continue
                try:
                    resident = self._copy_to_device(source)
                except BaseException as exc:
                    # The host tensor remains authoritative and reserved.
                    failures.append({"state_id": entry.state_id, "error": str(exc)})
                    logger.exception("Failed to restore persistent state %s", entry.state_id)
                    continue

                entry.device_tensor = resident
                entry.host_tensor = None
                entry.residency = Residency.RESIDENT
                entry.restores += 1
                entry.last_access = time.time()
                self._release_host_bytes(entry.nbytes)
                moved_states += 1
                moved_bytes += entry.nbytes

        result = self._transfer_result(
            session_id=session_id,
            moved_states=moved_states,
            moved_bytes=moved_bytes,
            already_states=already_states,
            failures=failures,
        )
        logger.info("Persistent-state restore result: %s", result)
        self._record("restore_session", session_id)
        return result

    def park_session_atomic(
        self, session_id: str, *, expected_state_ids: Optional[set[str]] = None,
    ) -> Dict[str, Any]:
        """Atomically park every resident state in one session.

        All entry locks are held in canonical order, capacity is reserved once,
        and every host copy is staged before any residency pointer changes.
        A failure therefore leaves the complete session resident.
        """
        self._require_live_session(session_id)
        entries = self._session_entries(session_id)
        if not entries:
            raise StateNotFound(f"session {session_id} has no persistent state")
        expected_ids = (
            {entry.state_id for entry in entries}
            if expected_state_ids is None else set(expected_state_ids)
        )
        if {entry.state_id for entry in entries} != expected_ids:
            raise RuntimeError("session membership differs from atomic park contract")
        with ExitStack() as locks:
            for entry in entries:
                locks.enter_context(entry.lock)
            with self._lock:
                if any(self._entries.get(entry.state_id) is not entry for entry in entries):
                    raise StateNotFound("session state changed while preparing atomic park")
            moving = [entry for entry in entries if entry.residency is Residency.RESIDENT]
            for entry in moving:
                if entry.draining or entry.active_borrows:
                    raise RuntimeError(
                        f"state {entry.state_id} is busy during atomic park"
                    )
                if entry.device_tensor is None:
                    raise StateNotFound(
                        f"resident state {entry.state_id} has no device tensor"
                    )
                for event in entry.pending_borrow_events:
                    event.synchronize()
                entry.pending_borrow_events.clear()
            reserve_bytes = sum(entry.nbytes for entry in moving)
            if reserve_bytes and not self._reserve_host_bytes(reserve_bytes):
                raise MemoryError(
                    "persistent host backing exhausted during atomic park: "
                    f"need {reserve_bytes} bytes"
                )
            staged: Dict[str, torch.Tensor] = {}
            try:
                for entry in moving:
                    staged[entry.state_id] = self._copy_to_host(entry.device_tensor)
            except BaseException:
                self._release_host_bytes(reserve_bytes)
                raise
            try:
                with self._lock:
                    current_ids = {
                        item.state_id for item in self._entries.values()
                        if item.session_id == session_id
                    }
                    if current_ids != expected_ids:
                        raise RuntimeError(
                            "session membership changed during atomic park"
                        )
                    now = time.time()
                    for entry in moving:
                        entry.host_tensor = staged[entry.state_id]
                        entry.device_tensor = None
                        entry.residency = Residency.PARKED
                        entry.parks += 1
                        entry.last_access = now
            except BaseException:
                self._release_host_bytes(reserve_bytes)
                raise
        result = self._transfer_result(
            session_id=session_id,
            moved_states=len(moving),
            moved_bytes=reserve_bytes,
            already_states=len(entries) - len(moving),
            failures=[],
        )
        self._record("park_session_atomic", session_id)
        return result

    def restore_session_atomic(
        self, session_id: str, *, expected_state_ids: Optional[set[str]] = None,
    ) -> Dict[str, Any]:
        """Atomically restore every parked state in one session.

        Device copies are staged before publication.  If allocation or copying
        fails, all host values remain authoritative and host accounting is
        unchanged.
        """
        self._require_live_session(session_id)
        entries = self._session_entries(session_id)
        if not entries:
            raise StateNotFound(f"session {session_id} has no persistent state")
        expected_ids = (
            {entry.state_id for entry in entries}
            if expected_state_ids is None else set(expected_state_ids)
        )
        if {entry.state_id for entry in entries} != expected_ids:
            raise RuntimeError("session membership differs from atomic restore contract")
        with ExitStack() as locks:
            for entry in entries:
                locks.enter_context(entry.lock)
            with self._lock:
                if any(self._entries.get(entry.state_id) is not entry for entry in entries):
                    raise StateNotFound("session state changed while preparing atomic restore")
            moving = [entry for entry in entries if entry.residency is Residency.PARKED]
            for entry in moving:
                if entry.draining or entry.active_borrows:
                    raise RuntimeError(
                        f"state {entry.state_id} is busy during atomic restore"
                    )
                if entry.host_tensor is None:
                    raise StateNotFound(
                        f"parked state {entry.state_id} has no host tensor"
                    )
            staged: Dict[str, torch.Tensor] = {}
            for entry in moving:
                staged[entry.state_id] = self._copy_to_device(entry.host_tensor)
            released_bytes = sum(entry.nbytes for entry in moving)
            with self._lock:
                current_ids = {
                    item.state_id for item in self._entries.values()
                    if item.session_id == session_id
                }
                if current_ids != expected_ids:
                    raise RuntimeError(
                        "session membership changed during atomic restore"
                    )
                now = time.time()
                for entry in moving:
                    entry.device_tensor = staged[entry.state_id]
                    entry.host_tensor = None
                    entry.residency = Residency.RESIDENT
                    entry.restores += 1
                    entry.last_access = now
                self._release_host_bytes_locked(released_bytes)
        result = self._transfer_result(
            session_id=session_id,
            moved_states=len(moving),
            moved_bytes=released_bytes,
            already_states=len(entries) - len(moving),
            failures=[],
        )
        self._record("restore_session_atomic", session_id)
        return result

    def get_parked_size_bytes(self, session_id: str) -> int:
        """Return the exact bytes a complete restore would allocate on device.

        The value is sampled from the authoritative entries while holding each
        entry lock.  Admission callers must still serialize the subsequent
        reservation and restore with the process-wide GPU guard so this sample
        cannot race another allocation-bearing operation.
        """
        total = 0
        for entry in self._session_entries(session_id):
            with entry.lock:
                if entry.residency is Residency.PARKED:
                    if entry.host_tensor is None:
                        raise RuntimeError(
                            f"parked persistent state {entry.state_id} has no host tensor"
                        )
                    total += int(entry.nbytes)
        return total

    def release(self, *, state_id: str, session_id: str) -> bool:
        """Destroy the owner's state.  Absent is idempotent; foreign is refused."""
        from djinn.wire.transport.protocol import LEASE_RENEW_STATE_ID

        if state_id == LEASE_RENEW_STATE_ID:
            return self.renew_session_lease(session_id)

        with self._lock:
            entry = self._entries.get(state_id)
        if entry is None:
            return False
        if entry.session_id != session_id:
            raise StateOwnershipViolation(f"state {state_id} belongs to another session")

        with entry.lock:
            self._drain_borrows_locked(entry)
            with self._lock:
                current = self._entries.get(state_id)
                if current is None:
                    return False
                if current is not entry:
                    raise RuntimeError(f"state {state_id} changed during release")
                if current.session_id != session_id:
                    raise StateOwnershipViolation(
                        f"state {state_id} belongs to another session"
                    )
                del self._entries[state_id]
                if entry.residency is Residency.PARKED:
                    self._release_host_bytes_locked(entry.nbytes)
            entry.device_tensor = None
            entry.host_tensor = None

        logger.info("Released state %s for session %s", state_id, session_id)
        if self._session_manager is not None:
            self._session_manager.release_ref(session_id, state_id)
        self._record("release", session_id, state_id=state_id)
        return True

    def release_session(self, session_id: str) -> int:
        """Drop every state owned by one session during lease cleanup."""
        entries = self._session_entries(session_id)
        released = 0
        for entry in entries:
            if self.release(state_id=entry.state_id, session_id=session_id):
                released += 1
        with self._lock:
            removed_keys = [
                key for key in self._transition_receipts if key[0] == session_id
            ]
            self._transition_receipts = {
                key: receipt
                for key, receipt in self._transition_receipts.items()
                if key[0] != session_id
            }
            self._transition_receipt_bytes -= sum(
                self._transition_receipt_sizes.pop(key) for key in removed_keys
            )
        self._record("close_session", session_id, released=released)
        return released

    def stats(self) -> Dict[str, Any]:
        """Return completed residency and capacity accounting."""
        with self._lock:
            entries = list(self._entries.values())
            host_reserved_bytes = self._host_reserved_bytes
            max_host_reserved_bytes = self._max_host_reserved_bytes
            transition_receipts = len(self._transition_receipts)
            transition_receipt_bytes = self._transition_receipt_bytes

        resident_bytes = 0
        parked_bytes = 0
        resident_states = 0
        parked_states = 0
        pinned_parked_bytes = 0
        sessions = set()
        for entry in entries:
            with entry.lock:
                sessions.add(entry.session_id)
                if entry.residency is Residency.RESIDENT:
                    resident_states += 1
                    resident_bytes += entry.nbytes
                else:
                    parked_states += 1
                    parked_bytes += entry.nbytes
                    if entry.host_tensor is not None and entry.host_tensor.is_pinned():
                        pinned_parked_bytes += entry.nbytes

        return {
            "device": str(self.device),
            "entries": len(entries),
            "sessions": len(sessions),
            "resident_states": resident_states,
            "parked_states": parked_states,
            "resident_bytes": resident_bytes,
            "parked_bytes": parked_bytes,
            "pinned_parked_bytes": pinned_parked_bytes,
            "host_capacity_bytes": self.host_capacity_bytes,
            "host_reserved_bytes": host_reserved_bytes,
            "max_host_reserved_bytes": max_host_reserved_bytes,
            "transition_receipts": transition_receipts,
            "transition_receipt_bytes": transition_receipt_bytes,
            "max_transition_receipts": self.max_transition_receipts,
            "max_transition_receipt_bytes": self.max_transition_receipt_bytes,
            "max_session_transition_receipts": self.max_session_transition_receipts,
            "max_session_transition_receipt_bytes": (
                self.max_session_transition_receipt_bytes
            ),
        }

    def session_stats(self, session_id: str) -> Dict[str, int]:
        entries = self._session_entries(session_id)
        with self._lock:
            receipt_keys = [
                key for key in self._transition_receipts if key[0] == session_id
            ]
            transition_receipts = len(receipt_keys)
            transition_receipt_bytes = sum(
                self._transition_receipt_sizes[key] for key in receipt_keys
            )
        resident_bytes = 0
        parked_bytes = 0
        resident_states = 0
        parked_states = 0
        for entry in entries:
            with entry.lock:
                if entry.residency is Residency.RESIDENT:
                    resident_states += 1
                    resident_bytes += entry.nbytes
                else:
                    parked_states += 1
                    parked_bytes += entry.nbytes
        return {
            "entries": len(entries),
            "resident_states": resident_states,
            "parked_states": parked_states,
            "resident_bytes": resident_bytes,
            "parked_bytes": parked_bytes,
            "transition_receipts": transition_receipts,
            "transition_receipt_bytes": transition_receipt_bytes,
        }

    def inventory(self) -> list[Dict[str, Any]]:
        """Return a stable metadata-only snapshot of private state.

        Tensor values never enter a resource report.  Each entry is locked
        while sampled so residency and byte accounting describe one completed
        placement state rather than a transition in flight.
        """
        with self._lock:
            entries = sorted(self._entries.values(), key=lambda item: item.state_id)
        result = []
        for entry in entries:
            with entry.lock:
                result.append({
                    "state_id": entry.state_id,
                    "session_id": entry.session_id,
                    "name": entry.name,
                    "residency": entry.residency.value,
                    "bytes": entry.nbytes,
                    "shape": list(self._backing_tensor(entry).shape),
                    "dtype": str(self._backing_tensor(entry).dtype),
                    "version": entry.version,
                })
        return result

    def export_session(self, session_id: str, epoch: int):
        """Create an immutable CPU bundle without changing source ownership."""
        from .state_transfer import TransferState, encode_bundle

        self._require_live_session(session_id)
        key = (session_id, epoch)
        with self._lock:
            existing = self._export_bundles.get(key)
            if existing is not None:
                return existing
            if session_id in self._prepared_export_sessions:
                raise RuntimeError(
                    f"session {session_id} already has an export preparation in progress"
                )
            # Publish the freeze before waiting for entry locks. Mutators check
            # it again after acquiring their entry lock, closing the race where
            # they passed a first check immediately before preparation.
            self._prepared_export_sessions.add(session_id)
        entries = self._session_entries(session_id)
        states = []
        # Holding every entry lock produces one session-level point-in-time
        # snapshot even when independent state IDs are being accessed.
        try:
            with ExitStack() as locks:
                for entry in entries:
                    locks.enter_context(entry.lock)
                for entry in entries:
                    source = self._backing_tensor(entry).detach()
                    snapshot = source.clone() if source.device.type == "cpu" else source.to("cpu")
                    states.append(
                        TransferState(
                            entry.state_id,
                            entry.name,
                            snapshot.contiguous(),
                            entry.version,
                        )
                    )
            bundle = encode_bundle(session_id, epoch, states)
            with self._lock:
                self._export_bundles[key] = bundle
                self._record("export_prepare", session_id, digest=bundle.digest,
                             epoch=epoch, states=len(states))
                return bundle
        except BaseException:
            with self._lock:
                self._prepared_export_sessions.discard(session_id)
            raise

    def commit_export(self, session_id: str, epoch: int, digest: str) -> Dict[str, Any]:
        """Atomically relinquish a previously exported source bundle."""
        with self._lock:
            committed = self._committed_exports.get(digest)
            if committed is not None:
                self._record("export_commit", session_id, digest=digest,
                             epoch=epoch, replayed=True)
                return dict(committed, replayed=True)
            bundle = self._export_bundles.get((session_id, epoch))
        if bundle is None or bundle.digest != digest:
            raise StateNotFound("prepared state export was not found")
        state_ids = [item["state_id"] for item in bundle.manifest]
        with self._lock:
            entries = [self._entries.get(state_id) for state_id in state_ids]
        if any(entry is None or entry.session_id != session_id for entry in entries):
            raise StateNotFound("prepared export no longer matches source state")

        host_bytes = 0
        with ExitStack() as locks:
            for entry in entries:
                locks.enter_context(entry.lock)
            for entry in entries:
                self._drain_borrows_locked(entry)
            with self._lock:
                if any(self._entries.get(entry.state_id) is not entry for entry in entries):
                    raise StateNotFound("source state changed while committing export")
                for entry in entries:
                    del self._entries[entry.state_id]
                    if entry.residency is Residency.PARKED:
                        host_bytes += entry.nbytes
                self._release_host_bytes_locked(host_bytes)
                receipt = {
                    "status": "success", "session_id": session_id,
                    "epoch": epoch, "bundle_digest": digest,
                    "released_states": len(entries), "replayed": False,
                }
                self._committed_exports[digest] = receipt
                self._prepared_export_sessions.discard(session_id)
            for entry in entries:
                entry.device_tensor = None
                entry.host_tensor = None
        if self._session_manager is not None:
            for state_id in state_ids:
                self._session_manager.release_ref(session_id, state_id)
        return dict(receipt)

    def abort_export(self, session_id: str, epoch: int, digest: str) -> Dict[str, Any]:
        """Forget an uncommitted prepared export; source state is unchanged."""
        with self._lock:
            bundle = self._export_bundles.get((session_id, epoch))
            if bundle is not None and bundle.digest == digest:
                del self._export_bundles[(session_id, epoch)]
                self._prepared_export_sessions.discard(session_id)
                return {"status": "success", "aborted": True, "bundle_digest": digest}
        if digest in self._committed_exports:
            raise StateNotFound("cannot abort an already committed export")
        self._record("export_abort", session_id)
        return {"status": "success", "aborted": False, "bundle_digest": digest}

    def import_session(self, bundle) -> Dict[str, Any]:
        """Atomically publish a validated bundle, with idempotent replay.

        Existing state IDs are rejected before any copy is attempted.  Newly
        staged entries are rolled back if a later copy or lease registration
        fails, so callers never observe half an imported session.
        """
        from .state_transfer import decode_bundle

        with self._lock:
            receipt = self._import_receipts.get(bundle.digest)
            if receipt is not None:
                return dict(receipt, replayed=True)
        states = decode_bundle(
            session_id=bundle.session_id,
            epoch=bundle.epoch,
            manifest=list(bundle.manifest),
            payload=bundle.payload,
            digest=bundle.digest,
        )
        with self._lock:
            conflicts = [item.state_id for item in states if item.state_id in self._entries]
        if conflicts:
            raise StateOwnershipViolation(
                "target already contains state IDs: " + ", ".join(conflicts)
            )

        self._ensure_session_lease(bundle.session_id)
        staged = []
        for item in states:
            resident = self._copy_to_device(item.tensor)
            staged.append(StateEntry(
                state_id=item.state_id, session_id=bundle.session_id,
                device_tensor=resident, host_tensor=None,
                residency=Residency.RESIDENT, nbytes_value=_tensor_nbytes(resident),
                name=item.name,
                version=item.version,
            ))

        receipt = {
            "status": "success",
            "session_id": bundle.session_id,
            "epoch": bundle.epoch,
            "bundle_digest": bundle.digest,
            "imported_states": len(states),
            "imported_bytes": len(bundle.payload),
            "replayed": False,
        }

        registered_refs = []
        try:
            if self._session_manager is not None:
                for entry in staged:
                    if not self._session_manager.register_ref(
                        bundle.session_id, entry.state_id, size_bytes=entry.nbytes
                    ):
                        raise RuntimeError(
                            f"session {bundle.session_id} lease expired during import"
                        )
                    registered_refs.append(entry.state_id)
            # One lock acquisition is the publication point: inventory/read
            # observers see either the old store or every imported state.
            with self._lock:
                replay = self._import_receipts.get(bundle.digest)
                if replay is not None:
                    for state_id in registered_refs:
                        self._session_manager.release_ref(bundle.session_id, state_id)
                    return dict(replay, replayed=True)
                conflicts = [
                    entry.state_id for entry in staged if entry.state_id in self._entries
                ]
                if conflicts:
                    raise StateOwnershipViolation(
                        "target already contains state IDs: " + ", ".join(conflicts)
                    )
                self._entries.update({entry.state_id: entry for entry in staged})
                self._import_receipts[bundle.digest] = receipt
        except BaseException:
            if self._session_manager is not None:
                for state_id in registered_refs:
                    self._session_manager.release_ref(bundle.session_id, state_id)
            raise

        self._record("import_commit", bundle.session_id)
        return dict(receipt)

    def renew_session_lease(self, session_id: str) -> bool:
        """Renew a managed session, cleaning it if its lease already expired."""
        if self._session_manager is None:
            return True
        if self._session_manager.heartbeat(session_id):
            self._record("lease_renew", session_id)
            return True
        self._record("lease_expired", session_id)
        self._session_manager.kill_session(session_id, only_if_expired=True)
        return False

    def _ensure_not_exporting(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._prepared_export_sessions:
                raise RuntimeError(
                    f"session {session_id} has a prepared state transfer; "
                    "mutating or executing it is fenced until commit or abort"
                )

    @staticmethod
    def _drain_borrows_locked(entry: StateEntry) -> None:
        """Fence new borrows and wait for all issued uses to complete."""
        entry.draining = True
        while entry.active_borrows:
            entry.borrow_condition.wait()
        for event in entry.pending_borrow_events:
            event.synchronize()
        entry.pending_borrow_events.clear()

    def _ensure_session_lease(self, session_id: str) -> None:
        if self._session_manager is None:
            return
        try:
            self._session_manager.create_session(session_id=session_id)
        except RuntimeError:
            # A new PERSIST after lease expiry starts a new incarnation only
            # after the old incarnation and all of its state are fully cleaned.
            self._session_manager.kill_session(session_id, only_if_expired=True)
            self._session_manager.create_session(session_id=session_id)

    def _require_live_session(self, session_id: str) -> None:
        if not self.renew_session_lease(session_id):
            raise StateNotFound(f"session {session_id} lease expired")

    def _copy_to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        source = tensor.detach()
        if self.device.type != "cuda":
            return source.to(self.device).clone().contiguous()
        if not torch.cuda.is_available():
            raise RuntimeError(f"cannot restore persistent state to unavailable {self.device}")
        if source.device == self.device:
            return source.clone().contiguous()
        if source.device.type != "cpu":
            return source.to(self.device).contiguous()

        with self._copy_lock, torch.cuda.device(self.device):
            stream = self._get_copy_stream()
            current = torch.cuda.current_stream(self.device)
            stream.wait_stream(current)
            target = torch.empty_like(
                source,
                device=self.device,
                memory_format=torch.contiguous_format,
            )
            with torch.cuda.stream(stream):
                target.copy_(source, non_blocking=source.is_pinned())
                target.record_stream(stream)
                completed = torch.cuda.Event()
                completed.record(stream)
            completed.synchronize()
        return target

    def _copy_to_host(self, tensor: torch.Tensor) -> torch.Tensor:
        source = tensor.detach()
        should_pin = self.device.type == "cuda" and torch.cuda.is_available()
        host = torch.empty_like(
            source,
            device="cpu",
            pin_memory=should_pin,
            memory_format=torch.contiguous_format,
        )
        if not source.is_cuda:
            host.copy_(source.to("cpu"))
            return host

        with self._copy_lock, torch.cuda.device(source.device):
            stream = self._get_copy_stream()
            current = torch.cuda.current_stream(source.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                host.copy_(source, non_blocking=True)
                source.record_stream(stream)
                completed = torch.cuda.Event()
                completed.record(stream)
            completed.synchronize()
        return host

    def _get_copy_stream(self) -> torch.cuda.Stream:
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=self.device)
        return self._copy_stream

    def _reserve_host_bytes(self, size_bytes: int) -> bool:
        with self._lock:
            if self._host_reserved_bytes + size_bytes > self.host_capacity_bytes:
                return False
            self._host_reserved_bytes += size_bytes
            self._max_host_reserved_bytes = max(
                self._max_host_reserved_bytes,
                self._host_reserved_bytes,
            )
            return True

    def _release_host_bytes(self, size_bytes: int) -> None:
        with self._lock:
            self._release_host_bytes_locked(size_bytes)

    def _release_host_bytes_locked(self, size_bytes: int) -> None:
        self._host_reserved_bytes -= size_bytes
        if self._host_reserved_bytes < 0:
            raise RuntimeError("persistent host-byte accounting became negative")

    def _session_entries(self, session_id: str) -> list[StateEntry]:
        with self._lock:
            return sorted(
                (
                    entry
                    for entry in self._entries.values()
                    if entry.session_id == session_id
                ),
                key=lambda entry: entry.state_id,
            )

    def _require(self, state_id: str, session_id: str) -> StateEntry:
        with self._lock:
            entry = self._entries.get(state_id)
        if entry is None:
            raise StateNotFound(f"state {state_id} not found")
        if entry.session_id != session_id:
            raise StateOwnershipViolation(f"state {state_id} belongs to another session")
        return entry

    @staticmethod
    def _backing_tensor(entry: StateEntry) -> torch.Tensor:
        tensor = (
            entry.device_tensor
            if entry.residency is Residency.RESIDENT
            else entry.host_tensor
        )
        if tensor is None:
            raise RuntimeError(
                f"state {entry.state_id} has no tensor in {entry.residency.value} tier"
            )
        return tensor

    def _transfer_result(
        self,
        *,
        session_id: str,
        moved_states: int,
        moved_bytes: int,
        already_states: int,
        failures: list[Dict[str, str]],
    ) -> Dict[str, Any]:
        return {
            "session_id": session_id,
            "moved_states": moved_states,
            "moved_bytes": moved_bytes,
            "already_states": already_states,
            "failed_states": len(failures),
            "failures": failures,
            **self.session_stats(session_id),
        }


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.element_size() * tensor.numel()


_store: Optional[PersistentStateStore] = None
_store_lock = threading.Lock()


def get_persistent_state_store() -> PersistentStateStore:
    """Return the process-wide store."""
    global _store
    with _store_lock:
        if _store is None:
            from djinn.server.session_manager import get_session_manager

            _store = PersistentStateStore(session_manager=get_session_manager())
        return _store


def peek_persistent_state_store() -> Optional[PersistentStateStore]:
    """Observe the process store without creating runtime state."""
    with _store_lock:
        return _store


def reset_persistent_state_store() -> None:
    """Drop the process-wide store (tests only)."""
    global _store
    with _store_lock:
        _store = None
