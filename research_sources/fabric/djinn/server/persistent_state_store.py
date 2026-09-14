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
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)

_DEFAULT_HOST_CAPACITY_GB = 32.0
_HOST_CAPACITY_ENV = "DJINN_PERSISTENT_HOST_CAPACITY_GB"


class StateNotFound(KeyError):
    """The requested state is not held by this worker."""


class StateOwnershipViolation(PermissionError):
    """The requesting session does not own the requested state."""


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
    lock: threading.RLock = field(
        default_factory=threading.RLock,
        repr=False,
        compare=False,
    )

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


class PersistentStateStore:
    """Hold designated state until its owner closes or the session is released."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        *,
        host_capacity_bytes: Optional[int] = None,
        session_manager: Optional[Any] = None,
    ) -> None:
        if device is None:
            device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        self.device = torch.device(device)
        if host_capacity_bytes is None:
            host_capacity_bytes = _configured_host_capacity_bytes()
        if host_capacity_bytes < 0:
            raise ValueError("host_capacity_bytes must be non-negative")

        self.host_capacity_bytes = int(host_capacity_bytes)
        self._host_reserved_bytes = 0
        self._max_host_reserved_bytes = 0
        self._entries: Dict[str, StateEntry] = {}
        # Successful imports are immutable receipts keyed by bundle digest.
        # They make acknowledgement-loss retries effect-free.
        self._import_receipts: Dict[str, Dict[str, Any]] = {}
        self._export_bundles: Dict[tuple[str, int], Any] = {}
        self._committed_exports: Dict[str, Dict[str, Any]] = {}
        self._prepared_export_sessions: set[str] = set()
        self._lock = threading.RLock()
        self._session_manager = session_manager
        if self._session_manager is not None:
            self._session_manager.register_cleanup_callback(self.release_session)

        # One dedicated stream lets copies overlap worker compute while the
        # host-side lock keeps enqueue order deterministic across RPC threads.
        self._copy_lock = threading.Lock()
        self._copy_stream: Optional[torch.cuda.Stream] = None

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
        self._require_live_session(session_id)
        entry = self._require(state_id, session_id)
        with entry.lock:
            tensor = self._backing_tensor(entry)
            source = tensor.detach()
            # A device change already allocates independent storage.  Clone
            # only CPU-backed values so resident CUDA reads do not incur a
            # redundant second host allocation and memcpy.
            result = source.clone() if source.device.type == "cpu" else source.to("cpu")
            entry.reads += 1
            entry.last_access = time.time()
            return result

    def borrow_for_execution(self, *, state_id: str, session_id: str) -> torch.Tensor:
        """Return the worker-resident tensor for worker-local computation.

        This is the whole point of designating state: a computation can consume
        it in place, with no worker->client->worker round trip and no tensor
        bytes leaving the worker. ``read`` is the client-facing snapshot; this is
        the execution-facing borrow.

        A parked value is restored to the device first, so parking stays
        invisible to the computation. The returned tensor is the live entry, not
        a copy -- callers must treat it as read-only, which the subgraph executor
        does because it only ever reads inputs.
        """
        self._ensure_not_exporting(session_id)
        self._require_live_session(session_id)
        entry = self._require(state_id, session_id)
        with entry.lock:
            self._ensure_not_exporting(session_id)
            if entry.residency is Residency.RESIDENT:
                tensor = entry.device_tensor
                if tensor is None:
                    raise StateNotFound(
                        f"state {state_id} is marked resident but has no tensor"
                    )
            else:
                source = entry.host_tensor
                if source is None:
                    raise StateNotFound(f"state {state_id} is parked but has no tensor")
                # Restore in place so the computation sees device-resident state
                # and the accounting stops charging host capacity for it.
                resident = self._copy_to_device(source)
                entry.device_tensor = resident
                entry.host_tensor = None
                entry.residency = Residency.RESIDENT
                entry.restores += 1
                self._release_host_bytes(entry.nbytes)
                tensor = resident
            entry.borrows += 1
            entry.last_access = time.time()
            return tensor

    def write(self, *, state_id: str, session_id: str, tensor: torch.Tensor) -> StateEntry:
        """Replace the owner's value while preserving its current tier."""
        if not torch.is_tensor(tensor):
            raise TypeError(f"persistent state requires a tensor, got {type(tensor)!r}")
        self._ensure_not_exporting(session_id)
        self._require_live_session(session_id)
        entry = self._require(state_id, session_id)

        with entry.lock:
            self._ensure_not_exporting(session_id)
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
            entry.last_access = time.time()
            return entry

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
        return result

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
        return True

    def release_session(self, session_id: str) -> int:
        """Drop every state owned by one session during lease cleanup."""
        entries = self._session_entries(session_id)
        released = 0
        for entry in entries:
            if self.release(state_id=entry.state_id, session_id=session_id):
                released += 1
        return released

    def stats(self) -> Dict[str, Any]:
        """Return completed residency and capacity accounting."""
        with self._lock:
            entries = list(self._entries.values())
            host_reserved_bytes = self._host_reserved_bytes
            max_host_reserved_bytes = self._max_host_reserved_bytes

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
        }

    def session_stats(self, session_id: str) -> Dict[str, int]:
        entries = self._session_entries(session_id)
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
                    states.append(TransferState(entry.state_id, entry.name, snapshot.contiguous()))
            bundle = encode_bundle(session_id, epoch, states)
            with self._lock:
                self._export_bundles[key] = bundle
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

        return dict(receipt)

    def renew_session_lease(self, session_id: str) -> bool:
        """Renew a managed session, cleaning it if its lease already expired."""
        if self._session_manager is None:
            return True
        if self._session_manager.heartbeat(session_id):
            return True
        self._session_manager.kill_session(session_id, only_if_expired=True)
        return False

    def _ensure_not_exporting(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._prepared_export_sessions:
                raise RuntimeError(
                    f"session {session_id} has a prepared state transfer; "
                    "mutating or executing it is fenced until commit or abort"
                )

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
