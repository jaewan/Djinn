"""Bounded, stop-and-wait identities for semantic model steps.

This module owns metadata only.  Response buffers and their budget leases stay
with the worker's existing output owners.  Sequence numbers count *attempts*,
including refusals; a KV version counts committed mutations.  Keeping these
separate prevents a delayed, refused request from becoming a new request later.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Optional


class ModelStepError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _uint(value: Any, name: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < int(positive):
        raise ModelStepError("MODEL_STEP_INVALID", f"{name} must be a {'positive' if positive else 'non-negative'} integer")
    return value


@dataclass(frozen=True)
class ModelStepIdentity:
    worker_epoch: str
    session_id: str
    session_epoch: int
    sequence: int
    base_version: int
    acknowledged: int

    @classmethod
    def parse(cls, value: Any, session_id: str, session_epoch: int,
              worker_epoch: str) -> "ModelStepIdentity":
        if type(value) is not dict or set(value) != {
                "worker_epoch", "sequence", "base_version", "acknowledged"}:
            raise ModelStepError("MODEL_STEP_INVALID", "model_step requires worker_epoch, sequence, base_version and acknowledged")
        supplied = value["worker_epoch"]
        if not isinstance(supplied, str) or not supplied or supplied != worker_epoch:
            raise ModelStepError("MODEL_STEP_WORKER_CHANGED", "worker incarnation differs; the previous outcome is unknown")
        sequence = _uint(value["sequence"], "sequence", positive=True)
        base = _uint(value["base_version"], "base_version")
        acknowledged = _uint(value["acknowledged"], "acknowledged")
        if acknowledged != sequence - 1:
            raise ModelStepError("MODEL_STEP_INVALID", "each new step must acknowledge its immediately preceding attempt")
        return cls(supplied, session_id, session_epoch, sequence, base, acknowledged)


@dataclass(eq=False)
class ModelStepRecord:
    identity: ModelStepIdentity
    digest: str
    state: "ModelStepSession"
    committed: bool = False
    terminal: bool = False
    response: Any = None
    segments: Any = None
    charge_key: Any = None
    metadata_lease: Any = None
    expiry: Any = None
    senders: int = 0
    retired: bool = False

    def validate_publication(self, current_version: int) -> None:
        """Called under the KV and exact-session publication guards."""
        with self.state.lock:
            if (self.state.current is not self or self.terminal or self.committed
                    or self.state.version != current_version
                    or self.identity.base_version != current_version):
                raise ModelStepError("MODEL_STEP_VERSION_CONFLICT", "KV version changed before publication")

    def committed_publication(self, new_version: int) -> None:
        # This is deliberately no-await and allocation-free relative to the
        # pre-created record, in the same guarded section as the KV swap.
        with self.state.lock:
            self.state.version = new_version
            self.committed = True


@dataclass(eq=False)
class ModelStepSession:
    epoch: int
    lock: Any
    version: int = 0
    sequence: int = 0
    current: Optional[ModelStepRecord] = None


#: Admission refusals that prove this exact attempt never ran and cannot run
#: later. Sessions are never dropped from the ledger, ``state.sequence`` only
#: grows within an incarnation, and ``begin`` installs only ``state.sequence + 1``
#: (or sequence 1 of a newer incarnation), so a sequence names at most one
#: installed attempt per incarnation. An identical copy admitted earlier would
#: meet the same refusal in ``begin``. Not STALE or SESSION_RETIRED: there the
#: client's own earlier attempt may have committed. Not CAPACITY: record
#: capacity shrinks when replies retire, so an identical copy waiting between
#: ``inspect`` and ``begin`` can still be installed (red team, 1 Dec 2026).
NEVER_EXECUTED = frozenset({"MODEL_STEP_ID_CONFLICT", "MODEL_STEP_SEQUENCE", "MODEL_STEP_BUSY",
                            "MODEL_STEP_VERSION_CONFLICT"})


class ModelStepLedger:
    """One latest attempt per session, with monotone attempt/version fences.

    Callers serialize admission on the worker event loop.  The lock also
    protects the synchronous KV-publication callback and explicit retirement.
    Never invoke tensor destruction or await I/O while holding it.
    """

    def __init__(self, max_sessions: int = 4096):
        if type(max_sessions) is not int or max_sessions <= 0:
            raise ValueError("max_sessions must be a positive integer")
        self.max_sessions = max_sessions
        self._sessions = {}
        self._records = set()
        self._lock = threading.RLock()

    def inspect(self, identity: ModelStepIdentity, digest: str):
        """Return (disposition, record) without creating or renewing a lease."""
        with self._lock:
            state = self._sessions.get(identity.session_id)
            if state is None or identity.session_epoch > state.epoch:
                if identity.sequence != 1 or identity.base_version != 0:
                    raise ModelStepError("MODEL_STEP_VERSION_CONFLICT", "a fresh session starts at sequence 1 and version 0")
                if state is None and len(self._sessions) >= self.max_sessions:
                    raise ModelStepError("MODEL_STEP_CAPACITY", "model-step session capacity is exhausted")
                previous = state.current if state is not None else None
                if previous is not None and not previous.terminal:
                    raise ModelStepError("MODEL_STEP_BUSY", "the previous incarnation is still running")
                self._check_record_capacity(previous)
                return "new", previous
            if identity.session_epoch < state.epoch:
                raise ModelStepError("MODEL_STEP_SESSION_RETIRED", "session incarnation is no longer current")
            record = state.current
            if identity.sequence == state.sequence and record is not None:
                if record.identity != identity or record.digest != digest:
                    raise ModelStepError("MODEL_STEP_ID_CONFLICT", "retry differs from the original serialized request")
                if not record.terminal:
                    return "pending", record
                if record.retired or record.response is None:
                    return "expired", record
                return "replay", record
            if identity.sequence <= state.sequence:
                raise ModelStepError("MODEL_STEP_STALE", "attempt is older than the retained sequence")
            if identity.sequence != state.sequence + 1:
                raise ModelStepError("MODEL_STEP_SEQUENCE", "attempt sequence is not the next sequence")
            if record is not None and not record.terminal:
                raise ModelStepError("MODEL_STEP_BUSY", "the preceding attempt is still running")
            if identity.base_version != state.version:
                raise ModelStepError("MODEL_STEP_VERSION_CONFLICT", "expected KV version is stale")
            self._check_record_capacity(record)
            return "new", record

    def refusal_metrics(self, identity: ModelStepIdentity, code: str) -> dict:
        """Metrics for an ``inspect`` refusal of ``identity``.

        Only for refusals raised by ``inspect`` before admission: ``begin``'s
        "changed during admission" refusal can coincide with this very payload
        being installed by an earlier copy, so it claims nothing.
        """
        metrics = {}
        if code in NEVER_EXECUTED:
            metrics["model_step"] = {
                "worker_epoch": identity.worker_epoch, "sequence": identity.sequence,
                "base_version": identity.base_version, "version": identity.base_version,
                "effect": "not_committed"}
        with self._lock:
            state = self._sessions.get(identity.session_id)
            if state is not None and state.epoch == identity.session_epoch:
                metrics["model_step_state"] = {
                    "worker_epoch": identity.worker_epoch, "session_id": identity.session_id,
                    "session_epoch": identity.session_epoch,
                    "sequence": state.sequence, "version": state.version}
        return metrics

    def _check_record_capacity(self, previous):
        # A reply still being sent cannot be reclaimed merely because its
        # session advanced. Bound those retired records as well as sessions.
        reclaimable = int(previous is not None and previous in self._records
                          and previous.terminal and not previous.senders)
        if len(self._records) - reclaimable >= self.max_sessions:
            raise ModelStepError("MODEL_STEP_CAPACITY", "model-step reply capacity is exhausted")

    def begin(self, identity: ModelStepIdentity, digest: str):
        """Install an attempt after its exact session hold has been admitted."""
        with self._lock:
            disposition, previous = self.inspect(identity, digest)
            if disposition != "new":
                raise ModelStepError("MODEL_STEP_BUSY", "attempt changed during admission")
            state = self._sessions.get(identity.session_id)
            if state is None or identity.session_epoch > state.epoch:
                state = ModelStepSession(identity.session_epoch, self._lock)
                self._sessions[identity.session_id] = state
            if previous is not None:
                previous.retired = True
            record = ModelStepRecord(identity, digest, state)
            state.current = record
            state.sequence = identity.sequence
            self._records.add(record)
            return record, previous

    def finish(self, record: ModelStepRecord, response: Any, segments: Any,
               charge_key: Any, metadata_lease: Any = None) -> None:
        with self._lock:
            if record.terminal:
                return
            record.response = response
            record.segments = segments
            record.charge_key = charge_key
            record.metadata_lease = metadata_lease
            record.terminal = True

    def records(self):
        with self._lock:
            return tuple(self._records)

    def retire(self, record: ModelStepRecord) -> Any:
        """Move a reply out of the lock when its final sender has gone."""
        with self._lock:
            record.retired = True
            if record.senders:
                return None
            response, segments = record.response, record.segments
            record.response = record.segments = None
            key, record.charge_key = record.charge_key, None
            metadata_lease, record.metadata_lease = record.metadata_lease, None
            self._records.discard(record)
            return key, response, segments, metadata_lease

    def borrow(self, record: ModelStepRecord) -> bool:
        with self._lock:
            if record.retired or record.response is None:
                return False
            record.senders += 1
            return True

    def release_borrow(self, record: ModelStepRecord) -> Any:
        with self._lock:
            if record.senders <= 0:
                raise RuntimeError("model-step response borrow underflow")
            record.senders -= 1
            if record.retired and not record.senders:
                response, segments = record.response, record.segments
                record.response = record.segments = None
                key, record.charge_key = record.charge_key, None
                metadata_lease, record.metadata_lease = record.metadata_lease, None
                self._records.discard(record)
                return key, response, segments, metadata_lease
            return None
