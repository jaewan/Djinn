"""Deterministic coordinator state machine for Djinn Fabric protocol v1."""

from __future__ import annotations

import logging
import math
import secrets
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Set, Tuple, cast

from .admission import WorkerAdmissionPolicy
from .mock_worker import WorkerAdapter, WorkerFenceError
from .model_manifest import ModelManifestRegistry
from .protocol import (
    MAX_IDENTIFIER_BYTES,
    MAX_INTEGER,
    PROTOCOL_VERSION,
    ErrorCode,
    ExecutionStatus,
    Operation,
    Request,
    RequestValidationError,
    Response,
    SessionHandle,
    SessionPhase,
    UnsupportedProtocolVersion,
    validate_request,
)
from .retention import MetadataRetentionPolicy


_TERMINAL_PHASES = {SessionPhase.CLOSED, SessionPhase.EXPIRED}
logger = logging.getLogger(__name__)


class ManualClock:
    """A monotonic clock controlled explicitly by deterministic tests."""

    def __init__(self, initial: float = 0.0):
        self._now = float(initial)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            raise ValueError("clock advance must be finite and nonnegative")
        self._now += seconds
        return self._now


@dataclass
class _Execution:
    execution_id: str
    epoch: int
    worker_id: str
    value: Any = None
    status: ExecutionStatus = ExecutionStatus.DISPATCHED
    queue_deadline: Optional[float] = None
    output_id: Optional[str] = None


@dataclass
class _WorkerAdmissionState:
    active: Set[Tuple[str, str]] = field(default_factory=set)
    queued: Deque[Tuple[str, str]] = field(default_factory=deque)
    high_water_active: int = 0
    high_water_queued: int = 0


@dataclass
class _CreateRecord:
    fingerprint: str
    session_id: str
    response: Optional[Response]
    terminal_at: Optional[float] = None


@dataclass
class _Session:
    handle: SessionHandle
    tenant_id: str
    epoch: int
    phase: SessionPhase
    lease_deadline: float
    owner_worker: Optional[str]
    state_worker: Optional[str]
    create_dedupe_key: Tuple[str, str]
    terminated_at: Optional[float] = None
    next_sequence: int = 1
    model_manifest_digest: Optional[str] = None
    active_execution: Optional[str] = None
    executions: Dict[str, _Execution] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    dedupe: OrderedDict[str, Tuple[str, Response]] = field(default_factory=OrderedDict)


class FabricCoordinator:
    """In-memory protocol-v1 authority over trusted worker adapters.

    The coordinator is deliberately deterministic when supplied a ``ManualClock`` and ID
    factories.  Its in-memory metadata is not durable; coordinator failure therefore loses all
    sessions in v1 rather than providing an exactly-once guarantee.
    """

    def __init__(
        self,
        workers: Iterable[WorkerAdapter],
        *,
        clock: Callable[[], float] = time.monotonic,
        lease_duration: float = 30.0,
        retention: Optional[MetadataRetentionPolicy] = None,
        admission: Optional[WorkerAdmissionPolicy] = None,
        manifest_registry: Optional[ModelManifestRegistry] = None,
        session_id_factory: Callable[[], str] = lambda: "session_" + uuid.uuid4().hex,
        capability_factory: Callable[[], str] = lambda: secrets.token_hex(32),
    ):
        worker_list = list(workers)
        if not worker_list:
            raise ValueError("at least one worker is required")
        if (
            isinstance(lease_duration, bool)
            or not isinstance(lease_duration, (int, float))
            or not math.isfinite(lease_duration)
            or lease_duration <= 0
        ):
            raise ValueError("lease_duration must be positive and finite")
        self.workers: Dict[str, WorkerAdapter] = {worker.worker_id: worker for worker in worker_list}
        if len(self.workers) != len(worker_list):
            raise ValueError("worker IDs must be unique")
        self.clock = clock
        self.lease_duration = float(lease_duration)
        self.retention = retention if retention is not None else MetadataRetentionPolicy()
        if not isinstance(self.retention, MetadataRetentionPolicy):
            raise TypeError("retention must be a MetadataRetentionPolicy")
        self.admission = admission if admission is not None else WorkerAdmissionPolicy()
        if not isinstance(self.admission, WorkerAdmissionPolicy):
            raise TypeError("admission must be a WorkerAdmissionPolicy")
        if manifest_registry is None:
            manifest_registry = ModelManifestRegistry()
        elif not isinstance(manifest_registry, ModelManifestRegistry):
            raise TypeError("manifest_registry must be a ModelManifestRegistry")
        self.manifest_registry = manifest_registry
        self.default_worker_id = min(self.workers)
        self.session_id_factory = session_id_factory
        self.capability_factory = capability_factory
        self._lock = threading.RLock()
        self.sessions: Dict[str, _Session] = {}
        self.create_dedupe: Dict[Tuple[str, str], _CreateRecord] = {}
        self._transition_log: Deque[Dict[str, Any]] = deque()
        self._terminal_order: OrderedDict[str, float] = OrderedDict()
        self._detached_create_order: OrderedDict[Tuple[str, str], float] = OrderedDict()
        self._reserved_session_ids: Set[str] = set()
        self._live_session_count = 0
        self._transition_events_dropped = 0
        self._dedupe_entries_dropped = 0
        self._gc_totals: Counter = Counter()
        self._worker_admission: Dict[str, _WorkerAdmissionState] = {
            worker_id: _WorkerAdmissionState() for worker_id in self.workers
        }
        self._admission_totals: Counter = Counter()

    def handle(self, authenticated_tenant: str, request: Any) -> Response:
        """Apply a client request using authenticated transport identity as authority."""

        with self._lock:
            return self._handle_locked(authenticated_tenant, request)

    def _handle_locked(self, authenticated_tenant: str, request: Any) -> Response:
        """Linearized implementation; the mock holds one lock across adapter effects."""

        basic_error = self._validate_basic(request)
        if basic_error is not None:
            return basic_error
        if not self._is_bounded_identifier(authenticated_tenant):
            return self._error(
                request,
                ErrorCode.UNAUTHORIZED,
                "authenticated tenant identity is invalid",
            )
        now = self._read_clock()
        self._collect_garbage_locked(now)
        try:
            fingerprint = request.fingerprint()
        except (TypeError, ValueError) as exc:
            return self._error(request, ErrorCode.MALFORMED_REQUEST, "payload is not canonical JSON: %s" % exc)

        if request.operation == Operation.CREATE:
            return self._create(authenticated_tenant, request, fingerprint, now)
        if request.handle is None or request.epoch is None or request.sequence < 1:
            return self._error(
                request,
                ErrorCode.MALFORMED_REQUEST,
                "session operations require a handle, positive epoch, and sequence >= 1",
            )

        session = self.sessions.get(request.handle.session_id)
        if session is None:
            return self._error(request, ErrorCode.UNKNOWN_SESSION, "unknown session")
        if (
            authenticated_tenant != session.tenant_id
            or not secrets.compare_digest(request.handle.capability, session.handle.capability)
        ):
            return self._error(request, ErrorCode.UNAUTHORIZED, "tenant or capability does not authorize session")

        expired = self._expire_if_due(session, now)
        self._expire_queued_executions_at(now)
        prior = session.dedupe.get(request.idempotency_key)
        if session.phase in _TERMINAL_PHASES:
            if session.phase == SessionPhase.CLOSED and request.operation == Operation.CLOSE and prior:
                prior_fingerprint, prior_response = prior
                if prior_fingerprint == fingerprint:
                    return prior_response.as_replay()
            code = ErrorCode.LEASE_EXPIRED if session.phase == SessionPhase.EXPIRED else ErrorCode.SESSION_CLOSED
            response = self._error(request, code, "session is terminal", session)
            if expired:
                self._collect_garbage_locked(now)
            return response
        if prior is not None:
            prior_fingerprint, prior_response = prior
            if prior_fingerprint != fingerprint:
                return self._error(
                    request,
                    ErrorCode.IDEMPOTENCY_CONFLICT,
                    "idempotency key was already used for a different request",
                    session,
                )
            return prior_response.as_replay()

        if request.epoch != session.epoch:
            return self._error(
                request,
                ErrorCode.STALE_EPOCH,
                "request epoch %s does not match current epoch %s" % (request.epoch, session.epoch),
                session,
            )
        if request.sequence != session.next_sequence:
            return self._error(
                request,
                ErrorCode.OUT_OF_ORDER,
                "request sequence %s does not match next sequence %s"
                % (request.sequence, session.next_sequence),
                session,
            )

        if request.operation == Operation.RENEW_LEASE:
            return self._renew_lease(session, request, fingerprint, now)
        if request.operation == Operation.CLOSE:
            return self._close(session, request, fingerprint, now)
        if request.operation == Operation.EXECUTE:
            return self._execute(session, request, fingerprint, now)
        if request.operation == Operation.CANCEL:
            return self._cancel(session, request, fingerprint, now)

        handlers = {
            Operation.REGISTER: self._register,
            Operation.EXECUTION_STATUS: self._execution_status,
            Operation.PARK: self._park,
            Operation.RESTORE: self._restore,
            Operation.MOVE: self._move,
            Operation.MATERIALIZE: self._materialize,
        }
        handler = handlers.get(request.operation)
        if handler is None:
            return self._error(request, ErrorCode.MALFORMED_REQUEST, "unsupported operation", session)
        return handler(session, request, fingerprint)

    def complete_execution(
        self, session_id: str, worker_id: str, epoch: int, execution_id: str
    ) -> Response:
        """Apply a worker completion event; stale completions have no coordinator effect."""

        with self._lock:
            return self._complete_execution_locked(session_id, worker_id, epoch, execution_id)

    def _complete_execution_locked(
        self, session_id: str, worker_id: str, epoch: int, execution_id: str
    ) -> Response:
        if (
            not self._is_bounded_identifier(session_id)
            or not self._is_bounded_identifier(worker_id)
            or not self._is_bounded_identifier(execution_id)
            or isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or epoch < 1
            or epoch > MAX_INTEGER
        ):
            return Response(
                ok=False,
                operation=Operation.EXECUTE,
                idempotency_key="",
                error=ErrorCode.MALFORMED_REQUEST,
                message="worker completion fields are invalid",
            )
        request = Request(
            operation=Operation.EXECUTE,
            idempotency_key="worker-completion:" + execution_id,
            sequence=0,
            epoch=epoch,
            payload={"execution_id": execution_id, "worker_id": worker_id},
        )
        now = self._read_clock()
        self._collect_garbage_locked(now)
        session = self.sessions.get(session_id)
        if session is None:
            return self._error(request, ErrorCode.UNKNOWN_SESSION, "unknown session")
        expired = self._expire_if_due(session, now)
        if session.phase in _TERMINAL_PHASES:
            code = ErrorCode.LEASE_EXPIRED if session.phase == SessionPhase.EXPIRED else ErrorCode.SESSION_CLOSED
            response = self._error(request, code, "terminal session rejects completion", session)
            if expired:
                self._collect_garbage_locked(now)
            return response
        if epoch != session.epoch or worker_id != session.owner_worker:
            return self._error(request, ErrorCode.STALE_EPOCH, "stale worker completion", session)
        execution = session.executions.get(execution_id)
        if (
            session.active_execution != execution_id
            or execution is None
            or execution.status != ExecutionStatus.DISPATCHED
        ):
            return self._error(
                request, ErrorCode.EXECUTION_NOT_FOUND, "execution is not dispatched", session
            )
        admission_key = (session_id, execution_id)
        worker_admission = self._worker_admission[worker_id]
        if admission_key not in worker_admission.active:
            raise RuntimeError("dispatched execution has no active admission slot")
        worker = self.workers[worker_id]
        try:
            output = worker.complete(session_id, epoch, execution_id)
        except (KeyError, RuntimeError, WorkerFenceError) as exc:
            return self._worker_rejected(request, session, "complete", exc)

        previous = session.phase
        output_id = "output:" + execution_id
        execution.status = ExecutionStatus.COMPLETED
        execution.value = None
        execution.output_id = output_id
        worker_admission.active.remove(admission_key)
        session.outputs[output_id] = output
        session.active_execution = None
        session.phase = SessionPhase.READY
        self._trace(session, "worker_complete", previous)
        self._admission_totals["completed"] += 1
        self._drain_worker_queue(worker_id, now)
        return Response(
            ok=True,
            operation=Operation.EXECUTE,
            idempotency_key=request.idempotency_key,
            epoch=session.epoch,
            phase=session.phase,
            data={"execution_id": execution_id, "output_id": output_id},
        )

    def expire_due_sessions(self) -> List[str]:
        """Expire every due lease in stable session-ID order."""

        with self._lock:
            return self._expire_due_sessions_locked()

    def _expire_due_sessions_locked(self) -> List[str]:
        now = self._read_clock()
        self._collect_garbage_locked(now)
        expired = self._expire_due_sessions_at(now)
        self._collect_garbage_locked(now)
        return expired

    def expire_due_executions(self) -> List[Tuple[str, str]]:
        """Expire queued wait budgets and promote eligible FIFO successors."""

        with self._lock:
            now = self._read_clock()
            self._collect_garbage_locked(now)
            return self._expire_queued_executions_at(now)

    def _expire_due_sessions_at(self, now: float) -> List[str]:
        due = [
            session_id
            for session_id, session in sorted(self.sessions.items())
            if session.phase not in _TERMINAL_PHASES and now >= session.lease_deadline
        ]
        for session_id in due:
            self._expire_if_due(self.sessions[session_id], now)
        return [
            session_id
            for session_id in due
            if self.sessions[session_id].phase == SessionPhase.EXPIRED
        ]

    def snapshot(self, session_id: str) -> Dict[str, Any]:
        """Return non-secret coordinator state for tests and reproducible artifacts."""

        with self._lock:
            return self._snapshot_locked(session_id)

    def _snapshot_locked(self, session_id: str) -> Dict[str, Any]:

        session = self.sessions[session_id]
        return {
            "session_id": session_id,
            "tenant_id": session.tenant_id,
            "epoch": session.epoch,
            "phase": session.phase.value,
            "lease_deadline": session.lease_deadline,
            "owner_worker": session.owner_worker,
            "state_worker": session.state_worker,
            "next_sequence": session.next_sequence,
            "active_execution": session.active_execution,
            "model_manifest_digest": session.model_manifest_digest,
            "execution_statuses": {
                key: value.status.value for key, value in sorted(session.executions.items())
            },
            "output_ids": sorted(session.outputs),
        }

    def collect_garbage(self) -> Dict[str, int]:
        """Collect expired/capacity-evicted terminal metadata in deterministic order."""

        with self._lock:
            return dict(self._collect_garbage_locked(self._read_clock()))

    @property
    def transition_log(self) -> List[Dict[str, Any]]:
        """Return a detached snapshot of the bounded transition history."""

        with self._lock:
            return deepcopy(list(self._transition_log))

    def metadata_snapshot(self) -> Dict[str, Any]:
        """Return non-secret retention counters and verify internal accounting."""

        with self._lock:
            self._assert_metadata_invariants()
            return {
                "live_sessions": self._live_session_count,
                "terminal_sessions": len(self._terminal_order),
                "retained_sessions": len(self.sessions),
                "active_create_records": self._live_session_count,
                "linked_terminal_create_records": len(self._terminal_order),
                "detached_create_tombstones": len(self._detached_create_order),
                "total_create_records": len(self.create_dedupe),
                "transition_events": len(self._transition_log),
                "transition_events_dropped": self._transition_events_dropped,
                "dedupe_entries_dropped": self._dedupe_entries_dropped,
                "gc_totals": dict(sorted(self._gc_totals.items())),
                "limits": asdict(self.retention),
            }

    def admission_snapshot(self) -> Dict[str, Any]:
        """Return non-secret worker slot/queue accounting after checking invariants."""

        with self._lock:
            self._assert_admission_invariants()
            workers = {}
            for worker_id, state in sorted(self._worker_admission.items()):
                workers[worker_id] = {
                    "active": len(state.active),
                    "queued": len(state.queued),
                    "active_execution_keys": sorted(state.active),
                    "queued_execution_keys": list(state.queued),
                    "high_water_active": state.high_water_active,
                    "high_water_queued": state.high_water_queued,
                }
            return {
                "workers": workers,
                "totals": dict(sorted(self._admission_totals.items())),
                "limits": asdict(self.admission),
            }

    def _collect_garbage_locked(self, now: float) -> Counter:
        collected: Counter = Counter()
        terminal_limit = self.retention.max_terminal_sessions
        terminal_ttl = self.retention.terminal_retention_seconds
        while self._terminal_order:
            session_id, terminated_at = next(iter(self._terminal_order.items()))
            ttl_due = now >= terminated_at and now - terminated_at >= terminal_ttl
            capacity_due = len(self._terminal_order) > terminal_limit
            if not ttl_due and not capacity_due:
                break
            reason = "ttl" if ttl_due else "capacity"
            self._terminal_order.popitem(last=False)
            session = self.sessions.pop(session_id)
            record = self.create_dedupe.get(session.create_dedupe_key)
            if record is None or record.terminal_at is None:
                raise RuntimeError("terminal session lost its create record")
            self._detached_create_order[session.create_dedupe_key] = record.terminal_at
            metric = "terminal_sessions_%s" % reason
            collected[metric] += 1
            self._gc_totals[metric] += 1
            self._append_transition(
                {
                    "session_id": session_id,
                    "event": "gc_terminal_session",
                    "from": session.phase.value,
                    "to": None,
                    "epoch": session.epoch,
                    "next_sequence": session.next_sequence,
                    "reason": reason,
                }
            )

        tombstone_limit = self.retention.max_create_tombstones
        tombstone_ttl = self.retention.create_tombstone_retention_seconds
        while self._detached_create_order:
            key, terminated_at = next(iter(self._detached_create_order.items()))
            ttl_due = now >= terminated_at and now - terminated_at >= tombstone_ttl
            capacity_due = len(self._detached_create_order) > tombstone_limit
            if not ttl_due and not capacity_due:
                break
            reason = "ttl" if ttl_due else "capacity"
            self._detached_create_order.popitem(last=False)
            record = self.create_dedupe.pop(key)
            self._reserved_session_ids.remove(record.session_id)
            metric = "create_tombstones_%s" % reason
            collected[metric] += 1
            self._gc_totals[metric] += 1
            self._append_transition(
                {
                    "session_id": record.session_id,
                    "event": "gc_create_tombstone",
                    "from": None,
                    "to": None,
                    "epoch": None,
                    "next_sequence": None,
                    "reason": reason,
                }
            )
        return collected

    def _expire_queued_executions_at(self, now: float) -> List[Tuple[str, str]]:
        expired: List[Tuple[str, str]] = []
        for worker_id in sorted(self._worker_admission):
            state = self._worker_admission[worker_id]
            retained: Deque[Tuple[str, str]] = deque()
            while state.queued:
                key = state.queued.popleft()
                session = self.sessions.get(key[0])
                execution = session.executions.get(key[1]) if session is not None else None
                if (
                    session is None
                    or execution is None
                    or execution.status != ExecutionStatus.QUEUED
                ):
                    raise RuntimeError("worker queue contains a stale execution reservation")
                if execution.queue_deadline is not None and now >= execution.queue_deadline:
                    self._mark_execution_timed_out(session, execution)
                    expired.append(key)
                else:
                    retained.append(key)
            state.queued = retained
            self._drain_worker_queue(worker_id, now)
        return expired

    def _mark_execution_timed_out(
        self, session: _Session, execution: _Execution
    ) -> None:
        if session.active_execution != execution.execution_id:
            raise RuntimeError("queued execution is not the session's active execution")
        previous = session.phase
        execution.status = ExecutionStatus.TIMED_OUT
        execution.value = None
        session.active_execution = None
        session.phase = SessionPhase.READY
        self._admission_totals["queue_timeouts"] += 1
        self._trace(session, "queue_timeout", previous)

    def _drain_worker_queue(self, worker_id: str, now: float) -> None:
        state = self._worker_admission[worker_id]
        active_limit = self.admission.max_active_executions_per_worker
        while state.queued and len(state.active) < active_limit:
            key = state.queued.popleft()
            session = self.sessions.get(key[0])
            execution = session.executions.get(key[1]) if session is not None else None
            if (
                session is None
                or execution is None
                or execution.status != ExecutionStatus.QUEUED
            ):
                raise RuntimeError("worker queue contains a stale execution reservation")
            if execution.queue_deadline is not None and now >= execution.queue_deadline:
                self._mark_execution_timed_out(session, execution)
                continue
            if now >= session.lease_deadline:
                self._expire(session, now, drain=False, detached_queue_key=key)
                continue
            try:
                self.workers[worker_id].execute(
                    session.handle.session_id,
                    execution.epoch,
                    execution.execution_id,
                    execution.value,
                )
            except (RuntimeError, WorkerFenceError) as exc:
                logger.warning(
                    "Worker adapter rejected queued execute for session %s: %s",
                    session.handle.session_id,
                    exc,
                )
                previous = session.phase
                execution.status = ExecutionStatus.WORKER_REJECTED
                execution.value = None
                session.active_execution = None
                session.phase = SessionPhase.READY
                self._admission_totals["queued_worker_rejections"] += 1
                self._trace(session, "queue_worker_reject", previous)
                continue
            execution.status = ExecutionStatus.DISPATCHED
            state.active.add(key)
            state.high_water_active = max(state.high_water_active, len(state.active))
            self._admission_totals["queue_dispatches"] += 1
            self._trace(session, "queue_dispatch", session.phase)

    def _release_session_admission(
        self,
        session: _Session,
        detached_queue_key: Optional[Tuple[str, str]] = None,
    ) -> Set[str]:
        affected: Set[str] = set()
        session_id = session.handle.session_id
        for execution in session.executions.values():
            key = (session_id, execution.execution_id)
            state = self._worker_admission[execution.worker_id]
            if execution.status == ExecutionStatus.DISPATCHED:
                if key not in state.active:
                    raise RuntimeError("dispatched execution has no active reservation")
                state.active.remove(key)
                affected.add(execution.worker_id)
                self._admission_totals["terminal_active_releases"] += 1
            elif execution.status == ExecutionStatus.QUEUED:
                if key != detached_queue_key:
                    try:
                        state.queued.remove(key)
                    except ValueError:
                        raise RuntimeError("queued execution has no queue reservation")
                affected.add(execution.worker_id)
                self._admission_totals["terminal_queue_releases"] += 1
        return affected

    def _assert_admission_invariants(self) -> None:
        observed: Dict[Tuple[str, str], str] = {}
        for worker_id, state in self._worker_admission.items():
            if len(state.active) > self.admission.max_active_executions_per_worker:
                raise RuntimeError("worker active admission limit was exceeded")
            if len(state.queued) > self.admission.max_queued_executions_per_worker:
                raise RuntimeError("worker queue admission limit was exceeded")
            if not len(state.active) <= state.high_water_active <= self.admission.max_active_executions_per_worker:
                raise RuntimeError("worker active high-water accounting is inconsistent")
            if not len(state.queued) <= state.high_water_queued <= self.admission.max_queued_executions_per_worker:
                raise RuntimeError("worker queue high-water accounting is inconsistent")
            if len(state.queued) != len(set(state.queued)):
                raise RuntimeError("worker admission queue contains a duplicate")
            if state.active.intersection(state.queued):
                raise RuntimeError("execution occupies active and queued slots")
            for key in state.active:
                if key in observed:
                    raise RuntimeError("execution has multiple admission reservations")
                observed[key] = "dispatched"
                session = self.sessions.get(key[0])
                execution = session.executions.get(key[1]) if session is not None else None
                if (
                    execution is None
                    or execution.worker_id != worker_id
                    or execution.status != ExecutionStatus.DISPATCHED
                ):
                    raise RuntimeError("worker admission reservation is inconsistent")
            for key in state.queued:
                if key in observed:
                    raise RuntimeError("execution has multiple admission reservations")
                observed[key] = "queued"
                session = self.sessions.get(key[0])
                execution = session.executions.get(key[1]) if session is not None else None
                if (
                    execution is None
                    or execution.worker_id != worker_id
                    or execution.status != ExecutionStatus.QUEUED
                ):
                    raise RuntimeError("worker admission reservation is inconsistent")
        expected = {}
        for session_id, session in self.sessions.items():
            for execution_id, execution in session.executions.items():
                if execution.status in {
                    ExecutionStatus.QUEUED,
                    ExecutionStatus.DISPATCHED,
                }:
                    expected[(session_id, execution_id)] = execution.status.value
        if observed != expected:
            raise RuntimeError("execution admission accounting is incomplete")

    def _assert_metadata_invariants(self) -> None:
        live_ids = {
            session_id
            for session_id, session in self.sessions.items()
            if session.phase not in _TERMINAL_PHASES
        }
        terminal_ids = {
            session_id
            for session_id, session in self.sessions.items()
            if session.phase in _TERMINAL_PHASES
        }
        if len(live_ids) != self._live_session_count:
            raise RuntimeError("live session accounting is inconsistent")
        if terminal_ids != set(self._terminal_order):
            raise RuntimeError("terminal session ordering is inconsistent")
        for session in self.sessions.values():
            record = self.create_dedupe.get(session.create_dedupe_key)
            if record is None or record.session_id != session.handle.session_id:
                raise RuntimeError("retained session lost its create record")
            if session.phase in _TERMINAL_PHASES:
                if record.response is not None or record.terminal_at != session.terminated_at:
                    raise RuntimeError("terminal create record was not redacted")
            elif record.response is None or record.terminal_at is not None:
                raise RuntimeError("live create record is not replayable")
        for key in self._detached_create_order:
            record = self.create_dedupe.get(key)
            if (
                record is None
                or record.session_id in self.sessions
                or record.response is not None
                or record.terminal_at is None
            ):
                raise RuntimeError("detached create tombstone accounting is inconsistent")
        expected_records = (
            self._live_session_count
            + len(self._terminal_order)
            + len(self._detached_create_order)
        )
        if len(self.create_dedupe) != expected_records:
            raise RuntimeError("create record accounting is inconsistent")
        if self._reserved_session_ids != {
            record.session_id for record in self.create_dedupe.values()
        }:
            raise RuntimeError("reserved session ID accounting is inconsistent")

    def _validate_basic(self, request: Any) -> Optional[Response]:
        if not isinstance(request, Request):
            return Response(
                ok=False,
                operation=None,
                idempotency_key="",
                error=ErrorCode.MALFORMED_REQUEST,
                message="request must be a Request",
            )
        if (
            isinstance(request.protocol_version, int)
            and not isinstance(request.protocol_version, bool)
            and request.protocol_version != PROTOCOL_VERSION
        ):
            return self._error(
                request,
                ErrorCode.INCOMPATIBLE_VERSION,
                "only protocol version %s is supported" % PROTOCOL_VERSION,
            )
        try:
            validate_request(request)
        except UnsupportedProtocolVersion:
            return self._error(
                request,
                ErrorCode.INCOMPATIBLE_VERSION,
                "only protocol version %s is supported" % PROTOCOL_VERSION,
            )
        except RequestValidationError as exc:
            return self._error(request, ErrorCode.MALFORMED_REQUEST, str(exc))
        return None

    def _create(
        self, tenant: str, request: Request, fingerprint: str, now: float
    ) -> Response:
        if request.handle is not None or request.epoch is not None or request.sequence != 0:
            return self._error(
                request,
                ErrorCode.MALFORMED_REQUEST,
                "create requires no handle/epoch and sequence 0",
            )
        key = (tenant, request.idempotency_key)
        prior = self.create_dedupe.get(key)
        if prior is not None:
            if prior.fingerprint != fingerprint:
                return self._error(
                    request,
                    ErrorCode.IDEMPOTENCY_CONFLICT,
                    "create idempotency key was reused with different payload",
                )
            session = self.sessions.get(prior.session_id)
            if session is None:
                return self._error(
                    request,
                    ErrorCode.SESSION_COLLECTED,
                    "created session metadata was collected",
                )
            expired = self._expire_if_due(session, now)
            if session.phase in _TERMINAL_PHASES:
                code = ErrorCode.LEASE_EXPIRED if session.phase == SessionPhase.EXPIRED else ErrorCode.SESSION_CLOSED
                response = self._error(request, code, "created session is terminal", session)
                if expired:
                    self._collect_garbage_locked(now)
                return response
            if prior.response is None:
                raise RuntimeError("live create dedupe record has no response")
            return prior.response.as_replay()

        if self._live_session_count >= self.retention.max_live_sessions:
            self._expire_due_sessions_at(now)
            self._collect_garbage_locked(now)
        if self._live_session_count >= self.retention.max_live_sessions:
            return self._error(
                request,
                ErrorCode.ADMISSION_REJECTED,
                "live session metadata capacity is exhausted",
            )
        worker_id = request.payload.get("worker_id", self.default_worker_id)
        if not isinstance(worker_id, str) or worker_id not in self.workers:
            return self._error(request, ErrorCode.MALFORMED_REQUEST, "unknown worker_id")
        session_id = self.session_id_factory()
        if not self._is_bounded_identifier(session_id):
            raise RuntimeError("session ID factory returned an invalid identifier")
        if session_id in self._reserved_session_ids:
            raise RuntimeError("session ID factory produced a retained duplicate")
        capability = self.capability_factory()
        if not self._is_bounded_identifier(capability):
            raise RuntimeError("capability factory returned an invalid identifier")
        handle = SessionHandle(session_id=session_id, capability=capability)
        session = _Session(
            handle=handle,
            tenant_id=tenant,
            epoch=1,
            phase=SessionPhase.CREATED,
            lease_deadline=self._deadline_from_now(now),
            owner_worker=worker_id,
            state_worker=worker_id,
            create_dedupe_key=key,
        )
        self.workers[worker_id].fence(session_id, session.epoch)
        self.sessions[session_id] = session
        self._live_session_count += 1
        self._trace(session, Operation.CREATE.value, None)
        response = Response(
            ok=True,
            operation=request.operation,
            idempotency_key=request.idempotency_key,
            epoch=session.epoch,
            phase=session.phase,
            data={
                "handle": {"session_id": handle.session_id, "capability": handle.capability},
                "lease_deadline": session.lease_deadline,
                "worker_id": worker_id,
            },
        )
        self.create_dedupe[key] = _CreateRecord(
            fingerprint=fingerprint,
            session_id=session_id,
            response=deepcopy(response),
        )
        self._reserved_session_ids.add(session_id)
        return response

    def _register(self, session: _Session, request: Request, fingerprint: str) -> Response:
        if session.phase != SessionPhase.CREATED:
            return self._invalid_transition(session, request, "register is legal only from created")
        digest = cast(str, request.payload["model_manifest_digest"])
        if not self.manifest_registry.contains_verified(digest):
            return self._error(
                request,
                ErrorCode.MODEL_MANIFEST_NOT_FOUND,
                "model manifest is not published in the coordinator registry",
                session,
            )
        worker = self.workers[session.owner_worker or ""]
        try:
            worker.register(session.handle.session_id, session.epoch, digest)
        except (RuntimeError, WorkerFenceError) as exc:
            return self._worker_rejected(request, session, "register", exc)
        previous = session.phase
        session.model_manifest_digest = digest
        session.phase = SessionPhase.READY
        return self._success(session, request, fingerprint, {"model_manifest_digest": digest}, previous)

    def _execute(
        self, session: _Session, request: Request, fingerprint: str, now: float
    ) -> Response:
        if session.phase != SessionPhase.READY:
            return self._invalid_transition(session, request, "execute is legal only from ready")
        if len(session.executions) >= self.retention.max_session_executions:
            return self._error(
                request,
                ErrorCode.ADMISSION_REJECTED,
                "session execution metadata capacity is exhausted",
                session,
            )
        execution_id = request.payload.get("execution_id")
        if not isinstance(execution_id, str) or not execution_id:
            return self._error(request, ErrorCode.MALFORMED_REQUEST, "execution_id is required", session)
        if execution_id in session.executions:
            return self._error(
                request,
                ErrorCode.INVALID_TRANSITION,
                "execution_id is unique for the session lifetime",
                session,
            )
        worker_id = session.owner_worker
        if worker_id is None:
            return self._error(request, ErrorCode.WORKER_REJECTED, "ready session has no owner", session)
        queue_timeout_ms = request.payload.get(
            "queue_timeout_ms", self.admission.default_queue_timeout_ms
        )
        if queue_timeout_ms > self.admission.max_queue_timeout_ms:
            return self._error(
                request,
                ErrorCode.MALFORMED_REQUEST,
                "queue_timeout_ms exceeds coordinator maximum %d"
                % self.admission.max_queue_timeout_ms,
                session,
            )
        worker_admission = self._worker_admission[worker_id]
        previous = session.phase
        execution = _Execution(
            execution_id,
            session.epoch,
            worker_id,
            value=deepcopy(request.payload.get("value")),
        )
        admission_key = (session.handle.session_id, execution_id)
        if len(worker_admission.active) < self.admission.max_active_executions_per_worker:
            try:
                self.workers[worker_id].execute(
                    session.handle.session_id,
                    session.epoch,
                    execution_id,
                    execution.value,
                )
            except (RuntimeError, WorkerFenceError) as exc:
                return self._worker_rejected(request, session, "execute", exc)
            worker_admission.active.add(admission_key)
            worker_admission.high_water_active = max(
                worker_admission.high_water_active, len(worker_admission.active)
            )
            self._admission_totals["immediate_dispatches"] += 1
            response_status = "dispatched"
        else:
            if queue_timeout_ms == 0:
                self._admission_totals["deadline_rejections"] += 1
                return self._error(
                    request,
                    ErrorCode.DEADLINE_EXCEEDED,
                    "no active slot was available for a zero-wait execution",
                    session,
                )
            if len(worker_admission.queued) >= self.admission.max_queued_executions_per_worker:
                self._admission_totals["capacity_rejections"] += 1
                return self._error(
                    request,
                    ErrorCode.ADMISSION_REJECTED,
                    "worker admission queue capacity is exhausted",
                    session,
                )
            execution.status = ExecutionStatus.QUEUED
            execution.queue_deadline = self._queue_deadline_from_now(now, queue_timeout_ms)
            worker_admission.queued.append(admission_key)
            worker_admission.high_water_queued = max(
                worker_admission.high_water_queued, len(worker_admission.queued)
            )
            self._admission_totals["queued_accepts"] += 1
            response_status = "queued"
        session.executions[execution_id] = execution
        session.active_execution = execution_id
        session.phase = SessionPhase.EXECUTING
        data: Dict[str, Any] = {
            "execution_id": execution_id,
            "worker_id": worker_id,
            "status": response_status,
        }
        if execution.queue_deadline is not None:
            data["queue_deadline"] = execution.queue_deadline
        return self._success(
            session,
            request,
            fingerprint,
            data,
            previous,
        )

    def _cancel(
        self, session: _Session, request: Request, fingerprint: str, now: float
    ) -> Response:
        if session.phase != SessionPhase.EXECUTING or session.active_execution is None:
            return self._invalid_transition(session, request, "cancel requires an executing session")
        execution_id = request.payload.get("execution_id")
        if execution_id != session.active_execution:
            return self._error(request, ErrorCode.EXECUTION_NOT_FOUND, "execution is not active", session)
        execution = session.executions[execution_id]
        admission_key = (session.handle.session_id, execution_id)
        worker_admission = self._worker_admission[execution.worker_id]
        if execution.status == ExecutionStatus.QUEUED:
            try:
                worker_admission.queued.remove(admission_key)
            except ValueError:
                raise RuntimeError("queued execution has no queue reservation")
            self._admission_totals["queued_cancellations"] += 1
        elif execution.status == ExecutionStatus.DISPATCHED:
            try:
                self.workers[execution.worker_id].cancel(
                    session.handle.session_id, session.epoch, execution_id
                )
            except (KeyError, RuntimeError, WorkerFenceError) as exc:
                return self._worker_rejected(request, session, "cancel", exc)
            if admission_key not in worker_admission.active:
                raise RuntimeError("dispatched execution has no active reservation")
            worker_admission.active.remove(admission_key)
            self._admission_totals["dispatched_cancellations"] += 1
        else:
            return self._error(
                request, ErrorCode.EXECUTION_NOT_FOUND, "execution is not active", session
            )
        previous = session.phase
        execution.status = ExecutionStatus.CANCELLED
        execution.value = None
        session.active_execution = None
        session.phase = SessionPhase.READY
        response = self._success(
            session,
            request,
            fingerprint,
            {"execution_id": execution_id, "status": "cancelled"},
            previous,
        )
        self._drain_worker_queue(execution.worker_id, now)
        return response

    def _execution_status(
        self, session: _Session, request: Request, fingerprint: str
    ) -> Response:
        execution_id = cast(str, request.payload["execution_id"])
        execution = session.executions.get(execution_id)
        if execution is None:
            return self._error(
                request, ErrorCode.EXECUTION_NOT_FOUND, "unknown execution", session
            )
        data = {
            "execution_id": execution_id,
            "worker_id": execution.worker_id,
            "status": execution.status.value,
        }
        if execution.output_id is not None:
            data["output_id"] = execution.output_id
        return self._success(session, request, fingerprint, data, session.phase)

    def _materialize(self, session: _Session, request: Request, fingerprint: str) -> Response:
        if session.phase != SessionPhase.READY:
            return self._invalid_transition(session, request, "materialize is legal only from ready")
        output_id = request.payload.get("output_id")
        if output_id not in session.outputs:
            return self._error(request, ErrorCode.OUTPUT_NOT_FOUND, "unknown output handle", session)
        return self._success(
            session,
            request,
            fingerprint,
            {"output_id": output_id, "value": session.outputs[output_id]},
            session.phase,
        )

    def _park(self, session: _Session, request: Request, fingerprint: str) -> Response:
        if session.phase != SessionPhase.READY:
            return self._invalid_transition(session, request, "park is legal only from ready")
        previous = session.phase
        source = session.owner_worker
        new_epoch = self._fence_all(session)
        if source is not None:
            self.workers[source].park(session.handle.session_id, new_epoch)
        session.phase = SessionPhase.PARKED
        session.owner_worker = None
        session.state_worker = source
        return self._success(
            session,
            request,
            fingerprint,
            {"state_worker": source},
            previous,
        )

    def _restore(self, session: _Session, request: Request, fingerprint: str) -> Response:
        if session.phase != SessionPhase.PARKED:
            return self._invalid_transition(session, request, "restore is legal only from parked")
        target = request.payload.get("target_worker", session.state_worker)
        if target not in self.workers:
            return self._error(request, ErrorCode.MALFORMED_REQUEST, "unknown target_worker", session)
        previous = session.phase
        new_epoch = self._fence_all(session)
        self.workers[target].restore(session.handle.session_id, new_epoch)
        session.owner_worker = target
        session.state_worker = target
        session.phase = SessionPhase.READY
        return self._success(
            session,
            request,
            fingerprint,
            {"worker_id": target},
            previous,
        )

    def _move(self, session: _Session, request: Request, fingerprint: str) -> Response:
        if session.phase not in {SessionPhase.READY, SessionPhase.PARKED}:
            return self._invalid_transition(session, request, "move is legal only from ready or parked")
        target = request.payload.get("target_worker")
        if target not in self.workers:
            return self._error(request, ErrorCode.MALFORMED_REQUEST, "unknown target_worker", session)
        source = session.owner_worker or session.state_worker
        if target == source:
            return self._invalid_transition(session, request, "move target must differ from state location")
        previous = session.phase
        new_epoch = self._fence_all(session)
        self.workers[target].restore(session.handle.session_id, new_epoch)
        session.owner_worker = target
        session.state_worker = target
        session.phase = SessionPhase.READY
        return self._success(
            session,
            request,
            fingerprint,
            {"source_worker": source, "worker_id": target},
            previous,
        )

    def _renew_lease(
        self, session: _Session, request: Request, fingerprint: str, now: float
    ) -> Response:
        session.lease_deadline = self._deadline_from_now(now)
        return self._success(
            session,
            request,
            fingerprint,
            {"lease_deadline": session.lease_deadline},
            session.phase,
        )

    def _close(
        self, session: _Session, request: Request, fingerprint: str, now: float
    ) -> Response:
        previous = session.phase
        affected_workers = self._release_session_admission(session)
        new_epoch = self._fence_all(session)
        for worker in self.workers.values():
            worker.close(session.handle.session_id, new_epoch)
        session.active_execution = None
        session.outputs.clear()
        session.executions.clear()
        session.dedupe.clear()
        session.owner_worker = None
        session.state_worker = None
        session.phase = SessionPhase.CLOSED
        self._mark_terminal(session, now)
        response = self._success(
            session, request, fingerprint, {"status": "closed"}, previous
        )
        for worker_id in sorted(affected_workers):
            self._drain_worker_queue(worker_id, now)
        self._collect_garbage_locked(now)
        return response

    def _expire(
        self,
        session: _Session,
        now: float,
        drain: bool = True,
        detached_queue_key: Optional[Tuple[str, str]] = None,
    ) -> None:
        previous = session.phase
        affected_workers = self._release_session_admission(session, detached_queue_key)
        new_epoch = self._fence_all(session)
        for worker in self.workers.values():
            worker.close(session.handle.session_id, new_epoch)
        session.active_execution = None
        session.outputs.clear()
        session.executions.clear()
        session.dedupe.clear()
        session.owner_worker = None
        session.state_worker = None
        session.phase = SessionPhase.EXPIRED
        session.next_sequence = 1
        self._mark_terminal(session, now)
        self._trace(session, "lease_expire", previous)
        if drain:
            for worker_id in sorted(affected_workers):
                self._drain_worker_queue(worker_id, now)

    def _expire_if_due(self, session: _Session, now: float) -> bool:
        if session.phase in _TERMINAL_PHASES:
            return False
        if now >= session.lease_deadline:
            self._expire(session, now)
            return True
        return False

    def _deadline_from_now(self, now: float) -> float:
        deadline = now + self.lease_duration
        if not math.isfinite(deadline):
            raise RuntimeError("coordinator lease deadline overflowed")
        return deadline

    @staticmethod
    def _queue_deadline_from_now(now: float, timeout_ms: int) -> float:
        deadline = now + timeout_ms / 1000.0
        if not math.isfinite(deadline):
            raise RuntimeError("coordinator queue deadline overflowed")
        return deadline

    def _read_clock(self) -> float:
        now = self.clock()
        if not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(now):
            raise RuntimeError("coordinator clock returned a non-finite numeric value")
        return float(now)

    @staticmethod
    def _is_bounded_identifier(value: Any) -> bool:
        if not isinstance(value, str) or not value:
            return False
        try:
            return len(value.encode("utf-8")) <= MAX_IDENTIFIER_BYTES
        except UnicodeEncodeError:
            return False

    def _mark_terminal(self, session: _Session, now: float) -> None:
        if session.terminated_at is not None:
            raise RuntimeError("session was marked terminal twice")
        session.terminated_at = now
        self._live_session_count -= 1
        if self._live_session_count < 0:
            raise RuntimeError("live session accounting became negative")
        self._terminal_order[session.handle.session_id] = now
        record = self.create_dedupe.get(session.create_dedupe_key)
        if record is not None:
            record.response = None
            record.terminal_at = now

    def _fence_all(self, session: _Session) -> int:
        new_epoch = session.epoch + 1
        for worker in self.workers.values():
            worker.fence(session.handle.session_id, new_epoch)
        session.epoch = new_epoch
        return new_epoch

    def _success(
        self,
        session: _Session,
        request: Request,
        fingerprint: str,
        data: Dict[str, Any],
        previous: SessionPhase,
    ) -> Response:
        if session.epoch == request.epoch:
            session.next_sequence += 1
        else:
            session.next_sequence = 1
        response = Response(
            ok=True,
            operation=request.operation,
            idempotency_key=request.idempotency_key,
            epoch=session.epoch,
            phase=session.phase,
            data=deepcopy(data),
        )
        session.dedupe[request.idempotency_key] = (fingerprint, deepcopy(response))
        while len(session.dedupe) > self.retention.max_session_dedupe_entries:
            session.dedupe.popitem(last=False)
            self._dedupe_entries_dropped += 1
        self._trace(session, request.operation.value, previous)
        return response

    def _invalid_transition(self, session: _Session, request: Request, message: str) -> Response:
        return self._error(request, ErrorCode.INVALID_TRANSITION, message, session)

    def _worker_rejected(
        self,
        request: Request,
        session: _Session,
        action: str,
        exc: Exception,
    ) -> Response:
        logger.warning(
            "Worker adapter rejected %s for session %s: %s",
            action,
            session.handle.session_id,
            exc,
        )
        return self._error(
            request,
            ErrorCode.WORKER_REJECTED,
            "worker rejected %s" % action,
            session,
        )

    def _error(
        self,
        request: Any,
        code: ErrorCode,
        message: str,
        session: Optional[_Session] = None,
    ) -> Response:
        return Response(
            ok=False,
            operation=request.operation if isinstance(getattr(request, "operation", None), Operation) else None,
            idempotency_key=request.idempotency_key if isinstance(getattr(request, "idempotency_key", None), str) else "",
            epoch=session.epoch if session else request.epoch if isinstance(getattr(request, "epoch", None), int) else None,
            phase=session.phase if session else None,
            error=code,
            message=message,
        )

    def _trace(
        self, session: _Session, event: str, previous: Optional[SessionPhase]
    ) -> None:
        self._append_transition(
            {
                "session_id": session.handle.session_id,
                "event": event,
                "from": previous.value if previous else None,
                "to": session.phase.value,
                "epoch": session.epoch,
                "next_sequence": session.next_sequence,
            }
        )

    def _append_transition(self, event: Dict[str, Any]) -> None:
        if len(self._transition_log) >= self.retention.max_transition_events:
            self._transition_log.popleft()
            self._transition_events_dropped += 1
        self._transition_log.append(event)
