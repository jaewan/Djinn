"""
Session Manager: Distributed Garbage Collection for v2.3

Implements: Session-scoped distributed GC with heartbeat monitoring

Problem:
- Heap allocations (RemoteRefs) can leak if client crashes
- Need automatic cleanup when client disconnects
- Need reference counting to prevent use-after-free

Solution:
- Each session has a lease with heartbeat
- All heap allocations registered to session
- Lease timeout → automatic cleanup
- Reference counting for safety

Architecture:
SessionManager
  └─ sessions[session_id]
       ├─ last_heartbeat: time
       ├─ lease_timeout: float
       ├─ refs: set of heap allocations
       └─ reference_count: dict
"""

import asyncio
import logging
import math
import os
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Dict, Set, Optional, Callable, List, Union
from dataclasses import dataclass, field
from enum import Enum

from djinn.backend.runtime.unified_vmu import UnifiedVMU
from djinn.errors import StaleEpochError
from djinn.server.memory_metrics import get_metrics as get_memory_metrics

logger = logging.getLogger(__name__)


class _AutoDetectVMU:
    """Sentinel: "attach whichever global VMU exists", distinct from "no VMU"."""

    def __repr__(self) -> str:          # pragma: no cover - debugging aid
        return "AUTO_VMU"

    def __bool__(self) -> bool:
        # Never let this be mistaken for a VMU by a truthiness test.
        return False


AUTO_VMU = _AutoDetectVMU()


def _peek_vmu(device_id: int = 0) -> Optional[UnifiedVMU]:
    """Observe an existing VMU without triggering its large HBM allocation."""
    from djinn.backend.runtime import unified_vmu

    return unified_vmu._global_vmus.get(device_id)


class SessionState(Enum):
    """Session lifecycle states."""
    INITIALIZING = "initializing"
    ACTIVE = "active"
    IDLE = "idle"
    DEAD = "dead"
    EXPIRY_DRAINING = "expiry_draining"
    CLOSE_DRAINING = "close_draining"
    STATE_DRAINED = "state_drained"
    FAILED = "failed"
    CLEANED = "cleaned"


@dataclass
class SessionLease:
    """Lease for a session."""
    session_id: str
    created_at: float
    last_heartbeat: float
    last_heartbeat_monotonic: float
    timeout_secs: Optional[float] = 300.0  # None for explicitly closed sessions
    refs: Set[str] = field(default_factory=set)  # Tensor reference IDs
    reference_count: Dict[str, int] = field(default_factory=dict)
    state: SessionState = SessionState.ACTIVE
    cleanup_in_progress: bool = False
    cleanup_started: bool = False
    cleanup_accounted: bool = False
    cleanup_refs_count: int = 0
    # Highest accepted incarnation epoch for this logical session. None keeps
    # legacy callers fully compatible until a fence-aware caller opts in.
    epoch: Optional[int] = None
    initialization_error: Optional[str] = None
    protected_v1: bool = False
    # A fenced semantic session cannot be mutated through an older request
    # path that does not carry the model-step version/sequence contract.
    model_step_protocol: bool = False
    # CLOSE-only protocol authentication survives tensor cleanup on this exact
    # bounded lease entry. It is neither execution authority nor a second
    # terminal state: successful close still requires the existing coordinator.
    # (worker incarnation, opening epoch, SHA-256 digest); never the bearer token.
    remote_close_auth: Optional[tuple] = field(default=None, repr=False)
    # Immutable for this incarnation: some routes own PyTorch storage instead
    # of VMU Data backing, but still require the same request/close authority.
    uses_vmu_arena: bool = True
    resource_borrows: int = 0
    request_holds: Dict[str, "RequestResourceHold"] = field(default_factory=dict)
    hard_revoked: bool = False
    # Phase-2 obligations: request identities that still owe a terminal outcome
    # record. A borrow leaving means session storage is safe to reclaim; an
    # obligation leaving means the outcome is durably recorded. D4 keeps these
    # separate so the arena can be freed long before the identifier is reusable.
    terminal_obligations: Set[str] = field(default_factory=set)
    
    @property
    def is_alive(self) -> bool:
        """Check if session lease is still valid."""
        # Wall-clock corrections must not shorten or extend a lease.  Keep the
        # wall timestamp above for diagnostics, but use monotonic time for the
        # liveness decision.
        elapsed = time.monotonic() - self.last_heartbeat_monotonic
        return self.state == SessionState.ACTIVE and (
            self.timeout_secs is None or elapsed < self.timeout_secs
        )
    
    @property
    def is_expired(self) -> bool:
        """Check if session lease has expired."""
        return not self.is_alive


class SessionLeaseInvalid(RuntimeError):
    """A semantic model request lost its captured publication authority."""

    def __init__(self, session_id: str, reason: str):
        self.session_id = session_id
        self.reason = reason
        super().__init__(f"session {session_id}: {reason}")

    def response(self) -> Dict:
        return {
            'status': 'error',
            'code': 'SESSION_LEASE_INVALID',
            'reason': self.reason,
            'message': str(self),
        }


@dataclass(eq=False)
class RequestResourceHold:
    """Exact-incarnation permission to use session resources for one request."""

    manager: "SessionManager"
    lease: SessionLease
    epoch: int
    request_id: str
    deadline_monotonic: float
    state: str = "pending"
    released: bool = False
    revocation_reason: Optional[str] = None

    def grant_started(self) -> None:
        self.manager.grant_request_started(self)

    def check(self) -> None:
        self.manager.check_request_authority(self)

    def release(self) -> None:
        self.manager.release_request_hold(self)


@dataclass(eq=False)
class SessionCleanupTicket:
    """Exact lease cleanup request whose acknowledgement means real completion."""

    lease: SessionLease
    cause: str
    callback_completed: threading.Event = field(default_factory=threading.Event)
    completed: threading.Event = field(default_factory=threading.Event)
    error: Optional[BaseException] = None

    @property
    def session_id(self) -> str:
        return self.lease.session_id

    @property
    def epoch(self) -> Optional[int]:
        return self.lease.epoch

    def acknowledge(self, error: Optional[BaseException] = None) -> None:
        self.error = error
        self.callback_completed.set()


PHASE_STATE_DRAINED = "phase1"
PHASE_CLEANED = "phase2"


@dataclass(eq=False)
class SessionCloseCoordinator:
    """The single close for one exact incarnation, shared by every cause.

    Soft expiry, explicit CLOSE, self-finalization and shutdown all converge
    here rather than each running their own teardown. Two facts make that
    possible:

    * whoever arrives first owns phase 1 and everyone else joins it, so a hard
      CLOSE that meets a running expiry drain *upgrades* it instead of starting
      a second one or waiting passively for work only CLOSE may revoke; and
    * completion is published to both worlds. The lease monitor is a plain
      thread and the server is an event loop, so each phase resolves a
      ``threading.Event`` for thread waiters and, via ``call_soon_threadsafe``,
      an ``asyncio.Future`` per loop waiter. Waiting on the loop therefore costs
      no worker thread -- ``asyncio.to_thread(event.wait, ...)`` is not
      cancellable, so a bounded shutdown that gave up on one would still leak
      the blocked thread for the whole cleanup budget.
    """

    lease: SessionLease
    cause: str
    hard: bool = False
    phase1_done: threading.Event = field(default_factory=threading.Event)
    phase1_error: Optional[BaseException] = None
    phase2_done: threading.Event = field(default_factory=threading.Event)
    phase2_error: Optional[BaseException] = None
    _waiters: List[tuple] = field(default_factory=list)
    _waiter_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def session_id(self) -> str:
        return self.lease.session_id

    @property
    def epoch(self) -> Optional[int]:
        return self.lease.epoch

    def _event(self, phase: str) -> threading.Event:
        return self.phase1_done if phase == PHASE_STATE_DRAINED else self.phase2_done

    def _error(self, phase: str) -> Optional[BaseException]:
        return self.phase1_error if phase == PHASE_STATE_DRAINED else self.phase2_error

    def _settle(self, future, phase: str) -> None:
        if future.done():
            return
        error = self._error(phase)
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(True)

    def waiter(self, phase: str):
        """Future resolved when ``phase`` completes, on the calling loop."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        with self._waiter_lock:
            if not self._event(phase).is_set():
                self._waiters.append((loop, future, phase))
                return future
        self._settle(future, phase)
        return future

    def complete(self, phase: str, error: Optional[BaseException] = None) -> None:
        """Resolve one phase exactly once, for thread and loop waiters alike."""
        with self._waiter_lock:
            event = self._event(phase)
            if event.is_set():
                return
            if phase == PHASE_STATE_DRAINED:
                self.phase1_error = error
            else:
                self.phase2_error = error
            event.set()
            pending = [item for item in self._waiters if item[2] == phase]
            self._waiters = [item for item in self._waiters if item[2] != phase]
        for loop, future, waiting_phase in pending:
            try:
                loop.call_soon_threadsafe(self._settle, future, waiting_phase)
            except RuntimeError:
                # A stopped loop cannot be notified. D4 requires that this
                # refuses cleanup success rather than falling back to a direct
                # free; the coordinator simply stays unacknowledged for it.
                logger.warning(
                    "Close coordinator for %s could not notify a stopped loop",
                    self.session_id,
                )

    def wait(self, phase: str, timeout: float) -> bool:
        """Blocking join for thread-side callers (monitor, shutdown, tests)."""
        if not self._event(phase).wait(timeout):
            return False
        error = self._error(phase)
        if error is not None:
            raise error
        return True


@dataclass(frozen=True, eq=False)
class SessionPublicationGuard:
    """Exact request authority for short checks; owns no arena/execution borrow."""
    manager: "SessionManager"
    lease: SessionLease
    epoch: Optional[int]

    @contextmanager
    def __call__(self):
        session_id = self.lease.session_id
        with self.manager.lock:
            if self.manager.sessions.get(session_id) is not self.lease:
                raise SessionLeaseInvalid(session_id, 'session_incarnation_changed')
            if not self.lease.is_alive:
                raise SessionLeaseInvalid(session_id, 'session_lease_not_live')
            if self.lease.epoch != self.epoch:
                raise SessionLeaseInvalid(session_id, 'session_epoch_changed')
            yield


class SessionManager:
    """
    Manages session leases and distributed garbage collection.
    
    Responsibilities:
    - Track session leases
    - Monitor heartbeats
    - Reference counting
    - Automatic cleanup on timeout
    - Memory tracking per session
    """
    
    def __init__(
        self,
        vmu: Union[UnifiedVMU, _AutoDetectVMU, None] = AUTO_VMU,
        heartbeat_timeout_secs: Optional[float] = 300.0,
        monitor_interval_secs: float = 5.0,
    ):
        """
        Initialize session manager.

        Args:
            vmu: ``AUTO_VMU`` (default) attaches whichever global VMU exists at
                construction time; ``None`` means this manager has no VMU and
                will not allocate or free session arenas; an instance is used
                directly.

                These were previously the same thing -- the constructor read
                ``vmu or self._try_get_vmu()``, so ``vmu=None`` silently meant
                "auto-detect". Whether a manager ended up VMU-bearing then
                depended on whether anything earlier in the process had called
                ``get_vmu()`` (historically also implicit in HostSwapPool), which made the
                identical constructor call mean two different things and left
                session ids leaking between managers. See
                OSDI_Evaluation/KNOWN_ISSUE_TEST_ISOLATION_20260905.md.
            heartbeat_timeout_secs: Session timeout, or None for explicit close only
        """
        if heartbeat_timeout_secs is not None and (
            not math.isfinite(heartbeat_timeout_secs) or heartbeat_timeout_secs <= 0
        ):
            raise ValueError("heartbeat_timeout_secs must be positive and finite")
        if not math.isfinite(monitor_interval_secs) or monitor_interval_secs <= 0:
            raise ValueError("monitor_interval_secs must be positive and finite")

        # `is` against the sentinel, never truthiness: an explicit None must stay
        # None rather than falling through to auto-detection.
        self.vmu = self._try_get_vmu() if vmu is AUTO_VMU else vmu
        self.metrics = get_memory_metrics()
        self._default_session_bytes = 0
        if self.vmu:
            self._default_session_bytes = getattr(self.vmu, "default_session_arena_bytes", 0)
        self.heartbeat_timeout_secs = heartbeat_timeout_secs
        self.sessions: Dict[str, SessionLease] = {}
        self.lock = threading.RLock()
        self._admission_condition = threading.Condition(self.lock)
        self._closing = False
        self.cleanup_callbacks: List[Callable[[str], None]] = []
        self._acknowledged_cleanup_callbacks: List[Callable[[SessionCleanupTicket], None]] = []
        self._close_coordinators: Dict[int, SessionCloseCoordinator] = {}
        self.monitor_interval_secs = monitor_interval_secs
        self._stop_monitor = threading.Event()
        
        # Statistics
        self.stats = {
            'sessions_created': 0,
            'sessions_killed': 0,
            'cleanup_failures': 0,
            'cleanup_retries': 0,
            'refs_registered': 0,
            'refs_released': 0,
            'memory_freed_mb': 0.0,
        }
        
        # Start background monitoring thread
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True
        )
        self.monitor_thread.start()
        
        logger.info(
            f"✅ SessionManager initialized (timeout={heartbeat_timeout_secs}s)"
        )

    def _record(self, op: str, session_id: str, **fields) -> None:
        """Optional observer for the executable reference checker (default off)."""
        recorder = getattr(self, "history", None)
        if recorder is not None:
            recorder.record(op, session_id, **fields)

    def register_cleanup_callback(self, callback: Callable[[str], None]) -> None:
        """
        Register a callback invoked when a session is killed/cleaned.

        Args:
            callback: Callable that accepts session_id.
        """
        if not callable(callback):
            raise ValueError("cleanup callback must be callable")

        with self.lock:
            if callback in self.cleanup_callbacks:
                return
            self.cleanup_callbacks.append(callback)

    def register_acknowledged_cleanup_callback(
        self, callback: Callable[[SessionCleanupTicket], None]
    ) -> None:
        """Register a callback that must acknowledge actual post-drain cleanup."""
        if not callable(callback):
            raise ValueError("cleanup callback must be callable")
        with self.lock:
            if callback not in self._acknowledged_cleanup_callbacks:
                self._acknowledged_cleanup_callbacks.append(callback)

    def unregister_acknowledged_cleanup_callback(self, callback) -> bool:
        with self.lock:
            if callback not in self._acknowledged_cleanup_callbacks:
                return False
            self._acknowledged_cleanup_callbacks.remove(callback)
            return True

    def close_coordinator_for(
        self, lease: SessionLease
    ) -> Optional[SessionCloseCoordinator]:
        with self.lock:
            return self._close_coordinators.get(id(lease))

    def begin_close(
        self, lease: SessionLease, *, expected_epoch: Optional[int] = None,
        hard: bool = True,
    ) -> Optional[SessionCloseCoordinator]:
        """Declare intent to close one exact incarnation.

        Returns the coordinator already driving phase 1, or ``None`` when the
        caller should drive it. A hard cause additionally revokes uncommitted
        publication here, before any owner is cancelled, so an executing request
        cannot commit between the decision to close and the cancellation that
        enforces it.

        This is the upgrade path D1 requires: when a soft expiry drain is
        already waiting on a borrow, CLOSE marks the lease revoked and notifies
        the waiters rather than joining the graceful wait it was supposed to
        cut short.
        """
        with self.lock:
            if self.sessions.get(lease.session_id) is not lease:
                raise RuntimeError("SESSION_INCARNATION_CHANGED")
            if expected_epoch is not None:
                expected_epoch = self._validate_epoch(expected_epoch)
                if lease.epoch != expected_epoch:
                    raise StaleEpochError(
                        f"session {lease.session_id} epoch {expected_epoch} is stale; "
                        f"current epoch is {lease.epoch}"
                    )
            if hard:
                lease.hard_revoked = True
                if lease.state in (
                    SessionState.ACTIVE, SessionState.IDLE, SessionState.DEAD,
                    SessionState.EXPIRY_DRAINING,
                ):
                    lease.state = SessionState.CLOSE_DRAINING
            coordinator = self._close_coordinators.get(id(lease))
            if coordinator is not None and (
                coordinator.phase1_done.is_set() or not lease.cleanup_in_progress
            ):
                # Only join an attempt that is actually being driven right now.
                #
                # A resolved coordinator is history: joining it would make this
                # caller inherit the previous outcome, and when that outcome was
                # a drain timeout a close that could now trivially succeed would
                # fail on a stale error with the arena still held.
                #
                # An unresolved coordinator with no attempt in progress is a
                # drain that gave up its budget while its owner was still
                # entitled to run. Joining that one waits for a phase 1 nobody
                # is performing, until the next monitor pass happens to retry.
                # Either way this caller drives instead. ``kill_session`` adopts
                # the existing unresolved coordinator rather than replacing it,
                # so waiters already attached to it are still resolved.
                coordinator = None
            if coordinator is not None and hard and not coordinator.hard:
                coordinator.hard = True
                coordinator.cause = "close"
                self._record("close_upgrade", lease.session_id, epoch=lease.epoch)
            self._record("close_begin", lease.session_id, epoch=lease.epoch,
                         hard=bool(hard), joined=coordinator is not None)
            # Wake the drain wait so an upgraded coordinator re-evaluates
            # promptly instead of sitting out the rest of its timeout.
            self._admission_condition.notify_all()
            return coordinator

    def quarantine_close(
        self, session_id: str, *, expected_epoch: Optional[int] = None,
        error: Optional[BaseException] = None,
    ) -> bool:
        """Record that phase 1 could not complete for this exact incarnation.

        A resource this close was responsible for did not release, so the arena
        must not be freed and the identifier must not become reusable. D4 is
        explicit that a failed phase 1 resolves a failure rather than a drain,
        and D7 that ownership is never surrendered merely because a step failed.
        Cleanup may be retried against the same identity later.
        """
        with self.lock:
            lease = self.sessions.get(session_id)
            if lease is None:
                return False
            if expected_epoch is not None and lease.epoch != expected_epoch:
                return False
            lease.cleanup_in_progress = False
            lease.state = SessionState.FAILED
            self.stats['cleanup_failures'] += 1
            self._record("close_quarantine", session_id, epoch=lease.epoch)
            coordinator = self._close_coordinators.get(id(lease))
            if coordinator is not None:
                coordinator.complete(
                    PHASE_STATE_DRAINED,
                    error or RuntimeError(
                        f"session {session_id} cleanup did not complete"))
            self._admission_condition.notify_all()
            return True

    def register_terminal_obligation(self, hold: "RequestResourceHold") -> None:
        """Record that ``hold``'s request still owes a terminal outcome.

        Opt-in on purpose: callers that only borrow session storage (and never
        publish a retained outcome) leave phase 2 with nothing to wait for, so
        their incarnation reaches CLEANED as soon as the arena is released.
        """
        with self.lock:
            hold.lease.terminal_obligations.add(hold.request_id)

    def discharge_terminal_obligation(self, hold: "RequestResourceHold") -> bool:
        """Mark one terminal outcome recorded; finish phase 2 when it was last.

        Returns True when this discharge completed the close.
        """
        with self.lock:
            lease = hold.lease
            lease.terminal_obligations.discard(hold.request_id)
            self._record("terminal_discharge", lease.session_id,
                         epoch=hold.epoch, request_id=hold.request_id,
                         remaining=len(lease.terminal_obligations))
            return self._finish_phase2_locked(lease)

    def _finish_phase2_locked(self, lease: SessionLease) -> bool:
        """Mark CLEANED once storage drained and every outcome is recorded.

        Held under ``self.lock``. Marking CLEANED is what authorizes a strictly
        newer incarnation to take the public identifier, so it must not happen
        while any outcome for this one is still unwritten -- otherwise a
        replacement can occupy the id before the previous request's result or
        tombstone exists.
        """
        if lease.state != SessionState.STATE_DRAINED or lease.terminal_obligations:
            return False
        lease.state = SessionState.CLEANED
        self._record("session_cleaned", lease.session_id, epoch=lease.epoch)
        coordinator = self._close_coordinators.get(id(lease))
        if coordinator is not None:
            coordinator.complete(PHASE_CLEANED)
        self._admission_condition.notify_all()
        return True

    def finish_close_phase2(self, lease: SessionLease) -> bool:
        """Public sweep entry: try to complete phase 2 for one incarnation."""
        with self.lock:
            return self._finish_phase2_locked(lease)

    def drained_leases(self) -> List[SessionLease]:
        """Incarnations whose storage is released but whose close is unfinished."""
        with self.lock:
            return [lease for lease in self.sessions.values()
                    if lease.state == SessionState.STATE_DRAINED]

    def unregister_cleanup_callback(self, callback: Callable[[str], None]) -> bool:
        """Remove a previously registered cleanup callback idempotently."""
        with self.lock:
            if callback not in self.cleanup_callbacks:
                return False
            self.cleanup_callbacks.remove(callback)
            return True

    def attach_vmu(self, vmu: UnifiedVMU) -> None:
        """Attach an already-created VMU without forcing eager HBM allocation."""
        if vmu is None:
            return
        with self.lock:
            if self.vmu is not None and self.vmu is not vmu:
                raise RuntimeError("SessionManager cannot switch VMU instances")
            self.vmu = vmu
            self._default_session_bytes = getattr(
                vmu,
                "default_session_arena_bytes",
                0,
            )
    
    def create_session(
        self,
        max_session_bytes: Optional[int] = None,
        *,
        model_kv_bytes: Optional[int] = None,
        expected_tokens: Optional[int] = None,
        session_id: Optional[str] = None,
        uses_vmu_arena: bool = True,
    ) -> str:
        """
        Create new session.
        
        Returns:
            session_id
        """
        if type(uses_vmu_arena) is not bool:
            raise ValueError("uses_vmu_arena must be boolean")
        if session_id is None:
            session_id = f"session_{uuid.uuid4().hex[:12]}"
        
        with self.lock:
            if self._closing:
                raise RuntimeError("session manager is closing")
            previous_epoch: Optional[int] = None
            if session_id in self.sessions:
                lease = self.sessions[session_id]
                if lease.state == SessionState.INITIALIZING:
                    self._admission_condition.wait_for(
                        lambda: lease.state != SessionState.INITIALIZING)
                    if lease.initialization_error is not None:
                        raise RuntimeError(lease.initialization_error)
                    if self.sessions.get(session_id) is not lease:
                        raise RuntimeError("session incarnation changed during admission")
                if lease.state == SessionState.ACTIVE:
                    if lease.uses_vmu_arena != uses_vmu_arena:
                        raise RuntimeError("session storage ownership mismatch")
                    if lease.protected_v1:
                        raise RuntimeError(
                            "REQUEST_LIFETIME_PROTOCOL_UNSUPPORTED: protected sessions "
                            "must use the V1 request authority")
                    if lease.is_expired:
                        raise RuntimeError(
                            f"session {session_id} lease expired before renewal"
                        )
                    lease.last_heartbeat = time.time()
                    lease.last_heartbeat_monotonic = time.monotonic()
                    logger.debug(
                        f"Session {session_id} already exists; refreshing heartbeat"
                    )
                    return session_id
                # A fully cleaned identifier may begin a new incarnation. Its
                # previous cleanup callbacks have already run.
                if lease.state != SessionState.CLEANED:
                    raise RuntimeError(
                        f"session {session_id} is not reusable in state {lease.state.value}"
                    )
                # Preserve the fence across ABA-safe identifier reuse. Resetting
                # it here would let an old incarnation's delayed request in.
                previous_epoch = lease.epoch
                # The old exact lease is permanently inadmissible once replaced.
                # Its completed coordinator no longer serves deduplication and
                # otherwise retains the whole lease on every epoch rollover.
                self._close_coordinators.pop(id(lease), None)
            
            now = time.time()
            lease = SessionLease(
                session_id=session_id,
                created_at=now,
                last_heartbeat=now,
                last_heartbeat_monotonic=time.monotonic(),
                timeout_secs=self.heartbeat_timeout_secs,
                epoch=previous_epoch,
                state=SessionState.INITIALIZING,
                uses_vmu_arena=uses_vmu_arena,
            )
            self.sessions[session_id] = lease
            self.stats['sessions_created'] += 1

        try:
            if lease.uses_vmu_arena:
                self._reserve_session_arena(
                    session_id,
                    max_session_bytes,
                    model_kv_bytes=model_kv_bytes,
                    expected_tokens=expected_tokens,
                )
        except BaseException as exc:
            logger.error("Failed to reserve session arena for %s: %s", session_id, exc)
            cleanup_failed = False
            if self.vmu and lease.uses_vmu_arena:
                try:
                    self.vmu.free_session_data(session_id)
                except Exception:
                    cleanup_failed = True
                    logger.exception("Failed to roll back session arena for %s", session_id)
            with self.lock:
                lease.initialization_error = f"session arena admission failed: {exc}"
                lease.state = SessionState.DEAD if cleanup_failed else SessionState.CLEANED
                self.stats['sessions_created'] -= 1
                self._admission_condition.notify_all()
            raise

        with self.lock:
            if self._closing:
                cleanup_failed = False
                try:
                    if self.vmu and lease.uses_vmu_arena:
                        self.vmu.free_session_data(session_id)
                except Exception:
                    cleanup_failed = True
                    logger.exception("Failed to release arena during manager close")
                finally:
                    lease.initialization_error = "session manager closed during admission"
                    lease.state = SessionState.DEAD if cleanup_failed else SessionState.CLEANED
                    self.stats['sessions_created'] -= 1
                    self._admission_condition.notify_all()
                raise RuntimeError(lease.initialization_error)
            lease.state = SessionState.ACTIVE
            lease.last_heartbeat = time.time()
            lease.last_heartbeat_monotonic = time.monotonic()
            self._admission_condition.notify_all()

        self._record_session_created()
        logger.debug(f"Created session: {session_id}")
        return session_id

    @staticmethod
    def _validate_epoch(epoch: int) -> int:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        return epoch

    def admit_request(
        self, session_id: str, epoch: int, request_id: str,
        deadline_monotonic: float,
        *, uses_vmu_arena: bool = True, model_step: bool = False, probe: bool = False,
    ) -> RequestResourceHold:
        """Atomically admit one V1 mutation and take its resource hold.

        This is deliberately distinct from ``accept_epoch``: ordinary V1
        execution cannot advance an existing incarnation, and reopening a
        cleaned public identifier requires a strictly newer epoch.
        """
        if type(uses_vmu_arena) is not bool:
            raise ValueError("uses_vmu_arena must be boolean")
        if type(model_step) is not bool:
            raise ValueError("model_step must be boolean")
        if type(probe) is not bool or (probe and model_step):
            # Step 4c: a probe never publishes, so it is admitted under either
            # session protocol and changes neither; it is never a model step.
            raise ValueError("probe must be boolean and excludes model_step")
        epoch = self._validate_epoch(epoch)
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("V1 requests require a non-empty session_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("V1 requests require a non-empty request identity")
        if not math.isfinite(deadline_monotonic):
            raise ValueError("request deadline must be finite")

        with self.lock:
            lease = self.sessions.get(session_id)
            metadata_limit = int(os.environ.get(
                "DJINN_REQUEST_SESSION_MAX_ENTRIES", "4096"))
            if metadata_limit < 1:
                raise ValueError("DJINN_REQUEST_SESSION_MAX_ENTRIES must be positive")
            if (lease is None and sum(item.protected_v1 for item in self.sessions.values())
                    >= metadata_limit):
                raise RuntimeError("REQUEST_LIFETIME_SESSION_CAPACITY")
            reopen = lease is not None and lease.state == SessionState.CLEANED
            if probe and (lease is None or reopen or not lease.protected_v1):
                # Red team R1: a probe continues an existing V1 session's state;
                # it must never create, reopen or first-protect a session.
                raise RuntimeError("PROBE_REQUIRES_SESSION_KV")
            if reopen and (lease.epoch is None or epoch <= lease.epoch):
                raise StaleEpochError(
                    f"session {session_id} epoch {epoch} must exceed cleaned high-water "
                    f"epoch {lease.epoch}"
                )
            if lease is not None and not reopen:
                if lease.state != SessionState.ACTIVE or lease.is_expired:
                    raise SessionLeaseInvalid(session_id, "session_admission_closed")
                if lease.epoch is not None and lease.epoch != epoch:
                    raise StaleEpochError(
                        f"session {session_id} epoch {epoch} does not match current "
                        f"epoch {lease.epoch}"
                    )
                if (lease.protected_v1 and not probe
                        and lease.model_step_protocol != model_step):
                    raise RuntimeError("MODEL_STEP_PROTOCOL_MISMATCH")

        if lease is None or reopen:
            self.create_session(session_id=session_id, uses_vmu_arena=uses_vmu_arena)

        with self.lock:
            lease = self.sessions.get(session_id)
            if lease is None or lease.state != SessionState.ACTIVE or lease.is_expired:
                raise SessionLeaseInvalid(session_id, "session_admission_closed")
            if lease.uses_vmu_arena != uses_vmu_arena:
                raise RuntimeError("session storage ownership mismatch")
            if (lease.protected_v1 and not probe
                    and lease.model_step_protocol != model_step):
                raise RuntimeError("MODEL_STEP_PROTOCOL_MISMATCH")
            if reopen:
                lease.epoch = epoch
            elif lease.epoch is None:
                lease.epoch = epoch
            elif lease.epoch != epoch:
                raise StaleEpochError(
                    f"session {session_id} epoch {epoch} does not match current "
                    f"epoch {lease.epoch}"
                )
            existing = lease.request_holds.get(request_id)
            if existing is not None and not existing.released:
                raise RuntimeError("REQUEST_LIFETIME_DUPLICATE")
            if any(not hold.released for hold in lease.request_holds.values()):
                raise RuntimeError("REQUEST_LIFETIME_SESSION_BUSY")
            hold = RequestResourceHold(
                manager=self, lease=lease, epoch=epoch, request_id=request_id,
                deadline_monotonic=deadline_monotonic,
            )
            if not probe:
                lease.model_step_protocol = model_step
            lease.protected_v1 = True
            lease.request_holds[request_id] = hold
            lease.resource_borrows += 1
            if (lease.uses_vmu_arena and self.vmu is not None
                    and hasattr(self.vmu, "protect_session_data")):
                self.vmu.protect_session_data(session_id, lease)
            self._record("request_admit", session_id, epoch=epoch, request_id=request_id)
            return hold

    def grant_request_started(self, hold: RequestResourceHold) -> None:
        """Linearize STARTED at actual scheduler callback entry."""
        with self.lock:
            lease = hold.lease
            if hold.released or lease.request_holds.get(hold.request_id) is not hold:
                raise SessionLeaseInvalid(lease.session_id, "request_hold_not_live")
            if self.sessions.get(lease.session_id) is not lease:
                raise SessionLeaseInvalid(lease.session_id, "session_incarnation_changed")
            if lease.epoch != hold.epoch:   # a fence between admission and start
                raise SessionLeaseInvalid(lease.session_id, "session_epoch_changed")
            if hold.state == "revoked":
                raise SessionLeaseInvalid(
                    lease.session_id, hold.revocation_reason or "request_revoked")
            if hold.state != "pending":
                if hold.state == "started":
                    return
                raise SessionLeaseInvalid(lease.session_id, "request_not_startable")
            if lease.state != SessionState.ACTIVE or not lease.is_alive:
                raise SessionLeaseInvalid(lease.session_id, "session_expired_before_start")
            if time.monotonic() >= hold.deadline_monotonic:
                raise SessionLeaseInvalid(lease.session_id, "request_deadline_exceeded")
            hold.state = "started"
            self._record("request_started", lease.session_id,
                         epoch=hold.epoch, request_id=hold.request_id)

    def revoke_request_hold(self, hold: RequestResourceHold, *, reason: str) -> bool:
        """Withdraw one request's permission to commit, leaving the lease alone.

        Used by the total-deadline timer. Unlike ``begin_close`` this touches no
        session state: the incarnation, its arena and its KV stay valid for any
        other work, because per D1 a per-request cancellation must not revoke an
        unrelated request or the replacement incarnation.
        """
        with self.lock:
            if hold.released or hold.state == "revoked":
                return False
            hold.state = "revoked"
            hold.revocation_reason = reason
            self._record("request_revoke", hold.lease.session_id,
                         epoch=hold.epoch, request_id=hold.request_id, reason=reason)
            self._admission_condition.notify_all()
            return True

    def check_request_authority(self, hold: RequestResourceHold) -> None:
        """Check hard revocation/deadline without treating soft expiry as revocation."""
        with self.lock:
            lease = hold.lease
            if hold.released or self.sessions.get(lease.session_id) is not lease:
                raise SessionLeaseInvalid(lease.session_id, "session_incarnation_changed")
            if lease.epoch != hold.epoch:
                raise SessionLeaseInvalid(lease.session_id, "session_epoch_changed")
            if hold.state == "revoked":
                raise SessionLeaseInvalid(
                    lease.session_id, hold.revocation_reason or "request_revoked")
            if hold.state != "started":
                raise SessionLeaseInvalid(lease.session_id, "request_not_started")
            if lease.hard_revoked or lease.state in (
                SessionState.CLOSE_DRAINING, SessionState.STATE_DRAINED,
                SessionState.CLEANED, SessionState.FAILED,
            ):
                raise SessionLeaseInvalid(lease.session_id, "request_revoked")
            if time.monotonic() >= hold.deadline_monotonic:
                raise SessionLeaseInvalid(lease.session_id, "request_deadline_exceeded")

    @contextmanager
    def request_publication_guard(self, hold: RequestResourceHold):
        with self.lock:
            self.check_request_authority(hold)
            yield

    def release_request_hold(self, hold: RequestResourceHold) -> None:
        with self.lock:
            if hold.released:
                return
            lease = hold.lease
            hold.released = True
            hold.state = "released"
            if lease.request_holds.get(hold.request_id) is hold:
                lease.request_holds.pop(hold.request_id, None)
            lease.resource_borrows = max(0, lease.resource_borrows - 1)
            self._record("request_release", lease.session_id,
                         epoch=hold.epoch, request_id=hold.request_id)
            self._admission_condition.notify_all()

    def accept_epoch(self, session_id: str, epoch: int) -> int:
        """Accept and monotonically advance one session's fence.

        The update is scoped to ``session_id`` under the manager lock. A fence
        for one tenant can therefore never affect another tenant's requests.
        """
        epoch = self._validate_epoch(epoch)
        with self.lock:
            lease = self.sessions.get(session_id)
            if lease is None:
                raise RuntimeError(f"session {session_id} not found")
            current = lease.epoch
            if current is not None and epoch < current:
                self._record("epoch_reject", session_id, epoch=epoch, current=current)
                raise StaleEpochError(
                    f"session {session_id} epoch {epoch} is stale; current epoch is {current}"
                )
            if current is None or epoch > current:
                lease.epoch = epoch
            self._record("epoch_accept", session_id, epoch=lease.epoch)
            return lease.epoch

    def capture_request_publication_guard(self, session_id: str):
        """Capture a live lease for short, synchronous publication checks.

        This is validation, not an execution borrow: expiry and arena cleanup
        remain possible between checks. Never hold the returned guard across
        an await, tensor transfer, model call or resource cleanup.
        """
        with self.lock:
            lease = self.sessions.get(session_id)
            if lease is None or not lease.is_alive:
                raise SessionLeaseInvalid(session_id, 'session_lease_not_live')
            epoch = lease.epoch

        return SessionPublicationGuard(self, lease, epoch)

    @contextmanager
    def publication_guard(
        self, session_id: str, epoch: Optional[int], *,
        expected_lease: Optional[SessionLease] = None,
    ):
        """Hold live incarnation and epoch stable across state publication.

        Unfenced legacy operations may supply ``None``; they still bind to the
        captured lease object so staging cannot cross identifier reuse.
        """
        if epoch is not None:
            epoch = self._validate_epoch(epoch)
        with self.lock:
            lease = self.sessions.get(session_id)
            if lease is None or not lease.is_alive:
                raise RuntimeError(f"session {session_id} is not active")
            if expected_lease is not None and lease is not expected_lease:
                raise RuntimeError(f"session {session_id} incarnation changed")
            if lease.epoch != epoch:
                self._record("fence_reject", session_id, epoch=epoch,
                             current=lease.epoch)
                raise StaleEpochError(
                    f"session {session_id} epoch {epoch} is stale; "
                    f"current epoch is {lease.epoch}"
                )
            self._record("fence_hold", session_id, epoch=epoch)
            yield
    
    def heartbeat(self, session_id: str, *, expected_epoch: int | None = None) -> bool:
        """
        Record heartbeat for session.
        
        Args:
            session_id: Session ID
        
        Returns:
            True if session is alive, False if expired/unknown
        """
        with self.lock:
            if session_id not in self.sessions:
                logger.warning(f"Heartbeat for unknown session: {session_id}")
                return False
            
            lease = self.sessions[session_id]

            if expected_epoch is not None:
                expected_epoch = self._validate_epoch(expected_epoch)
                if lease.epoch != expected_epoch:
                    self._record(
                        "heartbeat_epoch_reject", session_id,
                        epoch=expected_epoch, current=lease.epoch,
                    )
                    raise StaleEpochError(
                        f"session {session_id} epoch {expected_epoch} is stale; "
                        f"current epoch is {lease.epoch}"
                    )
            
            if lease.state != SessionState.ACTIVE or lease.is_expired:
                logger.warning(f"Heartbeat for expired session: {session_id}")
                return False
            
            # Update heartbeat
            lease.last_heartbeat = time.time()
            lease.last_heartbeat_monotonic = time.monotonic()
            return True
    
    def register_ref(self, session_id: str, ref_id: str, size_bytes: int = 0,
                     *, request_hold: Optional[RequestResourceHold] = None) -> bool:
        """
        Register heap allocation with session.
        
        Args:
            session_id: Session ID
            ref_id: Reference ID (tensor ID)
            size_bytes: Size for tracking
        
        Returns:
            True if registered successfully
        """
        with self.lock:
            if session_id not in self.sessions:
                logger.warning(f"Register ref for unknown session: {session_id}")
                return False
            
            lease = self.sessions[session_id]
            
            if request_hold is not None:
                if request_hold.manager is not self or request_hold.lease is not lease:
                    raise SessionLeaseInvalid(session_id, 'foreign_request_authority')
                self.check_request_authority(request_hold)
            elif lease.state != SessionState.ACTIVE or lease.is_expired:
                logger.warning(f"Register ref for expired session: {session_id}")
                return False
            
            lease.refs.add(ref_id)
            lease.reference_count[ref_id] = lease.reference_count.get(ref_id, 0) + 1
            self.stats['refs_registered'] += 1
            
            logger.debug(
                f"Registered ref {ref_id} in {session_id} "
                f"(total refs: {len(lease.refs)})"
            )
            
            return True
    
    def release_ref(self, session_id: str, ref_id: str) -> bool:
        """
        Release heap allocation.
        
        Args:
            session_id: Session ID
            ref_id: Reference ID to release
        
        Returns:
            True if released successfully
        """
        with self.lock:
            if session_id not in self.sessions:
                return False
            
            lease = self.sessions[session_id]
            
            if ref_id not in lease.refs:
                return False
            
            # Decrement reference count
            lease.reference_count[ref_id] -= 1
            
            if lease.reference_count[ref_id] <= 0:
                # Actually remove ref
                lease.refs.discard(ref_id)
                del lease.reference_count[ref_id]
                self.stats['refs_released'] += 1
                
                logger.debug(f"Released ref {ref_id}")
            
            return True
    
    def kill_session(
        self, session_id: str, *, only_if_expired: bool = False,
        expected_epoch: int | None = None,
        skip_acknowledged_callbacks: bool = False,
        graceful: bool = False,
        timeout_secs: float | None = None,
    ) -> int:
        """
        Kill session and cleanup all refs.
        
        Args:
            session_id: Session to kill
        
        Returns:
            Number of refs cleaned up
        """
        if timeout_secs is None:
            timeout_secs = float(os.environ.get(
                "DJINN_REQUEST_CLEANUP_TIMEOUT_SECONDS", "120"))
        if not math.isfinite(timeout_secs) or timeout_secs <= 0:
            raise ValueError("cleanup timeout must be positive and finite")
        cleanup_deadline = time.monotonic() + timeout_secs

        callbacks: List[Callable[[str], None]] = []
        acknowledged_callbacks = []
        protected = False
        cleanup_ticket = None
        cleanup_error: Optional[BaseException] = None
        with self.lock:
            if session_id not in self.sessions:
                return 0
            self._record("session_kill", session_id,
                         only_if_expired=bool(only_if_expired))

            lease = self.sessions[session_id]
            if lease.state == SessionState.INITIALIZING:
                initialized = self._admission_condition.wait_for(
                    lambda: lease.state != SessionState.INITIALIZING,
                    timeout=max(0.0, cleanup_deadline - time.monotonic()),
                )
                if not initialized:
                    raise TimeoutError(
                        f"session {session_id} initialization drain timed out")
                if self.sessions.get(session_id) is not lease:
                    return 0
            if expected_epoch is not None:
                expected_epoch = self._validate_epoch(expected_epoch)
                if lease.epoch != expected_epoch:
                    self._record(
                        "close_epoch_reject", session_id,
                        epoch=expected_epoch, current=lease.epoch,
                    )
                    raise StaleEpochError(
                        f"session {session_id} epoch {expected_epoch} is stale; "
                        f"current epoch is {lease.epoch}"
                    )
            # State may already be CLOSE_DRAINING because the server revoked
            # owners before entering the manager.  That is still the first
            # cleanup attempt; state alone cannot distinguish it from a retry.
            retrying_cleanup = lease.cleanup_started
            if lease.state not in (
                SessionState.ACTIVE, SessionState.DEAD,
                SessionState.EXPIRY_DRAINING, SessionState.CLOSE_DRAINING,
                SessionState.FAILED,
            ):
                return 0
            if only_if_expired and lease.state == SessionState.CLOSE_DRAINING:
                # An explicit closer owns this incarnation and is driving its
                # destructive cleanup outside this method, so running it here
                # would release every leaf resource a second time and report
                # zeros back to the client whose close did the real work.
                #
                # Excluding CLOSE_DRAINING from the monitor's candidate scan is
                # not sufficient by itself: that scan is a snapshot taken under
                # the lock and this runs outside it, so a lease that was
                # ACTIVE-and-expired when listed can be CLOSE_DRAINING by now.
                # The refusal has to be here, at the destruction linearization
                # point. The explicit path (only_if_expired False) is unaffected
                # -- it is the owner, and it still needs to proceed.
                return 0
            if retrying_cleanup and lease.cleanup_in_progress:
                running = self._close_coordinators.get(id(lease))
                if running is None or only_if_expired:
                    # The monitor coalesces onto the running close without
                    # blocking its single thread for every other session.
                    return 0
                # An explicit entrant must not read "someone else is busy" as
                # success: that is what let a hard CLOSE report a clean result
                # while a graceful drain was still holding the incarnation.
                # Join the running phase 1 and surface its real outcome. The
                # condition wait releases this lock, so the owner can finish.
                drained = self._admission_condition.wait_for(
                    running.phase1_done.is_set,
                    timeout=max(0.0, cleanup_deadline - time.monotonic()),
                )
                if not drained:
                    raise TimeoutError(
                        f"session {session_id} cleanup did not drain in time")
                if running.phase1_error is not None:
                    raise running.phase1_error
                return 0
            # The monitor discovers candidates without holding the lock. A
            # heartbeat may arrive before cleanup acquires it, so expiry must
            # be checked again at the actual destruction linearization point.
            if only_if_expired and not retrying_cleanup and not lease.is_expired:
                return 0

            if not retrying_cleanup:
                lease.cleanup_started = True
                lease.cleanup_refs_count = len(lease.refs)
            count = lease.cleanup_refs_count

            logger.info(
                f"Killing session {session_id}: "
                f"cleaning {count} refs"
            )

            protected = lease.protected_v1
            if retrying_cleanup:
                self.stats['cleanup_retries'] += 1
            else:
                # Mark as dead before invoking callbacks so the identifier
                # cannot be reused by a new incarnation until cleanup commits.
                if protected:
                    # Never downgrade a hard close back to a graceful drain:
                    # CLOSE_DRAINING carries revocation that EXPIRY_DRAINING does
                    # not, so overwriting it would quietly restore publication
                    # authority the close had already withdrawn.
                    if lease.state != SessionState.CLOSE_DRAINING:
                        lease.state = (
                            SessionState.EXPIRY_DRAINING if only_if_expired
                            else SessionState.CLOSE_DRAINING
                        )
                else:
                    lease.state = SessionState.DEAD
                # Protected accounting remains live until destructive cleanup
                # succeeds.  A timeout/failure must retain the owners it says it
                # could not safely reclaim.
                if not protected:
                    self.stats['refs_released'] += count
                    lease.refs.clear()
                    lease.reference_count.clear()
                    self.stats['sessions_killed'] += 1
                    lease.cleanup_accounted = True
            lease.cleanup_in_progress = True
            if protected and not only_if_expired and not graceful:
                lease.hard_revoked = True
            callbacks = list(self.cleanup_callbacks)
            acknowledged_callbacks = (
                [] if skip_acknowledged_callbacks
                else list(self._acknowledged_cleanup_callbacks)
            )
            if protected:
                # Every protected close gets a coordinator, callbacks or not:
                # it is the close identity that later entrants join, and the
                # only thing that can report phase-1 success or failure to
                # them. Creating it only when a callback happened to be
                # registered left explicit CLOSE with nothing to join.
                #
                # A coordinator whose phase 1 already resolved -- successfully or
                # not -- belongs to a finished attempt. Reusing a failed one
                # would hand this attempt's waiters the previous attempt's error.
                coordinator = self._close_coordinators.get(id(lease))
                if coordinator is None or coordinator.phase1_done.is_set():
                    coordinator = SessionCloseCoordinator(
                        lease=lease,
                        cause="expiry" if only_if_expired else "close",
                        hard=bool(lease.hard_revoked),
                    )
                    self._close_coordinators[id(lease)] = coordinator
                cleanup_ticket = coordinator

            # A pending callback will observe the draining state and refuse at
            # STARTED. A started callback retains authority across soft expiry.
            # Neither arena nor destructive callback may run before all exact
            # resource holds have left.
            if protected:
                drained = self._admission_condition.wait_for(
                    lambda: lease.resource_borrows == 0
                    or self.sessions.get(session_id) is not lease,
                    timeout=max(0.0, cleanup_deadline - time.monotonic()),
                )
                if not drained:
                    # Exceeding the drain budget is not the same event as a
                    # failed drain, and conflating them was a contradiction with
                    # D1. A STARTED request is entitled to finish under its own
                    # total deadline; the cleanup budget is a fixed 120 s while
                    # that deadline defaults to 1800 s, so a perfectly healthy
                    # long request would otherwise quarantine its own session and
                    # register a cleanup failure for doing exactly what it was
                    # licensed to do.
                    now = time.monotonic()
                    live_holds = [hold for hold in lease.request_holds.values()
                                  if not hold.released]
                    still_entitled = (
                        not lease.hard_revoked
                        and bool(live_holds)
                        and all(hold.state != "revoked"
                                and now < hold.deadline_monotonic
                                for hold in live_holds)
                    )
                    if still_entitled:
                        # Stay in the draining state and let a later pass retry
                        # the same coordinator. Nothing is resolved, so an
                        # external waiter keeps waiting rather than inheriting a
                        # failure that has not happened.
                        lease.cleanup_in_progress = False
                        self._record("drain_incomplete", session_id,
                                     epoch=lease.epoch, live_holds=len(live_holds))
                        self._admission_condition.notify_all()
                        return 0
                    # An owner past its deadline, explicitly revoked, or absent
                    # is genuinely unaccounted for. That is the quarantine D4
                    # describes: retain everything and report failure.
                    error = TimeoutError(
                        f"session {session_id} resource drain timed out")
                    lease.cleanup_in_progress = False
                    lease.state = SessionState.FAILED
                    self.stats['cleanup_failures'] += 1
                    if cleanup_ticket is not None:
                        cleanup_ticket.complete(PHASE_STATE_DRAINED, error)
                    self._admission_condition.notify_all()
                    raise error
                if self.sessions.get(session_id) is not lease:
                    return 0

        cleanup_succeeded = True
        for callback in callbacks:
            try:
                callback(session_id)
            except Exception as exc:
                cleanup_succeeded = False
                if cleanup_error is None:
                    cleanup_error = exc
                logger.error(
                    f"Session cleanup callback failed for {session_id}: {exc}"
                )

        if protected:
            for callback in acknowledged_callbacks:
                try:
                    # Each service gets an independent acknowledgement. Sharing
                    # the parent's Event let the first callback accidentally
                    # acknowledge every callback registered after it.
                    callback_ticket = SessionCleanupTicket(
                        lease=lease, cause=cleanup_ticket.cause)
                    callback(callback_ticket)
                    acknowledged = callback_ticket.callback_completed.wait(
                        max(0.0, cleanup_deadline - time.monotonic()))
                    if not acknowledged:
                        raise TimeoutError(
                            f"session {session_id} cleanup callback timed out")
                    if callback_ticket.error is not None:
                        raise callback_ticket.error
                    callback_ticket.completed.set()
                except BaseException as exc:
                    cleanup_succeeded = False
                    if cleanup_error is None:
                        cleanup_error = exc
                    logger.error(
                        "Acknowledged cleanup failed for %s: %s", session_id, exc
                    )

        if self.vmu and lease.uses_vmu_arena and cleanup_succeeded:
            try:
                self.vmu.free_session_data(
                    session_id, authority=lease if protected else None)
            except Exception as exc:
                cleanup_succeeded = False
                if cleanup_error is None:
                    cleanup_error = exc
                logger.error("Failed to free VMU arena for session %s: %s", session_id, exc)

        # Do not permit the same public session id to start a new incarnation
        # until every cleanup callback for the old one has completed. Without
        # this barrier, an old callback can delete state published by the new
        # incarnation (an ABA race).
        with self.lock:
            if self.sessions.get(session_id) is lease:
                lease.cleanup_in_progress = False
                if cleanup_succeeded:
                    if protected and not lease.cleanup_accounted:
                        self.stats['refs_released'] += lease.cleanup_refs_count
                        lease.refs.clear()
                        lease.reference_count.clear()
                        self.stats['sessions_killed'] += 1
                        lease.cleanup_accounted = True
                    if protected:
                        # Phase 1 ends here: storage is released, so the arena
                        # is reusable. The public identifier is NOT yet, because
                        # outcomes may still be unwritten. Phase 2 makes that
                        # transition, either immediately below when nothing is
                        # outstanding or later from discharge_terminal_obligation.
                        lease.state = SessionState.STATE_DRAINED
                        self._record("session_state_drained", session_id,
                                     epoch=lease.epoch)
                        if cleanup_ticket is not None:
                            cleanup_ticket.complete(PHASE_STATE_DRAINED)
                        self._finish_phase2_locked(lease)
                    else:
                        lease.state = SessionState.CLEANED
                else:
                    if protected:
                        lease.state = SessionState.FAILED
                    self.stats['cleanup_failures'] += 1
                    if cleanup_ticket is not None:
                        # Resolve before notifying, exactly as the success branch
                        # above does. A joiner waits on this condition for
                        # ``phase1_done``; publishing the failure only after the
                        # lock was released let it consume the notification while
                        # the predicate was still false and then sleep out its
                        # whole cleanup budget -- two minutes by default, for a
                        # close that could have failed immediately.
                        cleanup_ticket.complete(
                            PHASE_STATE_DRAINED,
                            cleanup_error or RuntimeError(
                                f"session {session_id} cleanup failed"))
                self._admission_condition.notify_all()

        if cleanup_ticket is not None:
            cleanup_ticket.complete(
                PHASE_STATE_DRAINED,
                None if cleanup_succeeded else (
                    cleanup_error or RuntimeError(
                        f"session {session_id} cleanup failed")),
            )

        if cleanup_succeeded:
            self._record_session_closed(time.time() - lease.created_at)

        if protected and not cleanup_succeeded:
            raise RuntimeError(
                f"session {session_id} cleanup failed") from cleanup_error

        return count
    
    def _monitor_loop(self):
        """Background thread monitoring heartbeats."""
        while not self._stop_monitor.wait(self.monitor_interval_secs):
            try:
                expired_sessions = []
                
                # Find expired sessions (hold lock briefly)
                with self.lock:
                    for session_id, lease in list(self.sessions.items()):
                        # CLOSE_DRAINING is deliberately absent: an explicit
                        # closer has claimed that incarnation and is driving it.
                        # The monitor used to pick it up anyway, pass the expiry
                        # recheck, and run the whole destructive close itself
                        # under cause="expiry" -- releasing every leaf resource a
                        # second time and leaving the client's CLOSE to report
                        # zeros for work it did not do. A close that fails lands
                        # in FAILED, which is still a candidate, so retry
                        # coverage is unaffected.
                        if lease.state in (
                            SessionState.DEAD, SessionState.EXPIRY_DRAINING,
                            SessionState.FAILED,
                        ) or (
                            lease.is_expired and lease.state == SessionState.ACTIVE
                        ):
                            expired_sessions.append(session_id)
                
                # Kill expired sessions WITHOUT holding lock
                # (kill_session acquires lock internally)
                for session_id in expired_sessions:
                    try:
                        self.kill_session(session_id, only_if_expired=True)
                    except Exception as session_error:
                        # One session's drain must not discard the rest of the
                        # pass. This thread is the only one doing this work, so
                        # an escaping error silently starved every session behind
                        # it until the next interval -- and a session that failed
                        # is re-selected first on that interval, so the same one
                        # could starve the others indefinitely.
                        logger.error(
                            "Monitor cleanup failed for session %s: %s",
                            session_id, session_error,
                        )
            
            except Exception as e:
                logger.error(f"Monitor loop error: {e}")
    
    def get_session_info(self, session_id: str) -> Optional[Dict]:
        """Get information about a session."""
        with self.lock:
            if session_id not in self.sessions:
                return None
            
            lease = self.sessions[session_id]
            
            return {
                'session_id': session_id,
                'state': lease.state.value,
                'created_at': lease.created_at,
                'last_heartbeat': lease.last_heartbeat,
                'is_alive': lease.is_alive,
                'refs_count': len(lease.refs),
                'timeout_secs': lease.timeout_secs,
                'epoch': lease.epoch,
            }
    
    def get_stats(self) -> Dict:
        """Get session manager statistics."""
        with self.lock:
            active_count = sum(
                1 for lease in self.sessions.values()
                if lease.is_alive
            )
            total_refs = sum(
                len(lease.refs) for lease in self.sessions.values()
            )
            stats = dict(self.stats)
            total_sessions = len(self.sessions)
        
        return {
            **stats,
            'active_sessions': active_count,
            'total_sessions': total_sessions,
            'total_refs': total_refs,
        }

    def close(self, *, timeout: float = 5.0) -> bool:
        """Stop this manager's lease monitor thread and release its VMU arenas.

        Releasing the arenas is not optional bookkeeping. Session identity lives
        in two places: this manager's ``sessions`` dict, which dies with the
        instance, and the VMU's per-session Data arenas, which are keyed by
        session id in process-global state that outlives it. Dropping a manager
        without freeing them leaks every id it ever created: a later manager in
        the same process cannot recreate one, because ``allocate_session_data``
        raises "Session <id> already exists" -- surfaced to the caller as
        INVALID_EPOCH, which describes neither the cause nor the fix.

        Note this manager may hold a VMU it was never handed: ``__init__`` maps
        ``vmu=None`` onto whichever global VMU exists at construction time, so
        whether a given instance leaks depends on what ran before it. That is
        the mechanism behind the suite's order dependence recorded in
        OSDI_Evaluation/KNOWN_ISSUE_TEST_ISOLATION_20260905.md.
        """
        self._stop_monitor.set()
        deadline = time.monotonic() + timeout
        with self.lock:
            self._closing = True
            if not self._admission_condition.wait_for(
                lambda: all(lease.state != SessionState.INITIALIZING for lease in self.sessions.values()),
                timeout=max(0., deadline - time.monotonic()),
            ):
                return False
        with self.lock:
            owned = [(sid, lease.protected_v1, lease.uses_vmu_arena)
                     for sid, lease in self.sessions.items()]
        for session_id, protected, uses_vmu_arena in owned:
            if protected:
                # Shutdown uses the same drain/callback/arena authority. This
                # may exceed the caller's wait budget; it never force-frees.
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                try:
                    self.kill_session(session_id, timeout_secs=remaining)
                except Exception:
                    logger.exception(
                        "close(): protected session %s did not drain", session_id)
                    return False
            elif self.vmu and uses_vmu_arena:
                try:
                    self.vmu.free_session_data(session_id)
                except Exception as exc:
                    logger.error(
                        "close(): failed to free VMU arena for session %s: %s",
                        session_id, exc,
                    )
        if threading.current_thread() is self.monitor_thread:
            return False
        self.monitor_thread.join(timeout=max(0., deadline - time.monotonic()))
        return not self.monitor_thread.is_alive()
    
    def cleanup_all(self) -> int:
        """Cleanup all sessions (for shutdown)."""
        with self.lock:
            sessions_to_kill = list(self.sessions.keys())
        
        total_refs = 0
        for session_id in sessions_to_kill:
            total_refs += self.kill_session(session_id)

        with self.lock:
            # Every protected incarnation retains its identity, CLEANED ones
            # included. Failed or quarantined leases obviously must stay, since
            # clearing them would authorize unsafe same-process reuse -- but a
            # CLEANED lease is the replay barrier itself. It carries the epoch
            # high-water mark that makes reopening an identifier require a
            # strictly newer epoch, so dropping it re-admits the retired epoch
            # and even epochs older than it (D2: "Do not evict it in a way that
            # permits stale replay").
            self.sessions = {
                sid: lease for sid, lease in self.sessions.items()
                if lease.protected_v1
            }
        
        self._update_session_metrics()
        logger.info(f"Cleaned up all sessions ({total_refs} refs)")
        return total_refs

    def _active_session_count(self) -> int:
        with self.lock:
            return sum(1 for lease in self.sessions.values() if lease.is_alive)

    def _record_session_created(self) -> None:
        if not self.metrics:
            return
        self.metrics.record_session_created()
        self._update_session_metrics()

    def _record_session_closed(self, lifetime_secs: float) -> None:
        if not self.metrics:
            return
        self.metrics.record_session_closed(lifetime_secs)
        self._update_session_metrics()

    def _update_session_metrics(self) -> None:
        if not self.metrics:
            return
        active = self._active_session_count()
        self.metrics.set_active_sessions(active)
        self._update_kv_pinned_bytes()

    def _update_kv_pinned_bytes(self) -> None:
        if not (self.metrics and self.vmu):
            return
        try:
            vmu_metrics = self.vmu.get_metrics()
            # Update existing KV pinned bytes metric
            self.metrics.set_pinned_kv_bytes(vmu_metrics.data_reserved_bytes)
            # Update new VMU metrics
            self.metrics.set_vmu_text_metrics(
                vmu_metrics.text_used_bytes,
                vmu_metrics.text_capacity_bytes
            )
            self.metrics.set_vmu_data_metrics(
                vmu_metrics.data_reserved_bytes,
                vmu_metrics.data_capacity_bytes,
                vmu_metrics.data_internal_waste_bytes,
                vmu_metrics.data_external_gap_bytes
            )
            self.metrics.set_vmu_stack_metrics(
                vmu_metrics.stack_allocated_bytes,
                vmu_metrics.stack_capacity_bytes,
                vmu_metrics.stack_reset_count
            )
            self.metrics.set_vmu_session_metrics(
                vmu_metrics.active_sessions,
                vmu_metrics.models_loaded
            )
        except Exception as exc:
            logger.debug(f"Failed to update VMU metrics: {exc}")

    def _try_get_vmu(self) -> Optional[UnifiedVMU]:
        try:
            # Lifetime tracking must not initialize the segmented VMU by
            # itself: its Text segment can reserve tens of GiB of HBM. Paths
            # that actually need VMU storage initialize it first, after which
            # get_session_manager() attaches the existing instance.
            return _peek_vmu()
        except Exception as exc:
            logger.warning(f"SessionManager could not initialize VMU: {exc}")
            return None

    def _estimate_session_bytes(
        self,
        max_session_bytes: Optional[int],
        model_kv_bytes: Optional[int] = None,
        expected_tokens: Optional[int] = None,
    ) -> int:
        if max_session_bytes:
            return max_session_bytes
        estimate = self._default_session_bytes
        if model_kv_bytes and expected_tokens:
            estimate = int(model_kv_bytes * expected_tokens * 1.2)
        elif model_kv_bytes:
            estimate = int(model_kv_bytes * 1.2)
        return max(estimate, self._default_session_bytes)

    def _reserve_session_arena(
        self,
        session_id: str,
        max_session_bytes: Optional[int],
        model_kv_bytes: Optional[int] = None,
        expected_tokens: Optional[int] = None,
    ) -> None:
        if not self.vmu:
            return
        size = self._estimate_session_bytes(max_session_bytes, model_kv_bytes, expected_tokens)
        if size <= 0:
            return
        self.vmu.reserve_session_arena(session_id, size)


# Global session manager instance
_global_session_manager: Optional[SessionManager] = None
_global_session_manager_lock = threading.Lock()


def _configured_positive_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def get_session_manager(vmu=AUTO_VMU) -> SessionManager:
    """Get or create global session manager."""
    global _global_session_manager

    with _global_session_manager_lock:
        if _global_session_manager is None:
            _global_session_manager = SessionManager(
                vmu=vmu,
                heartbeat_timeout_secs=_configured_positive_float(
                    "DJINN_SESSION_LEASE_TIMEOUT_SECONDS",
                    300.0,
                ),
                monitor_interval_secs=_configured_positive_float(
                    "DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS",
                    5.0,
                ),
            )
        elif _global_session_manager.vmu is None:
            existing_vmu = vmu or _peek_vmu()
            if existing_vmu is not None:
                _global_session_manager.attach_vmu(existing_vmu)
        return _global_session_manager


def reset_session_manager() -> None:
    """Stop and discard the process-wide manager (tests only)."""
    global _global_session_manager

    with _global_session_manager_lock:
        manager = _global_session_manager
        _global_session_manager = None
    if manager is not None:
        manager.close()
