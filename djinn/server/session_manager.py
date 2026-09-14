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
    CLEANED = "cleaned"


@dataclass
class SessionLease:
    """Lease for a session."""
    session_id: str
    created_at: float
    last_heartbeat: float
    last_heartbeat_monotonic: float
    timeout_secs: float = 300.0  # 5 minute default
    refs: Set[str] = field(default_factory=set)  # Tensor reference IDs
    reference_count: Dict[str, int] = field(default_factory=dict)
    state: SessionState = SessionState.ACTIVE
    cleanup_in_progress: bool = False
    # Highest accepted incarnation epoch for this logical session. None keeps
    # legacy callers fully compatible until a fence-aware caller opts in.
    epoch: Optional[int] = None
    initialization_error: Optional[str] = None
    
    @property
    def is_alive(self) -> bool:
        """Check if session lease is still valid."""
        # Wall-clock corrections must not shorten or extend a lease.  Keep the
        # wall timestamp above for diagnostics, but use monotonic time for the
        # liveness decision.
        elapsed = time.monotonic() - self.last_heartbeat_monotonic
        return self.state == SessionState.ACTIVE and elapsed < self.timeout_secs
    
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
        heartbeat_timeout_secs: float = 300.0,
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
                ``get_vmu()`` (constructing a HostSwapPool does), which made the
                identical constructor call mean two different things and left
                session ids leaking between managers. See
                OSDI_Evaluation/KNOWN_ISSUE_TEST_ISOLATION_20260905.md.
            heartbeat_timeout_secs: Session timeout
        """
        if not math.isfinite(heartbeat_timeout_secs) or heartbeat_timeout_secs <= 0:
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
    ) -> str:
        """
        Create new session.
        
        Returns:
            session_id
        """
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
            
            now = time.time()
            lease = SessionLease(
                session_id=session_id,
                created_at=now,
                last_heartbeat=now,
                last_heartbeat_monotonic=time.monotonic(),
                timeout_secs=self.heartbeat_timeout_secs,
                epoch=previous_epoch,
                state=SessionState.INITIALIZING,
            )
            self.sessions[session_id] = lease
            self.stats['sessions_created'] += 1

        try:
            self._reserve_session_arena(
                session_id,
                max_session_bytes,
                model_kv_bytes=model_kv_bytes,
                expected_tokens=expected_tokens,
            )
        except BaseException as exc:
            logger.error("Failed to reserve session arena for %s: %s", session_id, exc)
            cleanup_failed = False
            if self.vmu:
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
                    if self.vmu:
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
    
    def register_ref(self, session_id: str, ref_id: str, size_bytes: int = 0) -> bool:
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
            
            if lease.state != SessionState.ACTIVE or lease.is_expired:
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
    ) -> int:
        """
        Kill session and cleanup all refs.
        
        Args:
            session_id: Session to kill
        
        Returns:
            Number of refs cleaned up
        """
        callbacks: List[Callable[[str], None]] = []
        with self.lock:
            if session_id not in self.sessions:
                return 0
            self._record("session_kill", session_id,
                         only_if_expired=bool(only_if_expired))

            lease = self.sessions[session_id]
            if lease.state == SessionState.INITIALIZING:
                self._admission_condition.wait_for(
                    lambda: lease.state != SessionState.INITIALIZING)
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
            retrying_cleanup = lease.state == SessionState.DEAD
            if lease.state not in (SessionState.ACTIVE, SessionState.DEAD):
                return 0
            if retrying_cleanup and lease.cleanup_in_progress:
                return 0
            # The monitor discovers candidates without holding the lock. A
            # heartbeat may arrive before cleanup acquires it, so expiry must
            # be checked again at the actual destruction linearization point.
            if only_if_expired and not retrying_cleanup and not lease.is_expired:
                return 0

            count = 0 if retrying_cleanup else len(lease.refs)

            logger.info(
                f"Killing session {session_id}: "
                f"cleaning {count} refs"
            )

            if retrying_cleanup:
                self.stats['cleanup_retries'] += 1
            else:
                # Mark as dead before invoking callbacks so the identifier
                # cannot be reused by a new incarnation until cleanup commits.
                lease.state = SessionState.DEAD
                self.stats['refs_released'] += count
                lease.refs.clear()
                lease.reference_count.clear()
                self.stats['sessions_killed'] += 1
            lease.cleanup_in_progress = True
            callbacks = list(self.cleanup_callbacks)

        cleanup_succeeded = True
        for callback in callbacks:
            try:
                callback(session_id)
            except Exception as exc:
                cleanup_succeeded = False
                logger.error(
                    f"Session cleanup callback failed for {session_id}: {exc}"
                )

        if self.vmu:
            try:
                self.vmu.free_session_data(session_id)
            except Exception as exc:
                cleanup_succeeded = False
                logger.error("Failed to free VMU arena for session %s: %s", session_id, exc)

        # Do not permit the same public session id to start a new incarnation
        # until every cleanup callback for the old one has completed. Without
        # this barrier, an old callback can delete state published by the new
        # incarnation (an ABA race).
        with self.lock:
            if self.sessions.get(session_id) is lease:
                lease.cleanup_in_progress = False
                if cleanup_succeeded:
                    lease.state = SessionState.CLEANED
                else:
                    self.stats['cleanup_failures'] += 1

        if cleanup_succeeded:
            self._record_session_closed(time.time() - lease.created_at)

        return count
    
    def _monitor_loop(self):
        """Background thread monitoring heartbeats."""
        while not self._stop_monitor.wait(self.monitor_interval_secs):
            try:
                expired_sessions = []
                
                # Find expired sessions (hold lock briefly)
                with self.lock:
                    for session_id, lease in list(self.sessions.items()):
                        if lease.state == SessionState.DEAD or (
                            lease.is_expired and lease.state == SessionState.ACTIVE
                        ):
                            expired_sessions.append(session_id)
                
                # Kill expired sessions WITHOUT holding lock
                # (kill_session acquires lock internally)
                for session_id in expired_sessions:
                    self.kill_session(session_id, only_if_expired=True)
            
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
        if self.vmu:
            with self.lock:
                owned = list(self.sessions)
            for session_id in owned:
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
            self.sessions.clear()
        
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
