"""Client-side renewal for worker-owned persistent-state leases.

One daemon thread renews every session that currently has at least one live
``PersistentTensor`` handle.  The worker remains the lifetime authority: this
thread only presents evidence that the owning client process is still alive.
If the process exits abruptly, renewal stops and the worker's bounded lease
cleanup releases the session.

Renewal uses an internal reserved request over the persistent-state channel. It
does not masquerade as an application phase signal, expose parking or cleanup
decisions to the application, or require a second long-lived transport.
"""

from __future__ import annotations

import atexit
import asyncio
from dataclasses import dataclass
import logging
import math
import os
import threading
import time
import weakref
from typing import Any, Optional

from ..backend.runtime.blocking_async_bridge import run_coroutine_blocking

logger = logging.getLogger(__name__)

_RENEW_INTERVAL_ENV = "DJINN_SESSION_LEASE_RENEW_INTERVAL_SECONDS"
_RENEW_RPC_TIMEOUT_ENV = "DJINN_SESSION_LEASE_RPC_TIMEOUT_SECONDS"


def _positive_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


@dataclass
class _LeaseRegistration:
    coordinator: Any
    epoch: Optional[int] = None
    handles: int = 1


@dataclass
class _ExactRegistration:
    endpoint: Any  # weak reference; never owns the client session
    interval: float
    due: float


class SessionLeaseRenewer:
    """Renew all locally owned persistent sessions on one daemon thread."""

    def __init__(
        self,
        *,
        interval_seconds: Optional[float] = None,
        rpc_timeout_seconds: Optional[float] = None,
    ) -> None:
        self.interval_seconds = (
            _positive_float(_RENEW_INTERVAL_ENV, 30.0)
            if interval_seconds is None
            else float(interval_seconds)
        )
        self.rpc_timeout_seconds = (
            _positive_float(_RENEW_RPC_TIMEOUT_ENV, 5.0)
            if rpc_timeout_seconds is None
            else float(rpc_timeout_seconds)
        )
        if not math.isfinite(self.interval_seconds) or self.interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive and finite")
        if not math.isfinite(self.rpc_timeout_seconds) or self.rpc_timeout_seconds <= 0:
            raise ValueError("rpc_timeout_seconds must be positive and finite")

        self._lock = threading.RLock()
        self._registrations: dict[str, _LeaseRegistration] = {}
        self._exact_registrations: dict[tuple, _ExactRegistration] = {}
        self._scheduler_loop = None
        self._scheduler_wake = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._attempts = 0
        self._acknowledged = 0
        self._failed = 0

    def register(
        self,
        session_id: str,
        coordinator: Any,
        *,
        epoch: Optional[int] = None,
    ) -> _LeaseRegistration:
        """Keep ``session_id`` alive while one or more handles are registered."""
        if not session_id:
            raise ValueError("session_id is required for lease renewal")
        if coordinator is None or not hasattr(
            coordinator,
            "renew_remote_state_session",
        ):
            raise TypeError("lease renewal requires a connected coordinator")

        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("session lease renewer is stopped")
            registration = self._registrations.get(session_id)
            if registration is not None and registration.coordinator is not coordinator:
                raise RuntimeError(f"session {session_id} cannot move between coordinators")
            if registration is None or (epoch is not None and (
                    registration.epoch is None or epoch > registration.epoch)):
                registration = self._registrations[session_id] = _LeaseRegistration(coordinator, epoch)
            elif registration.epoch != epoch:
                raise RuntimeError(f"session {session_id} already has a newer local incarnation")
            else:
                registration.handles += 1
            self._start_locked()
            self._wake_locked()
            return registration

    def _start_locked(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run,
                name="djinn-session-lease-renewer", daemon=True)
            self._thread.start()

    def _wake_locked(self):
        if self._scheduler_loop is not None:
            self._scheduler_loop.call_soon_threadsafe(self._scheduler_wake.set)

    def register_exact(self, key: tuple, endpoint: Any, *, interval_seconds=None) -> None:
        """Register an exact caller-defined identity without retaining its owner.

        Endpoint supplies async ``renew() -> bool`` and may set ``terminal`` to
        stop retries. False/exception alone is transient. Re-registering the same
        key/object is idempotent; a different owner requires a different key.
        """
        if type(key) is not tuple or not key:
            raise TypeError("exact renewal key must be a nonempty immutable tuple")
        hash(key)
        if not callable(getattr(endpoint, "renew", None)):
            raise TypeError("exact renewal endpoint requires async renew()")
        interval = self.interval_seconds if interval_seconds is None else float(interval_seconds)
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval_seconds must be positive and finite")
        owner = weakref.ref(self)

        def expired(reference):
            renewer = owner()
            if renewer is not None:
                with renewer._lock:
                    item = renewer._exact_registrations.get(key)
                    if item is not None and item.endpoint is reference:
                        del renewer._exact_registrations[key]
                        renewer._wake_locked()

        reference = weakref.ref(endpoint, expired)
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("session lease renewer is stopped")
            existing = self._exact_registrations.get(key)
            if existing is not None and existing.endpoint() is not endpoint:
                raise RuntimeError("exact renewal identity already has another owner")
            if existing is None:
                self._exact_registrations[key] = _ExactRegistration(reference, interval, time.monotonic() + interval)
            self._start_locked()
            self._wake_locked()

    def unregister_exact(self, key: tuple) -> bool:
        with self._lock:
            removed = self._exact_registrations.pop(key, None) is not None
            self._wake_locked()
            return removed

    def unregister(self, session_id: str, registration=None) -> bool:
        """Drop one local handle registration, idempotently."""
        with self._lock:
            current = self._registrations.get(session_id)
            if current is None or (registration is not None and current is not registration):
                return False
            current.handles -= 1
            if current.handles <= 0:
                del self._registrations[session_id]
            return True

    def retire_session(self, session_id, coordinator, epoch, registration=None):
        """Remove keepalives only for the exact coordinator and closed incarnation."""
        with self._lock:
            current = self._registrations.get(session_id)
            if (current is not None and current.coordinator is coordinator and current.epoch == epoch
                    and (registration is None or current is registration)):
                del self._registrations[session_id]
                self._wake_locked()

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "registered_sessions": len(self._registrations),
                "exact_registrations": len(self._exact_registrations),
                "registered_handles": sum(
                    item.handles for item in self._registrations.values()
                ),
                "renewal_attempts": self._attempts,
                "renewals_acknowledged": self._acknowledged,
                "renewal_failures": self._failed,
                "interval_seconds": self.interval_seconds,
                "rpc_timeout_seconds": self.rpc_timeout_seconds,
            }

    def shutdown(self, *, timeout: float = 10.0) -> bool:
        """Stop renewal before the coordinator or async bridge is torn down."""
        with self._lock:
            self._registrations.clear()
            self._exact_registrations.clear()
            self._stop.set()
            self._wake_locked()
            thread = self._thread
        if thread is None:
            return True
        if threading.current_thread() is thread:
            return False
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def _run(self) -> None:
        try:
            run_coroutine_blocking(self._schedule())
        finally:
            with self._lock:
                self._scheduler_loop = self._scheduler_wake = None

    async def _renew_exact(self, item):
        endpoint = item.endpoint()
        if endpoint is None or getattr(endpoint, "terminal", False):
            return False
        try:
            return bool(await asyncio.wait_for(endpoint.renew(), timeout=self.rpc_timeout_seconds))
        except (Exception, asyncio.CancelledError):
            return False

    async def _schedule(self):
        wake = asyncio.Event()
        with self._lock:
            self._scheduler_loop = asyncio.get_running_loop()
            self._scheduler_wake = wake
        pending = {}
        legacy_due = time.monotonic() + self.interval_seconds
        try:
            while not self._stop.is_set():
                wake.clear()
                now = time.monotonic()
                for identity, (task, item) in list(pending.items()):
                    if task.done():
                        result = task.result()
                        del pending[identity]
                        with self._lock:
                            self._attempts += 1
                            self._acknowledged += bool(result)
                            self._failed += not bool(result)
                            if identity[0] == "exact":
                                key = identity[1]
                                if self._exact_registrations.get(key) is item:
                                    endpoint = item.endpoint()
                                    if endpoint is None or getattr(endpoint, "terminal", False):
                                        del self._exact_registrations[key]
                                    else:
                                        item.due = now + item.interval
                                    del endpoint
                with self._lock:
                    if now >= legacy_due:
                        for sid, item in self._registrations.items():
                            identity = ("legacy", sid)
                            if identity not in pending:
                                task = asyncio.create_task(self._renew_one(sid, item.coordinator, item.epoch, item))
                                pending[identity] = (task, item)
                                task.add_done_callback(lambda _: wake.set())
                        legacy_due = now + self.interval_seconds
                    for key, item in self._exact_registrations.items():
                        identity = ("exact", key)
                        if item.due <= now and identity not in pending:
                            task = asyncio.create_task(self._renew_exact(item))
                            pending[identity] = (task, item)
                            task.add_done_callback(lambda _: wake.set())
                    due = [legacy_due] + [item.due for key, item in self._exact_registrations.items()
                        if ("exact", key) not in pending]
                try:
                    await asyncio.wait_for(wake.wait(), timeout=max(0.001, min(due) - time.monotonic()))
                except asyncio.TimeoutError:
                    pass
        finally:
            for task, _ in pending.values():
                task.cancel()
            await asyncio.gather(*(task for task, _ in pending.values()), return_exceptions=True)

    async def _renew_all(
        self,
        registrations: list[tuple[str, Any, Optional[int]]],
    ) -> list[bool]:
        return list(
            await asyncio.gather(
                *(
                    self._renew_one(session_id, coordinator, epoch)
                    for session_id, coordinator, epoch in registrations
                )
            )
        )

    async def _renew_one(
        self, session_id: str, coordinator: Any, epoch: Optional[int], registration=None
    ) -> bool:
        from djinn.errors import StaleEpochError, StateNotFoundError
        try:
            renewal = (
                coordinator.renew_remote_state_session(session_id)
                if epoch is None
                else coordinator.renew_remote_state_session(session_id, epoch=epoch)
            )
            acknowledged = await asyncio.wait_for(
                renewal,
                timeout=self.rpc_timeout_seconds,
            )
            if not acknowledged:
                logger.warning(
                    "Worker refused lease renewal for session %s",
                    session_id,
                )
            return bool(acknowledged)
        except (StaleEpochError, StateNotFoundError):
            self.retire_session(session_id, coordinator, epoch, registration)
            return False
        except (Exception, asyncio.CancelledError) as exc:
            logger.warning(
                "Lease renewal RPC failed for session %s: %s",
                session_id,
                exc,
            )
            return False


_renewer: Optional[SessionLeaseRenewer] = None
_renewer_lock = threading.Lock()


def get_session_lease_renewer() -> SessionLeaseRenewer:
    """Return the process-wide client lease renewer."""
    global _renewer
    with _renewer_lock:
        if _renewer is None:
            _renewer = SessionLeaseRenewer()
        return _renewer


def retire_closed_session(session_id, coordinator, epoch):
    with _renewer_lock:
        if _renewer is not None:
            _renewer.retire_session(session_id, coordinator, epoch)


def shutdown_session_lease_renewer() -> bool:
    """Stop and discard the process-wide renewer."""
    global _renewer
    with _renewer_lock:
        renewer = _renewer
        _renewer = None
    if renewer is None:
        return True
    return renewer.shutdown()


atexit.register(shutdown_session_lease_renewer)
