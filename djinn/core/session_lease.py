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

        self._lock = threading.Lock()
        self._registrations: dict[str, _LeaseRegistration] = {}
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
    ) -> None:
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
            if registration is None:
                self._registrations[session_id] = _LeaseRegistration(
                    coordinator, epoch=epoch
                )
            else:
                if registration.coordinator is not coordinator:
                    raise RuntimeError(
                        f"session {session_id} cannot move between coordinators"
                    )
                if epoch is not None and (
                    registration.epoch is None or epoch > registration.epoch
                ):
                    registration.epoch = epoch
                registration.handles += 1
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run,
                    name="djinn-session-lease-renewer",
                    daemon=True,
                )
                self._thread.start()

    def unregister(self, session_id: str) -> bool:
        """Drop one local handle registration, idempotently."""
        with self._lock:
            registration = self._registrations.get(session_id)
            if registration is None:
                return False
            registration.handles -= 1
            if registration.handles <= 0:
                del self._registrations[session_id]
            return True

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "registered_sessions": len(self._registrations),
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
            self._stop.set()
            thread = self._thread
        if thread is None:
            return True
        if threading.current_thread() is thread:
            return False
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            with self._lock:
                registrations = [
                    (session_id, item.coordinator, item.epoch)
                    for session_id, item in self._registrations.items()
                ]
            if not registrations:
                continue

            try:
                results = run_coroutine_blocking(self._renew_all(registrations))
            except Exception as exc:
                logger.warning("Persistent-session lease renewal failed: %s", exc)
                with self._lock:
                    self._attempts += len(registrations)
                    self._failed += len(registrations)
                continue

            with self._lock:
                self._attempts += len(results)
                self._acknowledged += sum(results)
                self._failed += len(results) - sum(results)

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
        self, session_id: str, coordinator: Any, epoch: Optional[int]
    ) -> bool:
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
