"""
Flow control for TCP server.

Implements credit-based backpressure to prevent server overload.

One credit is one MiB of in-flight request payload (see the caller in
``server.py``), so the pool size *is* the byte budget for concurrently admitted
requests. Two properties this module must hold, both of which it has failed at
different times:

truthfulness
    A request is charged what it actually costs. An earlier repair clamped the
    charge to the per-client allowance, which stopped large requests being
    structurally unadmittable but made the limiter blind above that allowance:
    four 512 MiB requests were admitted concurrently -- 2 GiB in flight -- while
    the controller reported itself at capacity. A limiter that under-counts by 20x
    is worse than one that refuses, because the refusal is at least visible.

admissibility
    Any request that fits the pool must eventually be admissible. The original
    defect was the opposite: charging one credit per MiB against a per-client cap
    of ``max_credits // 4`` made every request above ~25 MiB impossible while
    telling the caller to retry, which retrying could never satisfy.

The two are reconciled by charging the true size and letting a *single* oversized
request use up to the whole pool when its client has nothing else in flight, while
several concurrent requests from one client stay under the per-client allowance.
A request larger than the entire pool can never be admitted, so it raises
:class:`RequestTooLargeError` rather than timing out with advice to retry.

**The per-client half of that is currently inert in production, and this module
cannot fix it alone.** The server derives ``client_id`` from ``(peer ip, peer
port)`` and the client coordinator opens a fresh connection per request, so every
request arrives as a previously unseen client with nothing in flight -- which means
the single-oversized-request exemption applies to *every* request and one tenant can
occupy the whole pool with concurrent requests. The per-client accounting here is
correct and is exercised by the tests with stable ids; what is missing upstream is a
tenant identity that outlives one socket. Until the wire carries one, treat the
global budget as the only enforced limit. ``reset_client_credits`` likewise has no
caller, so per-client state is only ever released by matching releases.

Acquisition is all-or-nothing. Taking credits one at a time, as this module used
to, both leaked them on timeout and let two large requests deadlock each holding
half of what the other needed.
"""

import asyncio
import logging
import os
import time
from typing import Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Total in-flight payload the server will admit, in MiB. The historical default of
# 100 was far below the workload -- a single 512 MiB djinn.persist could never be
# admitted -- and that mismatch is what the clamping repair was really hiding.
MAX_CREDITS_ENV = "DJINN_FLOW_CONTROL_MAX_MIB"
DEFAULT_MAX_CREDITS = 4096

# Fraction of the pool one client may hold across *several* concurrent requests.
_PER_CLIENT_DIVISOR = 4


class RequestTooLargeError(ValueError):
    """A request that cannot fit the pool no matter how long the caller waits.

    Distinct from a timeout on purpose: this is a capacity-configuration problem,
    and reporting it as "overloaded, please retry" invites an infinite retry loop
    against a request that can never succeed.
    """


def _default_max_credits() -> int:
    raw = os.environ.get(MAX_CREDITS_ENV)
    if not raw:
        return DEFAULT_MAX_CREDITS
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring non-integer %s=%r", MAX_CREDITS_ENV, raw)
        return DEFAULT_MAX_CREDITS
    if value <= 0:
        logger.warning("Ignoring non-positive %s=%r", MAX_CREDITS_ENV, raw)
        return DEFAULT_MAX_CREDITS
    return value


@dataclass
class FlowControlStats:
    """Statistics for flow control."""
    total_credits: int = 0
    available_credits: int = 0
    blocked_requests: int = 0
    total_acquired: int = 0
    total_released: int = 0
    rejected_too_large: int = 0
    peak_in_flight: int = 0


class FlowController:
    """
    Credit-based flow control for TCP server.

    Prevents server overload by limiting concurrent requests/data transfer.

    Features:
    - Credit-based backpressure, charged at the request's true size
    - Per-client allowance for concurrent requests, with a single oversized
      request permitted to use the whole pool
    - All-or-nothing acquisition
    - Statistics tracking
    """

    def __init__(self, max_credits: Optional[int] = None, credit_recovery_rate: float = 1.0):
        """
        Initialize flow controller.

        Args:
            max_credits: Total in-flight payload admitted, in MiB. Defaults to
                ``DJINN_FLOW_CONTROL_MAX_MIB`` or 4096.
            credit_recovery_rate: Retained for call compatibility. Credits are
                returned by ``release``, not recovered on a timer, so this is not
                used; it is kept so existing callers keep working rather than
                being silently ignored under a new name.
        """
        self.max_credits = int(max_credits) if max_credits else _default_max_credits()
        if self.max_credits <= 0:
            raise ValueError(f"max_credits must be positive, got {max_credits!r}")
        self.credit_recovery_rate = credit_recovery_rate

        self._available = self.max_credits
        self._condition = asyncio.Condition()
        self._stats = FlowControlStats(
            total_credits=self.max_credits,
            available_credits=self.max_credits,
        )
        self._last_recovery = time.time()

        # Per-client in-flight credits.
        self._client_credits: Dict[str, int] = {}
        self._max_credits_per_client = max(1, self.max_credits // _PER_CLIENT_DIVISOR)

        logger.info(
            "FlowController initialized: max_credits=%d MiB, per_client=%d MiB",
            self.max_credits,
            self._max_credits_per_client,
        )

    def _can_admit(self, need: int, client_id: Optional[str]) -> bool:
        """Whether ``need`` credits can be granted right now. Holds the condition."""
        if need > self._available:
            return False
        if client_id is None:
            return True
        in_flight = self._client_credits.get(client_id, 0)
        if in_flight == 0 and need > self._max_credits_per_client:
            # One request bigger than the per-client allowance is legitimate -- a
            # large djinn.persist is a single message -- so let it use up to the
            # whole pool, but only while this client has nothing else outstanding.
            # That keeps the allowance meaningful for concurrent requests without
            # making any single request unadmittable.
            return True
        return in_flight + need <= self._max_credits_per_client

    async def acquire(self, size: int = 1, client_id: Optional[str] = None, timeout: float = 5.0) -> bool:
        """
        Acquire credits for sending data.

        Args:
            size: Credits to acquire, one per MiB of payload. Charged in full.
            client_id: Optional client identifier for per-client tracking
            timeout: Maximum time to wait for credits (default: 5.0s)

        Returns:
            True if credits acquired, False if the wait timed out.

        Raises:
            RequestTooLargeError: if ``size`` exceeds the entire pool, so no amount
                of waiting could admit it.
        """
        need = max(1, int(size))
        if need > self.max_credits:
            self._stats.rejected_too_large += 1
            raise RequestTooLargeError(
                f"request needs {need} MiB but the total flow-control budget is "
                f"{self.max_credits} MiB; waiting cannot help. Raise "
                f"{MAX_CREDITS_ENV} if this payload size is expected."
            )

        async def _wait_and_take() -> None:
            async with self._condition:
                # Deduct only once the whole amount is available: partial
                # acquisition leaked credits on timeout and let two large requests
                # deadlock, each holding part of what the other needed.
                await self._condition.wait_for(lambda: self._can_admit(need, client_id))
                self._available -= need
                self._stats.available_credits = self._available
                self._stats.total_acquired += need
                in_flight = self.max_credits - self._available
                self._stats.peak_in_flight = max(self._stats.peak_in_flight, in_flight)
                if client_id:
                    self._client_credits[client_id] = (
                        self._client_credits.get(client_id, 0) + need
                    )

        try:
            await asyncio.wait_for(_wait_and_take(), timeout=timeout)
        except asyncio.TimeoutError:
            self._stats.blocked_requests += 1
            logger.warning(
                "Timeout acquiring %d MiB for %s after %.1fs (available=%d/%d)",
                need,
                client_id or "anonymous",
                timeout,
                self._available,
                self.max_credits,
            )
            return False

        logger.debug(
            "Acquired %d credits (available: %d/%d)",
            need,
            self._available,
            self.max_credits,
        )
        return True

    async def release(self, size: int = 1, client_id: Optional[str] = None):
        """
        Release credits after data sent/processed.

        Args:
            size: Credits to release. Must match what ``acquire`` was called with;
                since nothing is clamped, the two agree by construction.
            client_id: Optional client identifier for per-client tracking
        """
        amount = max(1, int(size))

        async with self._condition:
            outstanding = self.max_credits - self._available
            if client_id is not None:
                # Clamp per client, not only globally. Clamping globally alone let a
                # caller that released credits it never acquired consume ANOTHER
                # tenant's outstanding total: the pool then reported capacity that
                # was still in flight, and the genuine holder's release was clamped
                # in turn and left an unreturnable residual. A release is bounded by
                # what this client actually holds.
                held = self._client_credits.get(client_id, 0)
                if amount > held:
                    logger.error(
                        "Client %s released %d credits but holds %d; clamping. This "
                        "indicates a release without a matching acquire.",
                        client_id,
                        amount,
                        held,
                    )
                    amount = held
            if amount > outstanding:
                # Releasing more than is outstanding would inflate total capacity
                # permanently. Clamp, but say so: it means a double release or a
                # size mismatch upstream, which is a real bug.
                logger.error(
                    "Releasing %d credits but only %d are outstanding; clamping. "
                    "This indicates a double release or an acquire/release size "
                    "mismatch for client %s.",
                    amount,
                    outstanding,
                    client_id or "anonymous",
                )
                amount = outstanding
            self._available += amount
            self._stats.available_credits = self._available
            self._stats.total_released += amount
            if client_id:
                current = self._client_credits.get(client_id, 0)
                remaining = max(0, current - amount)
                if remaining:
                    self._client_credits[client_id] = remaining
                else:
                    self._client_credits.pop(client_id, None)
            self._condition.notify_all()

        logger.debug(
            "Released %d credits (available: %d/%d)",
            amount,
            self._available,
            self.max_credits,
        )

    def get_stats(self) -> Dict:
        """Get flow control statistics.

        Reads the controller's own counter rather than a synchronisation
        primitive's private attribute, so the number cannot drift from the
        accounting it is meant to describe.
        """
        return {
            'max_credits': self.max_credits,
            'available_credits': self._available,
            'in_flight_credits': self.max_credits - self._available,
            'max_credits_per_client': self._max_credits_per_client,
            'blocked_requests': self._stats.blocked_requests,
            'rejected_too_large': self._stats.rejected_too_large,
            'total_acquired': self._stats.total_acquired,
            'total_released': self._stats.total_released,
            'peak_in_flight_credits': self._stats.peak_in_flight,
            'active_clients': len(self._client_credits),
        }

    async def reset_client_credits(self, client_id: str):
        """Reset credits for a specific client (e.g. on disconnect)."""
        async with self._condition:
            credits = self._client_credits.pop(client_id, 0)
            if not credits:
                return
            self._available = min(self.max_credits, self._available + credits)
            self._stats.available_credits = self._available
            self._stats.total_released += credits
            self._condition.notify_all()
            logger.debug(f"Reset {credits} credits for client {client_id}")


# Global flow controller instance (singleton)
_global_flow_controller: Optional[FlowController] = None


def get_flow_controller(max_credits: Optional[int] = None, credit_recovery_rate: float = 1.0) -> FlowController:
    """Get or create global flow controller instance."""
    global _global_flow_controller
    if _global_flow_controller is None:
        _global_flow_controller = FlowController(max_credits, credit_recovery_rate)
    return _global_flow_controller


def reset_flow_controller() -> None:
    """Drop the singleton. For tests, which must not inherit a used pool."""
    global _global_flow_controller
    _global_flow_controller = None
