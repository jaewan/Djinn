"""Bound cold state preparations across RPCs on a single device owner.

This is a scheduling window. Physical allocations and release credit still
belong to the GPU reservation controller and the host stores.
"""
import asyncio
from collections import deque
import time

from djinn.core.deployment_profile import DEFAULT_PREPARATION_BYTES, DEFAULT_PREPARATION_SLOTS
from .completion_safe_launch import GpuCompletionUnknown, assert_gpu_completion_known, quarantine_if_completion_unknown


class PreparationWindow:
    def __init__(self, slots=DEFAULT_PREPARATION_SLOTS, window_bytes=DEFAULT_PREPARATION_BYTES, idle_seconds=1.0):
        self.slots = slots
        self.window_bytes = window_bytes
        self.idle_seconds = idle_seconds
        self.waiters = deque()
        self.sessions = {}
        self.active = self.charged = 0
        self.admitted = self.queued = self.expired = self.peak = 0
        self.quarantined = 0

    def opening(self):
        return Preparation(self)

    def _wake(self):
        while self.waiters and self.active < self.slots:
            future, grant = self.waiters[0]
            if future.done():
                self.waiters.popleft()
                continue
            if self.charged + grant.weight > self.window_bytes:
                break
            self.waiters.popleft()
            grant.admitted = True
            self.active += 1
            self.charged += grant.weight
            self.admitted += 1
            self.peak = max(self.peak, self.active)
            future.set_result(None)

    def resume(self, hold):
        return self.take_idle(hold.lease, hold.epoch)

    def take_idle(self, lease, epoch):
        grant = self.sessions.get(lease.session_id)
        if grant is not None and grant.lease is lease and grant.epoch == epoch:
            self.sessions.pop(lease.session_id)
            grant.timer.cancel()
            grant.timer = None
            return grant
        return None

    def report(self):
        return dict(active=self.active, waiting=len(self.waiters), window_bytes=self.window_bytes,
                    charged_bytes=self.charged, max_active=self.slots, peak_active=self.peak,
                    admitted=self.admitted, queued=self.queued, expired_inactive=self.expired,
                    quarantined=self.quarantined)


class Preparation:
    def __init__(self, window):
        self.window = window
        self.weight = 0
        self.admitted = self.captured = False
        self.lease = self.epoch = self.timer = None

    async def acquire(self, prefix_bytes, deadline):
        window = self.window
        assert_gpu_completion_known()
        # Unknown or oversized images prepare alone and face normal physical admission.
        self.weight = min(prefix_bytes or window.window_bytes, window.window_bytes)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        entry = (future, self)
        window.waiters.append(entry)
        window._wake()
        if self.admitted:
            return
        window.queued += 1

        def timed_out():
            if not future.done():
                future.set_exception(asyncio.TimeoutError())

        timeout = loop.call_later(remaining, timed_out)
        try:
            await future
            if time.monotonic() >= deadline:
                raise asyncio.TimeoutError
            assert_gpu_completion_known()
        except BaseException:
            if entry in window.waiters:
                window.waiters.remove(entry)
            self.release()
            window._wake()
            raise
        finally:
            timeout.cancel()

    def between_requests(self):
        if self.lease is None or self.lease.epoch != self.epoch or not self.lease.is_alive:
            self.release()
            return
        prior = self.window.sessions.get(self.lease.session_id)
        if prior is not None and prior is not self:
            prior.release()
        self.window.sessions[self.lease.session_id] = self
        self.timer = asyncio.get_running_loop().call_later(self.window.idle_seconds, self._expire)

    def _expire(self):
        self.window.expired += 1
        self.release()

    def release(self):
        if not self.admitted:
            return
        self.admitted = False
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        window = self.window
        if self.lease is not None and window.sessions.get(self.lease.session_id) is self:
            window.sessions.pop(self.lease.session_id)
        if self.lease is not None and quarantine_if_completion_unknown(self):
            window.quarantined += 1
            while window.waiters:
                future, _ = window.waiters.popleft()
                if not future.done():
                    future.set_exception(GpuCompletionUnknown("preparation completion was lost"))
            return
        window.active -= 1
        window.charged -= self.weight
        window._wake()
