"""A non-preemptive GPU admission queue with one bounded overtake per waiting job."""
import asyncio
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import time

_hint = ContextVar("gpu_dispatch_hint", default=("ordinary", 0.0))


@contextmanager
def dispatch_hint(kind, deadline=0.0):
    token = _hint.set((kind, deadline))
    try:
        yield
    finally:
        _hint.reset(token)


class BoundedDispatchLock:
    def __init__(self):
        self._locked = False
        self._waiters = deque()
        self._may_yield = set()
        self.overtakes = 0

    def locked(self):
        return self._locked

    def _wake(self):
        if self._waiters and not self._waiters[0].done():
            self._waiters[0].set_result(True)

    async def acquire(self):
        if not self._locked and not self._waiters:
            self._locked = True
            return True
        f = asyncio.get_running_loop().create_future()
        kind, deadline = _hint.get()
        if kind == "short" and time.monotonic() < deadline and self._waiters:
            last = self._waiters[-1]
            if last in self._may_yield and not last.done():
                self._waiters.insert(len(self._waiters)-1, f)
                self._may_yield.remove(last)
                self.overtakes += 1
            else:
                self._waiters.append(f)
        else:
            self._waiters.append(f)
        if kind == "long_read":
            self._may_yield.add(f)
        try:
            try:
                await f
            finally:
                self._waiters.remove(f)
                self._may_yield.discard(f)
        except asyncio.CancelledError:
            if not self._locked:
                self._wake()
            raise
        self._locked = True
        return True

    def release(self):
        if not self._locked:
            raise RuntimeError("GPU dispatch lock is already free")
        self._locked = False
        self._wake()

