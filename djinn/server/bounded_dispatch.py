"""Non-preemptive GPU dispatch with bounded overtaking and FIFO ties."""
import asyncio
from collections import deque
from contextlib import asynccontextmanager, contextmanager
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
        self._remaining_passes = {}
        self.overtakes = 0

    def locked(self):
        return self._locked

    def _wake(self):
        if self._waiters and not self._waiters[0].done():
            self._waiters[0].set_result(True)

    async def acquire(self, *, timeout_seconds=None):
        if not self._locked and not self._waiters:
            self._locked = True
            return True
        loop = asyncio.get_running_loop()
        f = loop.create_future()
        kind, deadline = _hint.get()
        if kind == "ready_read":
            index = len(self._waiters)
            for earlier in reversed(self._waiters):
                remaining = self._remaining_passes.get(earlier, 0)
                if earlier.done() or remaining == 0:
                    break
                self._remaining_passes[earlier] = remaining - 1
                self.overtakes += 1
                index -= 1
            self._waiters.insert(index, f)
        elif kind == "short" and time.monotonic() < deadline and self._waiters:
            last = self._waiters[-1]
            if last in self._may_yield and self._remaining_passes[last] and not last.done():
                self._waiters.insert(len(self._waiters)-1, f)
                self._may_yield.remove(last)
                self._remaining_passes[last] -= 1
                self.overtakes += 1
            else:
                self._waiters.append(f)
        else:
            self._waiters.append(f)
        if kind == "long_read":
            self._may_yield.add(f)
        if kind not in ("ready_read", "short"):
            self._remaining_passes[f] = 2
        expires = None
        timer = None
        try:
            if timeout_seconds is not None:
                def expire():
                    if not f.done():
                        f.set_result(False)
                expires = loop.time() + timeout_seconds
                timer = loop.call_at(expires, expire)
            granted = await f
            if not granted or (expires is not None and loop.time() >= expires):
                raise asyncio.TimeoutError
            self._locked = True
            return True
        finally:
            if timer is not None:
                timer.cancel()
            self._waiters.remove(f)
            self._may_yield.discard(f)
            self._remaining_passes.pop(f, None)
            # A selected waiter can expire or be cancelled before claiming ownership.
            if not self._locked:
                self._wake()

    def release(self):
        if not self._locked:
            raise RuntimeError("GPU dispatch lock is already free")
        self._locked = False
        self._wake()



class ModelDispatch:
    """Allow concurrent ordinary admissions and give a joined job a whole scheduling turn.

    This gate sits above session operations and the physical GPU lock. Close and
    completion cleanup never acquire it, so earlier admissions can always drain.
    """

    def __init__(self):
        self.entrance = asyncio.Lock()
        self.drained = asyncio.Event()
        self.drained.set()
        self.active = 0

    @asynccontextmanager
    async def turn(self, *, joined=False):
        if joined:
            async with self.entrance:
                await self.drained.wait()
                yield
            return
        async with self.entrance:
            self.active += 1
            self.drained.clear()
        try:
            yield
        finally:
            self.active -= 1
            if self.active == 0:
                self.drained.set()


def model_dispatch(server):
    gate = getattr(server, "_parked_model_dispatch", None)
    if gate is None:
        server._parked_model_dispatch = gate = ModelDispatch()
    return gate
