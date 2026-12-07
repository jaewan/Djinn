"""Deadline-ordered wait for GPU memory instead of an immediate capacity refusal (opt-in).

Design item A (7 Dec review): a capacity refusal is binary today, so a request that
arrives while memory is only briefly short (another tenant's step still holds its
workspace, a park is in flight) is refused even when it would fit a few hundred ms
later. With DJINN_MEMORY_WAIT_MS > 0, a request refused for capacity BEFORE any GPU
work (and after pressure parking found nothing more to park) waits for memory to be
released and retries, until its deadline:

  deadline = min(now + DJINN_MEMORY_WAIT_MS, the request's own offer deadline if any).

Order: earliest deadline first. A release (an admitted operation ending, a session's
KV leaving the device, a close) wakes the waiter with the earliest deadline. If its
retry still does not fit, it hands the turn to the next waiter that has not tried
since that release (a smaller request may fit where the head does not), so one large
request never blocks the queue. Every waiter also re-checks at least every
POLL_SECONDS, so a release that is not signalled costs latency, never liveness.

Not a lock and not an admission decision: admission stays the reservation ledger's
(gpu_reservation.reservation). A wait happens outside the GPU execution guard. A
joined parked probe never waits (it holds the dispatch entrance; see parked_probe).
"""
import asyncio
import contextlib
import contextvars
import heapq
import itertools
import os
import threading
import time

POLL_SECONDS = 0.05
_no_wait = contextvars.ContextVar("djinn_memory_wait_disabled", default=False)


@contextlib.contextmanager
def waiting_disabled():
    token = _no_wait.set(True)
    try:
        yield
    finally:
        _no_wait.reset(token)


def wait_budget_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("DJINN_MEMORY_WAIT_MS", "0")) / 1000.0)
    except ValueError:
        return 0.0


def request_deadline(request=None, now=None):
    """Absolute monotonic deadline for a memory wait, or None when waiting is off."""
    budget = wait_budget_seconds()
    if budget <= 0 or _no_wait.get():
        return None
    now = time.monotonic() if now is None else now
    deadline = now + budget
    offer = (request or {}).get("_offer_deadline") if isinstance(request, dict) else None
    if isinstance(offer, (int, float)) and offer > 0:
        deadline = min(deadline, float(offer))
    return deadline if deadline > now else None


class _Waiter:
    __slots__ = ("deadline", "seq", "loop", "future", "tried")

    def __init__(self, deadline, seq, loop, tried):
        self.deadline, self.seq, self.loop = deadline, seq, loop
        self.future = loop.create_future()
        self.tried = tried

    def __lt__(self, other):
        return (self.deadline, self.seq) < (other.deadline, other.seq)


class MemoryWaitQueue:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._heap = []
        self._seq = itertools.count()
        self._generation = 0          # bumped by every release
        self.stats = {"waits": 0, "wakes": 0, "retries": 0, "admitted_after_wait": 0,
                      "deadline_refusals": 0, "releases": 0, "wait_seconds": 0.0}

    def _wake_locked(self):
        """Wake the earliest-deadline waiter that has not tried since the last release."""
        for waiter in sorted(self._heap):
            if waiter.tried < self._generation and not waiter.future.done():
                self._heap.remove(waiter)
                heapq.heapify(self._heap)
                waiter.loop.call_soon_threadsafe(_resolve, waiter.future)
                self.stats["wakes"] += 1
                return

    def notify_released(self):
        """Memory was released (any thread)."""
        with self._lock:
            self._generation += 1
            self.stats["releases"] += 1
            self._wake_locked()

    def pass_on(self):
        """The woken waiter's retry did not fit: give the turn to the next eligible waiter."""
        with self._lock:
            self._wake_locked()

    async def wait(self, deadline, tried_generation=None):
        """Wait for a release or the poll interval. -> (retry, generation) ; retry False at the deadline."""
        now = self.clock()
        if deadline is None or now >= deadline:
            with self._lock:
                self.stats["deadline_refusals"] += 1
            return False, None
        loop = asyncio.get_running_loop()
        with self._lock:
            generation = self._generation if tried_generation is None else tried_generation
            waiter = _Waiter(deadline, next(self._seq), loop, generation)
            heapq.heappush(self._heap, waiter)
            self.stats["waits"] += 1
            if self._generation > generation:   # a release came since this waiter last tried
                self._wake_locked()
        try:
            await asyncio.wait_for(asyncio.shield(waiter.future), max(0.0, min(POLL_SECONDS, deadline - now)))
        except asyncio.TimeoutError:
            pass
        finally:
            with self._lock:
                if waiter in self._heap:
                    self._heap.remove(waiter)
                    heapq.heapify(self._heap)
                self.stats["wait_seconds"] += self.clock() - now
                self.stats["retries"] += 1
                current = self._generation
        return True, current


def _resolve(future):
    if not future.done():
        future.set_result(True)


_queue = None
_queue_lock = threading.Lock()


def get_memory_wait_queue() -> MemoryWaitQueue:
    global _queue
    with _queue_lock:
        if _queue is None:
            _queue = MemoryWaitQueue()
        return _queue


def peek_memory_wait_queue():
    return _queue


def notify_memory_released():
    """Cheap when nobody waits (no queue is created)."""
    queue = _queue
    if queue is not None:
        queue.notify_released()


def reset_memory_wait_queue_for_tests():
    global _queue
    with _queue_lock:
        _queue = None


async def retry_until_deadline(attempt, deadline, *, first_refusal, refused, relieve=None):
    """Run ``attempt()`` again after each wait until it succeeds or the deadline passes.

    ``attempt`` is an async callable that raises on refusal; ``refused(exc)`` says
    whether an exception is a capacity refusal worth waiting on (anything else is
    re-raised); ``relieve`` (optional, async) is tried after each failed retry
    (pressure parking). Returns the attempt's result; re-raises the last refusal at
    the deadline (``first_refusal`` if no retry ran).
    """
    queue = get_memory_wait_queue()
    generation, last = None, first_refusal
    while True:
        retry, generation = await queue.wait(deadline, generation)
        if not retry:
            raise last
        try:
            result = await attempt()
        except BaseException as exc:
            if not refused(exc):
                raise
            last = exc
            queue.pass_on()
            if relieve is not None:
                await relieve(exc)
            continue
        queue.stats["admitted_after_wait"] += 1
        return result
