"""Dropping a host lease must not block the thread that dropped it.

`weakref.finalize` fires during garbage collection, on whichever thread
happened to release the last reference -- under CPython's refcounting that is
normally a thread doing ordinary work, including the asyncio event loop.
Releasing a lease synchronizes its outstanding copy events, so a finalizer that
released inline stalled that thread for as long as the copy took: measured at
2.07 s here with a stand-in event, and unbounded in principle.

What must NOT change while fixing that: the backing and the charge are held
until the copy has genuinely completed. Deferring the wait is fine; skipping it
would free host memory under a live DMA, which is the whole reason the wait
exists.
"""

import gc
import threading
import time

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget


class _Copy:
    """A copy that takes `seconds` to finish, and can say whether it has."""

    def __init__(self, seconds=2.0):
        self.seconds = seconds
        self.done = False
        self.synchronized = False

    def query(self):
        return self.done

    def synchronize(self):
        self.synchronized = True
        time.sleep(self.seconds)
        self.done = True


def _leased(budget, event=None):
    lease = budget.reserve("owner", "kv", 1024)
    lease.commit([torch.zeros(256, dtype=torch.uint8)])
    if event is not None:
        lease.record_event(event)
    return lease


def test_dropping_a_lease_does_not_block_the_dropping_thread():
    budget = HostMemoryBudget(limit_bytes=1 << 20)
    copy = _Copy(seconds=2.0)
    lease = _leased(budget, copy)

    began = time.perf_counter()
    del lease
    gc.collect()
    blocked = time.perf_counter() - began

    assert blocked < 0.5, (
        f"the collecting thread waited {blocked:.2f}s on a GPU copy; on the "
        "event loop that stalls every request in flight")

    deadline = time.perf_counter() + 10
    while budget._total() and time.perf_counter() < deadline:
        time.sleep(0.05)
    assert budget._total() == 0, "the deferred release never reconciled the charge"
    assert copy.synchronized, (
        "the copy was never waited on -- host backing would have been freed "
        "under a live DMA, which is worse than the stall this replaced")


def test_the_charge_is_still_held_while_the_copy_is_outstanding():
    """Deferring the wait must not release ownership early."""
    budget = HostMemoryBudget(limit_bytes=1 << 20)
    lease = _leased(budget, _Copy(seconds=1.5))
    held = budget._total()
    assert held > 0

    del lease
    gc.collect()
    assert budget._total() == held, (
        "the charge was dropped before the copy completed")


def test_a_settled_lease_is_released_without_a_thread_handoff():
    """The common path: nothing outstanding, so release inline and stay cheap."""
    budget = HostMemoryBudget(limit_bytes=1 << 20)
    finished = _Copy(seconds=0.0)
    finished.done = True
    lease = _leased(budget, finished)

    before = set(t.name for t in threading.enumerate())
    del lease
    gc.collect()

    assert budget._total() == 0, "a settled lease should release immediately"
    spawned = set(t.name for t in threading.enumerate()) - before
    assert not any(n.startswith("host-lease-release") for n in spawned), (
        "a lease with nothing outstanding paid for a thread hand-off")


def test_an_unqueryable_event_defers_rather_than_releasing_early():
    """Conservative: if completion cannot be established, do not assume it."""
    class Opaque:
        def synchronize(self):
            time.sleep(0.3)

    budget = HostMemoryBudget(limit_bytes=1 << 20)
    lease = _leased(budget, Opaque())
    del lease
    gc.collect()
    # Not released synchronously, because completion could not be established.
    assert budget._total() > 0
    deadline = time.perf_counter() + 10
    while budget._total() and time.perf_counter() < deadline:
        time.sleep(0.05)
    assert budget._total() == 0


def test_explicit_release_still_waits_for_the_copy():
    """The contract callers order real work against must not have changed."""
    budget = HostMemoryBudget(limit_bytes=1 << 20)
    copy = _Copy(seconds=0.6)
    lease = _leased(budget, copy)

    began = time.perf_counter()
    lease.release()
    waited = time.perf_counter() - began

    assert waited >= 0.5, (
        f"release() returned after {waited:.2f}s without waiting for the copy; "
        "callers treat its return as proof the backing is free")
    assert copy.done and budget._total() == 0
