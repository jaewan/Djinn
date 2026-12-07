import asyncio
import time
from types import SimpleNamespace

import pytest

from djinn.server.preparation import PreparationWindow


@pytest.mark.asyncio
async def test_weighted_fifo_cancel_woken_and_exact_lease_expiry():
    window = PreparationWindow(slots=2, window_bytes=8, idle_seconds=0)
    first, large, small = (window.opening() for _ in range(3))
    deadline = time.monotonic() + 10
    await first.acquire(6, deadline)
    second = asyncio.create_task(large.acquire(10, deadline))
    third = asyncio.create_task(small.acquire(1, deadline))
    await asyncio.sleep(0)
    assert len(window.waiters) == 2 and window.charged == 6
    first.release()
    second.cancel()  # Its grant was woken, but it has not resumed.
    with pytest.raises(asyncio.CancelledError):
        await second
    await third
    assert window.charged == 1 and window.active == 1
    old = SimpleNamespace(session_id="s", epoch=1, is_alive=True)
    small.lease, small.epoch = old, 1
    small.between_requests()
    wrong = SimpleNamespace(session_id="s", epoch=1, is_alive=True)
    assert window.resume(SimpleNamespace(lease=wrong, epoch=1)) is None
    assert window.resume(SimpleNamespace(lease=old, epoch=2)) is None
    assert window.resume(SimpleNamespace(lease=old, epoch=1)) is small
    small.between_requests()
    await asyncio.sleep(.01)
    assert window.expired == 1 and not window.sessions and window.charged == 0


@pytest.mark.asyncio
async def test_deadline_and_unknown_completion_while_peer_waits(monkeypatch):
    from djinn.server import completion_safe_launch as completion
    from djinn.server import preparation
    window = PreparationWindow(slots=1, window_bytes=8)
    active = window.opening()
    await active.acquire(None, time.monotonic() + 10)
    assert window.charged == 8
    with pytest.raises(asyncio.TimeoutError):
        await window.opening().acquire(4, time.monotonic() + .01)
    assert not window.waiters
    blocked = asyncio.create_task(window.opening().acquire(4, time.monotonic() + 10))
    await asyncio.sleep(0)
    active.lease = SimpleNamespace(session_id="s")
    monkeypatch.setattr(preparation, "quarantine_if_completion_unknown", lambda owner: owner is active)
    active.release()
    with pytest.raises(completion.GpuCompletionUnknown):
        await blocked
    assert window.active == window.quarantined == 1 and window.charged == 8 and not window.waiters


@pytest.mark.asyncio
async def test_verified_reads_preserve_fifo_and_bound_passes():
    from djinn.server.bounded_dispatch import BoundedDispatchLock, dispatch_hint
    lock = BoundedDispatchLock()
    await lock.acquire()
    order = []

    async def enter(name, kind):
        with dispatch_hint(kind):
            await lock.acquire()
        order.append(name)
        lock.release()

    tasks = []
    for name, kind in (("open", "ordinary"), ("clean", "ordinary"), ("r1", "ready_read"),
                       ("r2", "ready_read"), ("r3", "ready_read")):
        tasks.append(asyncio.create_task(enter(name, kind)))
        await asyncio.sleep(0)
    lock.release()
    await asyncio.gather(*tasks)
    assert order == ["r1", "r2", "open", "clean", "r3"] and lock.overtakes == 4
