"""The uncontended GPU-guard fast path (gpu_serialization._acquire_with_deadline)."""
import asyncio

import pytest

from djinn.server import gpu_serialization as g


@pytest.mark.asyncio
async def test_uncontended_acquire_does_not_spawn_a_task():
    lock = asyncio.Lock()
    before = len(asyncio.all_tasks())
    await g._acquire_with_deadline(lock, 1.0)
    assert lock.locked() and len(asyncio.all_tasks()) == before
    lock.release()


@pytest.mark.asyncio
async def test_a_cancelled_task_never_enters_through_the_fast_path():
    lock = asyncio.Lock()
    entered = []

    async def worker():
        asyncio.current_task().cancel()          # cancellation pending before entry
        await g._acquire_with_deadline(lock, 1.0)
        entered.append(True)

    task = asyncio.create_task(worker())
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not entered and not lock.locked()


@pytest.mark.asyncio
async def test_contended_acquire_keeps_fifo_order():
    lock = asyncio.Lock()
    await lock.acquire()
    order = []

    async def waiter(name):
        await g._acquire_with_deadline(lock, 5.0)
        order.append(name)
        lock.release()

    tasks = [asyncio.create_task(waiter(i)) for i in range(3)]
    await asyncio.sleep(0)
    lock.release()
    await asyncio.gather(*tasks)
    assert order == [0, 1, 2]
