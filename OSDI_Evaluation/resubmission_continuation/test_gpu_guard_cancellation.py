"""Deterministic cancellation schedules on the real guard and cleanup loop."""
import asyncio
import importlib
import queue
from types import SimpleNamespace
import pytest
from djinn.server import gpu_serialization as serialization


@pytest.fixture(autouse=True)
def lock_scope(monkeypatch):
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr(serialization, '_lock', asyncio.Lock())


def cancel_at_acquire_completion(lock, parent, monkeypatch):
    original = lock.acquire
    async def acquire():
        result = await original()
        # The acquisition Task finishes before the cancelled parent resumes.
        # CPython 3.11.0 wait_for sees fut.done() and returns instead of raising.
        asyncio.get_running_loop().call_soon(parent().cancel)
        return result
    monkeypatch.setattr(lock, 'acquire', acquire)


@pytest.mark.asyncio
async def test_external_cancel_at_acquire_completion_is_not_swallowed(monkeypatch):
    lock = serialization.get_gpu_execution_lock()
    parent = None
    cancel_at_acquire_completion(lock, lambda: parent, monkeypatch)
    async def work():
        async with serialization.gpu_execution_guard(timeout_seconds=1):
            await asyncio.sleep(0)
        return 'incorrectly survived cancellation'
    parent = asyncio.create_task(work())
    result = await asyncio.gather(parent, return_exceptions=True)
    assert not lock.locked()
    assert parent.cancelled() and isinstance(result[0], asyncio.CancelledError), result


@pytest.mark.asyncio
async def test_lease_cleanup_terminates_when_cancel_meets_acquisition(monkeypatch):
    server_module = importlib.import_module('djinn.server.server')
    server = object.__new__(server_module.DjinnServer)
    server._lease_cleanup_queue = queue.SimpleQueue()
    server._lease_cleanup_queue.put('expired-owned-session')
    lock = serialization.get_gpu_execution_lock(); task = None
    cancel_at_acquire_completion(lock, lambda: task, monkeypatch)
    async def close(_):
        async with serialization.gpu_execution_guard(timeout_seconds=1):
            await asyncio.sleep(0)
    async def reconcile(): return 0
    server._close_session_resources = close
    monkeypatch.setattr(server_module, 'get_kv_session_manager', lambda:
        SimpleNamespace(cleanup_orphaned_resources=reconcile))
    task = asyncio.create_task(server._lease_cleanup_loop())
    try:
        done, _ = await asyncio.wait({task}, timeout=.1)
        completed_without_second_cancel = task in done
    finally:
        if not task.done(): task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not lock.locked()
    assert completed_without_second_cancel and task.cancelled()


@pytest.mark.asyncio
async def test_cancelled_queued_waiter_never_steals_holder_lock():
    lock = serialization.get_gpu_execution_lock(); await lock.acquire()
    entered = False
    async def wait():
        nonlocal entered
        async with serialization.gpu_execution_guard(timeout_seconds=1): entered = True
    task = asyncio.create_task(wait())
    await asyncio.sleep(0); task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled() and lock.locked() and not entered
    lock.release()
    async with serialization.gpu_execution_guard(timeout_seconds=1):
        assert lock.locked()


@pytest.mark.asyncio
async def test_queue_timeout_does_not_limit_execution_body():
    async with serialization.gpu_execution_guard(timeout_seconds=.01):
        await asyncio.sleep(.03)
    assert not serialization.get_gpu_execution_lock().locked()


@pytest.mark.asyncio
async def test_deadline_racing_with_completed_acquisition_releases_own_lock(monkeypatch):
    from djinn.server.gpu_reservation import GpuQueueRejected
    async def deadline_wins(fs, *, timeout):
        await next(iter(fs))
        return set(), set(fs)
    monkeypatch.setattr(serialization.asyncio, 'wait', deadline_wins)
    with pytest.raises(GpuQueueRejected):
        async with serialization.gpu_execution_guard(timeout_seconds=1):
            raise AssertionError('deadline-refused caller entered')
    assert not serialization.get_gpu_execution_lock().locked()


@pytest.mark.asyncio
async def test_reverting_to_wait_for_reproduces_the_failure(monkeypatch):
    async def old_acquire(lock, timeout_seconds):
        await asyncio.wait_for(lock.acquire(), timeout=timeout_seconds)
    monkeypatch.setattr(serialization, '_acquire_with_deadline', old_acquire)
    with pytest.raises(AssertionError, match='incorrectly survived cancellation'):
        await test_external_cancel_at_acquire_completion_is_not_swallowed(monkeypatch)


def cancel_after_deadline(parent, monkeypatch, count=1):
    """Use native wait/Lock; only choose the caller-cancellation schedule."""
    native_wait = asyncio.wait

    async def wait_then_cancel(fs, *, timeout):
        result = await native_wait(fs, timeout=timeout)
        if not result[0]:
            for _ in range(count):
                asyncio.get_running_loop().call_soon(parent().cancel)
        return result

    monkeypatch.setattr(serialization.asyncio, 'wait', wait_then_cancel)
    return native_wait


@pytest.mark.asyncio
@pytest.mark.parametrize('cancellations', [1, 3])
async def test_cancel_during_timed_out_acquisition_join_propagates(monkeypatch, cancellations):
    lock = serialization.get_gpu_execution_lock()
    await lock.acquire()
    task = None
    cancel_after_deadline(lambda: task, monkeypatch, cancellations)

    async def work():
        async with serialization.gpu_execution_guard(timeout_seconds=.001):
            raise AssertionError('must not acquire the holder lock')

    task = asyncio.create_task(work())
    outcome = await asyncio.gather(task, return_exceptions=True)
    assert lock.locked() and not lock._waiters
    lock.release()
    assert task.cancelled() and isinstance(outcome[0], asyncio.CancelledError), outcome


@pytest.mark.asyncio
async def test_lease_cleanup_stops_when_cancel_arrives_during_timeout_join(monkeypatch):
    server_module = importlib.import_module('djinn.server.server')
    server = object.__new__(server_module.DjinnServer)
    server._lease_cleanup_queue = queue.SimpleQueue()
    server._lease_cleanup_queue.put('expired-owned-session')
    lock = serialization.get_gpu_execution_lock()
    await lock.acquire()
    task = None
    native_wait = cancel_after_deadline(lambda: task, monkeypatch)

    async def close(_):
        async with serialization.gpu_execution_guard(timeout_seconds=.001):
            raise AssertionError('must not acquire the holder lock')

    async def reconcile():
        return 0

    server._close_session_resources = close
    monkeypatch.setattr(server_module, 'get_kv_session_manager', lambda:
        SimpleNamespace(cleanup_orphaned_resources=reconcile))
    task = asyncio.create_task(server._lease_cleanup_loop())
    try:
        done, _ = await native_wait({task}, timeout=.1)
        stopped = task in done
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert lock.locked() and not lock._waiters
    lock.release()
    assert stopped and task.cancelled(), 'cleanup required a second cancellation'


@pytest.mark.asyncio
async def test_timeout_without_external_cancel_remains_typed_rejection():
    from djinn.server.gpu_reservation import GpuQueueRejected
    lock = serialization.get_gpu_execution_lock()
    await lock.acquire()
    with pytest.raises(GpuQueueRejected):
        async with serialization.gpu_execution_guard(timeout_seconds=.001):
            raise AssertionError('must not acquire the holder lock')
    assert lock.locked() and not lock._waiters
    lock.release()
