import asyncio
import time
from types import SimpleNamespace

import pytest

import djinn.server.gpu_serialization as serialization
from djinn.server.gpu_reservation import GpuQueueRejected


@pytest.fixture(autouse=True)
def reset_lock(monkeypatch):
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    serialization._lock = None
    yield
    serialization._lock = None


@pytest.mark.asyncio
@pytest.mark.parametrize("bounded", ["0", "1"])
async def test_queue_deadline_is_typed_and_does_not_steal_lock(monkeypatch, bounded):
    monkeypatch.setenv("DJINN_PARKED_PROBE", bounded)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def holder():
        async with serialization.gpu_execution_guard(phase="prefill"):
            entered.set()
            await release.wait()

    task = asyncio.create_task(holder())
    await entered.wait()
    with pytest.raises(GpuQueueRejected) as captured:
        async with serialization.gpu_execution_guard(
            phase="decode", timeout_seconds=0.01
        ):
            raise AssertionError("timed-out waiter entered the GPU region")

    response = captured.value.response()
    assert response["code"] == "RESOURCE_EXHAUSTED"
    assert response["reason"] == "gpu_queue_deadline"
    assert response["metrics"]["phase"] == "decode"
    assert serialization.get_gpu_execution_lock().locked()
    release.set()
    await task
    assert not serialization.get_gpu_execution_lock().locked()


@pytest.mark.asyncio
async def test_expired_parked_reader_cannot_start_through_the_ordinary_queue():
    # No opener owns the guard any more. A free lock must still respect the original offer.
    async with serialization.gpu_execution_guard():
        pass
    retired_window = SimpleNamespace(owner=object())
    with pytest.raises(GpuQueueRejected):
        async with serialization.parked_reader_guard(retired_window, "reader", time.monotonic() - 1,
                                                      lambda _: True, phase="probe", timeout_seconds=1):
            pytest.fail("expired reader acquired an ordinary turn")
    assert not serialization.get_gpu_execution_lock().locked()


@pytest.mark.asyncio
async def test_absolute_deadline_on_late_wakeup_returns_acquired_lock(monkeypatch):
    now = 10.
    deadline = now + 1.
    monkeypatch.setattr(serialization, "time", SimpleNamespace(monotonic=lambda: now))

    class DelayedWakeup(asyncio.Lock):
        async def acquire(self):
            nonlocal now
            result = await super().acquire()
            now = deadline
            return result

    lock = DelayedWakeup()
    with pytest.raises(asyncio.TimeoutError):
        await serialization.acquire_before_deadline(lock, deadline)
    assert not lock.locked()


@pytest.mark.asyncio
async def test_guard_releases_after_body_failure():
    with pytest.raises(RuntimeError, match="injected"):
        async with serialization.gpu_execution_guard(timeout_seconds=1):
            raise RuntimeError("injected")
    async with serialization.gpu_execution_guard(timeout_seconds=1):
        assert serialization.get_gpu_execution_lock().locked()


@pytest.mark.asyncio
async def test_disabled_guard_is_async_noop(monkeypatch):
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "0")
    async with serialization.gpu_execution_guard(timeout_seconds=0):
        assert serialization._lock is None
