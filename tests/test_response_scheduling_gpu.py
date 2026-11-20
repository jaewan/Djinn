"""Actual CUDA completion and event-loop responsiveness; opt-in hardware gate."""
import asyncio
import os
import threading

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get('DJINN_TEST_COHORT_DEVICE') != 'cuda',
                               reason='explicit GPU qualification only')


@pytest.mark.asyncio
async def test_cancelled_offloop_owner_joins_real_cuda_before_guard_reuse(monkeypatch):
    import djinn.server.gpu_serialization as guards
    from djinn.server.completion_safe_launch import run_completion_safe
    monkeypatch.setattr(guards, '_lock', None)
    monkeypatch.setattr(guards, '_owner_task', None)
    stream = torch.cuda.Stream()
    event = torch.cuda.Event()
    issued = threading.Event()
    checked = threading.Event()
    tensor = torch.zeros(1, device='cuda')
    stream.wait_stream(torch.cuda.current_stream())
    observed = []

    def launch():
        with torch.cuda.stream(stream):
            torch.cuda._sleep(400_000_000)
            tensor.fill_(7)
            event.record(stream)
        issued.set()
        # Keep the worker alive until the event-loop assertion/cancel below.
        if not checked.wait(10):
            raise RuntimeError('event loop did not acknowledge launch')

    async def owner():
        async with guards.gpu_execution_guard():
            await run_completion_safe(launch, event.synchronize, cuda_device=0)

    async def follower():
        async with guards.gpu_execution_guard():
            observed.append((event.query(), tensor.item()))

    task = asyncio.create_task(owner())
    following = None
    try:
        deadline = asyncio.get_running_loop().time() + 10
        while not issued.is_set():
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(.001)
        assert not event.query(), 'must demonstrate outstanding GPU work'
        following = asyncio.create_task(follower())
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        assert not task.done() and not observed
        checked.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await following
        assert observed == [(True, 7.0)]
    finally:
        checked.set()
        await asyncio.gather(task, *([following] if following else []), return_exceptions=True)
        stream.synchronize()
