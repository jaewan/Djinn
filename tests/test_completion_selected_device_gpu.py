"""Hardware controls for off-thread selected-stream and CPU isolation."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest
import torch

from djinn.server import completion_safe_launch as completion
from djinn.server import gpu_serialization


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA hardware required')


@pytest.mark.asyncio
@pytest.mark.parametrize('dedicated', [False, True])
async def test_nondefault_selected_stream_orders_producer_and_worker(monkeypatch, dedicated):
    monkeypatch.setattr(gpu_serialization, '_lock', None)
    monkeypatch.setattr(gpu_serialization, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    device = torch.device('cuda:0')
    stream = torch.cuda.Stream(device=device)
    observed = []
    with torch.cuda.device(device), torch.cuda.stream(stream):
        source = torch.zeros(1024, device=device)
        torch.cuda._sleep(10_000_000)
        source.fill_(41)

        def launch():
            observed.append(torch.cuda.current_stream(device))
            return source + 1

        async with gpu_serialization.gpu_execution_guard():
            result = await completion.run_completion_safe(
                launch, lambda: torch.cuda.synchronize(device), cuda_device=device,
                dedicated_cuda_executor=dedicated)
    assert observed == [stream]
    assert torch.equal(result.cpu(), torch.full((1024,), 42.0))


@pytest.mark.asyncio
async def test_dedicated_cuda_submission_progresses_with_default_executor_occupied(monkeypatch):
    monkeypatch.setattr(gpu_serialization, '_lock', None)
    monkeypatch.setattr(gpu_serialization, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    loop = asyncio.get_running_loop()
    occupied = asyncio.Event()
    release = threading.Event()
    device = torch.device('cuda:0')
    thread_ids = []

    def block_default():
        loop.call_soon_threadsafe(occupied.set)
        release.wait(10)

    def launch():
        thread_ids.append(threading.get_ident())
        return torch.ones(4, device=device)

    with ThreadPoolExecutor(max_workers=1) as default:
        loop.set_default_executor(default)
        blocker = loop.run_in_executor(None, block_default)
        try:
            await asyncio.wait_for(occupied.wait(), timeout=5)
            for _ in range(2):
                async with gpu_serialization.gpu_execution_guard():
                    result = await completion.run_completion_safe(
                        launch, lambda: torch.cuda.synchronize(device), cuda_device=device,
                        dedicated_cuda_executor=True)
                assert not blocker.done()
                assert torch.equal(result.cpu(), torch.ones(4))
        finally:
            release.set()
            await blocker
    assert len(set(thread_ids)) == 1


def test_cpu_completion_on_gpu_visible_host_does_not_initialize_cuda():
    root = Path(__file__).resolve().parents[1]
    script = '''
import asyncio
import torch
from djinn.server.completion_safe_launch import run_completion_safe
from djinn.server.gpu_serialization import gpu_execution_guard
assert torch.cuda.is_available()
assert not torch.cuda.is_initialized()
async def run():
    async with gpu_execution_guard():
        result = await run_completion_safe(lambda: torch.ones(2), lambda: None)
    assert result.tolist() == [1, 1]
asyncio.run(run())
assert not torch.cuda.is_initialized()
'''
    environment = dict(os.environ, DJINN_IMPORT_MODE='managed', PYTHONPATH=str(root))
    result = subprocess.run([sys.executable, '-B', '-c', script], cwd=root,
                            env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
