"""Hardware controls for off-thread selected-stream and CPU isolation."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from djinn.server import completion_safe_launch as completion
from djinn.server import gpu_serialization


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA hardware required')


@pytest.mark.asyncio
async def test_nondefault_selected_stream_orders_producer_and_worker(monkeypatch):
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
                launch, lambda: torch.cuda.synchronize(device), cuda_device=device)
    assert observed == [stream]
    assert torch.equal(result.cpu(), torch.full((1024,), 42.0))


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
