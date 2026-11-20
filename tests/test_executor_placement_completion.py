"""Placement-selected completion at the bounded CPU executor test seam.

The fixture bypasses production model/input CUDA placement. This is a host-GPU
visibility regression control, not qualification of a general CPU serving mode.
"""
import pytest
import torch

from tests.test_completion_safe_launch import executor_fixture, CpuModel
from djinn.server import gpu_serialization as serial
from djinn.server import completion_safe_launch as completion


@pytest.mark.asyncio
@pytest.mark.parametrize('offloop', ['0', '1'])
async def test_cpu_execution_seam_does_not_create_cuda_completion(monkeypatch, offloop):
    import djinn.server.hybrid_executor as hybrid
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH', offloop)
    monkeypatch.setenv('DJINN_ENABLE_RING_TURNOVER', '1')
    monkeypatch.setenv('DJINN_RING_TURNOVER_ALLOWED_MODELS', 'cpu-control')
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(hybrid, '_begin_cuda_allocator_window', lambda: 0)
    monkeypatch.setattr(hybrid, '_end_cuda_allocator_window_mb', lambda _: 0)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    def forbidden(*args, **kwargs):
        pytest.fail('CPU execution created a CUDA event or terminal device fence')
    monkeypatch.setattr(torch.cuda, 'Event', forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    executor = executor_fixture()
    executor.vmu.device = torch.device('cpu')
    async with serial.gpu_execution_guard():
        result, metrics = await executor.execute_with_lazy_outputs(
            CpuModel(lambda: None), {'input_ids': torch.tensor([[1]])}, return_lazy=False)
    assert result.tolist() == [[2]] and metrics.success
    assert metrics._state_completion_event is None
