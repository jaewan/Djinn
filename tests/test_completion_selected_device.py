"""CPU schedule controls for explicit CUDA stream/device custody."""
import contextlib
import threading
from types import SimpleNamespace

import pytest
import torch

from djinn.server import completion_safe_launch as completion
from djinn.server import gpu_serialization


@pytest.fixture(autouse=True)
def isolated_guard(monkeypatch):
    monkeypatch.setattr(gpu_serialization, '_lock', None)
    monkeypatch.setattr(gpu_serialization, '_owner_task', None)
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')


def test_cpu_capture_does_not_consult_cuda(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('CPU capture consulted CUDA')

    monkeypatch.setattr(torch.cuda, 'is_available', forbidden)
    monkeypatch.setattr(torch.cuda, 'current_stream', forbidden)
    assert completion._TorchThreadState.capture().cuda_stream is None


@pytest.mark.asyncio
async def test_cpu_completion_does_not_enter_cuda_scope(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('CPU work entered CUDA')

    monkeypatch.setattr(torch.cuda, 'current_stream', forbidden)
    monkeypatch.setattr(torch.cuda, 'device', forbidden)
    monkeypatch.setattr(torch.cuda, 'stream', forbidden)
    joins = []
    async with gpu_serialization.gpu_execution_guard():
        result = await completion.run_completion_safe(
            lambda: torch.ones(1), lambda: joins.append(True))
    assert result.tolist() == [1]
    assert joins == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize('target', [3, torch.device('cuda:3'), torch.device('cuda')])
async def test_selected_stream_resolves_both_worker_and_fence_device(monkeypatch, target):
    # The caller's ambient device and fresh worker's default device deliberately
    # differ from the selected target. No CUDA operations run in this control.
    local = threading.local()
    local.device = 7
    selected = SimpleNamespace(device=torch.device('cuda:3'))
    captures, scopes, observations = [], [], []
    origin = threading.get_ident()

    def current_stream(device=None):
        captures.append((device, threading.get_ident()))
        assert device == target
        return selected

    @contextlib.contextmanager
    def device_scope(device):
        previous = getattr(local, 'device', 0)
        local.device = torch.device(device).index
        scopes.append((device, threading.get_ident()))
        try:
            yield
        finally:
            local.device = previous

    @contextlib.contextmanager
    def stream_scope(stream):
        assert stream is selected
        assert local.device == 3
        yield

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'current_stream', current_stream)
    monkeypatch.setattr(torch.cuda, 'device', device_scope)
    monkeypatch.setattr(torch.cuda, 'stream', stream_scope)

    def launch():
        observations.append(('launch', local.device, threading.get_ident()))
        return 19

    def fence():
        observations.append(('fence', local.device, threading.get_ident()))

    async with gpu_serialization.gpu_execution_guard():
        assert await completion.run_completion_safe(launch, fence, cuda_device=target) == 19
    assert captures == [(target, origin)]
    assert [row[:2] for row in observations] == [('launch', 3), ('fence', 3)]
    assert all(row[2] != origin for row in observations)
    assert [row[0] for row in scopes] == [selected.device, selected.device]
    assert local.device == 7


@pytest.mark.asyncio
async def test_explicit_stream_capture_failure_refuses_before_submission(monkeypatch):
    calls = []

    def unavailable(device):
        calls.append(('capture', device))
        raise RuntimeError('selected stream unavailable')

    monkeypatch.setattr(torch.cuda, 'current_stream', unavailable)
    async with gpu_serialization.gpu_execution_guard():
        with pytest.raises(RuntimeError, match='selected stream unavailable'):
            await completion.run_completion_safe(
                lambda: calls.append('launch'), lambda: calls.append('fence'),
                cuda_device=3)
    assert calls == [('capture', 3)]
    assert not completion._quarantine

