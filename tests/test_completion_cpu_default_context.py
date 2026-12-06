"""CPU default-context elision is opt-in and preserves scoped thread state."""
import inspect
import pytest
import torch
from torch.overrides import TorchFunctionMode, _get_current_function_mode_stack
from torch.utils._device import DeviceContext

from djinn.server.completion_safe_launch import _TorchThreadState, run_completion_safe


def state(default='cpu'):
    # Construct CPU state explicitly: these controls must not initialize CUDA
    # merely because the host running pytest owns a GPU.
    return _TorchThreadState(
        grad=False, inference=False, default_device=torch.device(default),
        cpu_autocast=False, cpu_dtype=torch.bfloat16,
        cuda_autocast=False, cuda_dtype=torch.float16, autocast_cache=True,
    )


def devices():
    return [mode for mode in _get_current_function_mode_stack() if isinstance(mode, DeviceContext)]


def test_opt_in_cpu_elides_only_redundant_device_context():
    assert not _get_current_function_mode_stack()
    original_grad = torch.is_grad_enabled()
    with state().activate(None, cpu_default_is_immutable=True):
        assert devices() == []
        assert torch.empty(0).device == torch.device('cpu')
        assert torch.is_grad_enabled() is False
    assert torch.is_grad_enabled() == original_grad
    assert not _get_current_function_mode_stack()


def test_plain_cpu_default_installs_no_device_context_unless_requested(monkeypatch):
    # A plain CPU default needs no per-op DeviceContext; restoration is
    # verified on exit instead (test_launch_thread_device_state.py).
    with state().activate(None):
        assert len(devices()) == 0
        assert torch.empty(0).device == torch.device('cpu')
    assert not _get_current_function_mode_stack()
    monkeypatch.setenv('DJINN_LAUNCH_DEVICE_MODE', '1')
    with state().activate(None):
        assert len(devices()) == 1
        assert torch.empty(0).device == torch.device('cpu')
    assert not _get_current_function_mode_stack()


@pytest.mark.parametrize('fail', [False, True])
def test_captured_meta_default_uses_context_and_restores_on_exception(fail):
    original = torch.get_default_device()
    try:
        with state('meta').activate(None, cpu_default_is_immutable=True):
            assert devices()
            assert torch.empty(0).device == torch.device('meta')
            if fail:
                raise ValueError('launch failed')
    except ValueError as error:
        assert fail and str(error) == 'launch failed'
    assert torch.get_default_device() == original
    assert not _get_current_function_mode_stack()


def test_worker_meta_default_is_overridden_and_restored_after_failure():
    with torch.device('meta'):
        original_modes = tuple(_get_current_function_mode_stack())
        with pytest.raises(ValueError, match='launch failed'):
            with state().activate(None, cpu_default_is_immutable=True):
                assert torch.empty(0).device == torch.device('cpu')
                raise ValueError('launch failed')
        assert torch.get_default_device() == torch.device('meta')
        assert tuple(_get_current_function_mode_stack()) == original_modes
    assert not _get_current_function_mode_stack()


@pytest.mark.parametrize('fail', [False, True])
def test_nested_temporary_device_context_restores_cpu_fast_path(fail):
    with state().activate(None, cpu_default_is_immutable=True):
        assert devices() == []
        try:
            with torch.device('meta'):
                assert torch.empty(0).device == torch.device('meta')
                if fail:
                    raise ValueError('nested failure')
        except ValueError as error:
            assert fail and str(error) == 'nested failure'
        assert devices() == []
        assert torch.empty(0).device == torch.device('cpu')
    assert not _get_current_function_mode_stack()


def test_existing_custom_mode_prevents_elision_and_is_preserved():
    calls = []
    class Recorder(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            calls.append(func)
            return func(*args, **(kwargs or {}))
    mode = Recorder()
    with mode:
        with state().activate(None, cpu_default_is_immutable=True):
            assert len(devices()) == 1
            assert mode in _get_current_function_mode_stack()
            assert torch.empty(0).device == torch.device('cpu')
        assert _get_current_function_mode_stack() == [mode]
    assert inspect.unwrap(torch.empty) in calls
    assert not _get_current_function_mode_stack()


@pytest.mark.asyncio
@pytest.mark.parametrize('opt_in', [False, True])
async def test_completion_wrapper_forwards_opt_in_without_changing_join(monkeypatch, opt_in):
    from djinn.server import gpu_serialization
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(gpu_serialization, '_lock', None)
    monkeypatch.setattr(gpu_serialization, '_owner_task', None)
    joins = []
    async with gpu_serialization.gpu_execution_guard():
        result = await run_completion_safe(
            lambda: (len(devices()), str(torch.empty(0).device)),
            lambda: joins.append(True), cpu_default_is_immutable=opt_in,
        )
    # Neither path installs a per-op DeviceContext over a plain CPU default.
    assert result == (0, 'cpu')
    assert joins == [True]


def test_cold_djinn_import_preserves_scoped_factory_defaults():
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    script = '''
import torch
import djinn
factories = [lambda: torch.empty(2), lambda: torch.zeros(2),
             lambda: torch.ones(2), lambda: torch.arange(2),
             lambda: torch.tensor([1., 2.])]
assert torch.get_default_device() == torch.device('cpu')
with torch.device('meta'):
    for factory in factories:
        assert factory().device == torch.device('meta')
    assert torch.empty(2, device='cpu').device == torch.device('cpu')
    assert torch.get_default_device() == torch.device('meta')
for factory in factories:
    assert factory().device == torch.device('cpu')
assert not torch.cuda.is_initialized()
print('cold import, scoped meta, explicit CPU, restored CPU: passed')
'''
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(root))
    result = subprocess.run([sys.executable, '-c', script], cwd=root, env=environment,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
