"""Managed import isolation and explicit legacy compatibility contracts."""
import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mode", ["managed", "compatibility"])
def test_import_mode_preserves_native_or_explicit_compatibility(tmp_path, mode):
    code = r'''
import os, pathlib, sys, torch
sys.path.insert(0, sys.argv[1])
names = ('arange', 'tensor', 'empty', 'zeros', 'randn')
original = tuple(getattr(torch, n) for n in names)
original_to = (torch.Tensor.to, torch.nn.Module.to)
torch.cuda._lazy_init = lambda: (_ for _ in ()).throw(AssertionError('CUDA init'))
import djinn
from djinn import RemoteTensorSession, RemoteTensorPlan
assert pathlib.Path(djinn.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]))
if os.environ['DJINN_IMPORT_MODE'] == 'managed':
    assert tuple(getattr(torch, n) for n in names) == original
    assert (torch.Tensor.to, torch.nn.Module.to) == original_to
    assert not djinn._compatibility_enabled
else:
    assert torch.arange is not original[0]
    assert djinn._compatibility_enabled
assert 'djinn.core.warmup' not in sys.modules
assert not [n for n in sys.modules if n == 'djinn.server' or n.startswith('djinn.server.')]
djinn.enable_compatibility()
enabled = tuple(getattr(torch, n) for n in names)
assert enabled[0] is not original[0]
djinn.enable_compatibility()
assert tuple(getattr(torch, n) for n in names) == enabled
assert not torch.cuda.is_initialized()
'''
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(ROOT)], cwd=tmp_path,
        env=dict(os.environ, DJINN_IMPORT_MODE=mode, CUDA_VISIBLE_DEVICES="",
                 PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"),
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_invalid_import_mode_refuses_before_interception(tmp_path):
    code = r'''
import sys, torch
sys.path.insert(0, sys.argv[1])
original = torch.arange
try:
    import djinn
except ValueError as error:
    assert 'DJINN_IMPORT_MODE' in str(error)
else:
    raise AssertionError('invalid mode accepted')
assert torch.arange is original
'''
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(ROOT)], cwd=tmp_path,
        env=dict(os.environ, DJINN_IMPORT_MODE="invalid", CUDA_VISIBLE_DEVICES="",
                 PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("relative,class_name", [
    ("djinn/frontend/core/lazy_tensor.py", "LazyTensor"),
    ("djinn/server/executor.py", "SimpleExecutor"),
])
def test_compatibility_classes_have_one_method_definition(relative, class_name):
    tree = ast.parse((ROOT / relative).read_text())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == class_name)
    methods = [n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    assert len(methods) == len(set(methods))


def test_executor_statistics_keep_operation_and_failure_snapshots():
    from djinn.server.executor import SimpleExecutor
    executor = SimpleExecutor.__new__(SimpleExecutor)
    executor.execution_count = 3
    executor.operation_handlers = {"add": object()}
    executor.stats = {"total_executions": 3, "ops_executed": {"add": 3}, "failures": ["failed"]}
    result = executor.get_stats()
    assert result == dict(execution_count=3, supported_operations=1, total_executions=3,
                          ops_executed={"add": 3}, failure_count=1, recent_failures=["failed"])
    result["ops_executed"]["add"] = 0
    result["recent_failures"].clear()
    assert executor.stats["ops_executed"]["add"] == 3
    assert executor.stats["failures"] == ["failed"]


def test_flat_slab_compatibility_refuses_before_touching_socket():
    from djinn.backend.runtime.unified_vmu import UnifiedVMU
    vmu = UnifiedVMU.__new__(UnifiedVMU)

    class NoSocketRead:
        def __getattr__(self, name):
            pytest.fail("retired API touched the socket")

    with pytest.raises(NotImplementedError, match="write_to_segment"):
        vmu.write_from_socket(NoSocketRead(), 1024)


def test_optional_shape_warmup_is_explicit_and_records_only_success(monkeypatch):
    from djinn.core import warmup
    from djinn.frontend.core.shape_inference import ShapeInference
    monkeypatch.setattr(warmup, "_warmup_complete", False)
    calls = []

    def fail(*args, **kwargs):
        raise RuntimeError("shape witness")

    monkeypatch.setattr(ShapeInference, "infer_shape", fail)
    with pytest.raises(RuntimeError, match="shape witness"):
        warmup._warmup_shape_inference()
    assert not warmup._warmup_complete
    def infer(*args, **kwargs):
        calls.append(args)
        return (2, 2)
    monkeypatch.setattr(ShapeInference, "infer_shape", infer)
    warmup._warmup_shape_inference()
    warmup._warmup_shape_inference()
    assert warmup._warmup_complete and len(calls) == 2
