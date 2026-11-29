"""Public package identity, diagnostic closure, and legacy compiler disposition."""
import asyncio
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def run_isolated(code, *arguments, cwd):
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, *map(str, arguments)],
        cwd=cwd,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                 HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1"),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_public_managed_classes_and_unsupported_compilers_are_client_safe(tmp_path):
    run_isolated("""
import pathlib, sys, torch
sys.path.insert(0, sys.argv[1])
def forbidden(*args, **kwargs):
    raise AssertionError('CUDA initialization during public API import')
torch.cuda._lazy_init = forbidden
import djinn
assert 'RemoteTensorPlan' not in vars(djinn)
assert 'RemoteTensorSession' not in vars(djinn)
from djinn import RemoteTensorPlan, RemoteTensorSession
from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan as Plan
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession as Session
assert RemoteTensorPlan is Plan and RemoteTensorSession is Session
for call in (
    lambda: djinn.compile_model_to_blocks(None, None),
    lambda: djinn.try_tensorrt_compilation(1, None, None),
):
    try:
        call()
    except NotImplementedError as exc:
        assert 'experimental' in str(exc)
    else:
        raise AssertionError('legacy compiler unexpectedly enabled')
assert not [name for name in sys.modules if name == 'djinn.server' or name.startswith('djinn.server.')]
assert not torch.cuda.is_initialized()
""", ROOT, cwd=tmp_path)


def test_public_compiler_diagnostics_delegate_without_compiling(monkeypatch):
    import djinn
    from djinn.server.optimizations import block_compiler, tensorrt_compiler

    compiler = tensorrt_compiler.TensorRTCompiler()
    monkeypatch.setattr(tensorrt_compiler, "_global_compiler", compiler)
    monkeypatch.setattr(compiler, "try_compile_tensorrt",
                        lambda *args, **kwargs: pytest.fail("profiling enabled compilation"))
    djinn.register_block_for_optimization(17, "diagnostic")
    for _ in range(101):
        djinn.profile_block_execution(17, 2.0)
    assert djinn.get_tensorrt_stats()["total_compilations"] == 0
    assert djinn.get_tensorrt_stats()["total_blocks"] == 1
    hint = djinn.get_optimization_hint(17)
    assert hint["execution_count"] == 101
    assert not hint.get("use_tensorrt", False)
    assert djinn.get_block_compilation_stats() == block_compiler.get_block_compiler().stats


@pytest.mark.parametrize("model_version", [0, 2])
def test_optimizer_does_not_reuse_model_id_only_bound_code(model_version):
    from djinn.server.optimizations.optimization_executor import OptimizationExecutor
    from djinn.server.performance_monitor import PerformanceMonitor

    request = {"operations": [], "factor": 10}
    inputs = {"x": 2}
    calls = []

    class CurrentExecutor:
        def execute(self, subgraph_request, input_data, timeout):
            assert subgraph_request is request and input_data is inputs
            calls.append((subgraph_request, timeout))
            return input_data["x"] * subgraph_request["factor"]

    class OldCompiler:
        def get_profile(self, *args):
            pytest.fail("unqualified automatic compilation was reactivated")

    executor = OptimizationExecutor.__new__(OptimizationExecutor)
    executor.executor = CurrentExecutor()
    executor.compiler = None
    executor.registry = None
    executor.tensorrt_compiler = OldCompiler()
    # Same model identifier, different bound computation: the old executor
    # returned 12 here, ignoring both the current request and model version.
    executor.tensorrt_cache = {"same-model": lambda x: x + 10}
    executor.monitor = PerformanceMonitor()
    result, stats = asyncio.run(executor.execute(
        request, inputs, model_id="same-model", model_version=model_version,
    ))
    assert result == 20 and len(calls) == 1
    assert not stats.tensorrt_used and not stats.tensorrt_compiled


@pytest.mark.parametrize("name,symbols", [
    ("allocator_budget", ("AllocatorBudget", "install_from_environment")),
    ("resident_profile", ("Observer",)),
    ("generation_profile", ("GenerationProfile", "install", "timeline_wrap")),
])
def test_evaluator_imports_are_compatibility_reexports(name, symbols):
    runtime = importlib.import_module("djinn.server." + name)
    previous = importlib.import_module("OSDI_Evaluation.resubmission_replay.dormancy." + name)
    for symbol in symbols:
        assert getattr(previous, symbol) is getattr(runtime, symbol)


@pytest.fixture(scope="module")
def installed_package(tmp_path_factory):
    """Build/install only this package, reusing the declared test environment."""
    root = tmp_path_factory.mktemp("installed-djinn")
    source, wheels, installed = root / "source", root / "wheels", root / "installed"
    source.mkdir()
    shutil.copy2(ROOT / "pyproject.toml", source / "pyproject.toml")
    for path in (ROOT / "djinn").rglob("*.py"):
        assert not path.is_symlink()
        target = source / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    build = subprocess.run(
        [sys.executable, "-B", "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
         "--no-index", "--wheel-dir", str(wheels), str(source)],
        capture_output=True, text=True, timeout=90,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    wheel, = wheels.glob("*.whl")
    install = subprocess.run(
        [sys.executable, "-B", "-m", "pip", "install", "--no-deps", "--no-index",
         "--no-compile", "--target", str(installed), str(wheel)],
        capture_output=True, text=True, timeout=60,
    )
    assert install.returncode == 0, install.stdout + install.stderr
    assert not (installed / "OSDI_Evaluation").exists()
    return root, installed


def test_installed_model_step_api_is_gpu_free(installed_package):
    root, installed = installed_package
    run_isolated('''
import pathlib, sys, torch
installed = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(installed))
def forbidden(*args, **kwargs):
    raise AssertionError('client import initialized CUDA')
torch.cuda._lazy_init = forbidden
import djinn
assert 'ModelStepClient' not in vars(djinn)
from djinn import ModelStepClient, ModelStepClientError
assert ModelStepClient.__module__ == 'djinn.core.model_step_client'
assert issubclass(ModelStepClientError, RuntimeError)
assert callable(djinn.retry_model_step)
assert callable(djinn.acknowledge_model_step_unavailable)
assert callable(djinn.forget_model_step_session)
assert not any(name == 'djinn.server' or name.startswith('djinn.server.') for name in sys.modules)
assert not torch.cuda.is_initialized()
''', installed, cwd=root)


@pytest.mark.parametrize("generation_mode", ["off", "timers"])
def test_installed_worker_diagnostic_hooks_do_not_require_evaluators(installed_package, generation_mode):
    root, installed = installed_package
    output = run_isolated("""
import asyncio, atexit, importlib.abc, importlib.metadata, json, os, pathlib, sys
installed = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(installed))
class RejectEvaluators(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'OSDI_Evaluation', 'scripts', 'tests'}:
            raise AssertionError('worker imported an evaluator: ' + fullname)
sys.meta_path.insert(0, RejectEvaluators())
import torch
def forbidden(*args, **kwargs):
    raise AssertionError('package smoke initialized CUDA')
torch.cuda._lazy_init = forbidden
import djinn
from djinn import RemoteTensorPlan, RemoteTensorSession
distribution, = [d for d in importlib.metadata.distributions(path=[str(installed)])
                if d.metadata['Name'] == 'djinn-gpu']
assert distribution.version == djinn.__version__
assert distribution.metadata['Requires-Python'] == '>=3.11'
assert not any(name.startswith('djinn.server') for name in sys.modules)
from djinn.server import server_main
from djinn.server import worker_supervisor
from djinn.server.allocator_budget import install_from_environment
from djinn.server.resident_profile import Observer
started = []
async def supervised(**kwargs):
    started.append(kwargs)
worker_supervisor.run_supervisor = supervised
os.environ['DJINN_RESIDENT_PROFILE_PATH'] = str(pathlib.Path.cwd() / 'entrypoint-spans.json')
original_arguments = sys.argv
try:
    sys.argv = ['djinn.server', '--host', '127.0.0.1', '--port', '5556']
    asyncio.run(server_main.main())
finally:
    sys.argv = original_arguments
assert len(started) == 1 and started[0]['port'] == 5556
os.environ['DJINN_EVAL_ALLOCATOR_BUDGET_GIB'] = '1'
os.environ['DJINN_EVAL_ALLOCATOR_BUDGET_PATH'] = str(pathlib.Path.cwd() / 'budget.json')
assert install_from_environment(worker_child=False) is None
class FakeCUDA:
    def get_device_properties(self, device):
        return type('Properties', (), {'total_memory': 2 * 1024**3})()
    def memory_allocated(self, device): return 0
    def memory_reserved(self, device): return 0
    def max_memory_allocated(self, device): return 0
    def max_memory_reserved(self, device): return 0
    def reset_peak_memory_stats(self, device=None): pass
    def set_per_process_memory_fraction(self, fraction, device):
        assert fraction == 0.5 and device == 0
original_cuda, torch.cuda = torch.cuda, FakeCUDA()
try:
    budget = install_from_environment(worker_child=True)
    assert budget.sample()['budget_bytes'] == 1024**3
    atexit.unregister(budget._at_exit)
finally:
    torch.cuda = original_cuda
os.environ['DJINN_GENERATION_PROFILE'] = sys.argv[2]
observer = Observer(pathlib.Path.cwd() / 'worker-spans.json').install()
assert observer.wrap(lambda: 7, 'smoke')() == 7
observer.dump()
Observer(pathlib.Path.cwd() / 'supervisor-spans.json').install_supervisor()
assert not torch.cuda.is_initialized()
checked = []
for name, module in list(sys.modules.items()):
    if name == 'djinn' or name.startswith('djinn.'):
        location = getattr(module, '__file__', None)
        if location:
            assert pathlib.Path(location).resolve().is_relative_to(installed), (name, location)
            checked.append(name)
assert not any(name.startswith('OSDI_Evaluation') for name in sys.modules)
print(json.dumps({'version': djinn.__version__, 'source_modules': len(checked),
                  'cuda_initialized': False, 'generation_mode': sys.argv[2]}))
""", installed, generation_mode, cwd=root)
    record = json.loads(output.strip().splitlines()[-1])
    assert record["source_modules"] > 20 and record["cuda_initialized"] is False
