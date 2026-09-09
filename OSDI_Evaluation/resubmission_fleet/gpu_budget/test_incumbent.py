"""CPU controls for the real imported engine-factory and process-role seams."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_budget import incumbent as z
from evidence_buffering import incumbent as y
from small_matched import incumbent as x
from test_r9s_incumbent import fixture


def test_exact_two_settings_and_original_config_unchanged():
    original = z.ORIGINAL_ENGINE_CONFIG()
    selected = z.engine_config()
    assert {k for k in set(original) | set(selected)
            if original.get(k) != selected.get(k)} == set(z.OVERRIDES)
    assert selected['kv_cache_memory_bytes'] == 2 * 2**30
    assert selected['gpu_memory_utilization'] == .45
    assert original['gpu_memory_utilization'] == .9 and 'kv_cache_memory_bytes' not in original
    assert selected['max_num_seqs'] == 80 and selected['max_num_batched_tokens'] == 8192
    assert selected['enforce_eager'] is False and selected['enable_prefix_caching'] is True
    assert z.client is y.client


@pytest.mark.parametrize('change', [dict(kv_cache_memory_bytes=None),
    dict(gpu_memory_utilization=.9), dict(kv_cache_memory_bytes=float(2 * 2**30)),
    dict(kv_cache_memory_bytes=True), dict(observation_error='unavailable'),
    dict(num_gpu_blocks=None), dict(num_gpu_blocks=True), dict(block_size=None)])
def test_no_missing_falsy_type_coercion_or_wrong_resolved_budget(change):
    bad = dict(z.OVERRIDES, num_gpu_blocks=2340, block_size=16)
    bad.update(change)
    with pytest.raises(ValueError, match='did not resolve'):
        z.require_budget(bad)


def real_worker_harness(tmp_path, monkeypatch, *, resolved_change=None):
    """Run X.worker itself; replace OS/engine dependencies, not its control flow."""
    state = dict(constructors=[], replies=[], backing_command=None, engine_closed=False)
    engine_process = SimpleNamespace(pid=42002, name='engine', exitcode=None,
        is_alive=lambda: not state['engine_closed'])

    class FakeLLM:
        def __init__(self, **kwargs):
            state['constructors'].append(kwargs)
            cache = dict(kv_cache_memory_bytes=kwargs.get('kv_cache_memory_bytes'),
                gpu_memory_utilization=kwargs.get('gpu_memory_utilization'), cache_dtype='auto',
                num_gpu_blocks=2340, block_size=16)
            cache.update(resolved_change or {})
            def shutdown(timeout):
                assert timeout == x.MANAGED_ENGINE_TIMEOUT_S
                state['engine_closed'] = True
                engine_process.exitcode = 0
            self.llm_engine = SimpleNamespace(model_config=SimpleNamespace(dtype='torch.float16'),
                vllm_config=SimpleNamespace(cache_config=SimpleNamespace(**cache),
                    kv_transfer_config=kwargs['kv_transfer_config'],
                    model_config=SimpleNamespace(enforce_eager=kwargs['enforce_eager']),
                    scheduler_config=SimpleNamespace(max_num_seqs=kwargs['max_num_seqs'],
                        max_num_batched_tokens=kwargs['max_num_batched_tokens']),
                    compilation_config='actual-test-compiled-config',
                    parallel_config=SimpleNamespace(worker_extension_cls=kwargs['worker_extension_cls'])),
                get_num_unfinished_requests=lambda: 0,
                engine_core=SimpleNamespace(shutdown=shutdown))
        def get_metrics(self):
            return []

    module, config = ModuleType('vllm'), ModuleType('vllm.config')
    module.LLM = FakeLLM
    module.SamplingParams = lambda **kwargs: kwargs
    module.envs = SimpleNamespace(VLLM_ALLOW_INSECURE_SERIALIZATION=False)
    config.KVTransferConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, 'vllm', module)
    monkeypatch.setitem(sys.modules, 'vllm.config', config)

    class Backing:
        pid, returncode = 42001, None
        def __init__(self, command, **kwargs):
            state['backing_command'] = command
        def poll(self):
            return self.returncode
        def terminate(self):
            self.returncode = -15
            (tmp_path / 'lmcache.log').write_text('LMCache HTTP server stopped\nApplication shutdown complete.\n')
        def wait(self, timeout):
            return self.returncode
        def kill(self):
            raise AssertionError('ordinary cleanup must not escalate')

    class Connection:
        def __init__(self):
            self.commands = iter([{'op': 'metrics'}, {'op': 'stop'}])
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def recv(self):
            return next(self.commands)
        def send(self, value):
            state['replies'].append(value)

    class Listener(Connection):
        def __init__(self, *args, **kwargs):
            pass
        def accept(self):
            return Connection()

    monkeypatch.setattr(x, 'Listener', Listener)
    monkeypatch.setattr(x.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(x.subprocess, 'Popen', Backing)
    monkeypatch.setattr(x.socket, 'create_connection', lambda *a, **kw: Connection())
    monkeypatch.setattr(x.importlib.metadata, 'version', lambda name: 'cpu-test')
    monkeypatch.setattr(x, 'process_identity', lambda pid: dict(pid=pid))
    monkeypatch.setattr(x, 'engine_processes', lambda llm: [engine_process])
    monkeypatch.setattr(x, 'event', lambda *args, **kwargs: None)
    monkeypatch.setattr(x, 'emit_child_event', lambda *args, **kwargs: None)
    monkeypatch.setattr(x, 'observe_engine', lambda llm, connector: {'original_observer_called': True})
    return state, module


def test_real_x_worker_factory_ready_resources_and_cleanup(tmp_path, monkeypatch):
    state, module = real_worker_harness(tmp_path, monkeypatch)
    original_factory, original_config, original_write = module.LLM, x.base.engine_config, x.write_json
    with patch.dict(os.environ):
        z.worker(tmp_path, fixture(), 'lmcache')
    assert len(state['constructors']) == 1
    kwargs = state['constructors'][0]
    assert kwargs['kv_cache_memory_bytes'] == 2 * 2**30 and kwargs['gpu_memory_utilization'] == .45
    assert kwargs['worker_extension_cls'] == x.WORKER_EXTENSION
    assert kwargs['kv_transfer_config'].kv_connector == 'LMCacheMPConnector'
    ready = json.loads((tmp_path / 'ready.json').read_text())
    receipt = json.loads((tmp_path / 'gpu_budget_resolution.json').read_text())
    assert ready['config'] == z.engine_config() and ready['gpu_budget'] == receipt
    assert {key: ready['resolved'][key] for key in z.OVERRIDES} == z.OVERRIDES
    observed = state['replies'][0]['resource_observation']
    assert observed['original_observer_called'] is True
    assert observed['gpu_budget']['resolved'] == dict(z.OVERRIDES, num_gpu_blocks=2340, block_size=16)
    assert observed['gpu_budget']['total_gpu_cap_established'] is False
    assert state['engine_closed'] and json.loads((tmp_path / 'worker_cleanup.json').read_text())['valid']
    command = state['backing_command']
    assert command[command.index('--l1-size-gb') + 1] == '48'
    assert module.LLM is original_factory and x.base.engine_config is original_config and x.write_json is original_write


@pytest.mark.parametrize('changed', [{'gpu_memory_utilization': .9}, {'kv_cache_memory_bytes': None},
    {'num_gpu_blocks': None}, {'num_gpu_blocks': 527}, {'num_gpu_blocks': 2341}, {'block_size': 32}])
def test_lost_resolved_override_refuses_before_ready_but_keeps_real_engine_cleanup(tmp_path, monkeypatch, changed):
    state, module = real_worker_harness(tmp_path, monkeypatch, resolved_change=changed)
    original_factory, original_config = module.LLM, x.base.engine_config
    with patch.dict(os.environ), pytest.raises(ValueError):
        z.worker(tmp_path, fixture(), 'lmcache')
    assert not (tmp_path / 'ready.json').exists()
    receipt = json.loads((tmp_path / 'gpu_budget_resolution.json').read_text())
    assert all(receipt['resolved'][key] == value for key, value in changed.items())
    assert state['engine_closed']
    cleanup = json.loads((tmp_path / 'worker_cleanup.json').read_text())
    assert cleanup['engine_shutdown'] is True and cleanup['backing']['valid'] is True
    assert module.LLM is original_factory and x.base.engine_config is original_config


def test_launcher_uses_both_actual_config_and_new_child_file_without_stale_policy(tmp_path):
    captured = {}
    def capture(path, extra):
        path.mkdir()
        captured['sources'] = extra
        return path
    original_file, original_config = x.__file__, x.base.engine_config
    def original_run(out, fixture_path, fx, connector):
        assert Path(x.__file__).resolve() == Path(z.__file__).resolve()
        assert x.base.engine_config() == z.engine_config()
        x.capture(out, extra=[fixture_path])
        raise RuntimeError('stop before processes')
    with patch.object(x, 'capture', capture), patch.object(x, 'run', original_run), \
            pytest.raises(RuntimeError, match='stop before processes'):
        z.run(tmp_path / 'new', tmp_path / 'fixture.json', fixture(), 'lmcache')
    policy = json.loads((tmp_path / 'new/evidence_buffering_protocol.json').read_text())
    assert policy['changed_engine_settings'] == z.OVERRIDES
    assert 'engine_config' not in policy['unchanged']
    assert 'not an unchanged-Y serving policy' in policy['scope']
    assert Path(original_file).resolve() in captured['sources']
    assert Path(y.__file__).resolve() in captured['sources']
    assert Path(z.__file__).resolve() in captured['sources']
    assert x.__file__ == original_file and x.base.engine_config is original_config


def test_refuse_unselected_connector_before_import_or_launch(tmp_path):
    with patch.object(x, 'run') as launched, pytest.raises(ValueError):
        z.run(tmp_path, tmp_path / 'fixture.json', {}, 'none')
    launched.assert_not_called()
    with pytest.raises(ValueError):
        z.worker(tmp_path, {}, 'none')


def test_actual_installed_llm_signature_and_cache_config_accept_both_settings_cpu_only():
    script = '''
import inspect, json
import torch
from vllm import LLM
from vllm.config import CacheConfig
assert not torch.cuda.is_initialized()
signature = inspect.signature(LLM.__init__)
assert 'kv_cache_memory_bytes' in signature.parameters
assert 'gpu_memory_utilization' in signature.parameters
cache = CacheConfig(kv_cache_memory_bytes=2*2**30, gpu_memory_utilization=.45,
                    block_size=16, enable_prefix_caching=True)
assert cache.kv_cache_memory_bytes == 2*2**30 and cache.gpu_memory_utilization == .45
assert not torch.cuda.is_initialized()
print(json.dumps({'kv_cache_memory_bytes': cache.kv_cache_memory_bytes,
    'gpu_memory_utilization': cache.gpu_memory_utilization,
    'cuda_initialized': torch.cuda.is_initialized()}))
'''
    result = subprocess.run([str(x.PYTHON), '-B', '-c', script], check=True,
        capture_output=True, text=True, timeout=60,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
            OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
    assert json.loads(result.stdout.splitlines()[-1]) == dict(z.OVERRIDES, cuda_initialized=False)
