"""CPU-only discrimination tests for the R9-X incumbent acquisition seams."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import incumbent as inc
from test_r9s_incumbent import Backend, fixture, output


def resources(unfinished=0):
    return {'unfinished_requests': unfinished, 'workers': [{
        'pid': 42, 'allocated_bytes': 100, 'reserved_bytes': 200,
        'peak_allocated_bytes': 150, 'peak_reserved_bytes': 220}],
        'physical_pinned_bytes': None}


class ObservedBackend(Backend):
    def __call__(self, op, **kwargs):
        reply = super().__call__(op, **kwargs)
        if op == 'metrics':
            reply['resource_observation'] = resources()
        return reply


class AcquisitionTests(unittest.TestCase):
    def test_capable_config_has_not_been_reimplemented_or_handicapped(self):
        config = inc.base.engine_config()
        self.assertFalse(config['enforce_eager'])
        self.assertTrue(config['enable_prefix_caching'])
        self.assertEqual((config['max_num_seqs'], config['max_num_batched_tokens']), (80, 8192))
        self.assertIsNone(inc.base.sampling_kwargs(inc.MODE)['logprobs'])
        self.assertEqual(inc.base.phases('lmcache', inc.MODE), [('visit0', 0), ('visit1', 1)])

    def test_selected_fixture_refuses_wrong_scope(self):
        fx = {'n': 80, 'context': 8192, 'generated_tokens': 2, 'visits': 2,
              'rows': [{'id': str(i), 'prompt_ids': [1] * 8192, 'tool_ids': [2] * 8} for i in range(80)]}
        self.assertIs(inc.strict_fixture(fx), fx)
        for change in (lambda f: f.update(n=8), lambda f: f.update(context=512),
                       lambda f: f['rows'][0].update(tool_ids=[2] * 7),
                       lambda f: f.update(generated_tokens=3)):
            changed = copy.deepcopy(fx)
            change(changed)
            with self.subTest(change=change), self.assertRaises(ValueError):
                inc.strict_fixture(changed)

    def run_complete(self, backend):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            stamps = []
            def marker(name, **fields):
                if name == 'cohort_receipt_durable':
                    self.assertTrue((out / 'complete_receipt.json').is_file())
                stamps.append(name)
            with patch.object(inc, 'emit_child_event', marker):
                report = inc.complete_protocol(out, fixture(), backend.connector, backend)
            receipt = json.loads((out / 'complete_receipt.json').read_text())
            self.assertEqual(report['complete_cohort']['receipt_sha256'], inc.digest(out / 'complete_receipt.json'))
            self.assertGreaterEqual(report['complete_cohort']['duration_s'], receipt['cohort_s'])
            self.assertEqual(stamps, ['cohort_started', 'cohort_receipt_durable'])
            return report, receipt

    def test_receipt_contains_both_rounds_with_dependent_own_outputs(self):
        for connector in ('none', 'lmcache'):
            with self.subTest(connector=connector):
                backend = ObservedBackend(connector, 'timed')
                report, receipt = self.run_complete(backend)
                self.assertTrue(report['acquisition_valid'])
                self.assertTrue(receipt['all_requests_finished'])
                self.assertEqual([len(rows) for rows in backend.batches], [2, 2])
                self.assertEqual(backend.batches[1][1]['prompt_ids'], [4, 5, 6, 13, 14, 10, 11])
                self.assertEqual(len(receipt['rows']), 4)
                self.assertNotIn('reset', backend.calls)
                self.assertNotIn('stop', backend.calls)

    def test_missing_unfinished_observation_cannot_be_zero_filled(self):
        report, receipt = self.run_complete(Backend(mode='timed'))
        self.assertFalse(report['acquisition_valid'])
        self.assertFalse(receipt['all_requests_finished'])

    def test_nonzero_unfinished_work_cannot_qualify(self):
        class Pending(ObservedBackend):
            def __call__(self, op, **kwargs):
                reply = super().__call__(op, **kwargs)
                if op == 'metrics':
                    reply['resource_observation']['unfinished_requests'] = 1
                return reply
        report, _ = self.run_complete(Pending(mode='timed'))
        self.assertFalse(report['acquisition_valid'])

    def test_failed_second_round_is_preserved_as_missing_work(self):
        backend = ObservedBackend(mode='timed')
        backend.fail_batch = 1
        report, receipt = self.run_complete(backend)
        self.assertFalse(report['acquisition_valid'])
        self.assertEqual(len(receipt['rows']), 4)
        self.assertEqual(sum(bool(row.get('error')) for row in receipt['rows']), 2)
        self.assertEqual(receipt['completed_session_outputs'], 0)

    def test_durable_receipt_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'r.json'
            inc.durable_json(path, {'a': 1})
            with self.assertRaises(FileExistsError):
                inc.durable_json(path, {'a': 2})
            self.assertEqual(json.loads(path.read_text()), {'a': 1})

    def test_launcher_refuses_without_main_supervisor_before_source_capture(self):
        with patch.dict('os.environ', {}, clear=True), self.assertRaisesRegex(ValueError, 'main-owned'):
            inc.run(Path('/not-created'), Path('/missing'), {}, 'none')

    def test_driver_episode_uses_actual_managed_waits_and_excludes_outer_sealing(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'capture'
            def capture(path, extra):
                path.mkdir()
                return path
            waits = []
            class Child:
                def __init__(self, command, **kwargs):
                    self.role = command[3]
                    self.pid = __import__('os').getpid()
                    self.returncode = None
                    if self.role == 'worker':
                        inc.write_json(out / 'ready.json', {'ready': True})
                def poll(self):
                    return self.returncode
                def wait(self, timeout):
                    waits.append((self.role, timeout))
                    self.returncode = 0
            with patch.dict('os.environ', {'DJINN_MONITOR_EVENT_LOG': '/not-used',
                    'DJINN_MONITOR_ANCHOR_NS': '1'}), patch.object(inc, 'capture', capture), \
                    patch.object(inc.base, 'preflight_ports'), patch.object(inc.base, 'capture_installed_sources'), \
                    patch.object(inc, 'capture_observer_sources'), patch.object(inc, 'emit_child_event'), \
                    patch.object(inc.subprocess, 'Popen', Child), patch.object(inc, 'seal') as sealed:
                self.assertEqual(inc.run(out, Path(directory) / 'fixture.json', fixture(), 'none'), 0)
                episode = json.loads((out / 'episode.json').read_text())
                started = json.loads((out / 'episode_started.json').read_text())
                self.assertEqual(episode['started_monotonic_ns'], started['started_monotonic_ns'])
                self.assertEqual((episode['worker_exitcode'], episode['client_exitcode']), (0, 0))
                self.assertGreater(episode['duration_s'], 0)
                self.assertEqual(waits, [('client', 1200), ('worker', 120)])
                sealed.assert_called_once_with(out)


class ObservationTests(unittest.TestCase):
    def llm(self, rows=None, unfinished=0):
        calls = []
        def rpc(method, timeout):
            calls.append((method, timeout))
            return rows if rows is not None else resources()['workers']
        return SimpleNamespace(collective_rpc=rpc,
            llm_engine=SimpleNamespace(get_num_unfinished_requests=lambda: unfinished)), calls

    def test_worker_rpc_is_supported_bounded_and_connector_free_has_no_host_invention(self):
        llm, calls = self.llm()
        observed = inc.observe_engine(llm, 'none')
        self.assertEqual(calls, [('r9x_allocator_observation', 5)])
        self.assertEqual(observed['unfinished_requests'], 0)
        self.assertIsNone(observed['physical_pinned_bytes'])
        self.assertEqual(observed['lmcache']['status'], 'not_applicable')

    def test_extension_exposes_only_one_observation_method_and_delegates(self):
        self.assertEqual([name for name in vars(inc.R9XWorkerObservation)
                          if not name.startswith('__')], ['r9x_allocator_observation'])
        worker = inc.R9XWorkerObservation()
        with patch.object(inc, 'worker_allocator_observation', return_value=resources()) as observed:
            self.assertEqual(worker.r9x_allocator_observation(), resources())
            observed.assert_called_once_with(worker)

    def test_missing_invalid_allocator_rows_refuse(self):
        for rows in ([], [{**resources()['workers'][0], 'pid': None}],
                     [{**resources()['workers'][0], 'allocated_bytes': None}],
                     [{**resources()['workers'][0], 'reserved_bytes': 50}]):
            llm, _ = self.llm(rows)
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                inc.observe_engine(llm, 'none')

    def test_lmcache_http_failure_is_explicit_not_a_zero(self):
        llm, _ = self.llm()
        with patch.object(inc, 'urlopen', side_effect=OSError('unavailable')):
            observed = inc.observe_engine(llm, 'lmcache')
        self.assertEqual(observed['lmcache']['status'], 'unavailable')
        self.assertIn('unavailable', observed['lmcache']['error'])
        self.assertIsNone(observed['lmcache']['physical_pinned_bytes'])

    def test_lmcache_status_is_retained_without_relabelling_heap_as_pinned(self):
        llm, _ = self.llm()
        raw = {'storage_manager': {'l1_manager': {'memory_used_bytes': 19, 'memory_total_bytes': 48}}}
        context = SimpleNamespace(read=lambda: json.dumps(raw).encode())
        class Reply:
            def __enter__(self):
                return context
            def __exit__(self, *unused):
                return False
        with patch.object(inc, 'urlopen', return_value=Reply()):
            observed = inc.observe_engine(llm, 'lmcache')
        self.assertEqual(observed['lmcache']['raw_status'], raw)
        self.assertIsNone(observed['lmcache']['physical_pinned_bytes'])

    def test_backing_normal_sigterm_requires_actual_lifespan_evidence(self):
        good = {'signal': int(signal.SIGTERM), 'returncode': -15, 'escalated': False}
        text = 'LMCache HTTP server stopped\nApplication shutdown complete.\n'
        self.assertTrue(inc.backing_cleanup_valid(good, text))
        for change in ({'signal': None}, {'returncode': 9}, {'returncode': -9},
                       {'returncode': None}, {'escalated': True}):
            self.assertFalse(inc.backing_cleanup_valid({**good, **change}, text))
        self.assertFalse(inc.backing_cleanup_valid(good, 'Application shutdown complete.'))
        self.assertFalse(inc.backing_cleanup_valid(good, text + 'Application shutdown failed'))

    def test_observer_source_inventory_exists_and_includes_registration_and_lifespan(self):
        paths = inc.installed_observer_sources()
        self.assertEqual(paths, sorted(set(paths)))
        self.assertTrue(all(path.is_file() for path in paths))
        self.assertTrue(any(path.name == 'l1_memory_manager.py' for path in paths))
        self.assertTrue(any(path.name == 'mixed_memory_allocator.py' for path in paths))
        self.assertTrue(any('uvicorn' in path.parts and path.name == 'server.py' for path in paths))
        for suffix in ('vllm/v1/serial_utils.py', 'vllm/utils/import_utils.py'):
            self.assertTrue(any(str(path).endswith(suffix) for path in paths))


class InstalledSerializationTests(unittest.TestCase):
    def test_real_pinned_serializer_accepts_named_extension_and_refuses_callable(self):
        # Run the installed baseline implementation, not a copied serializer or
        # the primary interpreter's differently versioned vLLM. No model or GPU.
        script = r'''
import importlib, json
from pathlib import Path
from unittest.mock import patch
from small_matched import incumbent as inc
from vllm import envs
from vllm.v1 import serial_utils
from vllm.utils import import_utils
from vllm.v1.engine import UtilityOutput
import torch
assert envs.VLLM_ALLOW_INSECURE_SERIALIZATION is False
assert not torch.cuda.is_initialized()
encoder = serial_utils.MsgpackEncoder()
request = (0, 4711, 'collective_rpc', (inc.WORKER_OBSERVATION_METHOD, 5, (), {}))
decoded = serial_utils.MsgpackDecoder().decode(encoder.encode(request))
assert decoded == [0, 4711, 'collective_rpc', ['r9x_allocator_observation', 5, [], {}]]
payload = {'pid': 101, 'monotonic_ns': 1234, 'cuda_device': 0, 'cuda_initialized': True,
    'allocated_bytes': 10, 'reserved_bytes': 20, 'peak_allocated_bytes': 11,
    'peak_reserved_bytes': 21, 'allocator_backend': 'native',
    'stats': {'allocated_bytes.all.current': 10},
    'host_allocator': {'status': 'unavailable', 'reason': 'API absent'},
    'physical_pinned_bytes': None}
extension = import_utils.resolve_obj_by_qualname(inc.WORKER_EXTENSION)
worker = extension()
with patch.object(importlib.import_module(extension.__module__),
                  'worker_allocator_observation', return_value=payload) as observed:
    returned = serial_utils.run_method(worker, decoded[3][0], tuple(decoded[3][2]), decoded[3][3])
    observed.assert_called_once_with(worker)
assert returned == payload
try:
    serial_utils.run_method(worker, 'r9x_missing_observer', (), {})
except NotImplementedError:
    pass
else:
    raise AssertionError('missing named method silently accepted')
reply = UtilityOutput(call_id=4711, result=serial_utils.UtilityResult([returned]))
response = serial_utils.MsgpackDecoder(UtilityOutput).decode(encoder.encode(reply))
assert response.call_id == 4711 and response.failure_message is None
assert response.result.result == [payload]
try:
    encoder.encode((0, 4712, 'collective_rpc', (inc.worker_allocator_observation, 5, (), {})))
except TypeError as exc:
    assert 'VLLM_ALLOW_INSECURE_SERIALIZATION=1' in str(exc)
else:
    raise AssertionError('the old callable defect was not detected')
assert not torch.cuda.is_initialized()
sources = [{'path': str(Path(module.__file__).resolve()), 'sha256': inc.digest(Path(module.__file__))}
           for module in (serial_utils, import_utils)]
print(json.dumps({'named_roundtrip': True, 'typed_reply_roundtrip': True,
    'callable_refused': True, 'missing_method_refused': True,
    'insecure_serialization': envs.VLLM_ALLOW_INSECURE_SERIALIZATION,
    'cuda_initialized': torch.cuda.is_initialized(), 'sources': sources}))
'''
        result = subprocess.run([str(inc.PYTHON), '-B', '-c', script], cwd=inc.REPO,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='', VLLM_ALLOW_INSECURE_SERIALIZATION='0',
                PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1', PYTHONPATH=os.pathsep.join((str(inc.REPO), str(inc.FLEET)))),
            capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        receipt = json.loads(result.stdout.splitlines()[-1])
        self.assertTrue(all(receipt[key] is True for key in (
            'named_roundtrip', 'typed_reply_roundtrip', 'callable_refused', 'missing_method_refused')))
        self.assertFalse(receipt['insecure_serialization'])
        self.assertFalse(receipt['cuda_initialized'])
        self.assertEqual(len(receipt['sources']), 2)
        for row in receipt['sources']:
            self.assertIn(Path(row['path']), inc.installed_observer_sources())
            self.assertEqual(inc.digest(Path(row['path'])), row['sha256'])
        print('installed_serializer_cpu_receipt=' + json.dumps(receipt, sort_keys=True))


class WorkerFlowTests(unittest.TestCase):
    def execute_worker(self, commands, *, insecure=False, resolved_extension=None):
        state = SimpleNamespace(alive=True, exitcode=None, pid=__import__('os').getpid(), name='fake-engine')
        state.is_alive = lambda: state.alive
        calls = []
        def shutdown(timeout):
            calls.append(('shutdown', timeout))
            state.alive, state.exitcode = False, 0
        model = SimpleNamespace(dtype='torch.float16', enforce_eager=False)
        resolved = SimpleNamespace(kv_transfer_config=None, model_config=model,
            cache_config=SimpleNamespace(cache_dtype='auto'),
            scheduler_config=SimpleNamespace(max_num_seqs=80, max_num_batched_tokens=8192),
            parallel_config=SimpleNamespace(worker_extension_cls=(inc.WORKER_EXTENSION
                if resolved_extension is None else resolved_extension)),
            compilation_config='fake-compiled')
        core = SimpleNamespace(resources=SimpleNamespace(engine_manager=SimpleNamespace(processes=[state])),
                               shutdown=shutdown)
        engine = SimpleNamespace(model_config=model, vllm_config=resolved, engine_core=core,
                                 get_num_unfinished_requests=lambda: 0)
        class LLM:
            def __init__(self, **kwargs):
                calls.append(('config', kwargs))
                self.llm_engine = engine
            def get_metrics(self):
                return []
            def generate(self, prompts, params, use_tqdm):
                calls.append(('generate', prompts, params, use_tqdm))
                return [output(row['prompt_token_ids'], rid=f'x{i}', logprobs=False)
                        for i, row in enumerate(prompts)]
        class Connection:
            def __enter__(self):
                return self
            def __exit__(self, *unused):
                return False
            def recv(self):
                return queue.pop(0)
            def send(self, reply):
                replies.append(reply)
        class Listener:
            def __init__(self, *unused, **kwargs):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *unused):
                return False
            def accept(self):
                return Connection()
        queue, replies = copy.deepcopy(commands), []
        vllm = ModuleType('vllm')
        vllm.LLM, vllm.SamplingParams = LLM, lambda **kwargs: kwargs
        vllm.envs = SimpleNamespace(VLLM_ALLOW_INSECURE_SERIALIZATION=insecure)
        config = ModuleType('vllm.config')
        config.KVTransferConfig = lambda **kwargs: kwargs
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            raised = None
            with patch.dict(sys.modules, {'vllm': vllm, 'vllm.config': config}), \
                    patch.object(inc, 'Listener', Listener), patch.object(inc.signal, 'signal'), \
                    patch.object(inc.importlib.metadata, 'version', return_value='fake-cpu'), \
                    patch.object(inc, 'emit_child_event'), \
                    patch.object(inc, 'observe_engine', return_value=resources()):
                try:
                    inc.worker(out, fixture(), 'none')
                except Exception as exc:
                    raised = exc
            receipt = json.loads((out / 'worker_cleanup.json').read_text())
            ready = json.loads((out / 'ready.json').read_text()) if (out / 'ready.json').exists() else None
            return calls, replies, receipt, raised, ready

    def test_real_worker_control_flow_uses_original_packing_and_actual_shutdown_calls(self):
        calls, replies, cleanup, failure, ready = self.execute_worker([
            {'op': 'metrics'}, {'op': 'generate', 'rows': [{'id': 's0', 'prompt_ids': [1, 2, 3]}]},
            {'op': 'stop'}])
        self.assertIsNone(failure)
        self.assertEqual([row['ok'] for row in replies], [True, True, True])
        self.assertEqual(replies[1]['rows'][0]['generated_ids'], [12, 13])
        self.assertEqual(calls[-1], ('shutdown', inc.MANAGED_ENGINE_TIMEOUT_S))
        self.assertTrue(cleanup['valid'])
        self.assertEqual(cleanup['engine_after'][0]['exitcode'], 0)
        self.assertFalse(calls[1][3])  # No tqdm or imposed serving instrumentation.
        expected = dict(inc.base.engine_config(), kv_transfer_config=None,
                        worker_extension_cls=inc.WORKER_EXTENSION)
        self.assertEqual(calls[0], ('config', expected))
        self.assertEqual(ready['config'], inc.base.engine_config())
        self.assertEqual(ready['resolved']['worker_extension_cls'], inc.WORKER_EXTENSION)
        self.assertIs(ready['resolved']['allow_insecure_serialization'], False)
        self.assertEqual(ready['observation']['rpc_method'], 'r9x_allocator_observation')

    def test_real_worker_control_flow_refuses_cache_reset_in_timed_run(self):
        calls, replies, cleanup, failure, _ = self.execute_worker([{'op': 'reset'}])
        self.assertIsNotNone(failure)
        self.assertFalse(replies[0]['ok'])
        self.assertFalse(cleanup['valid'])
        self.assertEqual(calls[-1], ('shutdown', inc.MANAGED_ENGINE_TIMEOUT_S))

    def test_worker_refuses_enabled_pickle_before_engine_launch(self):
        calls, _, cleanup, failure, ready = self.execute_worker([], insecure=True)
        self.assertIsNotNone(failure)
        self.assertEqual(calls, [])
        self.assertIsNone(ready)
        self.assertFalse(cleanup['valid'])

    def test_worker_refuses_wrong_resolved_extension_before_ready(self):
        calls, _, cleanup, failure, ready = self.execute_worker([], resolved_extension='other.Observer')
        self.assertIsNotNone(failure)
        self.assertIsNone(ready)
        self.assertFalse(cleanup['valid'])
        self.assertEqual(calls[-1], ('shutdown', inc.MANAGED_ENGINE_TIMEOUT_S))


if __name__ == '__main__':
    unittest.main()
