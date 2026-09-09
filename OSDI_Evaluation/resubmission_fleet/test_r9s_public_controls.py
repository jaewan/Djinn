"""CPU-only execution of public client loops and the actual observer closure.

The small fake cache tests which values are observed/mutated, not the byte-hash
implementation (covered separately by test_r9s_integrity). No runtime is loaded.
"""
import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
import copy
from contextlib import asynccontextmanager, ExitStack, nullcontext, redirect_stdout
import hashlib
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import public_fleet
from r9s_integrity import reduce_integrity


def module(name, **attributes):
    value = types.ModuleType(name)
    value.__dict__.update(attributes)
    return value


class Leaf:
    def __init__(self, values):
        self.values = list(values)
        self.shape = (1, 1, len(self.values), 1)
        self.ndim = 4

    def numel(self):
        return len(self.values)

    def element_size(self):
        return 2

    def __getitem__(self, location):
        assert location == (0, 0, 0, 0)
        return self.values[0]

    def __setitem__(self, location, value):
        assert location == (0, 0, 0, 0)
        self.values[0] = value


def cache(values):
    return ((Leaf(values), Leaf(values)),)


def signature(tree):
    leaves = [leaf for pair in tree for leaf in pair]
    payload = json.dumps([leaf.values for leaf in leaves]).encode()
    return {'schema': 'r9s-tree-signature/1', 'sha256': hashlib.sha256(payload).hexdigest(),
            'nbytes': sum(leaf.numel() * leaf.element_size() for leaf in leaves),
            'tensor_count': len(leaves), 'shapes': [list(leaf.shape) for leaf in leaves],
            'dtypes': ['float16'] * len(leaves), 'finite': True}


class MockPublic:
    """Use real nested observer code with tiny, explicitly owned cache objects."""
    def __init__(self, out, fail_op=None, failed_park=None):
        self.out, self.fail_op, self.failed_park = out, fail_op, failed_park
        self.sessions, self.mappings, self.images = {}, {}, {}
        self.calls, self.executions, self.closed_images = [], [], {}
        self.stopped = self.connection_closed = False
        self.reference = {'schema': 'r9r-reference/1', 'native_controls_agree': True,
            'fixture': {'n': 2, 'rows': [
                {'id': 'r9r-s000', 'prompt_ids': [10, 11, 12, 13], 'tool_ids': list(range(40, 48))},
                {'id': 'r9r-s001', 'prompt_ids': [20, 21, 22, 23], 'tool_ids': list(range(50, 58))}]}}
        self.refdir = out / 'reference'
        self.refdir.mkdir()
        public_fleet.write_json(self.refdir / 'reference.json', self.reference)
        public_fleet.write_json(self.refdir / 'manifest.json', {})
        self.pool = types.SimpleNamespace(swapped_sessions=self.mappings, release_session=self.release,
                                         get_stats=lambda: {})
        self.torch = module('torch', cuda=types.SimpleNamespace(device_count=lambda: 0,
            is_initialized=lambda: False, synchronize=lambda: None,
            memory_allocated=lambda: 0, memory_reserved=lambda: 0),
            tensor=lambda values, **kwargs: values, long='long', is_tensor=lambda result: False,
            no_grad=nullcontext)
        self.modules = {
            'torch': self.torch,
            'transformers': module('transformers', AutoModelForCausalLM=types.SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: object())),
            'djinn': module('djinn', init_async=self.initialize, close_session_async=self.close_session,
                            signal_phase_async=self.phase),
            'djinn.core': module('djinn.core'),
            'djinn.core.enhanced_model_manager': module('djinn.core.enhanced_model_manager',
                get_model_manager=lambda: types.SimpleNamespace(execute_model=self.execute_model)),
            'r9s_integrity': module('r9s_integrity', tree_signature=signature, reduce_integrity=reduce_integrity),
        }
        # Extract both nested definitions without importing any real server or
        # reconstructing their implementation in the mock. This catches branch
        # ordering bugs, including discard after close, in the production source.
        tree = ast.parse(inspect.getsource(public_fleet.worker))
        functions = [node for node in tree.body[0].body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and
                     node.name in ('cache_info', 'diagnostic')]
        assert len(functions) == 2

        @asynccontextmanager
        async def guard():
            yield

        scope = dict(mgr=types.SimpleNamespace(_sessions=self.sessions), get_swap_pool=lambda: self.pool,
            control_images=self.images, torch=self.torch, gpu_execution_guard=guard, Path=Path,
            time=time, observer=types.SimpleNamespace(snapshot=lambda: {}), executions=self.executions)
        exec(compile(ast.Module(body=functions, type_ignores=[]), public_fleet.__file__, 'exec'), scope)
        self.diagnostic = scope['diagnostic']

    def __enter__(self):
        self.stack = ExitStack()
        self.executor = self.stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.stack.enter_context(patch.dict(sys.modules, self.modules))
        self.stack.enter_context(patch.object(public_fleet, 'Client', lambda *args, **kwargs: self))
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    async def initialize(self, **kwargs):
        return {'status': 'success'}

    def release(self, sid):
        mapping = self.mappings.pop(sid, None)
        return mapping.size_bytes if mapping is not None else 0

    async def close_session(self, sid):
        self.calls.append(('close', sid))
        session = self.sessions.pop(sid, None)
        mapping = self.mappings.pop(sid, None)
        if session is not None:
            data = session.kv_cache if session.kv_cache is not None else mapping.cpu_data if mapping else None
            self.closed_images[sid] = signature(data) if data is not None else None
        return {'status': 'success'}

    async def execute_model(self, model, inputs, hints, return_metrics):
        sid = hints['session_id']
        self.calls.append(('generate', sid))
        session = self.sessions.get(sid)
        if session is not None and session.is_swapped:
            if sid not in self.mappings:
                raise RuntimeError('KV_RESTORE_FAILED: no host mapping')
            await self.phase('COMPUTE', sid)
        prefix = session.kv_cache[0][0].values if session is not None else []
        self.sessions[sid] = types.SimpleNamespace(
            kv_cache=cache(prefix + list(inputs['input_ids'][0]) + [30]), is_swapped=False)
        self.executions.append({'id': sid, 'success': True})
        return object(), {'generation': {'generated_ids': [30, 31]}}

    async def phase(self, phase, session_id):
        self.calls.append((phase, session_id))
        if phase == 'IO_WAIT' and session_id == self.failed_park:
            return False
        session = self.sessions[session_id]
        if phase == 'IO_WAIT':
            data = copy.deepcopy(session.kv_cache)
            self.mappings[session_id] = types.SimpleNamespace(cpu_data=data, size_bytes=signature(data)['nbytes'])
            session.kv_cache, session.is_swapped = None, True
        else:
            session.kv_cache = copy.deepcopy(self.mappings.pop(session_id).cpu_data)
            session.is_swapped = False
        return True

    def send(self, command):
        self.command = command
        self.calls.append((command['op'], command.get('id')))

    def recv(self):
        command = self.command
        if command['op'] == 'stop':
            self.stopped = True
            return {'ok': True}
        if command['op'] == self.fail_op:
            return {'ok': False, 'error': 'injected observer failure: ' + self.fail_op}
        try:
            # The real observer serves a separate event loop while the client
            # blocks on recv. No nested asyncio.run in the client's own thread.
            value = self.executor.submit(asyncio.run, self.diagnostic(command)).result(timeout=3)
            return {'ok': True, 'result': value}
        except BaseException as exc:
            return {'ok': False, 'error': repr(exc)}

    def close(self):
        self.connection_closed = True

    def run(self):
        asyncio.run(public_fleet.client(self.out, self.refdir, 'djinn_park', True))

    def read(self, name):
        return json.loads((self.out / name).read_text())


class PublicControlsTests(unittest.TestCase):
    def test_completed_session_closes_before_next_restore(self):
        with tempfile.TemporaryDirectory(prefix='r9s-close-order-cpu-') as temp, MockPublic(Path(temp)) as mock:
            mock.run()
            ids = [case['id'] for case in mock.reference['fixture']['rows']]
            for index, sid in enumerate(ids):
                restores = [i for i, call in enumerate(mock.calls) if call == ('COMPUTE', sid)]
                generations = [i for i, call in enumerate(mock.calls) if call == ('generate', sid)]
                closes = [i for i, call in enumerate(mock.calls) if call == ('close', sid)]
                self.assertEqual(len(restores), 1)
                self.assertEqual(len(generations), 2)
                self.assertEqual(len(closes), 1)
                self.assertLess(restores[0], generations[1])
                self.assertLess(generations[1], closes[0])
                if index + 1 < len(ids):
                    self.assertLess(closes[0], mock.calls.index(('COMPUTE', ids[index + 1])))

    def test_real_loop_positive_phases_injection_placement_and_cleanup(self):
        with tempfile.TemporaryDirectory(prefix='r9s-public-cpu-') as temp, MockPublic(Path(temp)) as mock:
            mock.run()
            report = mock.read('integrity.json')
            self.assertTrue(reduce_integrity(report)['qualified'])
            self.assertTrue(mock.read('client_report.json')['completed'])
            for case in mock.reference['fixture']['rows']:
                records = {row['phase']: row for row in report['records'] if row['id'] == case['id']}
                self.assertEqual({phase: row['placement'] for phase, row in records.items()}, {
                    'resident_before_park': 'device', 'host_after_park': 'host', 'resident_after_restore': 'device'})
                self.assertEqual(len({row['signature']['sha256'] for row in records.values()}), 1)
                self.assertTrue(all(row['cache_len'] == len(case['prompt_ids']) + 1 for row in records.values()))
                restored = mock.calls.index(('COMPUTE', case['id']))
                self.assertEqual(mock.calls[restored + 1:restored + 3],
                                 [('fingerprint', case['id']), ('generate', case['id'])])
            controls = {row['kind']: row for row in report['controls']}
            wrong = controls['wrong_owner']
            self.assertEqual(wrong['observed']['signature'], wrong['source_signature'])
            self.assertEqual(mock.closed_images[wrong['injected_source_id']], wrong['source_signature'])
            self.assertNotEqual(wrong['observed']['signature'], wrong['expected']['signature'])
            for op, kind in [('replace_host', 'wrong_owner'), ('poison_host', 'finite_corruption'),
                             ('apply_snapshot', 'stale_image')]:
                sid = controls[kind]['id']
                injected = mock.calls.index((op, sid))
                self.assertEqual(mock.calls[injected + 1:injected + 3], [('COMPUTE', sid), ('fingerprint', sid)])
            stale = controls['stale_image']
            self.assertEqual(stale['observed']['signature'], stale['older_image']['signature'])
            self.assertLess(stale['observed']['cache_len'], stale['expected']['cache_len'])
            self.assertEqual(len(report['control_closes']), 4)
            self.assertEqual(report['snapshot_cleanup'], {'remaining_snapshot_ids': []})
            self.assertEqual((mock.sessions, mock.mappings, mock.images), ({}, {}, {}))
            self.assertTrue(mock.stopped and mock.connection_closed)

    def test_actual_diagnostic_discard_does_not_require_closed_session(self):
        with tempfile.TemporaryDirectory(prefix='r9s-discard-cpu-') as temp, MockPublic(Path(temp)) as mock:
            sid = 'r9r-control-stale-image'
            mock.sessions[sid] = types.SimpleNamespace(kv_cache=None, is_swapped=True)
            mock.mappings[sid] = types.SimpleNamespace(cpu_data=cache([10, 11]), size_bytes=8)
            asyncio.run(mock.diagnostic({'op': 'snapshot_host', 'id': sid}))
            asyncio.run(mock.close_session(sid))
            self.assertNotIn(sid, mock.sessions)
            result = asyncio.run(mock.diagnostic({'op': 'discard_snapshot', 'id': sid}))
            self.assertEqual(result, {'remaining_snapshot_ids': []})

    def test_mutations_refuse_noncontrol_targets_and_unsafe_sources(self):
        with tempfile.TemporaryDirectory(prefix='r9s-target-cpu-') as temp, MockPublic(Path(temp)) as mock:
            for op in ('drop', 'replace_host', 'poison_host', 'snapshot_host', 'apply_snapshot', 'discard_snapshot'):
                with self.subTest(op=op), self.assertRaisesRegex(ValueError, 'disposable'):
                    asyncio.run(mock.diagnostic({'op': op, 'id': 'r9r-s000', 'source_id': 'r9r-control-other'}))
            sid = 'r9r-control-target'
            mock.sessions[sid] = types.SimpleNamespace(kv_cache=None, is_swapped=True)
            mock.mappings[sid] = types.SimpleNamespace(cpu_data=cache([10, 11]), size_bytes=8)
            before = signature(mock.mappings[sid].cpu_data)
            for source in ('r9r-s000', sid):
                with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'different disposable'):
                    asyncio.run(mock.diagnostic({'op': 'replace_host', 'id': sid, 'source_id': source}))
            self.assertEqual(signature(mock.mappings[sid].cpu_data), before)

    def test_observer_faults_preserve_partial_failure_and_request_worker_stop(self):
        for op in ('replace_host', 'poison_host', 'snapshot_host', 'apply_snapshot', 'discard_snapshot'):
            with self.subTest(op=op), tempfile.TemporaryDirectory(prefix='r9s-observer-fail-cpu-') as temp, \
                    MockPublic(Path(temp), fail_op=op) as mock:
                with self.assertRaisesRegex(RuntimeError, 'injected observer failure'):
                    mock.run()
                report = mock.read('client_report.json')
                self.assertNotIn('completed', report)
                self.assertIn(op, report['failure'])
                self.assertEqual(len(report['rows']), 4)
                self.assertIsNone(mock.read('integrity.json')['snapshot_cleanup'])
                failed = next(i for i, call in enumerate(mock.calls) if call[0] == op)
                self.assertEqual(mock.calls[failed + 1:], [('stop', None)])
                self.assertTrue(mock.stopped and mock.connection_closed)

    def test_refused_control_park_cannot_inject_device_state(self):
        sid = 'r9r-control-wrong-owner-target'
        with tempfile.TemporaryDirectory(prefix='r9s-park-fail-cpu-') as temp, \
                MockPublic(Path(temp), failed_park=sid) as mock:
            with self.assertRaisesRegex(RuntimeError, 'setup/park failed'):
                mock.run()
            self.assertFalse(any(call[0] == 'replace_host' for call in mock.calls))
            self.assertFalse(mock.read('integrity.json')['controls'])
            self.assertTrue(mock.stopped and mock.connection_closed)

    def test_cli_passes_integrity_to_client_and_refuses_resident(self):
        call = AsyncMock()
        with patch.object(public_fleet, 'client', call), patch.object(sys, 'argv',
                ['public_fleet.py', 'client', '--out', '/cpu-only', '--reference', '/reference', '--integrity']):
            public_fleet.main()
        call.assert_awaited_once_with(Path('/cpu-only'), Path('/reference'), 'djinn_park', True)
        with patch.object(public_fleet, 'client', AsyncMock()) as call, patch.object(sys, 'argv',
                ['public_fleet.py', 'client', '--out', '/cpu-only', '--reference', '/reference',
                 '--arm', 'djinn_resident', '--integrity']), patch('sys.stderr', io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                public_fleet.main()
        self.assertEqual(error.exception.code, 2)
        call.assert_not_called()

    def test_run_cli_wiring_fixture_binding_and_cleanup_gate(self):
        for failure in (None, 'offered_fixture_binding', 'control_closes_succeeded', 'snapshot_references_released'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory(prefix='r9s-cli-cpu-') as temp, \
                    MockPublic(Path(temp)) as mock:
                mock.run()
                evidence = mock.read('integrity.json')
                if failure == 'offered_fixture_binding':
                    evidence['expected'].reverse()
                elif failure == 'control_closes_succeeded':
                    evidence['control_closes']['r9r-control-finite-corruption']['status'] = 'error'
                elif failure == 'snapshot_references_released':
                    evidence['snapshot_cleanup'] = {'remaining_snapshot_ids': ['r9r-control-stale-image']}
                observations = mock.read('observations.json')
                mock.out = mock.out / 'cli'
                mock.out.mkdir()
                public_fleet.write_json(mock.out / 'integrity.json', evidence)
                public_fleet.write_json(mock.out / 'observations.json', observations)
                # Output-value reduction is covered elsewhere; bypass tensor I/O
                # so this runs the real CLI's integrity binding and final verdict.
                public_fleet.write_json(mock.out / 'client_report.json', {'rows': []})
                child = types.SimpleNamespace(returncode=0, poll=lambda: 0, wait=lambda **kwargs: 0)
                commands = []

                def popen(command, **kwargs):
                    commands.append((command, kwargs))
                    public_fleet.write_json(mock.out / 'ready.json', {})
                    return child

                def run(command, **kwargs):
                    commands.append((command, kwargs))
                    return types.SimpleNamespace(returncode=0)

                argv = ['public_fleet.py', 'run', '--out', str(mock.out), '--reference', str(mock.refdir), '--integrity']
                with patch.object(sys, 'argv', argv), patch.object(public_fleet, 'verify'), \
                        patch.object(public_fleet.socket, 'socket'), patch.object(public_fleet, 'capture', lambda out: out), \
                        patch.object(public_fleet, 'seal'), patch.object(public_fleet.subprocess, 'Popen', popen), \
                        patch.object(public_fleet.subprocess, 'run', run), \
                        patch.object(public_fleet, 'reduce_qualification', return_value={
                            'qualified': True, 'lifecycle_qualified': True}), redirect_stdout(io.StringIO()):
                    code = public_fleet.main()
                result = mock.read('reduction.json')
                self.assertEqual(code, 0 if failure is None else 2)
                self.assertEqual(result['qualified'], failure is None)
                self.assertEqual(result['lifecycle_qualified'], failure is None)
                self.assertTrue(mock.read('protocol.json')['byte_integrity_controls'])
                self.assertEqual([command[2] for command, _ in commands], ['worker', 'client'])
                self.assertTrue(all('--integrity' in command for command, _ in commands))
                self.assertEqual(commands[1][1]['env']['CUDA_VISIBLE_DEVICES'], '')
                if failure:
                    self.assertFalse(result['integrity'][failure])


if __name__ == '__main__':
    unittest.main()
