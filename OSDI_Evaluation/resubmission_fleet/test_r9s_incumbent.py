"""CPU-only R9-S adapter identity, dependency, and failure-accounting tests."""
import copy
from pathlib import Path
import sys
import socket
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r9s_incumbent import (CACHE_METRICS, counter_delta, engine_config, pack_outputs,
                           phases, run_protocol, sampling_kwargs, validate_fixture, preflight_ports)


def fixture():
    return {'rows': [{'id': 's0', 'prompt_ids': [1, 2, 3], 'tool_ids': [8, 9]},
                     {'id': 's1', 'prompt_ids': [4, 5, 6], 'tool_ids': [10, 11]}]}


def output(prompt, rid='request0', tokens=(12, 13), logprobs=True):
    completion = SimpleNamespace(index=0, token_ids=list(tokens), finish_reason='length', stop_reason=None,
        logprobs=[{token: SimpleNamespace(logprob=-.2, rank=1)} for token in tokens] if logprobs else None)
    return SimpleNamespace(request_id=rid, prompt_token_ids=list(prompt), outputs=[completion],
                           finished=True, num_cached_tokens=0, num_cache_creation_tokens=len(prompt))


class Backend:
    def __init__(self, connector='lmcache', mode='qualification'):
        self.connector, self.mode = connector, mode
        self.values = {name: 0 for name in CACHE_METRICS}
        self.calls, self.batches, self.resets = [], [], 0
        self.fail_batch = None
        self.bad_row_batch = None

    def __call__(self, op, **kwargs):
        self.calls.append(op)
        if op == 'metrics':
            return {'ok': True, 'metrics': [{'name': key, 'value': value} for key, value in self.values.items()]}
        if op == 'reset':
            self.resets += 1
            return {'ok': True, 'success': True}
        requests = kwargs['rows']
        batch = len(self.batches)
        self.batches.append(copy.deepcopy(requests))
        if batch == self.fail_batch:
            raise RuntimeError('simulated engine failure')
        total = sum(len(row['prompt_ids']) for row in requests)
        self.values[CACHE_METRICS[0]] += total
        self.values[CACHE_METRICS[2]] += total
        if batch:
            self.values[CACHE_METRICS[3 if self.resets else 1]] += len(requests)
        results = [output(row['prompt_ids'], rid=f'{batch}-{index}', tokens=(12 + index, 13 + index),
                          logprobs=self.mode == 'qualification') for index, row in enumerate(requests)]
        rows = pack_outputs(requests, results, self.mode == 'qualification')
        if batch == self.bad_row_batch:
            rows[0]['error'] = 'simulated per-row failure'
        return {'ok': True, 'rows': rows}


class IncumbentTests(unittest.TestCase):
    def test_port_preflight_refuses_live_listener_but_accepts_own_time_wait(self):
        with socket.socket() as server, socket.socket() as client:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(('127.0.0.1', 0))
            port = server.getsockname()[1]
            server.listen()
            with self.assertRaisesRegex(OSError, f'preflight port {port}'):
                preflight_ports((port,))
            client.connect(('127.0.0.1', port))
            accepted, _ = server.accept()
            with accepted:
                accepted.shutdown(socket.SHUT_WR)
            self.assertEqual(client.recv(1), b'')
        with socket.socket() as plain:
            with self.assertRaises(OSError) as old:
                plain.bind(('127.0.0.1', port))
            self.assertEqual(old.exception.errno, 98)
        preflight_ports((port,))

    def test_no_gpu_import_and_capable_config(self):
        self.assertNotIn('vllm', sys.modules)
        config = engine_config()
        self.assertFalse(config['enforce_eager'])
        self.assertTrue(config['enable_prefix_caching'])
        self.assertEqual((config['dtype'], config['max_num_seqs'], config['max_num_batched_tokens']), ('float16', 80, 8192))
        self.assertIsNone(config['kv_offloading_size'])
        self.assertEqual(sampling_kwargs('qualification')['logprobs'], 0)
        self.assertIsNone(sampling_kwargs('timed')['logprobs'])

    def test_fixture_rejects_invalid_dependencies(self):
        mutations = [lambda f: f['rows'][1].update(id='s0'),
                     lambda f: f['rows'][0].update(prompt_ids=[True]),
                     lambda f: f['rows'][0].update(tool_ids=[-1]),
                     lambda f: f['rows'][0].update(prompt_ids=[1] * 8448),
                     lambda f: f.update(generated_tokens=3), lambda f: f.update(n=80)]
        for mutation in mutations:
            changed = fixture()
            mutation(changed)
            with self.subTest(fixture=repr(changed)[:120]), self.assertRaises(ValueError):
                validate_fixture(changed)

    def test_engine_identity_and_diagnostics_are_checked(self):
        requests = [{'id': 's0', 'prompt_ids': [1, 2, 3]}]
        valid = output([1, 2, 3])
        self.assertNotIn('error', pack_outputs(requests, [valid], True)[0])
        mutations = [lambda o: setattr(o, 'prompt_token_ids', [9]),
                     lambda o: setattr(o, 'finished', False),
                     lambda o: setattr(o.outputs[0], 'token_ids', [12]),
                     lambda o: setattr(o.outputs[0], 'finish_reason', 'stop'),
                     lambda o: setattr(o.outputs[0], 'logprobs', None),
                     lambda o: setattr(o.outputs[0].logprobs[0][12], 'logprob', float('nan')),
                     lambda o: setattr(o, 'num_cached_tokens', -1)]
        for mutation in mutations:
            changed = copy.deepcopy(valid)
            mutation(changed)
            with self.subTest(mutation=mutation):
                self.assertIn('error', pack_outputs(requests, [changed], True)[0])
        self.assertIn('error', pack_outputs(requests, [], True)[0])
        self.assertIn('error', pack_outputs(requests, [valid, valid], True)[0])
        pair = requests + [{'id': 's1', 'prompt_ids': [1, 2, 3]}]
        self.assertIn('error', pack_outputs(pair, [valid, valid], True)[1])

    def test_qualification_uses_own_history_and_replays_after_reset(self):
        backend, events = Backend(), []
        report = run_protocol(fixture(), 'lmcache', 'qualification', backend, events.append)
        self.assertTrue(report['acquisition_valid'])
        self.assertTrue(report['control_checks_passed'])
        self.assertFalse(report['numerical_qualified'])
        self.assertEqual(backend.resets, 1)
        self.assertEqual(len(report['rows']), 6)
        self.assertEqual(backend.batches[1][0]['prompt_ids'], [1, 2, 3, 12, 13, 8, 9])
        self.assertEqual(backend.batches[1][1]['prompt_ids'], [4, 5, 6, 13, 14, 10, 11])
        self.assertEqual(backend.batches[1], backend.batches[2])
        self.assertEqual(backend.calls, ['metrics', 'generate', 'metrics', 'metrics', 'generate', 'metrics',
                                         'reset', 'metrics', 'generate', 'metrics'])
        self.assertEqual(sum(event['kind'] == 'phase_response' for event in events), 3)

    def test_timed_keeps_all_ready_requests_batched_without_resets(self):
        backend = Backend(mode='timed')
        report = run_protocol(fixture(), 'lmcache', 'timed', backend, lambda event: None)
        self.assertTrue(report['acquisition_valid'])
        self.assertEqual([len(batch) for batch in backend.batches], [2, 2])
        self.assertNotIn('reset', backend.calls)
        self.assertEqual(len(report['rows']), 4)
        self.assertTrue(all('selected_token_logprobs' not in row for row in report['rows']))

    def test_no_offload_does_not_attempt_external_restore(self):
        backend = Backend(connector='none')
        report = run_protocol(fixture(), 'none', 'qualification', backend, lambda event: None)
        self.assertEqual(report['policy'], 'no-offload')
        self.assertTrue(report['control_checks_passed'])
        self.assertEqual(backend.resets, 0)
        self.assertEqual(phases('none', 'qualification'), [('cold', 0), ('retained', 1)])

    def test_zero_reuse_is_legal_only_for_connector_free_workload(self):
        for role in ('calibration', 'confirmation', 'workload', None):
            for connector in ('none', 'lmcache'):
                with self.subTest(role=role, connector=connector):
                    fx = dict(fixture(), fixture_role=role)
                    backend = Backend(connector)
                    def request(op, **kwargs):
                        result = backend(op, **kwargs)
                        if op == 'generate':
                            backend.values[CACHE_METRICS[1]] = 0
                            backend.values[CACHE_METRICS[3]] = 0
                        return result
                    report = run_protocol(fx, connector, 'qualification', request, lambda e: None)
                    allowed = connector == 'none' and role == 'workload'
                    self.assertTrue(report['acquisition_valid'])
                    self.assertEqual(report['completed_session_outputs'], 2)
                    self.assertFalse(report['control_checks']['retained_reuse_observed'])
                    self.assertEqual(report['control_checks_passed'], allowed)
                    self.assertEqual(report['control_policy']['retained_reuse_required'], not allowed)

    def test_engine_failure_keeps_all_offered_work_and_durable_request(self):
        backend, events = Backend(), []
        backend.fail_batch = 1
        report = run_protocol(fixture(), 'lmcache', 'qualification', backend, events.append)
        self.assertFalse(report['acquisition_valid'])
        self.assertEqual(len(report['rows']), 6)
        self.assertEqual(report['offered_sessions'], 2)
        self.assertEqual(report['completed_session_outputs'], 0)
        self.assertEqual(sum(bool(row.get('error')) for row in report['rows']), 4)
        self.assertTrue(any(event['kind'] == 'phase_submitted' and event['phase'] == 'retained' for event in events))

    def test_failed_first_row_is_not_fed_to_dependent_visit(self):
        backend = Backend(mode='timed')
        backend.bad_row_batch = 0
        report = run_protocol(fixture(), 'lmcache', 'timed', backend, lambda event: None)
        self.assertEqual([row['id'] for row in backend.batches[1]], ['s1'])
        skipped = [row for row in report['rows'] if row['id'] == 's0' and row['visit'] == 1]
        self.assertEqual(len(skipped), 1)
        self.assertFalse(skipped[0]['submitted'])
        self.assertFalse(report['acquisition_valid'])
        self.assertEqual(report['completed_session_outputs'], 1)

    def test_client_rejects_mutated_prompt_even_without_worker_error_flag(self):
        backend = Backend(mode='timed')
        def mutate(op, **kwargs):
            reply = backend(op, **kwargs)
            if op == 'generate':
                reply['rows'][0]['full_prompt_ids'] = [99]
            return reply
        report = run_protocol(fixture(), 'lmcache', 'timed', mutate, lambda event: None)
        self.assertFalse(report['acquisition_valid'])
        self.assertIn('client validation', report['rows'][0]['error'])

    def test_counter_observations_reject_missing_duplicate_nan_and_decreases(self):
        valid = [{'name': name, 'value': 2} for name in CACHE_METRICS]
        self.assertTrue(all(value == 0 for value in counter_delta(valid, valid).values()))
        bad = [valid[:-1], valid + [valid[0]], [dict(row, value=float('nan')) for row in valid],
               [dict(row, value=1) for row in valid]]
        for after in bad:
            with self.subTest(after=after), self.assertRaises(ValueError):
                counter_delta(valid, after)


if __name__ == '__main__':
    unittest.main()
