"""CPU-only acquisition/reducer discrimination; no model or CUDA imports."""
import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fleet_common import (G, KV_BYTES_PER_TOKEN, boundary, fixture, identity, reduce_run,
                          reduce_qualification, reduce_pilot, select_reference)
from incumbent_fleet import reduce_incumbent
from public_fleet import kv_hits
from run_bounded import host_sample


class Tokenizer:
    def encode(self, text, **kwargs):
        return [ord(c) for c in text]


def example():
    fx = fixture(2, 512, Tokenizer())
    reference = {'schema': 'r9r-reference/1', 'fixture': fx, 'rows': [], 'native_controls_agree': True}
    report = {'arm': 'djinn_park', 'fixture_sha256': identity(fx), 'rows': [], 'close': {},
              'client_visible_gpus': 0, 'client_cuda_initialized': False}
    observations = {'final': {'sessions': {}, 'host_mappings': {}}}
    for v in range(2):
        for case in fx['rows']:
            sid = case['id']
            full = case['prompt_ids'] if v == 0 else boundary(case['prompt_ids'], [7, 8], case['tool_ids'])['full_prompt']
            reference['rows'].append({'id': sid, 'visit': v, 'prompt_ids': full, 'generated_ids': [7, 8]})
            report['rows'].append({'id': sid, 'visit': v, 'full_prompt_ids': full, 'generated_ids': [7, 8],
                                   'kv_scan_complete': True, 'kv_hits': [], 'phase_ack': True})
            observations[f'{sid}:v{v}:resident'] = {'sessions': {sid: {'cache_len': len(full) + G - 1}}, 'cuda_allocated': 1000}
            observations[f'{sid}:park'] = {'sessions': {sid: {'kv_resident': False}},
                'host_mappings': {sid: (512 + G - 1) * KV_BYTES_PER_TOKEN}, 'cuda_allocated': 999}
            report['close'][sid] = {'status': 'success'}
    return report, reference, observations


def cached_reference(reference):
    """A complete CPU fixture for the separate repeated-cached policy."""
    result = copy.deepcopy(reference)
    result.update(schema='r9s-cached-reference/1', fixture_sha256=identity(result['fixture']))
    result.pop('native_controls_agree', None)
    for row in result['rows']:
        row.update(repeat_generated_ids=list(row['generated_ids']), repeat_full_logits_exact=True,
            finite=True, repeat_prompt_identity=True, repeat_cache_boundary_identity=True,
            observed_cache_length=len(row['prompt_ids']) + G - 1,
            logical_prefix_sha256=identity(row['prompt_ids'] + row['generated_ids'][:-1]))
    return result


class FleetTests(unittest.TestCase):
    def test_fixture_lengths_and_identity(self):
        for context in (512, 8192):
            fx = fixture(80, context, Tokenizer())
            self.assertEqual(len({identity(r['prompt_ids']) for r in fx['rows']}), 80)
            self.assertTrue(all(len(r['prompt_ids']) == context and len(r['tool_ids']) == 8 for r in fx['rows']))
            self.assertEqual(fx, fixture(80, context, Tokenizer()))

    def test_boundary(self):
        b = boundary([1, 2, 3], [4, 5], [6, 7])
        self.assertEqual(b, {'cached_length': 4, 'suffix': [5, 6, 7], 'full_prompt': [1, 2, 3, 4, 5, 6, 7]})
        with self.assertRaises(ValueError):
            boundary([1], [], [2])

    def test_valid_control(self):
        self.assertTrue(reduce_run(*example())['qualified'])

    def test_mutations(self):
        mutations = {
            'wrong output': lambda r, o: r['rows'][2].update(generated_ids=[99, 88]),
            'empty output': lambda r, o: r['rows'][2].update(generated_ids=[]),
            'missing visit': lambda r, o: r['rows'].pop(),
            'duplicate visit': lambda r, o: r['rows'].append(copy.deepcopy(r['rows'][0])),
            'wrong owner': lambda r, o: r['rows'][0].update(id='foreign'),
            'different prompt': lambda r, o: r['rows'][0].update(full_prompt_ids=[1]),
            'failed close': lambda r, o: r['close']['r9r-s000'].update(status='error'),
            'missing close': lambda r, o: r['close'].pop('r9r-s000'),
            'KV payload': lambda r, o: r['rows'][0].update(kv_hits=['/past_key_values']),
            'unscanned payload': lambda r, o: r['rows'][0].pop('kv_scan_complete'),
            'fake backing': lambda r, o: o['r9r-s000:park']['host_mappings'].update({'r9r-s000': 0}),
            'no reclamation': lambda r, o: o['r9r-s000:park'].update(cuda_allocated=1000),
            'wrong cache boundary': lambda r, o: o['r9r-s000:v1:resident']['sessions']['r9r-s000'].update(cache_len=512),
            'unobserved final': lambda r, o: o.pop('final'),
            'close residue': lambda r, o: o['final']['sessions'].update({'r9r-s000': {}}),
            'failed phase': lambda r, o: r['rows'][0].update(phase_ack=False),
            'client CUDA': lambda r, o: r.update(client_visible_gpus=1),
            'wrong fixture': lambda r, o: r.update(fixture_sha256='bad'),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                r, ref, obs = example()
                mutate(r, obs)
                self.assertFalse(reduce_run(r, ref, obs)['qualified'])

    def test_deep_payload(self):
        value = {'past_key_values': [1]}
        for _ in range(20):
            value = {'nested': [value]}
        self.assertEqual(len(kv_hits(value)), 1)
        self.assertFalse(kv_hits({'logits': [1, 2], 'generation': {'generated_ids': [3]}}))

    def test_final_response_cleanup_cannot_be_an_ack_only(self):
        r, ref, obs = example()
        r['lifetime_policy'] = 'close_after_final_response'
        for case in ref['fixture']['rows']:
            obs[case['id'] + ':closed'] = {'sessions': {}, 'host_mappings': {}}
        self.assertTrue(reduce_run(r, ref, obs)['qualified'])
        sid = ref['fixture']['rows'][0]['id']
        for field in ('sessions', 'host_mappings'):
            with self.subTest(field=field):
                bad = copy.deepcopy(obs)
                bad[sid + ':closed'][field][sid] = 1
                self.assertFalse(reduce_run(r, ref, bad)['qualified'])
                del bad[sid + ':closed'][field]
                self.assertFalse(reduce_run(r, ref, bad)['qualified'])

    def test_correct_sessions_require_correct_outputs(self):
        r, ref, obs = example()
        self.assertEqual(reduce_run(r, ref, obs)['complete_correct_sessions'], 2)
        r['rows'][2]['generated_ids'] = [9, 10]
        self.assertEqual(reduce_run(r, ref, obs)['complete_correct_sessions'], 1)

    def test_qualification_control_mutations(self):
        r, ref, obs = example()
        r['controls'] = [
            {'kind': kind, 'correct_cache_len': 523, 'observed_cache_len': 523 + delta,
             'resumed': {'generated_ids': [1, 2]}, 'close': {'status': 'success'}}
            for kind, delta in [('omit', -1), ('duplicate', 1)]] + [
            {'kind': 'missing_backing', 'removed': {'released_bytes': 100},
             'resumed': {'error': 'KV_RESTORE_FAILED', 'generated_ids': []},
             'execution_count_before': 5, 'execution_count_after': 5, 'close': {'status': 'success'}}]
        comparisons = [{'id': x['id'], 'visit': x['visit'], 'exact': True} for x in ref['rows']]
        self.assertTrue(reduce_qualification(r, ref, obs, comparisons)['lifecycle_qualified'])
        mutations = {
            'wrong tensor': lambda r, o, c: c[0].update(exact=False),
            'missing tensor': lambda r, o, c: c.pop(),
            'duplicate tensor': lambda r, o, c: c.append(dict(c[0])),
            'missing control': lambda r, o, c: r['controls'].pop(),
            'duplicate control': lambda r, o, c: r['controls'].append(dict(r['controls'][0])),
            'wrong boundary': lambda r, o, c: r['controls'][0].update(observed_cache_len=523),
            'control did not generate': lambda r, o, c: r['controls'][0]['resumed'].update(generated_ids=[]),
            'failed control close': lambda r, o, c: r['controls'][1]['close'].update(status='error'),
            'no backing removed': lambda r, o, c: r['controls'][2]['removed'].update(released_bytes=0),
            'untyped refusal': lambda r, o, c: r['controls'][2]['resumed'].update(error='random timeout'),
            'generated on failure': lambda r, o, c: r['controls'][2]['resumed'].update(generated_ids=[1, 2]),
            'executed on failure': lambda r, o, c: r['controls'][2].update(execution_count_after=6),
            'no execution observation': lambda r, o, c: [r['controls'][2].pop(k) for k in ('execution_count_before', 'execution_count_after')],
            'control residue': lambda r, o, c: o['final']['host_mappings'].update({'r9r-control-omit': 100}),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                rr, oo, cc = copy.deepcopy((r, obs, comparisons))
                mutate(rr, oo, cc)
                self.assertFalse(reduce_qualification(rr, ref, oo, cc)['lifecycle_qualified'])

    def test_incumbent_mutations(self):
        _, ref, _ = example()
        r = {'fixture_sha256': identity(ref['fixture']), 'client_visible_gpus': 0,
             'client_cuda_initialized': False, 'server_info': {'dtype': 'float16'},
             'reset_attempts': [{'success': True}], 'shutdown_ack': True,
             'external_metrics_before': [{'name': 'vllm:external_prefix_cache_hits', 'value': 0}],
             'external_metrics_after': [{'name': 'vllm:external_prefix_cache_hits', 'value': 1024}],
             'rows': []}
        for phase in ('initial', 'gpu_hit', 'external_restore'):
            v = int(phase == 'external_restore')
            r['rows'].extend(dict(x, phase=phase, num_cached_tokens=511 if phase == 'gpu_hit' else 512)
                             for x in ref['rows'] if x['visit'] == v)
        self.assertTrue(reduce_incumbent(r, ref)['qualified'])
        mutations = {
            'wrong output': lambda r: r['rows'][0].update(generated_ids=[3, 4]),
            'no output': lambda r: r['rows'][0].update(generated_ids=[]),
            'missing response': lambda r: r['rows'].pop(),
            'duplicate response': lambda r: r['rows'].append(dict(r['rows'][0])),
            'wrong prompt': lambda r: r['rows'][0].update(prompt_ids=[1]),
            'wrong precision': lambda r: r['server_info'].update(dtype='bfloat16'),
            'GPU client': lambda r: r.update(client_visible_gpus=1),
            'reset failed': lambda r: r['reset_attempts'][0].update(success=False),
            'resident only': lambda r: r['external_metrics_after'][0].update(value=0),
            'missing metrics': lambda r: r.pop('external_metrics_before'),
            'duplicate metrics': lambda r: r['external_metrics_after'].append(dict(r['external_metrics_after'][0])),
            'wrong cache prefix': lambda r: r['rows'][-1].update(num_cached_tokens=0),
            'retained request recomputed': lambda r: r['rows'][2].update(num_cached_tokens=0),
            'shutdown failed': lambda r: r.update(shutdown_ack=False),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                rr = copy.deepcopy(r)
                mutate(rr)
                self.assertFalse(reduce_incumbent(rr, ref)['qualified'])

    def test_pilot_accounting_mutations(self):
        from test_pilot_safety import pilot_example
        r, ref = pilot_example()
        reduced = reduce_pilot(r, ref)
        self.assertTrue(reduced['valid_capture'])
        self.assertEqual(reduced['complete_correct_sessions'], 2)
        for name, change in {
            'wrong output': lambda r: r['rows'][2].update(generated_ids=[9, 10]),
            'missing visit': lambda r: r['rows'].pop(),
            'duplicate visit': lambda r: r['rows'].append(dict(r['rows'][0])),
            'fake parking': lambda r: r['observations']['round0']['host_mappings'].update({'r9r-s000': 0}),
            'failed cleanup': lambda r: r['close']['r9r-s001'].update(status='error'),
            'wrong fixture': lambda r: r.update(fixture_sha256='wrong'),
        }.items():
            with self.subTest(name=name):
                rr = copy.deepcopy(r)
                change(rr)
                self.assertFalse(reduce_pilot(rr, ref)['valid_capture'])
        # A declared capacity refusal remains in the denominator. It is not a
        # wrong-output success, nor automatically an invalid acquisition.
        r['rows'][2].pop('generated_ids')
        r['rows'][2].update(response_received=False, attempted=False, error='CUDA out of memory')
        reduced = reduce_pilot(r, ref)
        self.assertTrue(reduced['valid_capture'])
        self.assertEqual(reduced['offered_sessions'], 2)
        self.assertEqual(reduced['complete_correct_sessions'], 1)
        self.assertFalse(reduced['all_outputs_correct'])

    def test_reducers_accept_new_reference_without_relabeling_legacy_failure(self):
        from test_pilot_safety import pilot_example
        report, legacy, observations = example()
        pilot, _ = pilot_example()
        new = cached_reference(legacy)
        self.assertTrue(reduce_run(report, new, observations)['qualified'])
        result = reduce_pilot(pilot, new)
        self.assertTrue(result['valid_capture'])
        self.assertEqual(result['reference_schema'], 'r9s-cached-reference/1')
        self.assertNotIn('native_controls_agree', result['checks'])
        for schema, agree in [('r9r-reference/1', False), ('unknown', True), (None, True)]:
            with self.subTest(schema=schema, native_controls_agree=agree):
                bad = copy.deepcopy(legacy)
                bad.update(schema=schema, native_controls_agree=agree, qualified=True)
                self.assertFalse(reduce_run(report, bad, observations)['checks']['reference_complete'])
                self.assertFalse(reduce_pilot(pilot, bad)['checks']['reference_policy_qualified'])
        bad = copy.deepcopy(new)
        bad.update(native_controls_agree=True, qualified=True)
        bad['rows'][0]['repeat_full_logits_exact'] = False
        self.assertFalse(reduce_run(report, bad, observations)['checks']['reference_complete'])
        self.assertFalse(reduce_pilot(pilot, bad)['checks']['reference_policy_qualified'])

    def test_pilot_reference_gate_runs_before_any_client_or_worker(self):
        import pilot_fleet
        fx = fixture(8, 512, Tokenizer())
        legacy = {'schema': 'r9r-reference/1', 'fixture': fx, 'native_controls_agree': False,
            'rows': [{'id': case['id'], 'visit': v, 'generated_ids': [7, 8],
                      'prompt_ids': case['prompt_ids'] if not v else boundary(case['prompt_ids'], [7, 8], case['tool_ids'])['full_prompt']}
                     for case in fx['rows'] for v in range(2)]}
        with tempfile.TemporaryDirectory(prefix='r9s-reference-gate-') as temp:
            out = Path(temp)
            path = out / 'reference.json'
            argv = ['pilot_fleet.py', 'incumbent_client', '--out', str(out), '--reference', str(out), '--n', '8', '--arm', 'incumbent']
            with patch.object(sys, 'argv', argv), patch.object(pilot_fleet, 'incumbent_client', return_value=0) as client:
                path.write_text(json.dumps(legacy))
                with self.assertRaisesRegex(ValueError, 'reference policy did not qualify'):
                    pilot_fleet.main()
                client.assert_not_called()
                path.write_text(json.dumps(cached_reference(legacy)))
                self.assertEqual(pilot_fleet.main(), 0)
                client.assert_called_once()

    def test_reference_import_orders_remain_cpu_only(self):
        folder = Path(__file__).resolve().parent
        orders = [('r9s_reference', 'fleet_common', 'pilot_fleet'),
                  ('fleet_common', 'pilot_fleet', 'r9s_reference')]
        for order in orders:
            with self.subTest(order=order):
                code = ('import sys\nfor name in sys.argv[1:]: __import__(name)\n'
                        'assert "torch" not in sys.modules\nassert "transformers" not in sys.modules\n')
                subprocess.run([sys.executable, '-B', '-c', code, *order], cwd=folder,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1'), check=True, timeout=10)

    def test_reference_subset_not_outcome_selection(self):
        _, ref, _ = example()
        ref['fixture'] = fixture(80, 512, Tokenizer())
        ref['rows'] = [{'id': c['id'], 'visit': v, 'generated_ids': [1, 2]}
                       for c in ref['fixture']['rows'] for v in range(2)]
        selected = select_reference(ref, 8)
        self.assertEqual(selected['fixture']['n'], 8)
        self.assertEqual(len(selected['rows']), 16)
        self.assertEqual(selected['fixture']['rows'][-1]['id'], 'r9r-s007')
        self.assertEqual(ref['fixture']['n'], 80)
        with self.assertRaises(ValueError):
            select_reference(ref, 7)

    def test_host_samples_group_not_all_processes(self):
        with tempfile.TemporaryDirectory(prefix='r9r-proc-test-') as temp:
            proc = Path(temp)
            (proc / 'meminfo').write_text('MemAvailable: 8192 kB\n')
            for pid, group, rss in [(100, 77, 10), (101, 77, 20), (102, 88, 10000)]:
                folder = proc / str(pid)
                folder.mkdir()
                (folder / 'stat').write_text(f'{pid} (python with spaces) S 1 {group} 0\n')
                (folder / 'status').write_text(f'VmRSS: {rss} kB\nVmHWM: {rss + 100} kB\n')
            sample = host_sample(77, proc)
            self.assertEqual(sample['rss_sum_bytes'], 30 * 1024)
            self.assertEqual(sample['host_mem_available_bytes'], 8192 * 1024)
            self.assertEqual({p['pid'] for p in sample['processes']}, {100, 101})
            (proc / '101/stat').write_text('101 (reaped child) Z 1 77 0\n')
            self.assertEqual({p['pid'] for p in host_sample(77, proc)['processes']}, {100})


if __name__ == '__main__':
    unittest.main()
