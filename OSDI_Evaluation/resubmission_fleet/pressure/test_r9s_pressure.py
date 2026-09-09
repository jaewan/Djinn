"""CPU scheduler-policy and actual-history reduction controls; no GPU launch."""
import copy
from contextlib import chdir
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import r9s_pressure as pressure
from fleet_common import verify
from r9s_incumbent import CACHE_METRICS, counter_delta, engine_config
from test_r9s_histories import incumbent_example


def timed_example():
    fixture, report = incumbent_example(mode='timed')
    ready = report['server_info']
    ready.update(dtype='float16', config=engine_config(), resolved={
        'enforce_eager': False, 'kv_connector': 'LMCacheMPConnector', 'max_num_seqs': 80,
        'max_num_batched_tokens': 8192, 'kv_cache_dtype': 'auto',
        'compilation_config': "{'mode': <CompilationMode.VLLM_COMPILE: 3>, 'backend': 'inductor', CUDAGraphMode.FULL_AND_PIECEWISE}"})
    report.update(reset_attempts=[], cohort_s=4., phase_observations={})
    events = []
    for phase, visit in [('visit0', 0), ('visit1', 1)]:
        rows = [r for r in report['rows'] if r['phase'] == phase]
        for row in rows:
            row.update(batch_submitted_at=10. + visit * 2, batch_response_at=11. + visit * 2)
        before = {'metrics': [{'name': key, 'value': 0} for key in CACHE_METRICS]}
        after = copy.deepcopy(before)
        observation = dict(before=before, after=after, batch_s=1.,
                           counter_delta=counter_delta(before['metrics'], after['metrics']))
        report['phase_observations'][phase] = observation
        events += [dict(kind='phase_submitted', phase=phase, visit=visit,
                        requests=[{'id': r['id'], 'prompt_ids': r['submitted_prompt_ids']} for r in rows], skipped=[]),
                   dict(kind='phase_response', phase=phase, rows=rows, batch_s=1.),
                   dict(kind='phase_observations', phase=phase, **observation)]
    return fixture, report, ready, events


class PressureTests(unittest.TestCase):
    def test_relative_destination_is_repo_relative_and_canonical(self):
        with tempfile.TemporaryDirectory(prefix='r9s-relative-path-') as temporary:
            root, caller = (Path(temporary) / name for name in ('repo', 'caller'))
            root.mkdir()
            caller.mkdir()
            with chdir(caller), patch.object(pressure, 'REPO', root), \
                 patch.object(pressure, 'check_gate', return_value='a' * 64), \
                 patch.object(pressure, 'source_freeze', return_value=({}, {})), \
                 patch.object(pressure, 'run_process') as run:
                self.assertEqual(pressure.execute(Path('gate'), Path('prepared')), 0)
                run.assert_not_called()
            self.assertTrue((root / 'prepared/protocol.json').is_file())
            self.assertFalse((caller / 'prepared').exists())
            verify(root / 'prepared')

    def test_launcher_reduces_raw_safety_receipt_not_only_process_exit(self):
        for mutation in ('none', 'child_returncode', 'foreign_gpu', 'missing_host_counter', 'command'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory(prefix='r9s-launch-bind-') as temporary:
                out = Path(temporary)
                (out / 'logs').mkdir()
                destination = out / 'acquisition'
                invocation = ['/cpu-only.py', '--out', str(destination)]
                command = [str(pressure.PYTHON), '-B', *invocation]
                status = {'command': command, 'returncode': 0, 'failure': None, 'elapsed_s': 1.,
                          'final_gpu_census': [], 'owned_process_cleanup': {'after': []},
                          'host_rss_gib_ceiling': 96, 'min_available_gib': 8}
                sample = {'elapsed_s': .5, 'foreign': [], 'processes': [],
                          'host': {'rss_sum_bytes': 100, 'host_mem_available_bytes': 20 * 2**30}}
                if mutation == 'child_returncode':
                    status['returncode'] = 1
                elif mutation == 'foreign_gpu':
                    sample['foreign'] = [{'pid': 1234}]
                elif mutation == 'missing_host_counter':
                    sample['host'].pop('rss_sum_bytes')
                elif mutation == 'command':
                    status['command'] = command + ['--different']
                (out / 'logs/test.census.jsonl').write_text(json.dumps(sample) + '\n')
                with patch.object(pressure, 'run_process', return_value=0) as runner, \
                     patch.object(pressure, 'verify'), \
                     patch.object(pressure, 'read', side_effect=lambda path: status if str(path).endswith('.status.json') else {'invocation': invocation}):
                    if mutation == 'none':
                        pressure.launch(out, 'test', invocation, {}, True)
                    else:
                        with self.assertRaises(ValueError):
                            pressure.launch(out, 'test', invocation, {}, True)
                    self.assertIn('--host-rss-gib', runner.call_args[0][0])
                    self.assertTrue((out / 'events.jsonl').exists())

    def test_full_prescribed_matrix_and_rotated_orders(self):
        cells = pressure.matrix()
        self.assertEqual(len(cells), 36)
        self.assertEqual(sum(c['n'] for c in cells), 1584)
        self.assertEqual(len({tuple(c.values()) for c in cells}), 36)
        for block, first in enumerate(['djinn_resident', 'djinn_park', 'incumbent_lmcache']):
            rows = [c for c in cells if c['block'] == block]
            for index in range(0, 12, 3):
                self.assertEqual(rows[index]['arm'], first)
                self.assertEqual({r['arm'] for r in rows[index:index + 3]},
                                 {'djinn_resident', 'djinn_park', 'incumbent_lmcache'})

    def test_failed_gate_never_launches_and_preserves_failure(self):
        with tempfile.TemporaryDirectory(prefix='r9s-pressure-gate-') as temporary:
            out = Path(temporary) / 'capture'
            with patch.object(pressure, 'check_gate', side_effect=ValueError('unqualified workload')), \
                 patch.object(pressure, 'run_process') as run:
                with self.assertRaisesRegex(ValueError, 'unqualified workload'):
                    pressure.execute(Path('/nonexistent-gate'), out, True)
                run.assert_not_called()
            verify(out)
            report = json.loads((out / 'failure.json').read_text())
            self.assertEqual(report['attempted_cells'], [])
            self.assertEqual(len(report['unexecuted_cells']), 36)

    def test_default_prepares_only_even_with_passing_gate(self):
        with tempfile.TemporaryDirectory(prefix='r9s-pressure-prepare-') as temporary:
            out = Path(temporary) / 'capture'
            with patch.object(pressure, 'check_gate', return_value='a' * 64), \
                 patch.object(pressure, 'source_freeze', return_value=({}, {})), \
                 patch.object(pressure, 'run_process') as run:
                self.assertEqual(pressure.execute(Path('/cpu-only-gate'), out), 0)
                run.assert_not_called()
            verify(out)
            self.assertEqual(json.loads((out / 'preflight.json').read_text())['gpu_workers_launched'], 0)

    def test_actual_timed_policy_and_lineage(self):
        self.assertEqual(len(pressure.baseline_timed_gate(*timed_example())['rows']), 2)
        changes = {
            'eager': lambda f, r, a, e: a['resolved'].update(enforce_eager=True),
            'batch1': lambda f, r, a, e: a['resolved'].update(max_num_seqs=1),
            'wrong connector': lambda f, r, a, e: a['resolved'].update(kv_connector=None),
            'compile disabled': lambda f, r, a, e: a['resolved'].update(compilation_config='disabled'),
            'timed reset': lambda f, r, a, e: r['reset_attempts'].append({'success': True}),
            'logprobs': lambda f, r, a, e: r['rows'][0].update(selected_token_logprobs=[]),
            'missing phase': lambda f, r, a, e: r['phase_observations'].pop('visit1'),
            'lost journal': lambda f, r, a, e: e.pop(),
            'changed prompt': lambda f, r, a, e: r['rows'][-1]['submitted_prompt_ids'].pop(),
            'bad timing': lambda f, r, a, e: r.update(cohort_s=.5),
            'nonfinite timing': lambda f, r, a, e: r.update(cohort_s=float('nan')),
            'returned before submitted': lambda f, r, a, e: r['rows'][0].update(batch_response_at=0),
            'failure journal': lambda f, r, a, e: e.append({'kind': 'protocol_failure'}),
        }
        for name, mutate in changes.items():
            with self.subTest(name=name):
                values = timed_example()
                mutate(*values)
                with self.assertRaises((ValueError, KeyError)):
                    pressure.baseline_timed_gate(*values)


if __name__ == '__main__':
    unittest.main()
