"""Non-vacuity checks for the descriptive reducer, not causal validation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from r9l_attribution import TIMERS, _option, read_json, reduce_matrix, reduce_run


def fixture():
    cohort = [{'id': i, 'split': 'development' if i < 24 else 'confirmation'} for i in range(48)]
    report = {'completed': True, 'client_cuda_initialized': False, 'mode': 'application',
              'arm': 'djinn', 'schedule': 'growing', 'complete_analysis_ms': 500.0,
              'warmup_including_registration_ms': 2.0, 'rows': []}
    for case in cohort:
        row = {'case_id': case['id'], 'split': case['split'], 'elapsed_ms': 10.0,
               'close': {'status': 'success'}, 'outputs': {}}
        for role in ('donor', 'recipient', 'resume'):
            c = {'op': 'capture_heads', 'role': role} if role != 'resume' else {
                'op': 'resume_heads', 'schedule': 'growing' if case['split'] == 'development' else 'fixed'}
            value = {'metrics': {'session_id': 'head-'+str(case['id']), 'continuation': c,
                'executor_time_ms': 2.0, 'duration_ms': 1.0, 'queue_latency_ms': 0.01,
                'timing_breakdown_ms': {key: 0.1 for key in TIMERS}}}
            if role == 'resume': row['outputs']['heads-0' if case['split'] == 'development' else 'confirmation'] = value
            else: row[role] = value
        report['rows'].append(row)
    return cohort, report


def matrix_fixture():
    cohort, base = fixture()
    settings = ['djinn:all', 'nnsight:growing', 'djinn:growing', 'nnsight:all']
    protocol = {'application_orders': [settings[:] for _ in range(5)]}
    jobs, reports = [], []
    for block in range(5):
        for setting in settings:
            arm, schedule = setting.split(':')
            report = copy.deepcopy(base); report.update(arm=arm, schedule=schedule)
            for row in report['rows']:
                if arm == 'nnsight':
                    row['close'] = {'records': 0, 'host_bytes': 0, 'device_state_bytes': 0}
                    row['donor'] = {}; row['recipient'] = {}
                    row['outputs'] = {key: {} for key in row['outputs']}
                elif schedule == 'all':
                    for v in row['outputs'].values(): v['metrics']['continuation']['schedule'] = 'fixed'
            reports.append(report)
            jobs.append({'block': block, 'arm': arm, 'schedule': schedule, 'capture': f'capture-{block}-{setting}'})
    return protocol, jobs, reports, cohort


class AttributionTests(unittest.TestCase):
    def test_valid_run_preserves_raw_and_noncausal_accounting(self):
        cohort, report = fixture(); result = reduce_run(report, cohort)
        self.assertEqual(result['reported_executor_sum_ms'], 288.0)
        self.assertEqual(result['endpoint_minus_reported_executor_ms_noncausal'], 212.0)
        self.assertEqual(result['client_intercase_elapsed_ms'], 20.0)
        self.assertEqual(result['phase_case_ms']['confirmation']['median'], 10.0)
        self.assertEqual(len(result['cases']), 48)

    def test_valid_matrix_and_all_ratios_kept(self):
        result = reduce_matrix(*matrix_fixture())
        self.assertEqual(len(result['runs']), 20)
        self.assertEqual(result['comparisons'][1]['endpoint_ratios'], [1.0]*5)
        self.assertIn('DESCRIPTIVE_ONLY', result['conclusion'])
        self.assertIn('not', result['scope']['executor_time_ms'])

    def test_invalid_numbers_each_scope_rejected(self):
        for bad in (float('nan'), float('inf'), -1.0, True, '2', None):
            for scope in ('endpoint', 'case', 'executor', 'duration', 'queue', *TIMERS):
                with self.subTest(bad=bad, scope=scope):
                    cohort, report = fixture(); metrics = report['rows'][0]['donor']['metrics']
                    if scope == 'endpoint': report['complete_analysis_ms'] = bad
                    elif scope == 'case': report['rows'][0]['elapsed_ms'] = bad
                    elif scope in ('executor', 'duration', 'queue'):
                        metrics[{'executor': 'executor_time_ms', 'duration': 'duration_ms', 'queue': 'queue_latency_ms'}[scope]] = bad
                    else: metrics['timing_breakdown_ms'][scope] = bad
                    with self.assertRaises(ValueError): reduce_run(report, cohort)

    def test_structural_mutations_rejected(self):
        mutations = {
            'missing case': lambda r: r['rows'].pop(),
            'duplicate case': lambda r: r['rows'].__setitem__(1, copy.deepcopy(r['rows'][0])),
            'wrong phase': lambda r: r['rows'][24].update(split='development'),
            'wrong group': lambda r: r['rows'][24]['outputs'].update({'heads-0': {}}),
            'missing capture': lambda r: r['rows'][0].pop('donor'),
            'close failure': lambda r: r['rows'][0]['close'].update(status='error'),
            'zero endpoint': lambda r: r.update(complete_analysis_ms=0),
            'truncated endpoint': lambda r: r.update(complete_analysis_ms=479),
            'wrong session': lambda r: r['rows'][0]['donor']['metrics'].update(session_id='head-1'),
            'missing breakdown': lambda r: r['rows'][0]['donor']['metrics']['timing_breakdown_ms'].pop('execution'),
            'wrong role': lambda r: r['rows'][0]['donor']['metrics']['continuation'].update(role='recipient'),
            'wrong op': lambda r: r['rows'][0]['donor']['metrics']['continuation'].update(op='resume_heads'),
            'wrong schedule': lambda r: r['rows'][24]['outputs']['confirmation']['metrics']['continuation'].update(schedule='growing'),
            'nested time invalid': lambda r: r['rows'][0]['donor']['metrics'].update(duration_ms=3),
            'breakdown exceeds outer': lambda r: r['rows'][0]['donor']['metrics']['timing_breakdown_ms'].update(execution=3),
            'serial durations exceed case': lambda r: r['rows'][0].update(elapsed_ms=5),
            'incomplete acquisition': lambda r: r.update(completed=False),
            'not application': lambda r: r.update(mode='schedule'),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                cohort, report = fixture(); mutate(report)
                with self.assertRaises(ValueError): reduce_run(report, cohort)

    def test_matrix_mutations_rejected(self):
        mutations = {
            'missing cell': lambda p, j, r: j.pop(),
            'missing result': lambda p, j, r: r.pop(),
            'duplicate cell': lambda p, j, r: j.__setitem__(1, j[0]),
            'capture reused': lambda p, j, r: j[1].update(capture=j[0]['capture']),
            'wrong report': lambda p, j, r: r[0].update(arm='nnsight'),
            'wrong order': lambda p, j, r: j.reverse(),
            'fewer blocks': lambda p, j, r: p['application_orders'].pop(),
            'duplicated declared arm': lambda p, j, r: p['application_orders'][0].__setitem__(1, 'djinn:all'),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                protocol, jobs, reports, cohort = matrix_fixture(); mutate(protocol, jobs, reports)
                with self.assertRaises(ValueError): reduce_matrix(protocol, jobs, reports, cohort)

    def test_json_duplicates_and_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'input.json'
            for value in ('{"x": 1, "x": 2}', '{"x": NaN}', '{"x": Infinity}'):
                path.write_text(value)
                with self.assertRaises(ValueError): read_json(path)
            path.write_text(json.dumps({'x': 1}))
            self.assertEqual(read_json(path), {'x': 1})

    def test_ambiguous_command_options_rejected(self):
        for command in ([], ['--out'], ['--out', 'a', '--out', 'b']):
            with self.assertRaises(ValueError): _option(command, '--out')
        self.assertEqual(_option(['--out', 'a'], '--out'), 'a')


if __name__ == '__main__':
    unittest.main()
