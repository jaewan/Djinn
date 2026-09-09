"""CPU-only schedule custody, refusal, ordering, and launcher-wiring checks."""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r9s_schedule as schedule
import r9s_stage_gate
from fleet_common import REPO, seal, verify, write_json


def fixture_capture(root, stage='calibration'):
    directory = root / 'fixtures_v1'
    directory.mkdir()
    low, high = {'calibration': (80, 84), 'confirmation': (84, 88), 'workload': (0, 80)}[stage]
    for context in schedule.CONTEXTS:
        write_json(directory / f'{stage}_{context}.json', {
            'fixture_role': stage, 'context': context, 'n': high - low,
            'rows': [{'id': f'r9r-s{i:03d}'} for i in range(low, high)]})
    seal(directory)
    return directory


def capture_stub(path):
    path.mkdir()
    return path


def clean_status(job):
    return {'command': job['command'], 'returncode': 0, 'failure': None,
            'elapsed_s': 1.0, 'final_gpu_census': [], 'owned_process_cleanup': {'before': [], 'after': []},
            'host_rss_gib_ceiling': 96, 'min_available_gib': 8}


def complete(job, status=None, payload=None):
    destination = Path(job['capture'])
    destination.mkdir()
    write_json(destination / 'cpu_mock.json', payload or {'complete': True})
    seal(destination)
    if job['gpu']:
        write_json(job['status'], clean_status(job) if status is None else status)
        write_json(job['log'], {'cpu_mock': True})
        write_json(Path(job['log']).with_suffix('.census.jsonl'), {'cpu_mock': True})


class ScheduleTests(unittest.TestCase):
    def test_explicit_requalification_versions_do_not_replace_old_captures(self):
        old = schedule.make_plan('confirmation')
        new = schedule.make_plan('confirmation', run_version=2)
        self.assertFalse({j['capture'] for j in old['jobs']} & {j['capture'] for j in new['jobs']})
        self.assertEqual(old['fixtures'], new['fixtures'])
        self.assertEqual(old['stage_inputs']['previous_gate'], new['stage_inputs']['previous_gate'])
        for job in new['jobs']:
            self.assertTrue(job['capture'].endswith('_v2'))
            self.assertTrue(all(dependency.endswith('_v2') for dependency in job['dependencies']))
        work = schedule.make_plan('workload', previous_gate=new['gate_capture'])
        self.assertEqual(work['stage_inputs']['previous_gate'], new['gate_capture'])
        with self.assertRaises(ValueError):
            schedule.make_plan('confirmation', run_version=0)

    def test_matrix_names_scope_and_stage_gate_schema(self):
        for stage in schedule.STAGES:
            with self.subTest(stage=stage):
                plan = schedule.make_plan(stage)
                self.assertEqual(len(plan['jobs']), 25)
                self.assertEqual(sum(job['gpu'] for job in plan['jobs']), 16)
                self.assertEqual(len({job['capture'] for job in plan['jobs']}), 25)
                spec = plan['stage_inputs']
                self.assertEqual(spec['schema'], 'r9s-stage-input/1')
                self.assertEqual(set(spec['contexts']), {'512', '8192'})
                for context, cell in spec['contexts'].items():
                    keys = {'reference', 'public', 'incumbent_none', 'incumbent_lmcache'}
                    self.assertEqual(set(cell['acquisitions']), keys)
                    self.assertEqual(set(cell['oracles']), keys)
                    self.assertTrue(cell['fixture'].endswith(f'{stage}_{context}.json'))
                    self.assertTrue(cell['acquisitions']['reference']['capture'].endswith(f'native_{stage}_{context}_v1'))
                for job in plan['jobs']:
                    command = job['command']
                    if job['kind'] == 'public':
                        self.assertIn('--integrity', command)
                        self.assertEqual(command[command.index('--arm') + 1], 'djinn_park')
                    if job['kind'] == 'incumbent':
                        self.assertEqual(command[command.index('--mode') + 1], 'qualification')
                    if job['kind'] == 'oracle':
                        self.assertEqual(command[-2:], ['--projection', 'full'])
                self.assertEqual(plan['jobs'][-1]['kind'], 'gate')
                self.assertEqual(len(plan['jobs'][-1]['dependencies']), 24)
                self.assertIn('--input', plan['jobs'][-1]['command'])
                if stage == 'calibration':
                    self.assertIsNone(spec['previous_gate'])
                else:
                    previous = schedule.STAGES[schedule.STAGES.index(stage) - 1]
                    self.assertTrue(spec['previous_gate'].endswith(f'stage_gate_{previous}_v1'))

    def test_prepare_only_and_default_prepare_never_invoke_runner(self):
        for flag in ([], ['--prepare-only']):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory(prefix='r9s-plan-cpu-') as temp:
                root = Path(temp)
                fixture_capture(root)
                argv = ['r9s_schedule.py', '--stage', 'calibration', '--root', str(root), *flag]
                with patch.object(sys, 'argv', argv), patch.object(schedule, 'run_process') as runner, \
                        redirect_stdout(io.StringIO()) as printed:
                    self.assertEqual(schedule.main(), 0)
                runner.assert_not_called()
                self.assertEqual(json.loads(printed.getvalue())['stage'], 'calibration')
                self.assertEqual({p.name for p in root.iterdir()}, {'fixtures_v1'})

    def test_commands_bind_paths_flags_interpreter_and_duplicate_arguments(self):
        job = schedule.make_plan('calibration')['jobs'][0]
        old = list(job['command'])
        old[2] = str(Path(old[2]).relative_to(REPO))
        old[-3], old[-1] = str(Path(old[-3]).relative_to(REPO)), str(Path(old[-1]).relative_to(REPO))
        old[-4:] = old[-2:] + old[-4:-2]
        self.assertEqual(schedule.canonical_command(job['command']), schedule.canonical_command(old))
        changed = list(old)
        changed[0] = '/some/other/venv/bin/python'
        self.assertNotEqual(schedule.canonical_command(job['command']), schedule.canonical_command(changed))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            schedule.canonical_command(old + ['--out', '/unrelated'])
        for command in (old + ['--unknown', 'value'], [old[0], '-B'], [old[0]], [],
                        [old[0], '-B', '-B']):
            with self.subTest(command=command), self.assertRaises(ValueError):
                schedule.canonical_command(command)

    def test_existing_gpu_requires_clean_status_and_command_binding(self):
        mutations = {
            'success': lambda s: None,
            'nonzero': lambda s: s.update(returncode=2),
            'boolean zero': lambda s: s.update(returncode=False),
            'failure': lambda s: s.update(failure='foreign GPU'),
            'missing failure': lambda s: s.pop('failure'),
            'GPU remains': lambda s: s.update(final_gpu_census=[{'pid': 123}]),
            'owned remains': lambda s: s['owned_process_cleanup'].update(after=[{'pid': 123}]),
            'missing cleanup': lambda s: s.pop('owned_process_cleanup'),
            'wrong bound': lambda s: s.update(host_rss_gib_ceiling=128),
            'wrong command': lambda s: s['command'].extend(['--projection', 'selected']),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory(prefix='r9s-reuse-cpu-') as temp:
                job = schedule.make_plan('calibration', root=temp)['jobs'][0]
                status = copy.deepcopy(clean_status(job))
                mutate(status)
                complete(job, status)
                with patch.object(schedule, 'check_payload'):
                    if name == 'success':
                        self.assertTrue(schedule.existing(job)['launcher_status_sha256'])
                    else:
                        with self.assertRaises(ValueError):
                            schedule.existing(job)

    def test_incomplete_failed_or_orphan_job_never_appears_pending(self):
        for marker in ('directory', 'attempt', 'log', 'status', 'manifest_drift'):
            with self.subTest(marker=marker), tempfile.TemporaryDirectory(prefix='r9s-pending-cpu-') as temp:
                job = schedule.make_plan('calibration', root=temp)['jobs'][0]
                if marker == 'directory':
                    Path(job['capture']).mkdir()
                elif marker == 'manifest_drift':
                    complete(job)
                    write_json(Path(job['capture']) / 'new-unsealed.json', {})
                else:
                    write_json(job[marker], {'started': True})
                with patch.object(schedule, 'check_payload'), self.assertRaises((ValueError, FileNotFoundError)):
                    schedule.existing(job)

    def test_cpu_history_reuse_recomputes_complete_lineage_envelope(self):
        import r9s_histories
        expected = {'schema': 'r9s-bound-histories/1', 'rows': [], 'lineage': [{'hash': 'actual'}],
                    'source_manifests_verified': True, 'provenance': {'fixture_file': '/original'}}
        for changed in (False, True):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory(prefix='r9s-history-reuse-cpu-') as temp:
                job = schedule.make_plan('calibration', root=temp)['jobs'][1]
                directory = Path(job['capture'])
                directory.mkdir()
                observed = copy.deepcopy(expected)
                if changed:
                    observed['provenance']['fixture_file'] = '/invented'
                write_json(directory / 'histories.json', observed)
                seal(directory)
                with patch.object(r9s_histories, 'extract_sealed', return_value=expected):
                    if changed:
                        with self.assertRaisesRegex(ValueError, 'history envelope'):
                            schedule.existing(job)
                    else:
                        self.assertIsNone(schedule.existing(job)['launcher_status_sha256'])
                        self.assertFalse(Path(job['attempt']).exists())
                        self.assertFalse(Path(job['status']).exists())

    def test_late_failure_is_checked_before_any_new_earlier_launch(self):
        with tempfile.TemporaryDirectory(prefix='r9s-preflight-cpu-') as temp:
            root = Path(temp)
            fixture_capture(root)
            plan = schedule.make_plan('calibration', root)
            late = next(job for job in plan['jobs'] if job['name'] == 'incumbent_lmcache_calibration_8192_v1')
            status = clean_status(late)
            status['failure'] = 'recorded resource refusal'
            complete(late, status)
            with patch.object(schedule, 'capture', capture_stub), patch.object(schedule, 'check_payload'), \
                    patch.object(schedule, 'run_process') as runner:
                with self.assertRaisesRegex(ValueError, 'failed launcher'):
                    schedule.execute(plan)
            runner.assert_not_called()
            verify(Path(plan['out']))
            self.assertTrue((Path(plan['out']) / 'failure.json').exists())
            self.assertFalse(Path(plan['jobs'][0]['attempt']).exists())

    def test_predecessor_requires_seal_right_stage_and_fresh_reduction(self):
        for mutation in (None, 'missing seal', 'wrong stage', 'reported failure', 'rerun failure'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory(prefix='r9s-prior-cpu-') as temp:
                plan = schedule.make_plan('confirmation', root=temp)
                previous = Path(plan['stage_inputs']['previous_gate'])
                previous.mkdir()
                report = {'schema': 'r9s-stage-gate/1', 'stage': 'calibration', 'qualified': True, 'base': str(REPO)}
                if mutation == 'wrong stage':
                    report['stage'] = 'workload'
                elif mutation == 'reported failure':
                    report['qualified'] = False
                write_json(previous / 'stage_gate.json', report)
                write_json(previous / 'input.json', {'stage': 'calibration'})
                if mutation != 'missing seal':
                    seal(previous)
                fresh = {'stage': 'calibration', 'qualified': mutation != 'rerun failure'}
                with patch.object(r9s_stage_gate, 'validate_stage', return_value=fresh):
                    if mutation is None:
                        self.assertTrue(schedule.check_previous(plan))
                    else:
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            schedule.check_previous(plan)

    def test_attempt_is_durable_before_launch_gpu_wrapper_and_gate_last(self):
        with tempfile.TemporaryDirectory(prefix='r9s-execute-cpu-') as temp:
            root = Path(temp)
            fixture_capture(root)
            plan = schedule.make_plan('calibration', root)
            launched = []

            def runner(command, gpu):
                job = plan['jobs'][len(launched)]
                attempt = schedule.read(job['attempt'])
                self.assertEqual(attempt['command'], command)
                self.assertEqual(attempt['gpu'], gpu)
                events = [json.loads(line) for line in (Path(plan['out']) / 'events.jsonl').read_text().splitlines()]
                self.assertEqual(events[-1]['kind'], 'attempt_started')
                self.assertEqual(events[-1]['name'], job['name'])
                self.assertEqual(gpu, job['gpu'])
                if gpu:
                    self.assertEqual(Path(command[2]).name, 'run_bounded.py')
                    self.assertEqual(command[command.index('--') + 1:], job['command'])
                    self.assertEqual(command[command.index('--host-rss-gib') + 1], '96')
                    self.assertEqual(command[command.index('--min-available-gib') + 1], '8')
                else:
                    self.assertEqual(command, job['command'])
                complete(job)
                launched.append(job['name'])
                return 0

            with patch.object(schedule, 'capture', capture_stub), patch.object(schedule, 'check_payload'):
                self.assertEqual(schedule.execute(plan, runner=runner), 0)
            self.assertEqual(launched, [job['name'] for job in plan['jobs']])
            self.assertTrue(launched[-1].startswith('stage_gate_'))
            verify(Path(plan['out']))

    def test_reuse_does_not_fabricate_prospective_attempt(self):
        with tempfile.TemporaryDirectory(prefix='r9s-retrospective-cpu-') as temp:
            root = Path(temp)
            fixture_capture(root)
            plan = schedule.make_plan('calibration', root)
            for job in plan['jobs']:
                complete(job)
            with patch.object(schedule, 'capture', capture_stub), patch.object(schedule, 'check_payload'), \
                    patch.object(schedule, 'run_process') as runner:
                self.assertEqual(schedule.execute(plan), 0)
            runner.assert_not_called()
            self.assertFalse(any(Path(job['attempt']).exists() for job in plan['jobs']))
            events = [json.loads(line) for line in (Path(plan['out']) / 'events.jsonl').read_text().splitlines()]
            reuses = [event for event in events if event['kind'] == 'reuse']
            self.assertEqual(len(reuses), 25)
            self.assertTrue(all(event['retrospective_reuse'] for event in reuses))

    def test_return_failure_preserves_attempt_and_stops_without_retry(self):
        with tempfile.TemporaryDirectory(prefix='r9s-no-retry-cpu-') as temp:
            root = Path(temp)
            fixture_capture(root)
            plan = schedule.make_plan('calibration', root)
            with patch.object(schedule, 'capture', capture_stub), patch.object(schedule, 'run_process', return_value=2) as runner:
                with self.assertRaisesRegex(ValueError, 'no retries'):
                    schedule.execute(plan)
            self.assertEqual(runner.call_count, 1)
            self.assertTrue(Path(plan['jobs'][0]['attempt']).exists())
            self.assertFalse(Path(plan['jobs'][1]['attempt']).exists())
            verify(Path(plan['out']))
            with self.assertRaisesRegex(ValueError, 'orphan'):
                schedule.existing(plan['jobs'][0])

    def test_cpu_runner_hides_cuda_and_interrupt_terminates_owned_child(self):
        child = types.SimpleNamespace(poll=lambda: None, terminate=lambda: None, kill=lambda: None)
        waits = []

        def wait(**kwargs):
            waits.append(kwargs)
            if not kwargs:
                raise InterruptedError('test interruption')
            return 143

        child.wait = wait
        with patch.object(schedule.subprocess, 'Popen', return_value=child) as popen:
            with self.assertRaisesRegex(InterruptedError, 'test interruption'):
                schedule.run_process(['cpu-only'], False)
        self.assertEqual(popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(waits, [{}, {'timeout': 45}])


if __name__ == '__main__':
    unittest.main()
