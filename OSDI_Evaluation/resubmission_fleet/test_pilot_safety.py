"""CPU-only pressure-harness discrimination and owned-process cleanup checks."""
import asyncio
import copy
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign
import pilot_fleet
import run_bounded
from fleet_common import G, KV_BYTES_PER_TOKEN, reduce_pilot
from test_fleet import example


def pilot_example(arm='djinn_park'):
    report, reference, _ = example()
    report.update(arm=arm, cohort_started=10.0, cohort_ended=30.0, cohort_s=20.0,
        round_timings=[{'visit': v, 'ready_at': 11.0 + 10 * v, 'work_ended_at': 19.0 + 10 * v,
                        'observation_ended_at': 20.0 + 10 * v} for v in range(2)])
    empty = {'sessions': {}, 'host_mappings': {}, 'pool_stats': {'swaps_performed': 0}}
    report['observations'] = {tag: copy.deepcopy(empty) for tag in ('before_cohort', 'round0', 'round1', 'final')}
    parked = arm == 'djinn_park'
    barrier = report['observations']['round0']
    for case in reference['fixture']['rows']:
        sid = case['id']
        size = (len(case['prompt_ids']) + G - 1) * KV_BYTES_PER_TOKEN
        barrier['sessions'][sid] = {'cache_len': None if parked else len(case['prompt_ids']) + G - 1,
            'kv_resident': not parked, 'is_swapped': parked, 'device_bytes': 0 if parked else size}
        if parked:
            barrier['host_mappings'][sid] = size
    if parked:
        for tag in ('round0', 'round1', 'final'):
            report['observations'][tag]['pool_stats']['swaps_performed'] = reference['fixture']['n']
    for row in report['rows']:
        v = row['visit']
        begin = 12.0 + 10 * v + 3 * int(row['id'][-3:])
        row.update(attempted=True, response_received=True, ready_at=11.0 + 10 * v,
            visit_started_at=begin, visit_ended_at=begin + 1, submitted_at=begin + .1,
            response_at=begin + .3, request_ms=200.0, visit_with_phase_and_close_ms=1000.0)
        if v:
            row.update(close_started_at=begin + .5, close_ended_at=begin + .7)
        if parked:
            if v:
                row.update(restore_started_at=begin, restore_ended_at=begin + .05)
            else:
                row.update(park_started_at=begin + .4, park_ended_at=begin + .5)
    return report, reference


class PilotSafetyTests(unittest.TestCase):
    def test_returned_corruption_is_not_hidden_by_later_failure(self):
        for error_field, error in (('error', 'IO_WAIT refused'), ('lifecycle_errors', {'park': 'refused'})):
            with self.subTest(error_field=error_field):
                report, ref = pilot_example()
                report['rows'][0].update(generated_ids=[101, 102], **{error_field: error})
                result = reduce_pilot(report, ref)
                self.assertFalse(result['checks']['no_silent_output_or_input_mismatch'])
                self.assertFalse(result['valid_capture'])
        report, ref = pilot_example()
        report['rows'][0].update(kv_hits=['/past_key_values'], lifecycle_errors={'park': 'refused'})
        self.assertFalse(reduce_pilot(report, ref)['checks']['no_kv_in_successful_response'])

    def test_output_completion_and_cleanup_are_separate(self):
        report, ref = pilot_example()
        report['close']['r9r-s000'] = {'status': 'error'}
        report['rows'][2]['lifecycle_errors'] = {'close': 'worker refused'}
        result = reduce_pilot(report, ref)
        self.assertEqual(result['complete_correct_sessions'], 2)
        self.assertFalse(result['valid_capture'])
        self.assertEqual(len(result['lifecycle_failures']), 1)

    def test_resident_and_parked_barrier_mutations(self):
        for arm in ('djinn_resident', 'djinn_park'):
            report, ref = pilot_example(arm)
            self.assertTrue(reduce_pilot(report, ref)['valid_capture'])
            mutations = {
                'missing barrier': lambda r: r['observations'].pop('round0'),
                'missing live session': lambda r: r['observations']['round0']['sessions'].pop('r9r-s000'),
                'wrong placement': lambda r: r['observations']['round0']['sessions']['r9r-s000'].update(kv_resident=arm == 'djinn_park'),
                'wrong bytes': lambda r: r['observations']['round0']['sessions']['r9r-s000'].update(device_bytes=-1),
            }
            for name, mutate in mutations.items():
                with self.subTest(arm=arm, mutation=name):
                    changed = copy.deepcopy(report)
                    mutate(changed)
                    self.assertFalse(reduce_pilot(changed, ref)['valid_capture'])
        report, ref = pilot_example('djinn_resident')
        report['observations']['round1']['pool_stats']['swaps_performed'] = 1
        self.assertFalse(reduce_pilot(report, ref)['checks']['resident_control_never_swapped'])

    def test_timing_must_cover_responses_and_immediate_close(self):
        report, ref = pilot_example()
        mutations = {
            'missing cohort': lambda r: r.pop('cohort_s'),
            'negative cohort': lambda r: r.update(cohort_s=-1),
            'nonfinite endpoint': lambda r: r.update(cohort_ended=float('nan')),
            'resume before barrier': lambda r: r['round_timings'][1].update(ready_at=19),
            'missing response time': lambda r: r['rows'][0].pop('response_at'),
            'phase-close omitted': lambda r: r['rows'][2].pop('close_ended_at'),
            'close after visit': lambda r: r['rows'][2].update(close_ended_at=29),
            'deferred close overlaps next visit': lambda r: r['rows'][2].update(
                close_ended_at=26, visit_ended_at=27, visit_with_phase_and_close_ms=5000),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                changed = copy.deepcopy(report)
                mutate(changed)
                self.assertFalse(reduce_pilot(changed, ref)['checks']['valid_cohort_round_and_visit_timing'])

    def test_sigterm_keeps_delivered_output_journal(self):
        report, ref = pilot_example()
        delivered = [r for r in report['rows'] if r['id'] == 'r9r-s000']
        with tempfile.TemporaryDirectory(prefix='r3-receipt-test-') as temp:
            out = Path(temp)
            code = ('import json, os, signal, sys\nfrom pathlib import Path\n'
                'from pilot_fleet import ClientJournal\n'
                'journal=ClientJournal(Path(sys.argv[1]))\n'
                'journal.emit("header", report=json.loads(sys.argv[2]))\n'
                'journal.emit("request_batch", rows=json.loads(sys.argv[3]))\n'
                'os.kill(os.getpid(), signal.SIGTERM)\n')
            metadata = {k: report[k] for k in ('arm', 'fixture_sha256', 'client_visible_gpus', 'client_cuda_initialized')}
            proc = subprocess.run([sys.executable, '-B', '-c', code, str(out), json.dumps(metadata), json.dumps(delivered)],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                         PYTHONPATH=str(Path(__file__).resolve().parent)), capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, -signal.SIGTERM, proc.stderr)
            self.assertFalse((out / 'client_report.json').exists())
            recovered = pilot_fleet.recover_client_report(out)
            reduced = reduce_pilot(recovered, ref)
            self.assertEqual(reduced['offered_sessions'], 2)
            self.assertEqual(reduced['complete_correct_sessions'], 1)
            self.assertFalse(reduced['valid_capture'])

    def test_journal_lifecycle_record_cannot_replace_receipt(self):
        report, ref = pilot_example()
        with tempfile.TemporaryDirectory(prefix='r3-journal-test-') as temp:
            out = Path(temp)
            journal = pilot_fleet.ClientJournal(out)
            journal.emit('header', report={k: report[k] for k in ('arm', 'fixture_sha256', 'client_visible_gpus', 'client_cuda_initialized')})
            wrong = dict(report['rows'][0], generated_ids=[101, 102])
            journal.emit('request_result', row=wrong)
            journal.emit('visit_end', row=report['rows'][0])
            recovered = pilot_fleet.recover_client_report(out)
            self.assertEqual(recovered['rows'][0]['generated_ids'], [101, 102])
            self.assertTrue(recovered['journal_errors'])
            self.assertFalse(reduce_pilot(recovered, ref)['checks']['no_silent_output_or_input_mismatch'])

    def test_driver_keeps_output_when_parking_raises(self):
        _, ref = pilot_example()
        calls = []
        states, mappings = {}, {}
        reports = {}
        class Manager:
            async def execute_model(self, model, inputs, hints, return_metrics):
                sid = hints['session_id']
                calls.append(('generate', sid))
                states[sid] = {'kv_resident': True, 'is_swapped': False, 'device_bytes': 0}
                return object(), {'generation': {'generated_ids': [101, 102] if sid == 'r9r-s000' else [7, 8]}}
        async def initialize(**kwargs):
            return {'status': 'success'}
        async def close(sid):
            calls.append(('close', sid))
            states.pop(sid, None)
            mappings.pop(sid, None)
            return {'status': 'success'}
        async def phase(name, session_id):
            calls.append((name, session_id))
            if name == 'IO_WAIT' and session_id == 'r9r-s000':
                raise RuntimeError('parking failed after response')
            if name == 'IO_WAIT':
                states[session_id] = {'kv_resident': False, 'is_swapped': True, 'device_bytes': 0}
                mappings[session_id] = (512 + G - 1) * KV_BYTES_PER_TOKEN
            else:
                states[session_id] = {'kv_resident': True}
                mappings.pop(session_id, None)
            return True
        class Connection:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def send(self, command): calls.append((command['op'],))
            def poll(self, timeout): return True
            def recv(self):
                return {'ok': True, 'result': {'sessions': copy.deepcopy(states), 'host_mappings': copy.deepcopy(mappings)}}
        def module(name, **attributes):
            value = types.ModuleType(name)
            value.__dict__.update(attributes)
            return value
        modules = {
            'torch': module('torch', cuda=types.SimpleNamespace(device_count=lambda: 0, is_initialized=lambda: False),
                            tensor=lambda a, **k: a, long='long', is_tensor=lambda v: False),
            'transformers': module('transformers', AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a, **k: object())),
            'djinn': module('djinn', init_async=initialize, close_session_async=close, signal_phase_async=phase),
            'djinn.core': module('djinn.core'),
            'djinn.core.enhanced_model_manager': module('djinn.core.enhanced_model_manager', get_model_manager=lambda: Manager()),
        }
        with tempfile.TemporaryDirectory(prefix='r3-driver-test-') as temp, patch.dict(sys.modules, modules), \
                patch.object(pilot_fleet, 'Client', lambda *a, **k: Connection()), \
                patch.object(pilot_fleet, 'write_json', lambda p, v: reports.update({p.name: copy.deepcopy(v)})):
            asyncio.run(pilot_fleet.djinn_client(Path(temp), ref, 'djinn_park'))
            report = reports['client_report.json']
            self.assertEqual(report['rows'][0]['generated_ids'], [101, 102])
            self.assertIn('park', report['rows'][0]['lifecycle_errors'])
            self.assertFalse(reduce_pilot(report, ref)['checks']['no_silent_output_or_input_mismatch'])
            recovered = pilot_fleet.recover_client_report(Path(temp))
            self.assertFalse(recovered['journal_errors'])
            self.assertEqual(recovered['rows'][0]['generated_ids'], [101, 102])
            # The surviving session closes before post-round diagnostics.
            last_generation = max(i for i, call in enumerate(calls) if call[0] == 'generate')
            self.assertEqual(calls[last_generation + 1], ('close', 'r9r-s001'))

    def test_incomplete_seal_remains_an_attempted_campaign_cell(self):
        with tempfile.TemporaryDirectory(prefix='r3-campaign-test-') as temp:
            out = Path(temp)
            (out / 'source_manifest.json').write_text(json.dumps({'files': []}))
            def failed_launch(command):
                directory = Path(command[command.index('--out') + 1])
                directory.mkdir()
                (directory / 'reduction.json').write_text('{}')
                return 1
            argv = ['campaign.py', '--out', str(out), '--evidence-root', str(out / 'references')]
            with patch.object(sys, 'argv', argv), patch.object(campaign, 'capture', lambda p: p), \
                    patch.object(campaign, 'qualification_gate', lambda p: []), patch.object(campaign, 'seal'), \
                    patch.object(campaign, 'run_launcher', failed_launch), redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    campaign.main()
            failure = json.loads((out / 'campaign_failure.json').read_text())
            self.assertEqual(failure['attempted_cells'], 1)
            self.assertEqual(failure['results'][0]['offered_sessions'], 8)
            self.assertIn('evidence_error', failure['results'][0])
            self.assertNotEqual(failure['unexecuted_cells'][0], failure['results'][0]['cell'])
            events = [json.loads(line) for line in (out / 'events.jsonl').read_text().splitlines()]
            self.assertEqual([e['event'] for e in events], ['start', 'finish'])

    def test_launcher_reaps_owned_orphan_without_gpu_tools(self):
        # Exercise real Linux groups using only tiny CPU Python processes.
        with tempfile.TemporaryDirectory(prefix='r3-launcher-test-') as temp:
            log = Path(temp) / 'arm.log'
            code = ('import subprocess, sys\n'
                'child=subprocess.Popen([sys.executable,"-B","-c","import time; time.sleep(30)"])\n'
                'print(child.pid, flush=True)\n')
            argv = ['run_bounded.py', '--log', str(log), '--timeout', '10', '--', sys.executable, '-B', '-c', code]
            real_open = open
            def lock_open(path, *args, **kwargs):
                return real_open(os.devnull if str(path).startswith('/tmp/djinn-resource-locks/') else path, *args, **kwargs)
            with patch.object(sys, 'argv', argv), patch.object(run_bounded, 'census', return_value=[]), \
                    patch('builtins.open', lock_open), patch.object(run_bounded.fcntl, 'flock'), redirect_stdout(io.StringIO()):
                code = run_bounded.main()
            status = json.loads(log.with_suffix('.status.json').read_text())
            self.assertEqual(code, 1)
            self.assertIn('descendants remained', status['failure'])
            self.assertTrue(status['owned_process_cleanup']['before'])
            self.assertEqual(status['owned_process_cleanup']['after'], [])
            self.assertEqual(status['final_gpu_census'], [])

    def test_failed_gpu_diagnostic_still_cleans_up_and_writes_status(self):
        with tempfile.TemporaryDirectory(prefix='r3-census-test-') as temp:
            log = Path(temp) / 'arm.log'
            argv = ['run_bounded.py', '--log', str(log), '--timeout', '10', '--', sys.executable, '-B', '-c', 'import time; time.sleep(30)']
            real_open = open
            def lock_open(path, *args, **kwargs):
                return real_open(os.devnull if str(path).startswith('/tmp/djinn-resource-locks/') else path, *args, **kwargs)
            stalled = subprocess.TimeoutExpired('mock GPU diagnostic', 5)
            with patch.object(sys, 'argv', argv), patch.object(run_bounded, 'census', side_effect=[[], stalled, stalled]), \
                    patch('builtins.open', lock_open), patch.object(run_bounded.fcntl, 'flock'), redirect_stdout(io.StringIO()):
                code = run_bounded.main()
            status = json.loads(log.with_suffix('.status.json').read_text())
            self.assertEqual(code, 1)
            self.assertIn('TimeoutExpired', status['failure'])
            self.assertEqual(status['owned_process_cleanup']['after'], [])
            self.assertIsNone(status['final_gpu_census'])


if __name__ == '__main__':
    unittest.main()
