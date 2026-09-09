"""CPU mutation checks for fixture, wire/engine, replay, and sealed-source lineage."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fleet_common import identity, seal, write_json
from r9s_histories import extract_incumbent, extract_public, extract_reference, extract_sealed
from r9s_oracle import prepare_histories


def fixture():
    return {'n': 2, 'generated_tokens': 2, 'visits': 2, 'rows': [
        {'id': 's0', 'prompt_ids': [1, 2, 3], 'tool_ids': list(range(20, 28))},
        {'id': 's1', 'prompt_ids': [4, 5, 6], 'tool_ids': list(range(30, 38))}]}


def public_example():
    fx = fixture()
    report = {'arm': 'djinn_park', 'fixture_sha256': identity(fx), 'rows': [], 'completed': True,
              'client_visible_gpus': 0, 'client_cuda_initialized': False,
              'close': {case['id']: {'status': 'success', 'session_id': case['id']} for case in fx['rows']}}
    for case_index, case in enumerate(fx['rows']):
        first = [10 + case_index, 11 + case_index]
        for visit in (0, 1):
            generated = first if visit == 0 else [40 + case_index, 41 + case_index]
            report['rows'].append({'id': case['id'], 'visit': visit, 'generated_ids': list(generated), 'phase_ack': True,
                'sent_ids': list(case['prompt_ids']) if visit == 0 else first[-1:] + case['tool_ids'],
                'full_prompt_ids': list(case['prompt_ids']) if visit == 0 else case['prompt_ids'] + first + case['tool_ids'],
                'generation': {'contract': 'generation/1', 'generated_ids': list(generated), 'requested_new_tokens': 2,
                    'generated_token_count': 2, 'stop_reason': 'max_new_tokens', 'stop_on_eos': False,
                    'pending_suffix': generated[-1:], 'cached_generated_tokens': 1}})
    return fx, report


def incumbent_example(connector='lmcache', mode='qualification'):
    fx = fixture()
    report = {'schema': 'r9s-incumbent/1', 'fixture': copy.deepcopy(fx), 'fixture_sha256': identity(fx),
              'connector': connector, 'mode': mode, 'acquisition_valid': True, 'shutdown_ack': True, 'rows': [],
              'client_visible_gpus': 0, 'client_cuda_initialized': False,
              'server_info': {'fixture_sha256': identity(fx), 'connector': connector, 'mode': mode}}
    schedule = [('visit0', 0), ('visit1', 1)] if mode == 'timed' else [('cold', 0), ('retained', 1)] + (
        [('external_restore', 1)] if connector == 'lmcache' else [])
    for phase, visit in schedule:
        for case_index, case in enumerate(fx['rows']):
            first = [10 + case_index, 11 + case_index]
            generated = first if visit == 0 else [40 + case_index, 41 + case_index]
            prompt = list(case['prompt_ids']) if visit == 0 else case['prompt_ids'] + first + case['tool_ids']
            row = {'id': case['id'], 'visit': visit, 'phase': phase, 'generated_ids': generated,
                   'submitted_prompt_ids': list(prompt), 'prompt_ids': list(prompt), 'full_prompt_ids': list(prompt),
                   'engine_request_id': phase + '-' + case['id'], 'completion_index': 0,
                   'submitted': True, 'finished': True, 'finish_reason': 'length'}
            if mode == 'qualification':
                row['selected_token_logprobs'] = [{'token_id': token, 'logprob': -.2, 'rank': 1} for token in generated]
            report['rows'].append(row)
    return fx, report


def reference_example():
    fx = fixture()
    reference = {'schema': 'r9s-cached-reference/1', 'fixture': copy.deepcopy(fx), 'fixture_sha256': identity(fx),
                 'rows': [], 'qualified': True}
    for case_index, case in enumerate(fx['rows']):
        first = [10 + case_index, 11 + case_index]
        for visit in (0, 1):
            generated = list(first) if visit == 0 else [40 + case_index, 41 + case_index]
            prompt = list(case['prompt_ids']) if visit == 0 else case['prompt_ids'] + first + case['tool_ids']
            reference['rows'].append({'id': case['id'], 'visit': visit, 'prompt_ids': prompt, 'generated_ids': generated,
                'repeat_generated_ids': list(generated), 'finite': True, 'repeat_full_logits_exact': True,
                'repeat_prompt_identity': True, 'repeat_cache_boundary_identity': True,
                'steps': [{'step': index, 'chosen': token, 'cache_length': len(prompt) + index,
                           'logical_prefix_sha256': identity(prompt + generated[:index])} for index, token in enumerate(generated)],
                'observed_cache_length': len(prompt) + 1, 'logical_prefix_sha256': identity(prompt + generated[:1])})
    return fx, reference


class HistoryTests(unittest.TestCase):
    def test_valid_public_history_is_oracle_compatible_without_mutation(self):
        fx, report = public_example()
        before = copy.deepcopy((fx, report))
        result = extract_public(fx, report)
        self.assertEqual(len(prepare_histories(result)), 2)
        self.assertEqual(result['rows'][0]['first_ids'], [10, 11])
        self.assertTrue(result['lineage_validated'])
        self.assertFalse(result['source_manifests_verified'])
        self.assertEqual((fx, report), before)

    def test_public_prompt_boundary_and_return_metadata_mutations(self):
        mutations = {
            'changed sent prefill': lambda r: r['rows'][0].update(sent_ids=[9, 9, 9]),
            'drop pending': lambda r: r['rows'][1]['sent_ids'].pop(0),
            'duplicate pending': lambda r: r['rows'][1]['sent_ids'].insert(0, 11),
            'wrong first lineage': lambda r: r['rows'][1].update(sent_ids=[12] + list(range(20, 28))),
            'copied full prompt only': lambda r: r['rows'][1].pop('sent_ids'),
            'wrong copied prompt': lambda r: r['rows'][1].update(full_prompt_ids=[1]),
            'wrong worker output': lambda r: r['rows'][0]['generation'].update(generated_ids=[99, 98]),
            'wrong pending metadata': lambda r: r['rows'][0]['generation'].update(pending_suffix=[77]),
            'error after output': lambda r: r['rows'][1].update(error='parking/close failed after response'),
            'failed close': lambda r: r['close']['s0'].update(status='error'),
            'wrong close owner': lambda r: r['close']['s0'].update(session_id='s1'),
            'failure after all rows': lambda r: r.update(failure='later control failed'),
            'duplicate visit': lambda r: r['rows'].__setitem__(1, copy.deepcopy(r['rows'][0])),
            'missing visit': lambda r: r['rows'].pop(),
            'different fixture': lambda r: r.update(fixture_sha256='bad'),
        }
        for name, mutation in mutations.items():
            fx, report = public_example()
            mutation(report)
            with self.subTest(name=name), self.assertRaises(ValueError):
                extract_public(fx, report)

    def test_incumbent_phase_ids_and_shared_cold_lineage(self):
        fx, report = incumbent_example()
        result = extract_incumbent(fx, report)
        self.assertEqual(len(prepare_histories(result)), 4)
        self.assertEqual(len({r['id'] for r in result['rows']}), 4)
        self.assertEqual(result['rows'][0]['first_ids'], result['rows'][1]['first_ids'])
        self.assertEqual(result['lineage'][0]['first_source'], result['lineage'][1]['first_source'])

    def test_separated_public_failures_after_output_are_rejected(self):
        for field in ('generation_error', 'lifecycle_errors', 'evidence_error', 'journal_errors'):
            fx, report = public_example()
            for empty in ({}, []):
                report['rows'][1][field] = empty
                with self.subTest(field=field, empty=empty):
                    self.assertEqual(len(extract_public(fx, report)['rows']), 2)
            for error in ({'stage': 'failed after response'}, ['failed after response'], 'failed after response'):
                report['rows'][1][field] = error
                with self.subTest(field=field, error=error), self.assertRaises(ValueError):
                    extract_public(fx, report)

    def test_external_replay_may_have_different_actual_outputs(self):
        fx, report = incumbent_example()
        report['rows'][4]['generated_ids'] = [42, 43]
        report['rows'][4]['selected_token_logprobs'] = [{'token_id': token, 'logprob': -.3} for token in (42, 43)]
        result = extract_incumbent(fx, report)
        self.assertEqual(result['rows'][0]['second_ids'], [40, 41])
        self.assertEqual(result['rows'][1]['second_ids'], [42, 43])

    def test_incumbent_engine_prompt_and_replay_mutations(self):
        mutations = {
            'wrong engine prompt': lambda r: r['rows'][2].update(prompt_ids=[1]),
            'wrong submitted prompt': lambda r: r['rows'][2].update(submitted_prompt_ids=[1]),
            'missing engine prompt': lambda r: r['rows'][2].pop('prompt_ids'),
            'external replay prompt mismatch': lambda r: r['rows'][4].update(prompt_ids=[1, 2, 3, 40, 41] + list(range(20, 28))),
            'duplicate external': lambda r: r['rows'].__setitem__(5, copy.deepcopy(r['rows'][4])),
            'missing external': lambda r: r['rows'].pop(),
            'duplicate engine ID': lambda r: r['rows'][2].update(engine_request_id=r['rows'][0]['engine_request_id']),
            'wrong visit type': lambda r: r['rows'][0].update(visit=False),
            'error after valid output': lambda r: r['rows'][4].update(error='metric failure'),
            'wrong cold output': lambda r: r['rows'][0].update(generated_ids=[99, 98]),
            'wrong diagnostic token': lambda r: r['rows'][0]['selected_token_logprobs'][0].update(token_id=77),
            'nonfinite diagnostic': lambda r: r['rows'][0]['selected_token_logprobs'][0].update(logprob=float('nan')),
            'positive logprob': lambda r: r['rows'][0]['selected_token_logprobs'][0].update(logprob=.1),
            'unsubmitted output': lambda r: r['rows'][0].update(submitted=False),
            'wrong server fixture': lambda r: r['server_info'].update(fixture_sha256='wrong'),
        }
        for name, mutation in mutations.items():
            fx, report = incumbent_example()
            mutation(report)
            with self.subTest(name=name), self.assertRaises(ValueError):
                extract_incumbent(fx, report)

    def test_no_offload_and_timed_require_only_their_declared_phases(self):
        for connector, mode in [('none', 'qualification'), ('none', 'timed'), ('lmcache', 'timed')]:
            fx, report = incumbent_example(connector, mode)
            with self.subTest(connector=connector, mode=mode):
                self.assertEqual(len(extract_incumbent(fx, report)['rows']), 2)

    def test_reference_recomputes_step_lineage(self):
        fx, reference = reference_example()
        self.assertEqual(len(prepare_histories(extract_reference(fx, reference))), 2)
        mutations = {
            'wrong first-output lineage': lambda r: r['rows'][1].update(prompt_ids=[9]),
            'wrong logical prefix': lambda r: r['rows'][1]['steps'][0].update(logical_prefix_sha256='wrong'),
            'wrong observed cache': lambda r: r['rows'][1]['steps'][0].update(cache_length=2),
            'wrong chosen token': lambda r: r['rows'][1]['steps'][0].update(chosen=88),
            'missing step': lambda r: r['rows'][1]['steps'].pop(),
            'repeat failed': lambda r: r['rows'][1].update(repeat_cache_boundary_identity=False),
            'different repeat output': lambda r: r['rows'][1].update(repeat_generated_ids=[8, 9]),
            'error after valid output': lambda r: r['rows'][1].update(error='failure'),
            'missing case': lambda r: r['rows'].pop(),
            'duplicate case': lambda r: r['rows'].__setitem__(1, copy.deepcopy(r['rows'][0])),
            'legacy schema': lambda r: r.update(schema='r9r-reference/1', native_controls_agree=True),
        }
        for name, mutation in mutations.items():
            changed = copy.deepcopy(reference)
            mutation(changed)
            with self.subTest(name=name), self.assertRaises(ValueError):
                extract_reference(fx, changed)

    def test_fixture_cannot_hide_dropped_case_with_new_digest(self):
        fx, report = public_example()
        report['rows'] = [row for row in report['rows'] if row['id'] == 's0']
        with self.assertRaises(ValueError):
            extract_public(fx, report)
        bad = copy.deepcopy(fx)
        bad['rows'][0]['tool_ids'] = [True] * 8
        report['fixture_sha256'] = identity(bad)
        with self.assertRaises(ValueError):
            extract_public(bad, report)

    def test_sealed_provenance_and_postseal_mutation(self):
        fx, report = public_example()
        with tempfile.TemporaryDirectory(prefix='r9s-history-seal-') as temporary:
            root = Path(temporary)
            fixture_dir, acquisition_dir = root / 'fixture', root / 'acquisition'
            fixture_dir.mkdir()
            acquisition_dir.mkdir()
            fixture_path = fixture_dir / 'fixture.json'
            report_path = acquisition_dir / 'client_report.json'
            write_json(fixture_path, fx)
            write_json(report_path, report)
            write_json(acquisition_dir / 'exit.json', {'worker': 0, 'client': 0})
            seal(fixture_dir)
            seal(acquisition_dir)
            result = extract_sealed('public', fixture_path, acquisition_dir)
            self.assertTrue(result['source_manifests_verified'])
            self.assertIn(str(report_path), result['provenance']['sha256'])
            report['rows'][1]['sent_ids'][0] = 99
            report_path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                extract_sealed('public', fixture_path, acquisition_dir)


if __name__ == '__main__':
    unittest.main()
