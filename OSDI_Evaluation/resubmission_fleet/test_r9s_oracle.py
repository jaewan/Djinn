"""CPU-only oracle boundary/lineage/mutation tests; never imports model libraries."""
import copy
import math
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r9s_oracle import (LIMIT_NATS, VOCAB_SIZE, canonical_histories, identity,
                        prepare_histories, prepare_history, reduce_projection_validation,
                        reduce_scores, reference_contract, validate_logits_shape)


def history(sid='s0'):
    return {'id': sid, 'prompt_ids': [10, 11, 12], 'tool_ids': list(range(20, 28)),
            'first_ids': [30, 31], 'second_ids': [40, 41]}


def score_report(histories):
    rows = []
    for h in prepare_histories(histories):
        for i in range(4):
            rows.append({'id': h['id'], 'visit': i // 2, 'step': i % 2,
                'history_sha256': h['history_sha256'], 'transcript_sha256': h['transcript_sha256'],
                'transcript_length': len(h['transcript_ids']), 'position': h['target_positions'][i],
                'prefix_sha256': h['prefix_sha256s'][i], 'target_id': h['target_ids'][i],
                'logits_shape': [4, VOCAB_SIZE], 'logits_dtype': 'float32',
                'all_logits_finite': True, 'vector_sha256': 'a' * 64,
                'max_logit': 0.0, 'max_token_id': 99, 'selected_logit': -0.025,
                'regret_nats': 0.025, 'selected_logprob': -2.0,
                'top_scores': [{'id': 99, 'logit': 0.0}, {'id': h['target_ids'][i], 'logit': -0.025}]})
    return {'schema': 'r9s-oracle-scores/1', 'limit_nats': LIMIT_NATS,
            'histories_sha256': identity(canonical_histories(histories)),
            'reference': reference_contract(), 'rows': rows}


def validation_report(histories):
    return {'schema': 'r9s-projection-validation/1', 'histories': canonical_histories(histories),
            'histories_sha256': identity(canonical_histories(histories)), 'rows': [
                {'id': h['id'], 'history_sha256': h['history_sha256'],
                 'transcript_sha256': h['transcript_sha256'], 'target_positions': h['target_positions'],
                 'shape': [4, VOCAB_SIZE], 'dtype': 'float32', 'ordinary_finite': True,
                 'selected_finite': True, 'ordinary_sha256': 'b' * 64, 'selected_sha256': 'b' * 64,
                 'max_abs_logit_delta': 0.0} for h in prepare_histories(histories)]}


class OracleTests(unittest.TestCase):
    def test_module_import_does_not_import_model_libraries(self):
        command = [sys.executable, '-B', '-c',
            'import sys; import r9s_oracle; assert "torch" not in sys.modules; assert "transformers" not in sys.modules']
        subprocess.run(command, cwd=Path(__file__).resolve().parent, check=True)

    def test_actual_prefix_positions_and_hashes(self):
        h = history()
        p = prepare_history(h)
        self.assertEqual(p['transcript_ids'], [10, 11, 12, 30, 31] + list(range(20, 28)) + [40])
        self.assertEqual(p['target_positions'], [2, 3, 12, 13])
        self.assertEqual(p['target_ids'], [30, 31, 40, 41])
        expected_prefixes = [h['prompt_ids'], h['prompt_ids'] + [30],
            h['prompt_ids'] + h['first_ids'] + h['tool_ids'], p['transcript_ids']]
        self.assertEqual(p['prefix_sha256s'], [identity(x) for x in expected_prefixes])
        self.assertEqual(prepare_history(p), p)
        self.assertNotIn(41, p['transcript_ids'])

    def test_history_validation_mutations(self):
        mutations = {
            'boolean token': lambda h: h['prompt_ids'].__setitem__(0, True),
            'float token': lambda h: h['first_ids'].__setitem__(0, 30.0),
            'negative token': lambda h: h['second_ids'].__setitem__(0, -1),
            'outside vocab': lambda h: h['tool_ids'].__setitem__(0, VOCAB_SIZE),
            'missing pending': lambda h: h['first_ids'].pop(),
            'missing output': lambda h: h['second_ids'].pop(),
            'missing tool': lambda h: h['tool_ids'].pop(),
            'empty prompt': lambda h: h.update(prompt_ids=[]),
            'tuple prompt': lambda h: h.update(prompt_ids=(10, 11)),
            'oversized history': lambda h: h.update(prompt_ids=[1] * 32768),
            'bad owner': lambda h: h.update(id='../foreign'),
            'empty owner': lambda h: h.update(id=''),
            'declared wrong hash': lambda h: h.update(history_sha256='b' * 64),
            'wrong declared prefix': lambda h: h.update(prefix_sha256s=['b' * 64] * 4),
            'floating declared position': lambda h: h.update(target_positions=[2.0, 3, 12, 13]),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                h = history()
                mutate(h)
                with self.assertRaises(ValueError):
                    prepare_history(h)
        with self.assertRaises(ValueError):
            prepare_histories([history(), history()])

    def test_all_four_tokens_and_inclusive_frozen_threshold(self):
        histories = [history()]
        report = score_report(histories)
        report['rows'][0].update(selected_logit=-LIMIT_NATS, regret_nats=LIMIT_NATS)
        report['rows'][0].pop('top_scores')
        reduced = reduce_scores(histories, report)
        self.assertTrue(reduced['qualified'])
        self.assertEqual(reduced['accepted_tokens'], 4)
        self.assertFalse(reduced['external_input_lineage_verified'])
        self.assertAlmostEqual(reduced['required_probability_ratio_to_best'], math.exp(-0.05))
        over = math.nextafter(LIMIT_NATS, math.inf)
        report['rows'][0].update(selected_logit=-over, regret_nats=over)
        self.assertFalse(reduce_scores(histories, report)['qualified'])

    def test_no_mean_or_producer_verdict_gate(self):
        histories = [history()]
        report = score_report(histories)
        for row in report['rows']:
            row.pop('top_scores')
            row.update(max_token_id=row['target_id'], selected_logit=0.0, regret_nats=0.0)
        report['rows'][0].update(max_token_id=99, selected_logit=-0.1, regret_nats=0.1, accepted=True)
        report.update(qualified=True, mean_regret_nats=0.025)
        reduced = reduce_scores(histories, report)
        self.assertFalse(reduced['qualified'])
        self.assertEqual(reduced['accepted_tokens'], 3)

    def test_saved_score_mutations(self):
        histories = [history(), history('s1')]
        mutations = {
            'missing token': lambda r: r['rows'].pop(),
            'duplicate token': lambda r: r['rows'].append(copy.deepcopy(r['rows'][0])),
            'wrong owner': lambda r: r['rows'][0].update(id='foreign'),
            'wrong visit type': lambda r: r['rows'][0].update(visit=False),
            'wrong position': lambda r: r['rows'][0].update(position=3),
            'wrong chosen token': lambda r: r['rows'][0].update(target_id=88),
            'wrong lineage': lambda r: r['rows'][2].update(prefix_sha256='b' * 64),
            'wrong transcript': lambda r: r['rows'][0].update(transcript_sha256='b' * 64),
            'wrong history hash': lambda r: r['rows'][0].update(history_sha256='b' * 64),
            'wrong input identity': lambda r: r.update(histories_sha256='b' * 64),
            'no raw max': lambda r: r['rows'][0].pop('max_logit'),
            'no raw chosen': lambda r: r['rows'][0].pop('selected_logit'),
            'NaN chosen': lambda r: r['rows'][0].update(selected_logit=float('nan')),
            'infinite maximum': lambda r: r['rows'][0].update(max_logit=float('inf')),
            'enormous integer': lambda r: r['rows'][0].update(max_logit=10 ** 1000),
            'overflowing regret': lambda r: r['rows'][0].update(max_logit=1e308, selected_logit=-1e308),
            'negative regret': lambda r: r['rows'][0].update(selected_logit=1.0),
            'false finite': lambda r: r['rows'][0].update(all_logits_finite=False),
            'missing vector hash': lambda r: r['rows'][0].pop('vector_sha256'),
            'wrong dimensions': lambda r: r['rows'][0].update(logits_shape=[4, VOCAB_SIZE - 1]),
            'floating dimension': lambda r: r['rows'][0].update(logits_shape=[4.0, VOCAB_SIZE]),
            'wrong dtype': lambda r: r['rows'][0].update(logits_dtype='float16'),
            'changed threshold': lambda r: r.update(limit_nats=0.1),
            'not promoted': lambda r: r['reference'].update(weights_promoted_from_served_fp16=False),
            'TF32 enabled': lambda r: r['reference'].update(tf32_matmul=True),
            'bad model': lambda r: r['reference'].update(revision='other'),
            'invented regret': lambda r: r['rows'][0].update(regret_nats=0.0),
            'NaN diagnostic': lambda r: r['rows'][0].update(selected_logprob=float('nan')),
            'bad top scores': lambda r: r['rows'][0].update(top_scores=[{'id': 99, 'logit': 100}]),
            'malformed score row': lambda r: r['rows'].__setitem__(0, None),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                report = score_report(histories)
                mutate(report)
                self.assertFalse(reduce_scores(histories, report)['qualified'])

    def test_changed_actual_output_changes_later_prefixes(self):
        histories = [history()]
        report = score_report(histories)
        changed = copy.deepcopy(histories)
        changed[0]['first_ids'][0] = 55
        self.assertFalse(reduce_scores(changed, report)['qualified'])
        original, altered = prepare_history(histories[0]), prepare_history(changed[0])
        self.assertEqual(original['prefix_sha256s'][0], altered['prefix_sha256s'][0])
        self.assertNotEqual(original['prefix_sha256s'][1:], altered['prefix_sha256s'][1:])

    def test_projection_diagnostic_is_not_a_full_projection_gate(self):
        histories = [history()]
        validation = validation_report(histories)
        self.assertTrue(reduce_projection_validation(validation)['qualified'])
        validation['rows'][0].update(selected_sha256='c' * 64, max_abs_logit_delta=1e-7)
        self.assertFalse(reduce_projection_validation(validation)['qualified'])
        report = score_report(histories)
        report['projection_validation'] = validation
        self.assertTrue(reduce_scores(histories, report)['qualified'])
        report['reference'] = reference_contract('selected')
        self.assertFalse(reduce_scores(histories, report)['qualified'])
        report['projection_validation'] = validation_report(histories)
        self.assertTrue(reduce_scores(histories, report)['qualified'])
        report.pop('projection_validation')
        self.assertFalse(reduce_scores(histories, report)['qualified'])

    def test_projection_requires_covered_context_and_dimensions(self):
        histories = [history()]
        report = score_report(histories)
        report['reference'] = reference_contract('selected')
        calibration = history('calibration')
        calibration['prompt_ids'].append(13)
        report['projection_validation'] = validation_report([calibration])
        self.assertFalse(reduce_scores(histories, report)['qualified'])
        validation = validation_report(histories)
        validation['rows'][0]['shape'] = [VOCAB_SIZE]
        self.assertFalse(reduce_projection_validation(validation)['qualified'])
        for shape in ([4, VOCAB_SIZE], [1, 3, VOCAB_SIZE], [True, 14, VOCAB_SIZE], [1, 14, VOCAB_SIZE - 1]):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                validate_logits_shape(shape, 14, 'full')
        validate_logits_shape([1, 14, VOCAB_SIZE], 14, 'full')
        validate_logits_shape([1, 4, VOCAB_SIZE], 14, 'selected')


if __name__ == '__main__':
    unittest.main()
