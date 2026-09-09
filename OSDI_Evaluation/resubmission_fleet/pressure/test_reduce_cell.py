"""CPU delivery-score composition tests; model/runtime behavior is not mocked as evidence."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reduce_cell
from r9s_histories import extract_reference
from test_r9s_histories import reference_example
from test_r9s_oracle import history, score_report


class DeliveryTests(unittest.TestCase):
    def test_reference_reuse_requires_exact_prefix_and_target_not_history_label(self):
        source = [history('qualification')]
        scores = score_report(source)
        actual = [dict(source[0], id='timed')]
        result = reduce_cell.reuse_numerical_scores(actual, source, scores)
        self.assertTrue(result['complete'])
        self.assertEqual(result['covered_tokens'], 4)
        self.assertTrue(all(row['id'] == 'timed' for row in result['tokens']))
        for field, expected_covered in [('second_ids', 3), ('tool_ids', 2), ('prompt_ids', 0)]:
            with self.subTest(field=field):
                changed = copy.deepcopy(actual)
                changed[0][field][-1] += 1
                reduced = reduce_cell.reuse_numerical_scores(changed, source, scores)
                self.assertFalse(reduced['complete'])
                self.assertEqual(reduced['covered_tokens'], expected_covered)

    def test_reuse_revalidates_source_and_uses_worst_duplicate(self):
        source = [history('first'), history('second')]
        scores = score_report(source)
        for row in scores['rows'][4:]:
            row.pop('top_scores')
            row.update(selected_logit=-.03, regret_nats=.03)
        result = reduce_cell.reuse_numerical_scores([history('timed')], source, scores)
        self.assertTrue(result['complete'])
        self.assertTrue(all(row['regret_nats'] == .03 and len(row['source_row_indices']) == 2 for row in result['tokens']))
        scores['rows'][0].update(selected_logit=-1., regret_nats=1., accepted=True)
        scores['qualified'] = True
        with self.assertRaises(ValueError):
            reduce_cell.reuse_numerical_scores([history('timed')], source, scores)

    def example(self):
        fx, reference = reference_example()
        scores = score_report(extract_reference(fx, reference))
        report = {'rows': [dict(r, full_prompt_ids=r['prompt_ids'], response_received=True)
                           for r in reference['rows']]}
        return report, reference, scores

    def audit(self, report, reference, scores, pilot_valid=True):
        # Isolate composition from the independently tested fleet reducer and
        # fixed N={8,80} selector. These tiny oracle fixtures contain two cases.
        with patch.object(reduce_cell, 'select_reference', return_value=reference), \
             patch.object(reduce_cell, 'reduce_pilot', return_value={'valid_capture': pilot_valid}):
            return reduce_cell.public_delivery_audit(report, reference, scores, 8)

    def test_binds_all_tokens_and_does_not_upgrade_failed_acquisition(self):
        report, reference, scores = self.example()
        result = self.audit(report, reference, scores)
        self.assertTrue(result['valid_capture'])
        self.assertEqual(result['delivered_tokens'], 8)
        self.assertTrue(result['reference_score_reuse'])
        self.assertFalse(result['fresh_fp32_acquisition'])
        self.assertFalse(self.audit(report, reference, scores, False)['valid_capture'])

    def test_partial_response_remains_scored_without_invented_future(self):
        report, reference, scores = self.example()
        report['rows'][1] = {'id': 's0', 'visit': 1, 'response_received': False,
                             'error': 'restore refused'}
        result = self.audit(report, reference, scores)
        self.assertEqual(result['delivered_tokens'], 6)
        self.assertTrue(result['valid_capture'])
        self.assertEqual(sum(r['id'] == 's0' for r in result['scores']), 2)

    def test_later_failure_cannot_hide_changed_output_or_prefix(self):
        for field in ('generated_ids', 'full_prompt_ids'):
            with self.subTest(field=field):
                report, reference, scores = self.example()
                report['rows'][0][field] = [91, 92]
                report['rows'][0]['lifecycle_errors'] = {'park': 'refused'}
                self.assertFalse(self.audit(report, reference, scores)['valid_capture'])

    def test_wrong_reference_score_or_history_is_rejected(self):
        for change in ('score', 'prefix', 'target', 'missing'):
            with self.subTest(change=change):
                report, reference, scores = self.example()
                if change == 'score':
                    scores['rows'][0].update(selected_logit=-1, regret_nats=1)
                elif change == 'prefix':
                    scores['rows'][0]['prefix_sha256'] = 'b' * 64
                elif change == 'target':
                    scores['rows'][0]['target_id'] += 1
                else:
                    scores['rows'].pop()
                with self.assertRaises(ValueError):
                    self.audit(report, reference, scores)

    def test_vocabulary_comparison_includes_output_before_lifecycle_error(self):
        import torch
        report = {'rows': [{'id': 's0', 'visit': 0, 'generated_ids': [1, 2],
                            'response_received': True, 'lifecycle_errors': {'park': 'refused'}}]}
        with tempfile.TemporaryDirectory(prefix='r9s-delivery-vectors-') as temporary:
            root = Path(temporary)
            actual, native = root / 'actual', root / 'native'
            actual.mkdir()
            native.mkdir()
            vector = torch.zeros((1, reduce_cell.VOCAB_SIZE), dtype=torch.float32)
            torch.save(vector, actual / 's0-v0-returned.pt')
            torch.save(vector, native / 's0-v0-cached-logits.pt')
            self.assertTrue(reduce_cell.compare_delivered_vectors(report, actual, native)['qualified'])
            vector[0, 10] = 1
            torch.save(vector, actual / 's0-v0-returned.pt')
            self.assertFalse(reduce_cell.compare_delivered_vectors(report, actual, native)['qualified'])
            vector[0, 10] = float('nan')
            torch.save(vector, actual / 's0-v0-returned.pt')
            self.assertFalse(reduce_cell.compare_delivered_vectors(report, actual, native)['qualified'])
            for sid, visit in [('../foreign', 0), ('s0', True), ('s0', 2)]:
                changed = copy.deepcopy(report)
                changed['rows'][0].update(id=sid, visit=visit)
                with self.subTest(sid=sid, visit=visit), self.assertRaises(ValueError):
                    reduce_cell.compare_delivered_vectors(changed, actual, native)


if __name__ == '__main__':
    unittest.main()
