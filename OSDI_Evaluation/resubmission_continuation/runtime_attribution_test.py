"""Discrimination checks for the evaluation-only provider census."""
import unittest

import torch

from runtime_attribution import GEOMETRY, OperatorCensus, census, digest_state, make_model


class RuntimeAttributionTests(unittest.TestCase):
    def test_operator_census_observes_real_call_and_leaves_result(self):
        value = torch.tensor([1.0, 2.0])
        observed = OperatorCensus()
        with observed:
            result = value + 2
        self.assertEqual(result.tolist(), [3.0, 4.0])
        self.assertEqual(observed.counts, {'aten.add.Tensor': 1})
        value + 2
        self.assertEqual(sum(observed.counts.values()), 1)

    def test_model_identity_is_deterministic_and_discriminates_changed_bytes(self):
        model, other = make_model(), make_model()
        self.assertEqual(digest_state(model), digest_state(other))
        with torch.no_grad():
            next(other.parameters()).view(-1)[0].add_(1)
        self.assertNotEqual(digest_state(model), digest_state(other))

    def test_geometry_and_observed_real_layers(self):
        result = census(batch=2, length=5)
        self.assertEqual(result['attention_visits'], [[i, [2, 5, GEOMETRY['n_embd']]] for i in range(3)])
        self.assertGreater(result['total_operator_calls'], 0)
        self.assertEqual(result['operator_calls']['aten.addmm.default'], 12)
        self.assertFalse(result['cuda_initialized'])
        self.assertTrue(result['census_output_exact_to_uninstrumented'])

    def test_invalid_geometry_refuses_before_model(self):
        for batch, length in [(0, 3), (True, 3), (1, 0), (1, 33)]:
            with self.subTest(batch=batch, length=length), self.assertRaises(ValueError):
                census(batch=batch, length=length)


if __name__ == '__main__':
    unittest.main()
