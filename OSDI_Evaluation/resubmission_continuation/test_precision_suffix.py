import unittest
import torch
from baseline import RetainedWorker, tree_copy
from fixtures import tiny_model
from reference import full_reference
from precision_suffix import GROUPS, evaluate, independent_full_replay


class PrecisionTests(unittest.TestCase):
    def test_all_architectures_cuts_precisions_and_batch_algorithms(self):
        torch.set_num_threads(1)
        for arch in ('gpt2', 'opt'):
            for seed in (0, 1):
                model = tiny_model(arch, seed).half()
                ids = torch.tensor([[1, 4, 9, 6]]); donor_ids = torch.tensor([[1, 7, 2, 6]])
                extra = {'attention_mask': torch.ones_like(ids)}
                if arch == 'gpt2': extra['position_ids'] = torch.tensor([[2, 3, 4, 5]])
                saved = []
                worker = RetainedWorker(model, 'tiny')
                for cut in range(3):
                    donor = full_reference(model, donor_ids, cut, inputs=extra)[1][:, -1:].cpu()
                    _, handle = worker.capture('A', ids, cut, **extra)
                    state = tree_copy(worker.states[handle].state, 'cpu'); worker.close('A')
                    saved.append((cut, state, donor))
                for dtype in (torch.float32, torch.float64):
                    model.to(dtype=dtype)
                    for cut, state, donor in saved:
                        actual = evaluate(model, [state], [donor], cut, device='cpu', dtype=dtype)[0]
                        for algorithm, groups in GROUPS.items():
                            with self.subTest(arch=arch, seed=seed, dtype=dtype, cut=cut, algorithm=algorithm):
                                expected = torch.cat([independent_full_replay(model, ids, extra, cut, state, donor, g, dtype) for g in groups])
                                self.assertEqual(actual[algorithm].dtype, dtype)
                                self.assertTrue(torch.equal(actual[algorithm], expected), float((actual[algorithm]-expected).abs().max()))
                                # A real value mutation must not survive the oracle.
                                self.assertFalse(torch.equal(actual[algorithm] + 1, expected))

    def test_refuses_missing_context(self):
        model = tiny_model('opt', 0)
        with self.assertRaisesRegex(ValueError, 'incomplete context'):
            evaluate(model, [{'hidden': torch.ones(1, 4, 64), 'context': {}}],
                     [torch.ones(1, 1, 64)], 0, device='cpu', dtype=torch.float32)


if __name__ == '__main__': unittest.main()
