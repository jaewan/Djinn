"""Run in the pinned isolated NNsight environment, CPU only."""
from contextlib import ExitStack
import unittest
import torch
from fixtures import tiny_model
from head_nnsight_backend import Service
from head_patching_reference import capture, full_replay


class Tests(unittest.TestCase):
    def test_explicit_device_retention_uses_same_originals(self):
        torch.set_num_threads(1)
        model = tiny_model('gpt2', 17)
        service = Service(model, state_placement='device')
        clean, corrupt = torch.tensor([[1, 2, 3, 4]]), torch.tensor([[1, 2, 9, 4]])
        _, _, donors = capture(model, clean)
        _, prefixes, _ = capture(model, corrupt)
        _, donor = service.capture('A', clean[0].tolist(), 'donor', [1, 2], [3, 7])
        _, recipient = service.capture('A', corrupt[0].tolist(), 'recipient', [1], [3, 7])
        patches = [[[1, 0]], [[2, 1]], [[1, 1], [2, 3]]]
        expected = full_replay(model, corrupt, prefixes, donors, patches, score_ids=[3, 7])
        for _ in range(2):
            torch.testing.assert_close(service.resume('A', recipient, donor, patches, [3, 7]), expected, atol=1e-6, rtol=1e-5)
        self.assertTrue(service.stats('A')['host_bytes'] > 0)  # CPU unit model; GPU qualification observes device bytes.
        self.assertEqual(service.close('A')['records'], 0)

    def test_capture_reuse_batch_skip_and_reference(self):
        torch.set_num_threads(1)
        for scores in (None, [3, 7]):
            for patches in ([[[0, 1]]], [[[1, 0]], [[1, 2]], []], [[[2, 1]], [[1, 1], [2, 3]], []]):
                with self.subTest(scores=scores, patches=patches):
                    model = tiny_model('gpt2', 17)
                    clean, corrupt = torch.tensor([[1, 2, 3, 4, 5, 6, 7]]), torch.tensor([[1, 2, 3, 9, 5, 6, 7]])
                    clean_out, _, donors = capture(model, clean)
                    corrupt_out, prefixes, _ = capture(model, corrupt)
                    expected = full_replay(model, corrupt, prefixes, donors, patches, score_ids=scores)
                    service = Service(model)
                    d_out, donor = service.capture('A', clean[0].tolist(), 'donor', [0, 1, 2], scores)
                    r_out, recipient = service.capture('A', corrupt[0].tolist(), 'recipient', [0, 1, 2], scores)
                    for actual, target in ((d_out, clean_out), (r_out, corrupt_out)):
                        torch.testing.assert_close(actual, target[:, -1, scores] if scores else target, atol=1e-6, rtol=1e-5)
                    originals = {key: {i: value.clone() for i, value in state['values'].items()}
                                 for key, state in service.states.items()}
                    visits = []
                    with ExitStack() as hooks:
                        for i, block in enumerate(model.transformer.h):
                            hooks.callback(block.attn.c_attn.register_forward_pre_hook(
                                lambda _m, _a, i=i: visits.append(i)).remove)
                        actual = service.resume('A', recipient, donor, patches, scores)
                    start = min(layer for patch in patches for layer, _ in patch)
                    self.assertEqual(visits, list(range(start, 3)))
                    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
                    for key, values in originals.items():
                        for i, value in values.items():
                            self.assertTrue(torch.equal(value, service.states[key]['values'][i]))
                    with self.assertRaises(KeyError): service.resume('B', recipient, donor, patches, scores)
                    self.assertEqual(service.close('A')['records'], 0)
                    with self.assertRaises(KeyError): service.resume('A', recipient, donor, patches, scores)


if __name__ == '__main__': unittest.main(verbosity=2)
