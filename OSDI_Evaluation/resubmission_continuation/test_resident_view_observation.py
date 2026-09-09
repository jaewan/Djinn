"""CPU controls for physical allocation/binding observation, not CUDA proof."""
from types import SimpleNamespace
import unittest
import torch

from resident_view_observation import resident_views


class ObservationTests(unittest.TestCase):
    def fixture(self, alias=False):
        # Nonzero base offset catches an arena-storage-relative offset mistake.
        arena = torch.zeros(128, dtype=torch.uint8)
        buffer = arena[32:96]
        model = torch.nn.Module()
        model.register_parameter('a', torch.nn.Parameter(buffer[16:32].view(torch.float32)))
        model.register_parameter('b', model.a)
        alloc = lambda offset: SimpleNamespace(is_resident=True, offset=offset,
            size_bytes=16, dtype=torch.float32, shape=(4,))
        reg = SimpleNamespace(layer_allocations={'a': alloc(16 if alias else 0), 'b': alloc(16)})
        return model, buffer, reg

    def test_separate_allocations_are_not_confused_with_tied_binding(self):
        rows = resident_views(*self.fixture())
        self.assertEqual([r['offset_bytes'] for r in rows], [0, 16])
        self.assertEqual([r['binding_offset_bytes'] for r in rows], [16, 16])
        self.assertTrue(all(r['binding_storage_is_ring'] for r in rows))

    def test_alias_allocations_and_binding_share_one_view(self):
        rows = resident_views(*self.fixture(True))
        self.assertEqual([r['offset_bytes'] for r in rows], [16, 16])
        self.assertEqual([r['binding_offset_bytes'] for r in rows], [16, 16])
        self.assertEqual(rows[0]['binding_shape'], rows[0]['shape'])
        self.assertEqual(rows[0]['binding_stride'], rows[0]['stride'])

    def test_detached_wrong_storage_is_observed_even_when_values_equal(self):
        model, buffer, reg = self.fixture(True)
        model.a.data = model.a.detach().clone()
        self.assertTrue(all(not r['binding_storage_is_ring'] for r in resident_views(model, buffer, reg)))

    def test_missing_binding_is_not_skipped(self):
        model, buffer, reg = self.fixture()
        del model.b
        with self.assertRaises(KeyError):
            resident_views(model, buffer, reg)

    def test_streamed_allocation_does_not_claim_residency(self):
        model, buffer, reg = self.fixture()
        reg.layer_allocations['a'].is_resident = False
        self.assertEqual([r['name'] for r in resident_views(model, buffer, reg)], ['b'])


if __name__ == '__main__':
    unittest.main()
