"""Bounded CPU tensor/signature tests and pure integrity-reducer mutations."""
import copy
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r9s_integrity import CONTROL_KINDS, PHASES, reduce_integrity, tree_signature


class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.set_num_threads(1)
        if torch.cuda.is_initialized():
            raise RuntimeError('these tests require a CPU-only execution context')

    def cache(self, length=3, offset=0, dtype=None):
        torch = self.torch
        dtype = torch.float16 if dtype is None else dtype
        key = (torch.arange(2 * length * 4, dtype=torch.float32).reshape(1, 2, length, 4) + offset).to(dtype)
        return ((key, key + 1),)

    def report(self):
        original = tree_signature(self.cache())
        different = tree_signature(self.cache(offset=2))
        shorter = tree_signature(self.cache(length=2))
        report = {'schema': 'r9s-kv-integrity/1', 'expected': [{'id': 'a', 'cache_len': 3}],
            'records': [{'id': 'a', 'owner_id': 'a', 'phase': phase,
                         'placement': 'host' if phase == 'host_after_park' else 'device',
                         'cache_len': 3, 'signature': copy.deepcopy(original)} for phase in PHASES],
            'controls': []}
        for kind in CONTROL_KINDS:
            sid = 'control-' + kind
            report['controls'].append({'kind': kind, 'id': sid, 'injected_source_id': 'other-session',
                'expected': {'owner_id': sid, 'cache_len': 3, 'signature': copy.deepcopy(original)},
                'observed': {'owner_id': sid, 'cache_len': 2 if kind == 'stale_image' else 3,
                             'signature': copy.deepcopy(shorter if kind == 'stale_image' else different)}})
            if kind == 'wrong_owner':
                report['controls'][-1]['source_signature'] = copy.deepcopy(different)
            if kind == 'stale_image':
                report['controls'][-1]['older_image'] = copy.deepcopy(report['controls'][-1]['observed'])
        return report

    def test_import_is_lazy(self):
        subprocess.run([sys.executable, '-B', '-c',
            'import sys; import r9s_integrity; assert "torch" not in sys.modules'],
            cwd=Path(__file__).resolve().parent, check=True)

    def test_signatures_preserve_logical_values_and_ignore_wrappers_strides(self):
        torch = self.torch
        original = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).transpose(1, 2)
        self.assertFalse(original.is_contiguous())
        signature = tree_signature(original)
        self.assertEqual(signature, tree_signature(original.contiguous()))
        self.assertEqual(signature, tree_signature([[original]]))
        self.assertEqual(signature['nbytes'], 24 * 4)
        self.assertEqual(signature['shapes'], [[2, 4, 3]])
        self.assertEqual(signature['dtypes'], ['float32'])
        self.assertEqual(signature['tensor_count'], 1)
        self.assertTrue(signature['finite'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_bfloat16_hashing_and_leaf_order_dtype_shape_discrimination(self):
        torch = self.torch
        tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4).to(torch.bfloat16).transpose(0, 1)
        self.assertEqual(tree_signature(tensor), tree_signature(tensor.contiguous()))
        self.assertEqual(tree_signature(tensor)['nbytes'], 24)
        a, b = tensor, tensor + 1
        self.assertNotEqual(tree_signature([a, b])['sha256'], tree_signature([b, a])['sha256'])
        self.assertNotEqual(tree_signature(a)['sha256'], tree_signature(a.float())['sha256'])
        self.assertNotEqual(tree_signature(a)['sha256'], tree_signature(a.reshape(2, 6))['sha256'])
        self.assertNotEqual(tree_signature(a)['sha256'], tree_signature(b)['sha256'])

    def test_cache_adapter_and_nonfinite_reporting(self):
        torch = self.torch
        cache = self.cache()

        class Adapter:
            def to_legacy_cache(self):
                return cache

        self.assertEqual(tree_signature(Adapter()), tree_signature(cache))
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value):
                modified = self.cache(dtype=torch.float32)
                modified[0][0][0, 0, 0, 0] = value
                self.assertFalse(tree_signature(modified)['finite'])

    def test_complex_conjugate_views_hash_logical_values(self):
        tensor = self.torch.tensor([1 + 2j, 3 - 4j], dtype=self.torch.complex64)
        view = tensor.conj()
        self.assertTrue(view.is_conj())
        self.assertEqual(tree_signature(view), tree_signature(view.resolve_conj()))
        self.assertNotEqual(tree_signature(view)['sha256'], tree_signature(tensor)['sha256'])

    def test_empty_unsupported_and_cyclic_inputs_are_rejected(self):
        torch = self.torch
        cyclic = []
        cyclic.append(cyclic)
        for bad in ([], (), [torch.ones(1), []], torch.empty(0), None, 7, {'key': torch.ones(1)}, cyclic,
                    torch.ones(2, device='meta'), torch.eye(2).to_sparse()):
            with self.subTest(kind=type(bad).__name__), self.assertRaises((TypeError, ValueError)):
                tree_signature(bad)

    def test_positive_and_real_finite_negative_controls(self):
        report = self.report()
        reduced = reduce_integrity(report)
        self.assertTrue(reduced['qualified'], reduced)
        self.assertFalse(reduced['runtime_arbitrary_corruption_detection_claimed'])
        self.assertFalse(reduced['public_cleanup_checked_here'])
        self.assertTrue(all(c['rejected_by_independent_oracle'] for c in reduced['controls']))

    def test_mutations(self):
        mutations = {
            'missing positive record': lambda r: r['records'].pop(),
            'duplicate positive record': lambda r: r['records'].append(copy.deepcopy(r['records'][0])),
            'unknown phase': lambda r: r['records'][0].update(phase='ack'),
            'wrong positive owner': lambda r: r['records'][0].update(id='other'),
            'wrong observed owner': lambda r: r['records'][0].update(owner_id='other'),
            'missing observed owner': lambda r: r['records'][0].pop('owner_id'),
            'wrong placement': lambda r: r['records'][1].update(placement='device'),
            'missing placement': lambda r: r['records'][0].pop('placement'),
            'missing signature': lambda r: r['records'][0].pop('signature'),
            'missing digest': lambda r: r['records'][0]['signature'].pop('sha256'),
            'nonfinite positive': lambda r: r['records'][0]['signature'].update(finite=False),
            'wrong restored digest': lambda r: r['records'][2]['signature'].update(sha256='f' * 64),
            'wrong cache boundary': lambda r: r['records'][0].update(cache_len=2),
            'shape contradicts boundary': lambda r: r['records'][0]['signature']['shapes'][0].__setitem__(-2, 2),
            'floating dimension': lambda r: r['records'][0]['signature']['shapes'][0].__setitem__(0, 1.0),
            'wrong dtype': lambda r: r['records'][0]['signature']['dtypes'].__setitem__(0, 'float32'),
            'wrong bytes': lambda r: r['records'][0]['signature'].update(nbytes=1),
            'wrong tensor count': lambda r: r['records'][0]['signature'].update(tensor_count=1),
            'duplicate offered': lambda r: r['expected'].append(copy.deepcopy(r['expected'][0])),
            'boolean boundary': lambda r: r['expected'][0].update(cache_len=True),
            'no offered sessions': lambda r: r.update(expected=[]),
            'missing control': lambda r: r['controls'].pop(),
            'duplicate control': lambda r: r['controls'].append(copy.deepcopy(r['controls'][0])),
            'same owner source': lambda r: r['controls'][0].update(injected_source_id=r['controls'][0]['id']),
            'missing actual source': lambda r: r['controls'][0].pop('source_signature'),
            'wrong actual source': lambda r: r['controls'][0]['source_signature'].update(sha256='e' * 64),
            'nonfinite actual source': lambda r: r['controls'][0]['source_signature'].update(finite=False),
            'owner label alone': lambda r: r['controls'][0].update(observed=copy.deepcopy(r['controls'][0]['expected']), rejected=True),
            'different owner label': lambda r: r['controls'][0]['observed'].update(owner_id='foreign'),
            'finite corruption unchanged': lambda r: r['controls'][1].update(observed=copy.deepcopy(r['controls'][1]['expected']), rejected=True),
            'NaN corruption substitute': lambda r: r['controls'][1]['observed']['signature'].update(finite=False),
            'stale label alone': lambda r: r['controls'][2].update(observed=copy.deepcopy(r['controls'][2]['expected']), rejected=True),
            'stale unchanged digest': lambda r: r['controls'][2]['observed']['signature'].update(sha256=r['controls'][2]['expected']['signature']['sha256']),
            'stale false length': lambda r: r['controls'][2]['observed'].update(cache_len=3),
            'missing older image': lambda r: r['controls'][2].pop('older_image'),
            'wrong older digest': lambda r: r['controls'][2]['older_image']['signature'].update(sha256='e' * 64),
            'wrong older boundary': lambda r: r['controls'][2]['older_image'].update(cache_len=1),
            'wrong older owner': lambda r: r['controls'][2]['older_image'].update(owner_id='other'),
            'malformed row': lambda r: r['records'].__setitem__(0, None),
            'malformed control': lambda r: r['controls'].__setitem__(0, None),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                report = self.report()
                mutate(report)
                report['qualified'] = True
                self.assertFalse(reduce_integrity(report)['qualified'])

    def test_finite_same_shape_actual_byte_change_fails_positive_gate(self):
        report = self.report()
        changed = self.cache()
        changed[0][1][0, 1, 2, 3] += 1
        report['records'][2]['signature'] = tree_signature(changed)
        reduced = reduce_integrity(report)
        self.assertTrue(reduced['checks']['records_well_formed_and_finite'])
        self.assertFalse(reduced['checks']['resident_host_restore_equal'])
        self.assertFalse(reduced['qualified'])


if __name__ == '__main__':
    unittest.main()
