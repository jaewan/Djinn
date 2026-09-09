"""Synthetic reducer controls; actual saved outputs receive per-row mutations."""
import copy
import unittest
import torch
from attribution_audit import row_checks


class AuditTests(unittest.TestCase):
    def test_qualification_and_distinct_failure_classes(self):
        output = torch.ones(1, 2, 3, dtype=torch.float16)
        env = {'mode': 'qualify', 'model': 'opt', 'policy': 'pinned_no_clear'}
        row = {'elapsed_ms': 1.0, 'resources': {'cuda_peak_allocated': 100, 'VmHWM': 200},
            'visits': list(range(48)), 'observation': {'cache_clear_calls': 0,
                'copies': [{'bytes': 10, 'source_pinned': True}]}}
        self.assertTrue(all(row_checks(row, output, output, env).values()))
        for kind in ('trace', 'copy', 'pin', 'clear', 'time', 'gpu', 'host', 'output'):
            with self.subTest(kind=kind):
                r = copy.deepcopy(row); value = output
                if kind == 'trace': r['visits'][0] = 1
                elif kind == 'copy': r['observation']['copies'][0]['bytes'] = 0
                elif kind == 'pin': r['observation']['copies'][0]['source_pinned'] = False
                elif kind == 'clear': r['observation']['cache_clear_calls'] = 1
                elif kind == 'time': r['elapsed_ms'] = float('nan')
                elif kind == 'gpu': r['resources']['cuda_peak_allocated'] = 0
                elif kind == 'host': r['resources']['VmHWM'] = 113 * 1024**3
                else: value = output + 1
                self.assertFalse(all(row_checks(r, value, output, env).values()))

    def test_timing_rejects_observation(self):
        output = torch.ones(1)
        row = {'elapsed_ms': 1, 'resources': {'cuda_peak_allocated': 1, 'VmHWM': 1},
               'visits': [], 'observation': None}
        env = {'mode': 'pilot'}
        self.assertTrue(all(row_checks(row, output, output, env).values()))
        row['observation'] = {}
        self.assertFalse(all(row_checks(row, output, output, env).values()))


if __name__ == '__main__': unittest.main()
