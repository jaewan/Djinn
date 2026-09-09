"""CPU adversarial accounting; fabricated times do not constitute measurements."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r9s_pressure import matrix
from summarize import summarize_cells, public_timing_breakdown


def rows():
    return [dict(cell=cell, complete_correct_sessions=cell['n'],
                 cohort_s=2. if cell['arm'].startswith('djinn_') else 1.) for cell in matrix()]


class SummaryTests(unittest.TestCase):
    def test_wall_breakdown_does_not_double_count_operations(self):
        report = {'cohort_s': 10., 'round_timings': [{'work_ended_at': 7., 'observation_ended_at': 8.}],
                  'rows': [{'visit_with_phase_and_close_ms': 7000., 'request_ms': 3000.,
                            'submitted_at': 0., 'response_at': 3.,
                            'park_started_at': 3., 'park_ended_at': 4.,
                            'close_started_at': 4., 'close_ended_at': 5.}]}
        result = public_timing_breakdown(report)
        self.assertEqual(sum(result['within_visit_operations_wall_s'].values()), 5.)
        self.assertEqual(result['other_visit_wall_s'], 2.)
        self.assertEqual(result['round_barrier_wall_s'], 1.)
        self.assertEqual(result['other_cohort_wall_s'], 2.)
        self.assertFalse(result['gpu_compute_or_transfer_time_isolated'])
        for mutate in (lambda r: r.update(cohort_s=6.),
                       lambda r: r['rows'][0].update(request_ms=9000.),
                       lambda r: r['rows'][0].update(close_started_at=3.5),
                       lambda r: r['rows'][0].update(park_ended_at=2.)):
            changed = copy.deepcopy(report)
            mutate(changed)
            with self.assertRaises(ValueError):
                public_timing_breakdown(changed)

    def test_full_matrix_ratios_have_explicit_direction_and_no_significance(self):
        result = summarize_cells(rows())
        self.assertEqual(result['offered_sessions_in_revalidated_cells'], 1584)
        self.assertEqual(len(result['comparisons']), 8)
        self.assertEqual(result['complete_correct_sessions'], 1584)
        for comparison in result['comparisons']:
            self.assertTrue(comparison['eligible'])
            self.assertEqual(comparison['ratio_geomean'], 2.)
            self.assertEqual([p['block'] for p in comparison['pairs']], [0, 1, 2])
            self.assertFalse(comparison['statistical_significance_established'])

    def test_fast_incomplete_cohort_is_not_a_speedup(self):
        actual = rows()
        target = next(r for r in actual if r['cell'] == dict(block=1, context=8192, n=80, arm='djinn_resident'))
        target.update(complete_correct_sessions=48, cohort_s=.001)
        result = summarize_cells(actual)
        self.assertEqual(result['complete_correct_sessions'], 1584 - 32)
        self.assertEqual(result['offered_sessions_in_revalidated_cells'], 1584)
        comparison = next(c for c in result['comparisons'] if c['context'] == 8192 and c['n'] == 80 and c['djinn_arm'] == 'djinn_resident')
        self.assertFalse(comparison['eligible'])
        self.assertNotIn('ratio_geomean', comparison)
        self.assertNotIn('pairs', comparison)
        self.assertEqual(comparison['incomplete_blocks'], [1])
        self.assertEqual(sum(c['eligible'] for c in result['comparisons']), 7)

    def test_partial_matrix_does_not_select_successful_prefix_ratios(self):
        for count in (0, 3, 35):
            with self.subTest(count=count):
                result = summarize_cells(rows()[:count])
                self.assertFalse(result['complete_matrix'])
                self.assertEqual(result['comparisons'], [])

    def test_malformed_denominators_times_and_cell_order_refuse(self):
        mutations = [lambda r: r.append(copy.deepcopy(r[-1])),
                     lambda r: r.__setitem__(1, copy.deepcopy(r[0])),
                     lambda r: r.reverse(),
                     lambda r: r[0].update(complete_correct_sessions=9),
                     lambda r: r[0].update(complete_correct_sessions=-1),
                     lambda r: r[0].update(complete_correct_sessions=True),
                     lambda r: r[0].update(cohort_s=0),
                     lambda r: r[0].update(cohort_s=float('nan')),
                     lambda r: r[0].update(cohort_s=float('inf')),
                     lambda r: r[0].update(cohort_s=True)]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                actual = rows()
                mutation(actual)
                with self.assertRaises(ValueError):
                    summarize_cells(actual)


if __name__ == '__main__':
    unittest.main()
