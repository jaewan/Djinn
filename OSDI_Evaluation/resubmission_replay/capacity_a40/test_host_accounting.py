"""H1: host categories must stay separable, and absent readings must stay absent."""
import unittest

from OSDI_Evaluation.resubmission_replay.capacity_a40.host_accounting import (
    accountings,
    categorize,
    summarize,
)


def process(pid=1, rss=100, anon=10, file=80, shmem=10, lck=0, swap=0, rollup=True):
    fields = {'VmRSS': rss, 'RssAnon': anon, 'RssFile': file,
              'RssShmem': shmem, 'VmLck': lck, 'VmSwap': swap}
    row = dict(pid=pid, fields=fields, rollup={}, unreadable=[])
    if rollup:
        row['rollup'] = {'Private_Dirty': anon, 'Private_Clean': file // 2,
                         'Shared_Dirty': 0, 'Shared_Clean': file // 2,
                         'Pss': rss - shmem // 2}
    return row


def observation(*processes, available=1000, time_ns=1):
    return dict(time_ns=time_ns, processes=list(processes),
                host=dict(available=available))


class CategorizeTests(unittest.TestCase):
    def test_totals_sum_across_the_owned_tree(self):
        c = categorize(observation(process(1), process(2)))
        self.assertEqual(c['processes'], 2)
        self.assertEqual(c['totals']['raw_rss'], 200)
        self.assertEqual(c['totals']['anonymous'], 20)
        self.assertEqual(c['totals']['file_backed'], 160)
        self.assertEqual(c['incomplete'], [])

    def test_absent_rollup_is_recorded_as_incomplete_not_zero(self):
        c = categorize(observation(process(1, rollup=False)))
        self.assertIn('private_dirty', c['incomplete'])
        self.assertIn('pss', c['incomplete'])
        self.assertFalse(accountings(c['totals'], c['incomplete'])['complete'])

    def test_one_unreadable_process_makes_the_whole_category_a_lower_bound(self):
        c = categorize(observation(process(1), process(2, rollup=False)))
        self.assertIn('pss', c['incomplete'])
        note = accountings(c['totals'], c['incomplete'])['caveats']
        self.assertTrue(any('lower bound' in x for x in note))

    def test_empty_observation_is_not_an_error_but_is_empty(self):
        c = categorize(dict(time_ns=1, processes=[]))
        self.assertEqual(c['totals']['raw_rss'], 0)
        self.assertEqual(c['processes'], 0)


class AccountingTests(unittest.TestCase):
    def totals(self, **overrides):
        base = dict(raw_rss=1000, anonymous=100, file_backed=880, shmem=20,
                    locked=0, private_dirty=100, private_clean=440,
                    shared_dirty=0, shared_clean=440, pss=900, swap=0)
        base.update(overrides)
        return base

    def test_rules_are_reported_side_by_side(self):
        r = accountings(self.totals(), [])
        self.assertEqual(r['rules']['raw_owned_rss']['bytes'], 1000)
        self.assertEqual(r['rules']['irreclaimable_lower_bound']['bytes'], 200)
        self.assertEqual(r['rules']['proportional_pss']['bytes'], 900)
        self.assertEqual(r['rules']['rss_less_clean_file_pages']['bytes'], 120)
        self.assertTrue(all(x['complete'] for x in r['rules'].values()))

    def test_a_rule_missing_an_input_reports_none_not_a_number(self):
        """Without smaps_rollup, Pss sums to 0 and would read as zero sharing."""
        r = accountings(self.totals(pss=0, private_clean=0, shared_clean=0),
                        ['pss', 'private_clean', 'shared_clean'])
        self.assertIsNone(r['rules']['proportional_pss']['bytes'])
        self.assertFalse(r['rules']['proportional_pss']['complete'])
        self.assertIsNone(r['rules']['rss_less_clean_file_pages']['bytes'])
        # Raw RSS needs nothing that is missing, so it still reports.
        self.assertEqual(r['rules']['raw_owned_rss']['bytes'], 1000)

    def test_no_rule_is_presented_as_authoritative(self):
        caveats = ' '.join(accountings(self.totals(), [])['caveats'])
        self.assertIn('owner decision', caveats)
        self.assertIn('not authoritative', caveats.replace('no rule here is ', 'not '))

    def test_pinning_is_never_asserted_to_be_zero(self):
        """A small VmLck does not mean little CUDA-pinned memory."""
        caveats = ' '.join(accountings(self.totals(locked=0), [])['caveats'])
        self.assertIn('unknown, not zero', caveats)

    def test_clean_file_pages_are_not_called_reclaimable(self):
        caveats = ' '.join(accountings(self.totals(), [])['caveats'])
        self.assertIn('not equivalent to safely reclaimable', caveats)

    def test_rule_never_goes_negative(self):
        r = accountings(self.totals(raw_rss=10, private_clean=500, shared_clean=500), [])
        self.assertEqual(r['rules']['rss_less_clean_file_pages']['bytes'], 0)


class SummarizeTests(unittest.TestCase):
    def test_peaks_are_per_category_and_the_peak_sample_is_kept(self):
        rows = [observation(process(1, rss=100, anon=10), time_ns=1, available=900),
                observation(process(1, rss=500, anon=400), time_ns=2, available=400)]
        s = summarize(rows)
        self.assertEqual(s['samples'], 2)
        self.assertEqual(s['peaks']['raw_rss'], 500)
        self.assertEqual(s['peaks']['anonymous'], 400)
        self.assertEqual(s['at_peak_raw_rss']['time_ns'], 2)
        self.assertEqual(s['min_host_available'], 400)

    def test_rules_are_computed_at_the_peak_rss_sample(self):
        rows = [observation(process(1, rss=100, anon=90), time_ns=1),
                observation(process(1, rss=500, anon=10), time_ns=2)]
        self.assertEqual(summarize(rows)['rules']['raw_owned_rss']['bytes'], 500)

    def test_an_earlier_incomplete_sample_does_not_unmeasure_the_peak(self):
        """A transient child missing once must not blank the peak observation."""
        rows = [observation(process(1, rss=100, rollup=False), time_ns=1),
                observation(process(1, rss=500), time_ns=2)]
        s = summarize(rows)
        self.assertEqual(s['rules']['proportional_pss']['complete'], True)
        # Still surfaced, rather than silently dropped.
        self.assertIn('pss', s['incomplete_any_sample'])

    def test_each_rule_anchors_at_the_peak_of_its_own_quantity(self):
        """Peak RSS and peak committed memory are different moments."""
        rows = [observation(process(1, rss=100, anon=90), time_ns=1),
                observation(process(1, rss=500, anon=10), time_ns=2)]
        s = summarize(rows)
        self.assertEqual(s['rule_anchor_time_ns']['raw_owned_rss'], 2)
        self.assertEqual(s['rule_anchor_time_ns']['irreclaimable_lower_bound'], 1)
        self.assertEqual(s['rules']['raw_owned_rss']['bytes'], 500)

    def test_a_gap_anywhere_makes_the_peak_uncertain_even_if_the_anchor_is_clean(self):
        """A sample that could not report may hide a higher true peak."""
        rows = [observation(process(1, rss=100), time_ns=1),
                observation(process(1, rss=500, rollup=False), time_ns=2)]
        s = summarize(rows)
        pss = s['rules']['proportional_pss']
        # Computable at its anchor...
        self.assertTrue(pss['complete'])
        self.assertIsNotNone(pss['bytes'])
        # ...but not certainly the peak.
        self.assertFalse(pss['peak_certain'])
        self.assertIn('pss', pss['unmeasured_in_some_sample'])
        # Raw RSS was readable throughout, so its peak is certain.
        self.assertTrue(s['rules']['raw_owned_rss']['peak_certain'])
        self.assertEqual(s['rules']['raw_owned_rss']['bytes'], 500)

    def test_empty_file_is_refused(self):
        with self.assertRaises(ValueError):
            summarize([])


if __name__ == '__main__':
    unittest.main()
