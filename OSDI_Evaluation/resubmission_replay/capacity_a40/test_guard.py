import unittest
from OSDI_Evaluation.resubmission_replay.capacity_a40.guard import (
    COMMITTED_LIMIT_BYTES,
    committed_bytes,
    owned_swap_bytes,
    violation,
)


class GuardTests(unittest.TestCase):
    def test_safe(self):
        self.assertIsNone(violation(20*2**30,100*2**30,0,set()))

    def test_low_host(self):
        self.assertIsNotNone(violation(9*2**30,0,0,set()))

    def test_high_rss(self):
        self.assertIsNotNone(violation(20*2**30,113*2**30,0,set()))

    def test_swap(self):
        self.assertIsNotNone(violation(20*2**30,0,257*2**20,set()))

    def test_foreign(self):
        self.assertIsNotNone(violation(20*2**30,0,0,{999}))



class CommittedModeTests(unittest.TestCase):
    """The diagnostic rule changes WHICH owned-memory limit applies, nothing else."""

    def test_raw_rss_mode_is_unchanged_by_default(self):
        self.assertIsNotNone(violation(20*2**30, 113*2**30, 0, set()))
        self.assertIsNone(violation(20*2**30, 100*2**30, 0, set()))

    def test_committed_mode_does_not_trip_on_reclaimable_rss(self):
        """112 GiB of clean mapped checkpoint is not a host commitment."""
        self.assertIsNone(violation(20*2**30, 120*2**30, 0, set(),
                                    committed=2*2**30, mode='committed'))

    def test_committed_mode_trips_on_real_commitment(self):
        self.assertIsNotNone(violation(120*2**30, 0, 0, set(),
                                       committed=21*2**30, mode='committed'))

    def test_unreadable_committed_memory_is_failure_not_zero(self):
        self.assertIsNotNone(violation(120*2**30, 0, 0, set(),
                                       committed=None, mode='committed'))

    def test_the_limits_that_protect_the_host_are_identical_in_both_modes(self):
        for mode, committed in (('raw-rss', None), ('committed', 0)):
            self.assertIsNotNone(violation(9*2**30, 0, 0, set(),
                                           committed=committed, mode=mode))
            self.assertIsNotNone(violation(20*2**30, 0, 257*2**20, set(),
                                           committed=committed, mode=mode))
            self.assertIsNotNone(violation(20*2**30, 0, 0, {999},
                                           committed=committed, mode=mode))

    def test_committed_bytes_reads_this_process(self):
        import os
        total, unreadable = committed_bytes([os.getpid()])
        self.assertEqual(unreadable, [])
        self.assertGreater(total, 0)

    def test_absent_process_is_reported_unreadable(self):
        total, unreadable = committed_bytes([999999999])
        self.assertEqual(unreadable, [999999999])


if __name__ == '__main__':
    unittest.main()


class OwnedSwapTests(unittest.TestCase):
    """Swap refusals must name memory this run actually moved."""

    def test_owned_swap_is_preferred_over_system_growth(self):
        # The machine swapped heavily; we did not.
        self.assertIsNone(violation(20*2**30, 0, 4*2**30, set(), owned_swap=0))

    def test_owned_swap_over_the_limit_still_refuses(self):
        self.assertIsNotNone(violation(20*2**30, 0, 0, set(),
                                       owned_swap=257*2**20))

    def test_system_growth_is_the_fallback_when_ownership_is_unreadable(self):
        self.assertIsNotNone(violation(20*2**30, 0, 257*2**20, set(),
                                       owned_swap=None))
        self.assertIsNone(violation(20*2**30, 0, 1*2**20, set(), owned_swap=None))

    def test_owned_swap_reads_this_process(self):
        import os
        total, unreadable = owned_swap_bytes([os.getpid()])
        self.assertEqual(unreadable, [])
        self.assertGreaterEqual(total, 0)

    def test_absent_process_is_unreadable_not_zero(self):
        total, unreadable = owned_swap_bytes([999999999])
        self.assertEqual(unreadable, [999999999])
