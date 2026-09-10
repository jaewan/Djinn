import unittest
from OSDI_Evaluation.resubmission_replay.capacity_a40.guard import violation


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


if __name__=='__main__':unittest.main()
