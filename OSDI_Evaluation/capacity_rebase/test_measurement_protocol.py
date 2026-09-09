"""The denominator repair: rates must use ACTUAL generated tokens.

`measure_decode` divided elapsed time by `config.generated_tokens`, the
REQUESTED count. An arm that stopped early therefore reported a per-token
latency lower than it achieved, and two arms stopping at different points were
compared as if they had done the same work. Section 8.1 of the resubmission
plan: requested tokens are not completed work.

The interface could not express the truth either -- `run_inference` returned a
bare float -- so the repair changes the interface, and a legacy float-returning
arm now fails loudly rather than being silently credited.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from measurement_protocol import (  # noqa: E402
    ExperimentConfig, InferenceOutcome, MeasurementProtocol,
)


class Arm(MeasurementProtocol):
    """Reports honestly: takes 100 ms per token, may stop before the request."""

    def __init__(self, cfg, produced, legacy=False):
        super().__init__("fake/model", cfg)
        self.produced, self.legacy = produced, legacy
        self.min_seen = None

    def load_model(self):
        self.model_size_gb = 1.0

    def get_model_size_gb(self):
        return 1.0

    def run_inference(self, max_new_tokens, min_new_tokens=None):
        self.min_seen = min_new_tokens
        n = min(self.produced, max_new_tokens)
        if self.legacy:
            return 100.0 * n                       # the old shape
        return InferenceOutcome(elapsed_ms=100.0 * n, tokens_generated=n,
                                stop_reason="eos" if n < max_new_tokens else "length")


def cfg(gen=10):
    c = ExperimentConfig()
    c.generated_tokens = gen
    c.measurement_runs = 1
    c.warmup_runs = 0
    return c


class DecodeDenominator(unittest.TestCase):
    def test_full_length_arm_is_unchanged(self):
        a = Arm(cfg(10), produced=10)
        a.load_model()
        r = a.measure_decode()
        self.assertAlmostEqual(r.decode_results[0].latency_ms, 100.0, places=3)
        self.assertEqual(r.decode_results[0].tokens_generated, 10)

    def test_early_stopping_arm_is_not_flattered(self):
        """The defect: 5 tokens x 100 ms = 500 ms was divided by the REQUESTED
        10, reporting 50 ms/token for an arm that achieved 100."""
        a = Arm(cfg(10), produced=5)
        a.load_model()
        r = a.measure_decode()
        res = r.decode_results[0]
        self.assertEqual(res.tokens_generated, 5, "actual count must be recorded")
        self.assertEqual(res.tokens_requested, 10)
        self.assertAlmostEqual(res.latency_ms, 100.0, places=3,
                               msg="must divide by actual (5), not requested (10)")
        self.assertNotAlmostEqual(res.latency_ms, 50.0, places=1,
                                  msg="50 ms/token is the pre-repair figure")
        self.assertEqual(res.stop_reason, "eos")

    def test_legacy_float_arm_is_refused_not_credited(self):
        a = Arm(cfg(10), produced=5, legacy=True)
        a.load_model()
        with self.assertRaisesRegex(RuntimeError, "did not report actual"):
            a.measure_decode()

    def test_min_new_tokens_is_passed_so_arms_can_match_work(self):
        a = Arm(cfg(10), produced=10)
        a.load_model()
        a.measure_decode()
        self.assertEqual(a.min_seen, 10,
                         "arms must be told the length to pin, or 'matched "
                         "work' is only assumed")


class E2EDenominator(unittest.TestCase):
    def test_e2e_uses_actual_generated_tokens(self):
        a = Arm(cfg(10), produced=4)
        a.load_model()
        r = a.measure_e2e()
        res = r.e2e_results[0]
        self.assertEqual(res.tokens_generated, 4)
        self.assertEqual(res.tokens_requested, 10)
        expected = (a.config.prompt_tokens + 4) * 1000.0 / res.latency_ms
        self.assertAlmostEqual(res.tokens_per_second, expected, places=3)

    def test_e2e_refuses_a_legacy_arm(self):
        a = Arm(cfg(10), produced=4, legacy=True)
        a.load_model()
        with self.assertRaisesRegex(RuntimeError, "did not report actual"):
            a.measure_e2e()


if __name__ == "__main__":
    unittest.main()
