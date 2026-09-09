"""Stdlib-only discriminating tests; no imports of Djinn, torch or pytest hooks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from reconcile import digest, reduce_cohort, signatures_match, unique_pairs, verify_historical_manifest


class ReductionTests(unittest.TestCase):
    def setUp(self):
        self.config = {"turns": 2, "reason_tokens": 0, "slo_ms": 30.0}
        self.cohort = {"n": 1, "arm": "djinn", "n_failed": 0,
                       "clients": {"c00": {"returncode": 0}}, "window": [1.0, 3.0]}
        self.signature = {"sha256": "a" * 64, "shape": [8]}
        self.steps = {"prefill", "turn0_tool", "turn1_tool", "finalize"}
        self.expected = {k: copy.deepcopy(self.signature) for k in self.steps}
        self.reports = {"c00": {"label": "c00", "arm": "djinn", "completed": True,
                                 "turn_latencies_ms": [10, 20], "errors": [], "seed": 7,
                                 "output_signatures": copy.deepcopy(self.expected)}}

    def reduce(self):
        return reduce_cohort(self.cohort, self.reports, self.config, {"7": self.expected})

    def test_success_is_not_application_goodput(self):
        r = self.reduce()
        self.assertEqual(r["oracle_qualified_clients"], 1)
        self.assertEqual(r["matched_output_checkpoints"], 4)
        self.assertEqual(r["observed_completed_clients_per_window_second"], .5)
        self.assertIsNone(r["correct_useful_application_goodput"])

    def test_mutated_late_completion_does_not_pass_slo(self):
        self.reports["c00"]["turn_latencies_ms"][-1] = 300
        r = self.reduce()
        self.assertEqual(r["historical_plot_completed_clients"], 1)
        self.assertEqual(r["clients_with_every_recorded_turn_within_slo"], 0)
        self.assertFalse(r["cohort_sustained_under_declared_p95_slo"])

    def test_missing_client_not_success(self):
        self.reports.clear()
        r = self.reduce()
        self.assertEqual(r["missing_clients"], ["c00"])
        self.assertEqual(r["reported_completed_validated"], 0)
        self.assertFalse(r["cohort_sustained_under_declared_p95_slo"])

    def test_crash_overrides_completed_boolean(self):
        self.cohort["clients"]["c00"]["returncode"] = -9
        self.assertEqual(self.reduce()["reported_completed_validated"], 0)

    def test_missing_return_code_not_success(self):
        self.cohort["clients"].clear()
        self.assertEqual(self.reduce()["reported_completed_validated"], 0)

    def test_error_overrides_completed_boolean(self):
        self.reports["c00"]["errors"] = ["worker failed"]
        self.assertEqual(self.reduce()["oracle_qualified_clients"], 0)

    def test_lost_final_turn_not_success(self):
        self.reports["c00"]["turn_latencies_ms"].pop()
        self.assertEqual(self.reduce()["reported_completed_validated"], 0)

    def test_invalid_latency_and_wrong_identity(self):
        for value in (float("nan"), -1, True):
            self.reports["c00"]["turn_latencies_ms"] = [10, value]
            self.assertEqual(self.reduce()["malformed_clients"], ["c00"])
        self.reports["c00"]["turn_latencies_ms"] = [10, 20]
        self.reports["c00"]["label"] = "c01"
        self.assertEqual(self.reduce()["malformed_clients"], ["c00"])

    def test_bad_output_and_missing_checkpoint(self):
        for mutation in ("hash", "shape", "missing"):
            self.reports["c00"]["output_signatures"] = copy.deepcopy(self.expected)
            actual = self.reports["c00"]["output_signatures"]
            if mutation == "missing":
                actual.pop("finalize")
            else:
                actual["finalize"]["sha256" if mutation == "hash" else "shape"] = "b" * 64 if mutation == "hash" else [1]
            self.assertEqual(self.reduce()["oracle_qualified_clients"], 0)

    def test_absent_or_empty_oracle_not_vacuous(self):
        self.assertFalse(signatures_match({}, {}, set()))
        r = reduce_cohort(self.cohort, self.reports, self.config)
        self.assertIsNone(r["oracle_qualified_clients"])

    def test_zero_window_refused(self):
        self.cohort["window"] = [1, 1]
        with self.assertRaises(ValueError):
            self.reduce()

    def test_duplicate_json_and_unexpected_clients_refused(self):
        with self.assertRaises(ValueError):
            json.loads('{"c00": 1, "c00": 2}', object_pairs_hook=unique_pairs)
        self.reports["c01"] = copy.deepcopy(self.reports["c00"])
        with self.assertRaises(ValueError):
            self.reduce()


class SealTests(unittest.TestCase):
    def test_seal_discriminates_mutation_and_extra_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = b"evidence"
            (root / "data").write_bytes(data)
            (root / "manifest.sha256").write_text(digest(data) + "  data\n")
            self.assertTrue(verify_historical_manifest(root)["verified"])
            (root / "data").write_bytes(b"changed")
            self.assertFalse(verify_historical_manifest(root)["verified"])
            (root / "data").write_bytes(data)
            (root / "extra").write_bytes(b"new")
            self.assertFalse(verify_historical_manifest(root)["verified"])


if __name__ == "__main__":
    unittest.main()
