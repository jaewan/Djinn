"""Targeted tests for the document-analysis workload layer.

Negative cases change exactly one fixture field each, so a failure names the
rule that caught it. These test the helper's state machine over a synthetic
fixture; they establish nothing about the real server's KV binding, admission
or restore semantics, which live in djinn/server and are unverified here.

    CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python -m unittest discover \
      -s OSDI_Evaluation/resubmission_document_analysis -p 'test_workload.py' -v
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import workload as W  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixture.json"


def base_raw() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def write(raw: dict) -> Path:
    tmp = Path(tempfile.mkdtemp()) / "fixture.json"
    tmp.write_text(json.dumps(raw), encoding="utf-8")
    return tmp


def build(raw: dict):
    fx = W.load_fixture(write(raw))
    events = W.enumerate_events(fx)
    W.check_coverage(fx, events)
    return fx, events


class ShippedFixture(unittest.TestCase):
    def test_it_validates_and_covers_the_workflow(self):
        fx, events = build(base_raw())
        ops = [e.op for e in events]
        self.assertEqual(ops[0], W.OP_OPEN)
        self.assertIn(W.OP_TOOL_START, ops)
        self.assertIn(W.OP_TOOL_END, ops)
        self.assertEqual(ops.count(W.OP_CLOSE), 2)

    def test_the_interleaving_under_test_is_present(self):
        _, events = build(base_raw())
        a = [i for i, e in enumerate(events)
             if e.op == W.OP_VISIT and e.session_id == "session-a"]
        b = [i for i, e in enumerate(events)
             if e.op == W.OP_VISIT and e.session_id == "session-b"]
        self.assertGreaterEqual(len(a), 2)
        self.assertTrue(any(a[0] < i < a[-1] for i in b),
                        "session B must execute between A's visits")

    def test_tool_runs_inside_the_parked_interval(self):
        """Corrected 2026-09-06. The tool must start only after the idle phase is
        acknowledged and finish before the session resumes: parking is what frees
        the device, so a tool that ran before the ACK would not exercise the
        workflow at all. The earlier revision asserted the opposite order."""
        _, events = build(base_raw())
        seq = [(e.op, e.detail.get("phase")) for e in events if e.session_id == "session-a"]
        visit = next(i for i, (op, _) in enumerate(seq) if op == W.OP_VISIT)
        idle = next(i for i, (op, ph) in enumerate(seq)
                    if op == W.OP_SIGNAL and ph == W.PHASE_IO_WAIT)
        start = next(i for i, (op, _) in enumerate(seq) if op == W.OP_TOOL_START)
        end = next(i for i, (op, _) in enumerate(seq) if op == W.OP_TOOL_END)
        resume = next(i for i, (op, ph) in enumerate(seq)
                      if op == W.OP_SIGNAL and ph == W.PHASE_COMPUTE)
        self.assertLess(visit, idle, "GPU work completes before IO_WAIT")
        self.assertLess(idle, start, "the tool starts only after the IO_WAIT ack")
        self.assertLess(start, end, "start and completion are distinct observations")
        self.assertLess(end, resume, "the tool completes before the session resumes")

    def test_b_executes_during_the_tool_interval(self):
        """B holding the device between TOOL_START and TOOL_END is the point."""
        _, events = build(base_raw())
        start = next(i for i, e in enumerate(events) if e.op == W.OP_TOOL_START)
        end = next(i for i, e in enumerate(events) if e.op == W.OP_TOOL_END)
        b = [i for i, e in enumerate(events)
             if e.op == W.OP_VISIT and e.session_id == "session-b"]
        self.assertTrue(any(start < i < end for i in b),
                        "session B must execute while A is parked and the tool runs")

    def test_compute_precedes_the_resumed_visit(self):
        _, events = build(base_raw())
        seq = [e for e in events if e.session_id == "session-a"]
        compute = next(i for i, e in enumerate(seq)
                       if e.op == W.OP_SIGNAL and e.detail.get("phase") == W.PHASE_COMPUTE)
        resumed = next(i for i, e in enumerate(seq)
                       if e.op == W.OP_VISIT and e.detail.get("appends_tool_result"))
        self.assertLess(compute, resumed)


class InputIdentity(unittest.TestCase):
    def test_identity_is_stable_across_loads(self):
        self.assertEqual(W.load_fixture(FIXTURE).identity,
                         W.load_fixture(FIXTURE).identity)

    def test_identity_is_insensitive_to_key_order_only(self):
        raw = base_raw()
        reordered = {k: raw[k] for k in sorted(raw)}
        self.assertEqual(W.load_fixture(write(raw)).identity,
                         W.load_fixture(write(reordered)).identity)

    def test_identity_changes_when_content_changes(self):
        raw = base_raw()
        before = W.load_fixture(write(raw)).identity
        raw["visits"][0]["max_new_tokens"] = 33
        self.assertNotEqual(before, W.load_fixture(write(raw)).identity)


class Retrieval(unittest.TestCase):
    def test_tool_returns_real_selected_document_text(self):
        raw = base_raw()
        hits = W.retrieve(raw["corpus"], raw["tool_calls"]["tc-1"]["query"], 1)
        self.assertEqual(hits[0]["doc_id"], "doc-gqa")
        source = next(d for d in raw["corpus"] if d["doc_id"] == "doc-gqa")["text"]
        self.assertEqual(hits[0]["text"], source,
                         "the tool must return actual corpus content verbatim")

    def test_tool_text_reaches_the_dependent_visit(self):
        raw = base_raw()
        _, events = build(raw)
        appended = next(e for e in events
                        if e.op == W.OP_VISIT and e.detail.get("appends_tool_result"))
        self.assertIn("eight times less cache", appended.detail["tool_text"])

    def test_query_with_no_terms_is_refused(self):
        with self.assertRaises(W.FixtureError):
            W.retrieve(base_raw()["corpus"], "   ", 1)


class NegativeCases(unittest.TestCase):
    """One field changed per case."""

    def test_tool_result_appended_twice_is_refused(self):
        raw = base_raw()
        raw["visits"].append({
            "visit_id": "a3", "session_id": "session-a",
            "prompt": "again", "max_new_tokens": 8, "requires_tool_result": "tc-1"})
        raw["order"].append("a3")
        with self.assertRaisesRegex(W.FixtureError, "more than once"):
            build(raw)

    def test_wrong_session_consuming_the_result_is_refused(self):
        raw = base_raw()
        raw["visits"][2]["session_id"] = "session-b"
        with self.assertRaisesRegex(W.FixtureError, "belongs to session"):
            build(raw)

    def test_result_consumed_before_it_is_produced_is_refused(self):
        raw = base_raw()
        raw["order"] = ["a2", "a1", "b1"]
        with self.assertRaisesRegex(W.FixtureError, "never started"):
            build(raw)

    def test_repeated_execution_of_a_declared_visit_is_refused(self):
        """Replaces an 'after close' test that passed for the wrong reason: the
        old order ['a1','b1','a2','a2'] was rejected as a repeated visit, not
        because anything ran after CLOSE_SESSION."""
        raw = base_raw()
        raw["order"] = ["a1", "b1", "a2", "a2"]
        with self.assertRaisesRegex(W.FixtureError, "more than once in order"):
            build(raw)

    def test_duplicate_visit_id_in_the_declaration_is_refused(self):
        raw = base_raw()
        raw["visits"].append(dict(raw["visits"][1], session_id="session-b"))
        with self.assertRaisesRegex(W.FixtureError, "duplicate visit_id"):
            build(raw)

    def test_repeated_tool_emission_is_refused(self):
        """[a1, a1, ...] would run the same tool twice; so would two visits
        declaring the same emits_tool_call."""
        raw = base_raw()
        raw["visits"].append({"visit_id": "a1b", "session_id": "session-a",
                              "prompt": "again", "max_new_tokens": 8,
                              "emits_tool_call": "tc-1"})
        raw["order"] = ["a1", "a1b", "b1", "a2"]
        with self.assertRaisesRegex(W.FixtureError, "emitted more than once"):
            build(raw)

    def test_tool_output_missing_is_refused(self):
        raw = base_raw()
        raw["tool_calls"]["tc-1"]["query"] = "zzzz nonexistent terminology"
        with self.assertRaisesRegex(W.FixtureError, "produced no output"):
            build(raw)

    def test_unconsumed_tool_result_is_refused(self):
        raw = base_raw()
        del raw["visits"][2]["requires_tool_result"]
        with self.assertRaisesRegex(W.FixtureError, "never appended"):
            build(raw)

    def test_tool_call_declared_for_another_session_is_refused(self):
        raw = base_raw()
        raw["tool_calls"]["tc-1"]["session_id"] = "session-b"
        with self.assertRaisesRegex(W.FixtureError, "declared for session"):
            build(raw)

    def test_tool_call_placed_directly_in_order_is_refused(self):
        raw = base_raw()
        raw["order"] = ["a1", "tc-1", "b1", "a2"]
        with self.assertRaisesRegex(W.FixtureError, "emitted by a visit"):
            build(raw)

    def test_missing_required_field_is_refused(self):
        raw = base_raw()
        del raw["corpus"]
        with self.assertRaisesRegex(W.FixtureError, "missing required field"):
            build(raw)

    def test_malformed_json_is_refused(self):
        tmp = Path(tempfile.mkdtemp()) / "bad.json"
        tmp.write_text("{not json", encoding="utf-8")
        with self.assertRaisesRegex(W.FixtureError, "not valid JSON"):
            W.load_fixture(tmp)

    def test_wrong_schema_version_is_refused(self):
        raw = base_raw()
        raw["schema"] = "document-analysis/999"
        with self.assertRaisesRegex(W.FixtureError, "schema"):
            build(raw)

    def test_unknown_session_in_a_visit_is_refused(self):
        raw = base_raw()
        raw["visits"][1]["session_id"] = "session-z"
        with self.assertRaisesRegex(W.FixtureError, "unknown session"):
            build(raw)

    def test_non_positive_token_budget_is_refused(self):
        raw = base_raw()
        raw["visits"][0]["max_new_tokens"] = 0
        with self.assertRaisesRegex(W.FixtureError, "positive max_new_tokens"):
            build(raw)

    def test_single_session_fixture_fails_coverage(self):
        raw = base_raw()
        raw["visits"] = [v for v in raw["visits"] if v["session_id"] == "session-a"]
        raw["order"] = ["a1", "a2"]
        raw["sessions"] = ["session-a"]
        with self.assertRaisesRegex(W.FixtureError, "at least two sessions"):
            build(raw)

    def test_no_interleaved_session_fails_coverage(self):
        raw = base_raw()
        raw["order"] = ["a1", "a2", "b1"]
        with self.assertRaisesRegex(W.FixtureError, "must execute between"):
            build(raw)


class ApprovalGating(unittest.TestCase):
    def test_benchmark_refuses_without_a_service_objective(self):
        fx = W.load_fixture(FIXTURE)
        self.assertIsNone(fx.service_objective)
        with self.assertRaisesRegex(W.ApprovalError, "response objective"):
            W.require_service_objective(fx)

    def test_cli_dry_run_succeeds_and_benchmark_refuses(self):
        self.assertEqual(W.main(["--fixture", str(FIXTURE), "--dry-run"]), 0)
        self.assertEqual(W.main(["--fixture", str(FIXTURE), "--benchmark"]), 3)

    def test_cli_reports_malformed_fixture_without_traceback(self):
        tmp = Path(tempfile.mkdtemp()) / "bad.json"
        tmp.write_text("{}", encoding="utf-8")
        self.assertEqual(W.main(["--fixture", str(tmp), "--dry-run"]), 2)


class NoHeavyImports(unittest.TestCase):
    def test_helper_pulls_in_no_ml_stack(self):
        """The helper must stay runnable without Djinn, torch or transformers."""
        for mod in ("torch", "transformers", "djinn"):
            self.assertNotIn(mod, sys.modules,
                             f"{mod} was imported; the helper must stay stdlib-only")


if __name__ == "__main__":
    unittest.main()
