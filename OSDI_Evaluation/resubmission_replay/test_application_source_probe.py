"""CPU schema checks and controlled tests of pinned upstream scheduler methods.

The scheduler tests inject synthetic completion times. They explain clock
semantics, not LMCache performance or an observed operator idle distribution.
"""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

from application_source_probe import characterize, sha

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "artifacts/resubmission/20260906_application_source_probe/sources/lmcache/benchmarks/multi_round_qa/multi-round-qa.py"
SOURCE_SHA = "1ce7c87a97a23d2421bf0b3c0f5dba1c92a63286c4a502ab6285c4c13c3e49f7"


class CharacterizationTests(unittest.TestCase):
    def setUp(self):
        self.records = [{"id": "a", "annotation": {
            "dialogue_break": ["First question?", "And its change?"],
            "turn_program": ["1", "subtract(2, 1)"], "exe_ans_list": [1, 1]}}]

    def test_content_is_not_timing_or_value_evidence(self):
        result = characterize(self.records)
        self.assertEqual(result["question_turns"], 2)
        self.assertFalse(result["performance_pilot_selected"])
        for field in ("real_idle_distribution", "observed_live_kv_bytes",
                      "competing_demand_trace", "application_response_requirement",
                      "native_model_quality"):
            self.assertIsNone(result[field])

    def test_missing_answer_not_counted_as_complete_annotation(self):
        self.records[0]["annotation"]["exe_ans_list"].pop()
        self.assertEqual(characterize(self.records)["incomplete_program_or_answer_lists"], ["a"])

    def test_duplicate_conversation_refused(self):
        self.records.append(copy.deepcopy(self.records[0]))
        with self.assertRaises(ValueError):
            characterize(self.records)

    def test_empty_split_refused(self):
        with self.assertRaises(ValueError):
            characterize([])

    def test_empty_question_refused(self):
        self.records[0]["annotation"]["dialogue_break"][1] = ""
        with self.assertRaises(ValueError):
            characterize(self.records)


def load_scheduler_methods():
    data = SOURCE.read_bytes()
    if sha(data) != SOURCE_SHA:
        raise ValueError("upstream source changed; do not silently repin this diagnostic")
    tree = ast.parse(data)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "UserSession")
    selected = {"step", "_launch_new_request", "_on_request_finished"}
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name in selected]
    if {node.name for node in methods} != selected:
        raise ValueError("missing source methods")
    namespace = {"RequestExecutor": object, "Response": object,
                 "logger": SimpleNamespace(debug=lambda *a: None, warning=lambda *a: None)}
    # Execute only the three inspected methods, not upstream module imports,
    # CLI code, network client, or benchmark runner.
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return {name: namespace[name] for name in selected}


@unittest.skipUnless(SOURCE.is_file(), "run application_source_probe acquisition first")
class UpstreamClockTests(unittest.TestCase):
    def session(self):
        class History(list):
            def on_user_query(self, value):
                self.append(value)

            def on_system_response(self, value):
                self.append(value)

        class Session:
            def _build_system_prompt(self):
                return ""

            def _build_new_question(self):
                self.question_id += 1
                return "question"

            def _update_result(self, response):
                pass

        for name, method in load_scheduler_methods().items():
            setattr(Session, name, method)
        session = Session()
        session.user_config = SimpleNamespace(num_rounds=3, gap_between_requests=10,
                                               answer_len=8, user_id=0)
        session.last_request_time = None
        session.last_unfinished_log = 0
        session.question_id = 0
        session.use_sharegpt = False
        session.has_unfinished_request = False
        session.chat_history = History()
        executor = SimpleNamespace(launch_request=lambda *a, **kw: None)
        response = SimpleNamespace(body="answer", prompt_tokens=1, generation_tokens=1)
        return session, executor, response

    def test_launch_gap_is_not_idle_duration(self):
        session, executor, response = self.session()
        session.step(0.0, executor)
        self.assertTrue(session.has_unfinished_request)
        # Synthetic service completion at t=2, NOT an observed serving time.
        session._on_request_finished(response)
        session.step(2.0, executor)
        session.step(10.0, executor)
        self.assertEqual(session.question_id, 1)  # source uses strict >
        session.step(10.001, executor)
        self.assertEqual(session.question_id, 2)
        self.assertAlmostEqual(session.last_request_time - 2.0, 8.001)

    def test_slow_request_erases_most_of_the_nominal_gap(self):
        session, executor, response = self.session()
        session.step(0.0, executor)
        session.step(10.001, executor)
        self.assertEqual(session.question_id, 1)  # unfinished request fences launch
        session._on_request_finished(response)  # synthetic completion at t=12
        session.step(12.001, executor)
        self.assertEqual(session.question_id, 2)
        self.assertAlmostEqual(session.last_request_time - 12.0, .001)


if __name__ == "__main__":
    unittest.main()
