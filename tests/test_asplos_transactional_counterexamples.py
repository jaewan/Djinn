"""Tests for diagnostic labeling, not transactional correctness passes."""

import asyncio
import importlib.util
from pathlib import Path


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "asplos_transactional_counterexamples.py"
_SPEC = importlib.util.spec_from_file_location("asplos_transactional_counterexamples", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_hostile_schedules_are_explicitly_labeled_diagnostics():
    report = asyncio.run(_MODULE.run_all())
    outcomes = {item["name"]: item["outcome"] for item in report["histories"]}

    assert outcomes == {
        "lost_update": "counterexample_reproduced",
        "retry_collision": "counterexample_reproduced",
        "read_mutates_identity": "counterexample_reproduced",
        "epochless_strict_mode_gap": "counterexample_reproduced",
        "admission_only_fence": "counterexample_reproduced",
        "close_lease_versus_borrow": "invariant_satisfied",
        "receipt_expiry_and_id_reuse": "counterexample_reproduced",
        "generation_loss": "invariant_satisfied",
    }
    assert report["counts"] == {
        "histories": 8,
        "counterexamples_reproduced": 6,
        "invariants_satisfied": 2,
    }


def test_every_history_has_complete_ordered_event_fields_and_blocker():
    report = asyncio.run(_MODULE.run_all())
    required = {
        "history_index",
        "timestamp_monotonic_ns",
        "history",
        "session_id",
        "state_id",
        "execution_id",
        "operation_kind",
        "request_digest",
        "phase",
        "response",
        "details",
    }
    for history in report["histories"]:
        assert history["events"]
        assert history["reference_model"]["accepted"] == (
            history["outcome"] == "invariant_satisfied"
        )
        assert [event["history_index"] for event in history["events"]] == list(
            range(len(history["events"]))
        )
        assert all(required == set(event) for event in history["events"])
    assert {row["history"] for row in report["blocker_matrix"]} == {
        item["name"] for item in report["histories"]
    }
