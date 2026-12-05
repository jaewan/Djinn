"""Adversarial edits to a known complete schedule must fail offline verification."""
import json

import pytest

import analyze
from run import EXP, HERE


@pytest.fixture
def evidence():
    old = HERE / "campaign"
    data = json.loads((old / "native-resident-drain-early-1.json").read_text())
    oracle = json.loads((EXP / "results/qualified_resident/oracle.json").read_text())["references"]
    manifest = json.loads((old/"manifest.json").read_text())
    return data, oracle, manifest


@pytest.mark.parametrize("change", ["out_of_order", "orphan", "retry_before_close", "false_cleanup",
                                    "unearned_queue_time", "invented_drain_wait", "all_skipped", "reload_before_drain",
                                    "changed_release", "invented_status"])
def test_reject_impossible_schedule(evidence, change):
    data, oracle, manifest = evidence
    rows = data["offers"]
    correct, track, close, reload, opening, edit, bob_track, bob_close = rows
    if change == "changed_release":
        data["releases_ms"]["alice"] += 100
    elif change == "invented_status":
        correct["status"] = "paused"
    elif change == "out_of_order":
        rows[0],rows[1] = rows[1],rows[0]
    elif change == "orphan":
        edit["status"] = "missing_predecessor"
    elif change == "retry_before_close":
        correct["retry"] = True
    elif change == "false_cleanup":
        data["cleanup_sessions"] = ["bob"]
    elif change == "unearned_queue_time":
        opening["due_ms"] += 1
    elif change == "invented_drain_wait":
        data["drain_wait_ms"] += 20
    elif change == "all_skipped":
        data["offers"] = [dict(user=user,operation=step[0],status="missing_predecessor")
                          for user, steps in analyze.STEPS.items() for step in steps]
        data["cleanup_sessions"] = ["alice"]
        data["generation_ids"][1] = None
        data["drain_wait_ms"] = 0
    else:
        rows.remove(reload)
        rows.insert(0,reload)
        reload.update(start_ms=0,finish_ms=0)
    with pytest.raises(AssertionError):
        analyze.check_history(data, oracle, manifest)


@pytest.mark.parametrize("field", ["mask_sha256", "session_generation", "allocator", "runner_sha256"])
def test_reject_false_measured_evidence(field):
    path = HERE / "review/default/native-resident-drain-early-1.json"
    data = json.loads(path.read_text())
    manifest = json.loads((path.parent/"manifest.json").read_text())
    oracle = json.loads((EXP/"results/qualified_resident/oracle.json").read_text())["references"]
    analyze.check_history(data,oracle,manifest)
    if field in ("mask_sha256","session_generation"):
        row = next(r for r in data["offers"] if r["operation"]=="correct")
        row[field] = ["0"*64] if field=="mask_sha256" else data["generation_ids"][1]
    else:
        data[field] = "different"
    with pytest.raises(AssertionError):
        analyze.check_history(data,oracle,manifest)
