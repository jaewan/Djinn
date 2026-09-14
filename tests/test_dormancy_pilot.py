"""The orchestrator must not let two venvs quietly run different workloads."""
import json
import sys
from pathlib import Path

import pytest

from OSDI_Evaluation.resubmission_replay.dormancy.pilot import (
    SubprocessArm, load_cell, run_pilot)
from OSDI_Evaluation.resubmission_replay.dormancy.search import SearchRefused
from OSDI_Evaluation.resubmission_replay.dormancy.workload import (
    CellResult, TurnResult, Workload, write_cell)

REPO = Path(__file__).resolve().parents[1]


def written_cell(tmp_path, arm, n, identity, complete=True, latency=1.0):
    result = CellResult(arm=arm, workload_identity=identity, sessions=n, think_seconds=1.0)
    for s in range(n):
        for t in range(2):
            ok = complete or not (s == 0 and t == 0)
            result.turns.append(TurnResult(session=s, turn=t, submitted_at=0.0,
                                           completed_at=latency if ok else None,
                                           reused_state=True if t else None,
                                           error=None if ok else "dropped"))
    return write_cell(tmp_path, result)


def test_a_cell_round_trips_through_json():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        work = Workload(sessions=2, turns=2, think_seconds=1.0)
        path = written_cell(Path(d), "arm", 2, work.identity())
        back = load_cell(path)
        assert back.sessions == 2 and back.complete(4)
        assert back.state_survival() == 1.0
        assert back.workload_identity == work.identity()


def test_a_cell_that_produced_nothing_is_a_failure_not_a_capacity(tmp_path):
    """A crashed subprocess must not read as 'this N did not work out'."""
    runner = SubprocessArm("djinn_declared", sys.executable, tmp_path,
                           base_ids=[1, 2, 3], repo=REPO)
    # cell.py will refuse: no such arm python behaviour is exercised, the point
    # is that no result file appears.
    runner.python = "/nonexistent/python"
    result = runner(Workload(sessions=1, turns=2, think_seconds=1.0))
    assert result.failure is not None and "cannot launch" in result.failure
    assert not result.complete(2)


def test_an_arm_running_a_different_workload_is_refused(tmp_path, monkeypatch):
    """Two venvs with different defaults must not be silently compared."""
    work = Workload(sessions=1, turns=2, think_seconds=1.0)
    runner = SubprocessArm("x", sys.executable, tmp_path, base_ids=[1], repo=REPO)

    def fake_run(*a, **k):
        written_cell(tmp_path, "x", 1, "a-different-identity")
        class P: returncode, stderr, stdout = 0, "", ""
        return P()
    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    with pytest.raises(SearchRefused, match="not comparable"):
        runner(work)


def test_the_plan_supplies_prompt_ids_so_no_arm_tokenizes(tmp_path):
    """Explicit ids are the only way two venvs provably share a workload."""
    runner = SubprocessArm("djinn_declared", sys.executable, tmp_path,
                           base_ids=[5, 6, 7], repo=REPO)
    runner.python = "/nonexistent/python"
    runner(Workload(sessions=1, turns=2, think_seconds=1.0))
    spec = json.loads(next(tmp_path.glob("*.spec.json")).read_text())
    assert spec["base_ids"] == [5, 6, 7]
    assert spec["workload_identity"]


def test_an_arm_that_refuses_is_recorded_and_the_others_still_run(tmp_path):
    plan = {"repo": str(REPO), "base_ids": [1, 2, 3],
            "workload": {"sessions": 1, "turns": 2, "think_seconds": 1.0},
            "arms": [{"arm": "djinn_declared", "python": "/nonexistent/python"},
                     {"arm": "vllm_apc", "python": "/nonexistent/python"}]}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    summary = run_pilot(plan_path, tmp_path / "out")
    assert set(summary["arms"]) == {"djinn_declared", "vllm_apc"}
    for record in summary["arms"].values():
        assert "refused" in record, "a cell that cannot run must refuse, not score"
