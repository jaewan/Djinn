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
    plan = {"repo": str(REPO), "base_ids": [1, 2, 3], "absolute_slo_seconds": 5,
            "workload": {"sessions": 1, "turns": 2, "think_seconds": 1.0},
            "arms": [{"arm": "djinn_declared", "python": "/nonexistent/python"},
                     {"arm": "vllm_apc", "python": "/nonexistent/python"}]}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    # Not exercising the device gate here -- see the two tests that do.
    summary = run_pilot(plan_path, tmp_path / "out", require_exclusive_device=False)
    assert set(summary["arms"]) == {"djinn_declared", "vllm_apc"}
    for record in summary["arms"].values():
        assert "refused" in record, "a cell that cannot run must refuse, not score"


def test_a_cell_that_leaves_the_device_busy_fails_itself(tmp_path, monkeypatch):
    """Otherwise the next arm refuses for a process it did not create, and the
    failure is attributed to the innocent arm that ran after."""
    from OSDI_Evaluation.resubmission_replay.dormancy import pilot as mod

    work = Workload(sessions=1, turns=2, think_seconds=1.0)
    runner = SubprocessArm("x", sys.executable, tmp_path, base_ids=[1], repo=REPO)

    def fake_run(*a, **k):
        written_cell(tmp_path, "x", 1, work.identity())
        class P: returncode, stderr, stdout = 0, "", ""
        return P()
    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    monkeypatch.setattr(mod, "wait_for_device_drain", lambda *a, **k: False)
    monkeypatch.setattr(mod, "device_holders", lambda: "4242, 22000 MiB")

    result = runner(work)
    assert result.failure is not None
    assert "did not drain" in result.failure and "4242" in result.failure


def test_pilot_refuses_to_start_on_a_card_another_user_holds():
    """Never clean up, never blame an arm for, a colleague's process."""
    from unittest.mock import patch
    import pytest
    from OSDI_Evaluation.resubmission_replay.dormancy import pilot

    with patch.object(pilot, "_holder_rows", return_value=[(4242, "20000 MiB", 99999)]):
        assert pilot.foreign_holders() == [(4242, "20000 MiB")]
        with pytest.raises(pilot.DeviceNotAvailable, match="another user"):
            _run_with(pilot)


def _run_with(pilot):
    import json, tempfile
    from pathlib import Path
    plan = {"base_ids": [1, 2], "absolute_slo_seconds": 5, "workload": {"sessions": 1, "turns": 1,
            "think_seconds": 1.0, "prompt_tokens": 2, "generated_tokens": 1,
            "model": "m", "revision": "r", "dtype": "float16", "suffix_tokens": 1},
            "arms": []}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "plan.json"
        path.write_text(json.dumps(plan))
        return pilot.run_pilot(path, Path(tmp) / "out")


def test_pilot_refuses_to_start_on_a_card_still_occupied_by_us():
    """Our own leftover is still a reason to stop -- it is not a capacity."""
    from unittest.mock import patch
    import os, pytest
    from OSDI_Evaluation.resubmission_replay.dormancy import pilot

    with patch.object(pilot, "_holder_rows", return_value=[(4242, "20000 MiB", os.getuid())]), \
         patch.object(pilot, "wait_for_device_drain", return_value=False):
        assert pilot.foreign_holders() == []          # ours, so not "another user"
        with pytest.raises(pilot.DeviceNotAvailable, match="still occupied"):
            _run_with(pilot)


def test_the_arm_interpreter_bin_is_on_path(tmp_path, monkeypatch):
    """A venv python run by absolute path does not activate its venv.

    vLLM's flashinfer backend shells out to `ninja`; the venv had it in bin/ and
    the engine still failed, reported only as "Engine core initialization
    failed" with an empty failed-process list.
    """
    import os, subprocess, sys
    from OSDI_Evaluation.resubmission_replay.dormancy.pilot import SubprocessArm
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload

    seen = {}
    def fake_run(*a, **k):
        seen["path"] = k["env"]["PATH"]
        class P: returncode, stderr, stdout = 1, "", ""
        return P()
    monkeypatch.setattr(subprocess, "run", fake_run)
    runner = SubprocessArm("x", sys.executable, tmp_path, base_ids=[1], repo=REPO)
    runner(Workload(sessions=1, turns=2, think_seconds=1.0))
    # Asserted against the venv layout, NOT against a re-derivation of what the
    # code computes -- comparing the code to its own expression passes whatever
    # it does, and did: resolve() walks a venv's python symlink out to the real
    # interpreter, naming a bin/ with none of the venv's console scripts.
    first = seen["path"].split(os.pathsep)[0]
    assert first == str(Path(sys.executable).parent)
    assert Path(first, "python").exists() or Path(first, "python3").exists()
    assert "uv/python" not in first or "/.venv" in first
