"""The harness must not be able to report a capacity it did not demonstrate."""
import pytest

from OSDI_Evaluation.resubmission_replay.dormancy.search import (
    Budget, SearchRefused, calibrate, find_n_max)
from OSDI_Evaluation.resubmission_replay.dormancy.workload import (
    CellResult, TurnResult, Workload, percentile)


def cell(arm, n, turns_ok, k=5, latency=1.0, reused=None, failure=None):
    result = CellResult(arm=arm, workload_identity="w", sessions=n, think_seconds=10.0,
                        failure=failure)
    made = 0
    for s in range(n):
        for t in range(k):
            ok = made < turns_ok
            result.turns.append(TurnResult(session=s, turn=t, submitted_at=0.0,
                                           completed_at=latency if ok else None,
                                           reused_state=reused,
                                           error=None if ok else "dropped"))
            made += 1
    return result


def capped_arm(capacity, k=5, latency=1.0):
    """Feasible up to `capacity` sessions, then drops turns."""
    def run(work: Workload):
        total = work.sessions * k
        ok = total if work.sessions <= capacity else total - 1
        return cell("x", work.sessions, ok, k=k, latency=latency)
    return run


def test_finds_the_exact_capacity():
    run = capped_arm(7)
    n_max, _, cells = find_n_max(run, Workload(sessions=1, turns=5, think_seconds=1.0),
                                 slo_seconds=10.0, budget=Budget(max_cells=20))
    assert n_max == 7
    assert any(c.sessions > 7 for c in cells), "must observe a failure to bound N_max"


def test_latency_alone_can_make_a_cell_infeasible():
    """Completing every turn is not enough; the SLO has to bind."""
    def run(work: Workload):
        return cell("x", work.sessions, work.sessions * 5, latency=0.5 if work.sessions <= 4 else 9.0)
    n_max, _, _ = find_n_max(run, Workload(sessions=1, turns=5, think_seconds=1.0),
                             slo_seconds=1.0, budget=Budget(max_cells=20))
    assert n_max == 4


def test_a_dropped_session_is_never_counted_as_capacity():
    run = capped_arm(3)
    n_max, _, _ = find_n_max(run, Workload(sessions=1, turns=5, think_seconds=1.0),
                             slo_seconds=10.0, budget=Budget(max_cells=20))
    assert n_max == 3


def test_exhausted_budget_refuses_rather_than_returning_a_floor():
    run = capped_arm(1000)
    with pytest.raises(SearchRefused, match="cell budget"):
        find_n_max(run, Workload(sessions=1, turns=5, think_seconds=1.0),
                   slo_seconds=10.0, budget=Budget(max_cells=3))


def test_wall_clock_budget_refuses_before_running():
    run = capped_arm(1000)
    with pytest.raises(SearchRefused, match="wall-clock"):
        find_n_max(run, Workload(sessions=1, turns=5, think_seconds=3600.0),
                   slo_seconds=10.0, budget=Budget(max_cells=50, max_wall_seconds=60))


def test_calibration_refuses_an_arm_that_cannot_serve_one_session():
    def run(work: Workload):
        return cell("x", work.sessions, 0, failure="OOM at N=1")
    with pytest.raises(SearchRefused, match="failed at N=1"):
        calibrate(run, Workload(sessions=1, turns=5, think_seconds=1.0))


def test_slo_is_three_times_the_arms_own_single_session_p99():
    def run(work: Workload):
        return cell("x", work.sessions, work.sessions * 5, latency=2.0)
    assert calibrate(run, Workload(sessions=1, turns=5, think_seconds=1.0)) == pytest.approx(6.0)


def test_state_survival_excludes_the_first_turn():
    """Turn 0 has nothing to resume; counting it would flatter every arm."""
    result = cell("x", 2, 10, reused=True)
    for t in result.turns:
        if t.turn == 0:
            t.reused_state = False
    assert result.state_survival() == 1.0


def test_state_survival_is_none_when_no_arm_reports_it():
    assert cell("x", 2, 10, reused=None).state_survival() is None


def test_sessions_are_staggered_not_released_in_lockstep():
    offsets = Workload(sessions=4, think_seconds=600.0).start_offsets()
    assert offsets == [0.0, 150.0, 300.0, 450.0]
    assert len(set(offsets)) == 4


def test_workload_identity_changes_with_anything_an_arm_could_vary():
    base = Workload(sessions=4)
    assert base.identity() != Workload(sessions=4, prompt_tokens=4096).identity()
    assert base.identity() != Workload(sessions=4, generated_tokens=64).identity()
    assert base.identity() == Workload(sessions=4).identity()


def test_percentile_returns_a_value_that_occurred():
    assert percentile([1.0, 2.0, 3.0, 100.0], 99) == 100.0
    assert percentile([], 99) is None
