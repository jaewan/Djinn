"""The harness must not be able to report a capacity it did not demonstrate."""
from pathlib import Path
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


def test_session_ceiling_does_not_masquerade_as_measured_capacity():
    with pytest.raises(SearchRefused, match='session ceiling'):
        find_n_max(capped_arm(1000), Workload(sessions=1, turns=5, think_seconds=1),
                   slo_seconds=10, budget=Budget(max_sessions=8, max_cells=20))


def test_nearest_rank_percentile_at_integer_boundary():
    assert percentile(list(range(1, 101)), 99) == 99
    assert percentile([1, 2], 50) == 1


def test_duplicate_rows_cannot_stand_in_for_missing_turns():
    result = cell('x', 1, 2, k=2)
    result.turns[1].turn = 0
    assert not result.complete(2)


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


# --- arm adapter contract -------------------------------------------------

from OSDI_Evaluation.resubmission_replay.dormancy.arms import (  # noqa: E402
    ArmFailure, reconcile, reduce_vllm_cached_tokens)


def test_a_partial_prefix_hit_is_not_a_reuse():
    """If any prior token was recomputed, the turn paid prefill for it."""
    assert reduce_vllm_cached_tokens(cached_tokens=8192, prior_prefix_len=8192) is True
    assert reduce_vllm_cached_tokens(cached_tokens=8191, prior_prefix_len=8192) is False
    assert reduce_vllm_cached_tokens(cached_tokens=0, prior_prefix_len=8192) is False


def test_an_over_long_cache_hit_still_counts():
    assert reduce_vllm_cached_tokens(cached_tokens=9000, prior_prefix_len=8192) is True


def test_an_unreported_cache_figure_is_unknown_not_false():
    """An unknown must never become evidence for the mechanism under test."""
    assert reduce_vllm_cached_tokens(cached_tokens=None, prior_prefix_len=8192) is None


def test_the_first_turn_has_nothing_to_resume():
    assert reduce_vllm_cached_tokens(cached_tokens=0, prior_prefix_len=0) is None


def test_two_sources_that_disagree_fail_the_cell():
    """Never pick the flattering source."""
    with pytest.raises(ArmFailure, match="disagree"):
        reconcile(engine_says=True, connector_says=False)
    with pytest.raises(ArmFailure, match="disagree"):
        reconcile(engine_says=False, connector_says=True)


def test_one_source_missing_defers_to_the_other():
    assert reconcile(None, True) is True
    assert reconcile(False, None) is False
    assert reconcile(None, None) is None


def test_agreeing_sources_pass_through():
    assert reconcile(True, True) is True
    assert reconcile(False, False) is False


def test_unmeasurable_device_bytes_is_unknown_not_a_sentinel_number():
    """-1 reads as a byte count to anything that sums or compares it."""
    from unittest.mock import patch
    from OSDI_Evaluation.resubmission_replay.dormancy import arms

    with patch.object(arms.subprocess, "run", side_effect=OSError("no nvidia-smi")):
        assert arms.device_bytes_for([123]) is None
    class Failed:
        returncode, stdout = 9, ""
    with patch.object(arms.subprocess, "run", return_value=Failed()):
        assert arms.device_bytes_for([123]) is None


def test_zero_device_bytes_is_a_real_answer_not_an_error():
    """Inspected-and-holding-nothing must stay distinguishable from unknown."""
    from unittest.mock import patch
    from OSDI_Evaluation.resubmission_replay.dormancy import arms

    class Ok:
        returncode, stdout = 0, "999, 4096\n"
    with patch.object(arms.subprocess, "run", return_value=Ok()):
        assert arms.device_bytes_for([123]) == 0          # our pid absent
        assert arms.device_bytes_for([999]) == 4096 * 1024 * 1024


def test_an_arm_that_cannot_serve_one_session_refuses_rather_than_scoring_zero():
    """N_max of 0 would be reported as a capacity. It is a failed arm."""
    def run(work: Workload):
        return cell("x", work.sessions, 0, failure=None)   # every turn drops
    with pytest.raises(SearchRefused, match="not a capacity of 0"):
        find_n_max(run, Workload(sessions=1, turns=5, think_seconds=1.0),
                   slo_seconds=10.0, budget=Budget(max_cells=20))


def test_failing_only_the_absolute_slo_is_reported_as_such():
    def run(work: Workload):
        return cell("x", work.sessions, work.sessions * 5, latency=5.0)
    with pytest.raises(SearchRefused, match="absolute SLO"):
        find_n_max(run, Workload(sessions=1, turns=5, think_seconds=1.0),
                   slo_seconds=100.0, absolute_slo_seconds=1.0,
                   budget=Budget(max_cells=20))


def test_state_survival_never_hides_how_thin_its_denominator_is():
    """One known reuse among many unknowns must not read as a full-cell claim."""
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import CellResult, TurnResult

    result = CellResult(arm="x", workload_identity="w", sessions=1, think_seconds=1.0)
    for turn in range(1, 11):
        result.turns.append(TurnResult(session=0, turn=turn, submitted_at=0.0,
                                       completed_at=1.0,
                                       reused_state=True if turn == 1 else None))
    assert result.state_survival() == 1.0          # over the KNOWN turns
    assert result.state_survival_coverage() == 0.1  # ...which is one turn in ten
    assert result.to_json()["state_survival_coverage"] == 0.1


def test_full_coverage_reports_one():
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import CellResult, TurnResult

    result = CellResult(arm="x", workload_identity="w", sessions=1, think_seconds=1.0)
    for turn, reused in ((1, True), (2, False)):
        result.turns.append(TurnResult(session=0, turn=turn, submitted_at=0.0,
                                       completed_at=1.0, reused_state=reused))
    assert result.state_survival() == 0.5
    assert result.state_survival_coverage() == 1.0


def test_sliding_window_refusal_does_not_depend_on_the_unused_suffix_adapter():
    """The dormancy arm does not use SuffixAdapter; sliding-window semantics
    still make this particular model ineligible for the full-context fixture.
    """
    import pytest
    from unittest.mock import patch
    from types import SimpleNamespace
    from OSDI_Evaluation.resubmission_replay.dormancy import make_fixture

    class FakeTransformers:
        class AutoConfig:
            @staticmethod
            def from_pretrained(*a, **k):
                return SimpleNamespace(architectures=["MistralForCausalLM"],
                                       sliding_window=4096, vocab_size=32000)
    with patch.dict("sys.modules", {"transformers": FakeTransformers}):
        with pytest.raises(SystemExit, match="sliding-window attention"):
            make_fixture.build(Path("/tmp/unused.json"), "mistralai/Mistral-7B-v0.1", "rev")


def test_a_fixture_is_refused_for_sliding_window_attention():
    import pytest
    from unittest.mock import patch
    from types import SimpleNamespace
    from OSDI_Evaluation.resubmission_replay.dormancy import make_fixture

    class FakeTransformers:
        class AutoConfig:
            @staticmethod
            def from_pretrained(*a, **k):
                return SimpleNamespace(architectures=["LlamaForCausalLM"],
                                       sliding_window=4096, vocab_size=32000)
    with patch.dict("sys.modules", {"transformers": FakeTransformers}):
        with pytest.raises(SystemExit, match="sliding-window attention"):
            make_fixture.build(Path("/tmp/unused.json"), "some/llama-sw", "rev")


def test_device_bytes_follow_a_child_that_owns_the_device():
    """vLLM V1 holds the device from its EngineCore CHILD, not from the arm.

    Asking about the arm's own pid reported 0 bytes for an arm holding roughly
    40 GB -- a false zero in half of what this experiment compares.
    """
    import os, subprocess
    from OSDI_Evaluation.resubmission_replay.dormancy.arms import with_descendants

    child = subprocess.Popen(["sleep", "30"])
    try:
        found = with_descendants([os.getpid()])
        assert child.pid in found, "a direct child was not attributed to us"
        assert os.getpid() in found
        assert child.pid not in with_descendants([child.pid + 10**7])
    finally:
        child.kill(); child.wait(timeout=10)


def test_descendants_of_an_unknown_pid_are_just_that_pid():
    from OSDI_Evaluation.resubmission_replay.dormancy.arms import with_descendants
    assert with_descendants([10**7 + 12345]) == [10**7 + 12345]


# --- the reduction must not manufacture the difference it measures ---------

def test_a_block_aligned_prefix_hit_is_a_reuse():
    """The exact case that put vLLM's survival at 0.5 for no real reason.

    Prompt grows by the tokens generated, so every prior prefix after the first
    is off a block boundary. vLLM caches 4128 of 4136 -- 99.8% -- and the
    8-token remainder is not cacheable by any engine.
    """
    from OSDI_Evaluation.resubmission_replay.dormancy.arms import reduce_vllm_cached_tokens

    assert reduce_vllm_cached_tokens(4128, 4136, 16) is True
    assert reduce_vllm_cached_tokens(4096, 4096, 16) is True


def test_a_genuine_partial_hit_is_still_a_miss():
    """Forgiving the sub-block remainder must not forgive real recomputation."""
    from OSDI_Evaluation.resubmission_replay.dormancy.arms import reduce_vllm_cached_tokens

    assert reduce_vllm_cached_tokens(2048, 4136, 16) is False     # half the prefix
    assert reduce_vllm_cached_tokens(0, 4136, 16) is False         # nothing
    assert reduce_vllm_cached_tokens(4112, 4136, 16) is False      # one block short


def test_an_unknown_cached_count_stays_unknown():
    from OSDI_Evaluation.resubmission_replay.dormancy.arms import reduce_vllm_cached_tokens

    assert reduce_vllm_cached_tokens(None, 4136, 16) is None
    assert reduce_vllm_cached_tokens(4128, 0, 16) is None          # turn 0


def test_both_arms_evidence_survives_into_the_result():
    """An arm whose evidence is dropped cannot be audited, and the two arms
    have to be equally auditable to be compared."""
    from OSDI_Evaluation.resubmission_replay.dormancy.driver import _resume_detail

    vllm = _resume_detail({"cached_tokens": 4128, "prior_prefix": 4136,
                           "block_size": 16, "seconds": 1.0})
    assert vllm == {"cached_tokens": 4128, "prior_prefix": 4136, "block_size": 16}
    djinn = _resume_detail({"resume": {"status": "ok", "kv_action": "restored"},
                            "seconds": 1.0})
    assert djinn == {"status": "ok", "kv_action": "restored"}


# --- a fairness contract must not take the machine down --------------------

def test_a_host_tier_bigger_than_the_machine_is_refused():
    """96 GB declared on a 125 GB shared host left 1 GB free.

    The arms do not allocate a declared tier the same way -- Djinn's pool fills
    lazily, LMCache takes its up front -- so the same number cost nothing on one
    arm and stalled a CPU past the soft-lockup watchdog on the other.
    """
    import pytest
    from unittest.mock import mock_open, patch
    from OSDI_Evaluation.resubmission_replay.dormancy.arms import check_host_tier, ArmFailure

    meminfo = "MemTotal:       131072000 kB\nMemFree:  1000 kB\n"     # 125 GiB
    with patch("builtins.open", mock_open(read_data=meminfo)):
        with pytest.raises(ArmFailure, match="exceeds the"):
            check_host_tier(96.0, what="test tier")
        check_host_tier(32.0, what="test tier")          # survivable, allowed


def test_an_unreadable_meminfo_does_not_invent_a_limit():
    """Unknown is not a licence to refuse a plan that may be fine."""
    from unittest.mock import patch
    from OSDI_Evaluation.resubmission_replay.dormancy.arms import check_host_tier

    with patch("builtins.open", side_effect=OSError("no /proc")):
        check_host_tier(96.0, what="test tier")          # no exception


def test_no_declared_tier_is_not_checked():
    from OSDI_Evaluation.resubmission_replay.dormancy.arms import check_host_tier
    check_host_tier(None, what="test tier")
    check_host_tier(0, what="test tier")
