"""The driver must not manufacture or destroy the effect it is measuring."""
import pytest

from OSDI_Evaluation.resubmission_replay.dormancy.arms import TurnOutcome
from OSDI_Evaluation.resubmission_replay.dormancy.driver import (
    Clock, next_prompt, run_cell, turn_suffix)
from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload


class FakeClock(Clock):
    """Advances instantly, so a 600 s think time costs a test nothing."""

    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        if seconds > 0:
            self.t += seconds


class RecordingArm:
    name = "recording"

    def __init__(self, *, batches=True, reused=True):
        self.batches, self.reused = batches, reused
        self.events, self.batch_sizes, self.sessions = [], [], {}

    def setup(self, work):
        self.events.append(("setup", work.sessions))

    def open_session(self, session):
        handle = f"s{session}"
        self.sessions[handle] = 0
        return handle

    def turn(self, handle, turn, ids):
        self.events.append(("turn", handle, turn, len(ids)))
        return TurnOutcome(generated_ids=[1, 2], reused_state=self.reused if turn else None)

    def turn_batch(self, requests):
        self.batch_sizes.append(len(requests))
        return [self.turn(h, t, ids) for h, t, ids in requests]

    def go_idle(self, handle, seconds):
        self.events.append(("idle", handle, seconds))

    def wake(self, handle):
        self.events.append(("wake", handle))

    def idle_gpu_bytes(self):
        return 4096

    def teardown(self):
        return {"torn": True}


def test_idle_sample_waits_for_all_sessions_to_have_resident_history():
    class Arm(RecordingArm):
        def __init__(self):
            super().__init__()
            self.seen = set()
            self.sampled = []
        def turn(self, handle, turn, ids):
            self.seen.add(handle)
            return super().turn(handle, turn, ids)
        def idle_gpu_bytes(self):
            self.sampled.append(len(self.seen))
            return 4096
    arm = Arm()
    run_cell(arm, Workload(sessions=3, turns=2, think_seconds=60, think_jitter=0),
             base_ids=[1, 2, 3], clock=FakeClock())
    assert arm.sampled == [3]


def test_future_arrivals_are_not_dispatched_early():
    result = run_cell(RecordingArm(),
        Workload(sessions=2, turns=1, think_seconds=0.04),
        base_ids=[1, 2], clock=FakeClock())
    assert all(t.dispatched_at >= t.submitted_at for t in result.turns)


def test_every_session_completes_every_turn():
    arm, work = RecordingArm(), Workload(sessions=4, turns=3, think_seconds=60.0)
    result = run_cell(arm, work, base_ids=list(range(16)), clock=FakeClock())
    assert result.failure is None
    assert result.complete(work.sessions * work.turns)
    assert {t.session for t in result.turns} == {0, 1, 2, 3}


def test_sessions_are_staggered_so_the_cell_is_not_a_thundering_herd():
    arm, work = RecordingArm(), Workload(sessions=4, turns=1, think_seconds=400.0)
    run_cell(arm, work, base_ids=list(range(8)), clock=FakeClock())
    # Four sessions released across one think period must not all land together.
    assert max(arm.batch_sizes) < 4, f"batches {arm.batch_sizes} look like lockstep"


def test_due_turns_are_offered_together_so_a_batching_engine_can_batch():
    """Driving vLLM one request at a time would measure a crippled engine."""
    arm, work = RecordingArm(), Workload(sessions=6, turns=1, think_seconds=0.0)
    run_cell(arm, work, base_ids=list(range(8)), clock=FakeClock())
    assert max(arm.batch_sizes) == 6, f"expected one batch of 6, got {arm.batch_sizes}"


class NonBatchingArm(RecordingArm):
    """An arm that simply does not define turn_batch, as most will not."""
    turn_batch = None

    def __getattribute__(self, name):
        if name == "turn_batch":
            raise AttributeError(name)
        return object.__getattribute__(self, name)


def test_an_arm_without_batching_still_runs():
    """The driver falls back to one turn at a time rather than requiring batching."""
    arm, work = NonBatchingArm(), Workload(sessions=3, turns=2, think_seconds=10.0)
    result = run_cell(arm, work, base_ids=list(range(8)), clock=FakeClock())
    assert result.complete(6)
    assert arm.batch_sizes == []                     # never batched
    assert len([e for e in arm.events if e[0] == "turn"]) == 6


def test_the_prefix_grows_and_must_persist():
    """Growth is real, but the suffix is now the driver's to append.

    next_prompt used to append the suffix itself and take only the LAST turn's
    output, which is precisely how the conversation stopped accumulating. It
    now takes the whole history, and the driver extends that history with
    generated + suffix after each turn.
    """
    work = Workload(sessions=1, turns=3, think_seconds=1.0, suffix_tokens=8)
    first = next_prompt(work, [1, 2, 3], [])
    second = next_prompt(work, [1, 2, 3], [9, 9] + turn_suffix(work, [1, 2, 3]))
    assert first == [1, 2, 3]
    assert second[:3] == [1, 2, 3] and len(second) == 3 + 2 + 8


def test_each_session_is_woken_before_every_turn_after_the_first():
    arm, work = RecordingArm(), Workload(sessions=2, turns=3, think_seconds=5.0)
    run_cell(arm, work, base_ids=list(range(8)), clock=FakeClock())
    wakes = [e for e in arm.events if e[0] == "wake"]
    assert len(wakes) == 2 * 2          # turns 1 and 2 for each of 2 sessions


def test_no_idle_is_declared_after_the_final_turn():
    """Parking a session that will never return would flatter idle-byte numbers."""
    arm, work = RecordingArm(), Workload(sessions=2, turns=2, think_seconds=5.0)
    run_cell(arm, work, base_ids=list(range(8)), clock=FakeClock())
    assert len([e for e in arm.events if e[0] == "idle"]) == 2   # one per session


def test_setup_failure_is_recorded_not_raised():
    class Broken(RecordingArm):
        def setup(self, work):
            raise RuntimeError("OOM at N=1")
    result = run_cell(Broken(), Workload(sessions=1, turns=1), base_ids=[1], clock=FakeClock())
    assert result.failure is not None and "OOM at N=1" in result.failure
    assert not result.complete(1)


def test_an_arm_returning_the_wrong_number_of_outcomes_fails_the_cell():
    class Miscounting(RecordingArm):
        def turn_batch(self, requests):
            return [TurnOutcome(generated_ids=[1], reused_state=None)]
    result = run_cell(Miscounting(), Workload(sessions=4, turns=1, think_seconds=0.0),
                      base_ids=[1], clock=FakeClock())
    assert result.failure is not None and "outcomes" in result.failure


def test_teardown_runs_even_after_a_failure():
    class Failing(RecordingArm):
        def turn_batch(self, requests):
            raise RuntimeError("engine died")
    arm = Failing()
    result = run_cell(arm, Workload(sessions=1, turns=1), base_ids=[1], clock=FakeClock())
    assert "engine died" in result.failure
    assert result.notes.get("torn") is True


def test_state_survival_is_reported_from_the_turns_the_driver_recorded():
    arm, work = RecordingArm(reused=True), Workload(sessions=2, turns=3, think_seconds=5.0)
    result = run_cell(arm, work, base_ids=list(range(8)), clock=FakeClock())
    assert result.state_survival() == 1.0


def test_a_half_successful_setup_still_tears_down():
    """A worker started before setup threw must not be left holding the device."""
    class HalfSetup(RecordingArm):
        def setup(self, work):
            self.events.append(("setup", work.sessions))
            raise RuntimeError("registration failed after the worker came up")

    arm = HalfSetup()
    result = run_cell(arm, Workload(sessions=1, turns=1), base_ids=[1], clock=FakeClock())
    assert "registration failed" in result.failure
    assert result.notes.get("torn") is True, "teardown must run even when setup fails"


# --- sessions must be distinct, or a shared prefix cache serves them all ---

def test_each_session_gets_a_prompt_of_its_own():
    """Identical sessions let one engine's prefix cache serve all of them.

    Every session sent the same base prompt and, under greedy decoding,
    generated the same continuation. vLLM reached N=94 on prompts costing it a
    single session of KV while Djinn paid for all 94 -- prefix deduplication
    measured as capacity.
    """
    from OSDI_Evaluation.resubmission_replay.dormancy.driver import session_prompt
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload

    work = Workload(sessions=8, session_marker_tokens=32)
    base = list(range(1000, 5096))
    prompts = [session_prompt(work, base, s) for s in range(8)]

    assert len({tuple(p) for p in prompts}) == 8, "sessions share a prompt"
    # They must diverge at the HEAD; a common head is still a shared prefix.
    assert len({p[0] for p in prompts}) == 8
    for p in prompts:
        assert len(p) == len(base)              # same length, same work
        assert set(p) <= set(base)              # in vocabulary by construction


def test_session_prompts_are_deterministic_across_arms():
    """A workload that differed between arms would not be a comparison."""
    from OSDI_Evaluation.resubmission_replay.dormancy.driver import session_prompt
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload

    work = Workload(sessions=4)
    base = list(range(500, 4596))
    assert session_prompt(work, base, 2) == session_prompt(work, base, 2)


# --- think time must not put every session in lockstep --------------------

def test_think_time_varies_per_session_but_is_reproducible():
    """One shared think time makes N sessions return at the same instant, so N
    prefills batch into one step -- a synchronised spike no agent workload
    produces, and the spike is what exhausted Djinn's prefill budget."""
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload

    work = Workload(sessions=8, turns=3, think_seconds=60.0, think_jitter=0.25)
    times = [work.think_for(s, t) for s in range(8) for t in range(3)]
    assert len(set(times)) > 1, "every session still returns in lockstep"
    assert all(45.0 <= v <= 75.0 for v in times), times
    assert work.think_for(3, 1) == work.think_for(3, 1)          # reproducible


def test_zero_jitter_keeps_the_declared_think_time_exactly():
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload

    work = Workload(sessions=4, think_seconds=60.0, think_jitter=0.0)
    assert {work.think_for(s, t) for s in range(4) for t in range(3)} == {60.0}


def test_jitter_and_marker_are_part_of_the_workload_identity():
    """Two arms that disagree on either did not run the same experiment."""
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload

    base = Workload(sessions=4)
    assert base.identity() != Workload(sessions=4, think_jitter=0.5).identity()
    assert base.identity() != Workload(sessions=4, session_marker_tokens=64).identity()


def test_each_turn_extends_the_previous_turn_exactly():
    """"Prior state" is only meaningful if turn i+1 contains turn i.

    History used to be overwritten, so turn 2 sent base+gen1 while turn 1 sent
    base+gen0: they diverged right after base and no engine could reuse a
    prefix that was not there. Every arm scored survival 0.5 for that reason.
    """
    from OSDI_Evaluation.resubmission_replay.dormancy.driver import next_prompt, turn_suffix
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload

    work = Workload(sessions=1, turns=3, generated_tokens=4, suffix_tokens=2)
    base = list(range(100, 200))
    suffix = turn_suffix(work, base)

    history = []
    turn0 = next_prompt(work, base, history)
    assert turn0 == base

    history.extend([1, 2, 3, 4] + suffix)
    turn1 = next_prompt(work, base, history)
    assert turn1[:len(turn0)] == turn0, "turn 1 does not extend turn 0"

    history.extend([5, 6, 7, 8] + suffix)
    turn2 = next_prompt(work, base, history)
    assert turn2[:len(turn1)] == turn1, "turn 2 does not extend turn 1"
    assert len(turn2) == len(base) + 2 * (4 + 2)


def test_the_suffix_stays_in_vocabulary():
    """Ids 0..7 are whatever those ids happen to mean in the model's vocabulary."""
    from OSDI_Evaluation.resubmission_replay.dormancy.driver import turn_suffix
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload

    base = list(range(5000, 9096))
    suffix = turn_suffix(Workload(sessions=1, suffix_tokens=8), base)
    assert len(suffix) == 8
    assert set(suffix) <= set(base)


def test_the_longest_turn_matches_what_make_plan_sizes_for():
    """The validator sized the window as prompt + turns x (generated + suffix)."""
    from OSDI_Evaluation.resubmission_replay.dormancy.driver import next_prompt, turn_suffix
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload

    work = Workload(sessions=1, turns=3, generated_tokens=32, suffix_tokens=8)
    base = list(range(4096))
    history = []
    for _ in range(work.turns):
        history.extend(list(range(work.generated_tokens)) + turn_suffix(work, base))
    longest = len(next_prompt(work, base, history))
    assert longest == len(base) + work.turns * (work.generated_tokens + work.suffix_tokens)
