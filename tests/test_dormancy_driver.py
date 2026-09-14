"""The driver must not manufacture or destroy the effect it is measuring."""
import pytest

from OSDI_Evaluation.resubmission_replay.dormancy.arms import TurnOutcome
from OSDI_Evaluation.resubmission_replay.dormancy.driver import (
    Clock, next_prompt, run_cell)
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
    work = Workload(sessions=1, turns=3, think_seconds=1.0, suffix_tokens=8)
    first = next_prompt(work, [1, 2, 3], [])
    second = next_prompt(work, [1, 2, 3], [9, 9])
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
