"""Arm C/C' must not turn Djinn's own reporting ambiguity into evidence."""
import pytest

from OSDI_Evaluation.resubmission_replay.dormancy.arm_djinn import (
    DjinnArm, reduce_djinn_resume)
from OSDI_Evaluation.resubmission_replay.dormancy.arms import ArmFailure
from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload


def test_a_restored_session_reused_state():
    assert reduce_djinn_resume({"status": "ok", "action": "restored"}) is True
    assert reduce_djinn_resume({"status": "ok", "action": "restored",
                                "kv_action": "restored"}) is True


def test_a_session_with_no_kv_did_not_reuse_state():
    assert reduce_djinn_resume(
        {"status": "ok", "action": "no_kv_state", "kv_action": "no_kv_state"}) is False


def test_the_ambiguous_label_is_unknown_not_a_reuse():
    """`already_resident_or_empty` names two different states.

    Still-resident KV is a genuine reuse; empty KV means the session lost its
    state. Recording it as True would let a lost session count as evidence for
    the mechanism under test.
    """
    assert reduce_djinn_resume(
        {"status": "ok", "action": "already_resident_or_empty",
         "kv_action": "already_resident_or_empty"}) is None


def test_an_error_response_is_not_a_reuse():
    assert reduce_djinn_resume({"status": "error", "action": "restore_failed"}) is False
    assert reduce_djinn_resume({"status": "error", "action": "lease_expired"}) is False


def test_a_missing_response_is_unknown():
    assert reduce_djinn_resume(None) is None
    assert reduce_djinn_resume("not a dict") is None


class FakeDjinn:
    """Records what the arm asked the server to do."""

    def __init__(self, resume=None):
        self.calls, self.resume = [], resume or {"status": "ok", "action": "restored"}

    def start(self, work):
        self.calls.append(("start", work.model))
        return object(), [4242]

    def execute(self, model, handle, prompt_ids):
        self.calls.append(("execute", handle, len(prompt_ids)))
        return [1, 2, 3]

    def signal(self, handle, phase, ms):
        self.calls.append(("signal", handle, phase, ms))
        return self.resume

    def close(self, handle):
        self.calls.append(("close", handle))

    def stop(self):
        return {"stopped": True}


def drive(arm, fake, turns=2, think=30.0):
    work = Workload(sessions=1, turns=turns, think_seconds=think)
    arm.setup(work)
    handle = arm.open_session(0)
    outcomes = []
    for t in range(turns):
        if t > 0:
            arm.wake(handle)
        outcomes.append(arm.turn(handle, t, list(range(8))))
        arm.go_idle(handle, think)
    return handle, outcomes


def test_declared_dormancy_signals_io_wait_with_the_think_time():
    fake = FakeDjinn()
    handle, _ = drive(DjinnArm(declare=True, endpoint=fake), fake)
    signals = [c for c in fake.calls if c[0] == "signal"]
    assert ("signal", handle, "IO_WAIT", 30000) in signals
    assert ("signal", handle, "COMPUTE", None) in signals


def test_inferred_dormancy_sends_no_signal_at_all():
    """C' must not quietly get the declaration; that asymmetry is the experiment."""
    fake = FakeDjinn()
    drive(DjinnArm(declare=False, endpoint=fake), fake)
    assert [c for c in fake.calls if c[0] == "signal"] == []


def test_the_first_turn_reports_no_reuse_judgement():
    fake = FakeDjinn()
    _, outcomes = drive(DjinnArm(declare=True, endpoint=fake), fake)
    assert outcomes[0].reused_state is None          # nothing to resume
    assert outcomes[1].reused_state is True


def test_inferred_dormancy_cannot_report_reuse_and_says_so():
    """C' has no COMPUTE response to read, so its reuse is unknown, not False."""
    fake = FakeDjinn()
    _, outcomes = drive(DjinnArm(declare=False, endpoint=fake), fake)
    assert outcomes[1].reused_state is None


def test_a_turn_on_an_unopened_session_fails_loudly():
    arm = DjinnArm(declare=True, endpoint=FakeDjinn())
    arm.setup(Workload(sessions=1))
    with pytest.raises(ArmFailure, match="unopened session"):
        arm.turn("ghost", 0, [1, 2, 3])


def test_teardown_closes_every_session_it_opened():
    fake = FakeDjinn()
    arm = DjinnArm(declare=True, endpoint=fake)
    arm.setup(Workload(sessions=3))
    for i in range(3):
        arm.open_session(i)
    assert arm.teardown()["sessions_closed"] == 3


def test_residency_is_now_reported_unambiguously():
    """The server splits what used to be one label for two opposite states."""
    assert reduce_djinn_resume({"status": "ok", "kv_action": "already_resident"}) is True
    assert reduce_djinn_resume({"status": "ok", "kv_action": "no_kv_state"}) is False
    assert reduce_djinn_resume({"status": "ok", "kv_action": "swapped_not_restored"}) is False
    assert reduce_djinn_resume({"status": "ok", "kv_action": "kv_state_unknown"}) is None


def test_a_pre_fix_server_still_reads_as_unknown():
    """Older workers emit the ambiguous label; it must not be guessed either way."""
    assert reduce_djinn_resume(
        {"status": "ok", "kv_action": "already_resident_or_empty"}) is None


def test_the_kv_manager_distinguishes_the_three_states():
    from types import SimpleNamespace
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager

    manager = KVSessionManager.__new__(KVSessionManager)
    manager._sessions = {"a": SimpleNamespace(is_swapped=True),
                         "b": SimpleNamespace(is_swapped=False)}
    assert manager.session_residency("a") == "swapped"
    assert manager.session_residency("b") == "resident"
    assert manager.session_residency("missing") == "absent"
