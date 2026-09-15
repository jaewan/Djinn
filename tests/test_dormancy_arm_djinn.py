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

    def execute(self, model, handle, prompt_ids, generated_tokens):
        self.calls.append(("execute", handle, len(prompt_ids), generated_tokens))
        return list(range(generated_tokens)) or [1, 2, 3]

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


def test_the_generation_budget_reaches_the_server():
    """A turn that does not ask for tokens gets a forward pass, not a generation."""
    fake = FakeDjinn()
    work = Workload(sessions=1, turns=2, think_seconds=5.0, generated_tokens=32)
    arm = DjinnArm(declare=True, endpoint=fake)
    arm.setup(work)
    handle = arm.open_session(0)
    arm.turn(handle, 0, list(range(8)))
    execute = [c for c in fake.calls if c[0] == "execute"][0]
    assert execute[3] == 32, "the arm must pass the contract's generated-token count"


def test_token_ids_come_from_the_metrics_not_the_logits():
    """`result` is last-step logits. Casting it to ints yields values that are
    not token ids, which flatten happily on turn one and trip the embedding
    bounds check on turn two."""
    import torch
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_djinn import _generated_ids

    logits = torch.randn(1, 32000)
    metrics = {"generation": {"generated_ids": [5, 6, 7]}}
    assert _generated_ids(logits, metrics, 3) == [5, 6, 7]


def test_a_turn_without_generation_metrics_fails_loudly():
    import torch
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_djinn import _generated_ids
    with pytest.raises(ArmFailure, match="no generation metrics"):
        _generated_ids(torch.randn(1, 8), {"generation": None}, 3)


def test_a_short_generation_fails_rather_than_being_accepted():
    import torch
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_djinn import _generated_ids
    with pytest.raises(ArmFailure, match="generated 2 tokens"):
        _generated_ids(torch.randn(1, 8), {"generation": {"generated_ids": [1, 2]}}, 3)


# --- kv_action must reach the arm (the primary metric) ---------------------

def test_arm_asks_for_the_full_response_not_just_success():
    """signal_phase returns bool, which cannot carry kv_action.

    Reducing a bool left reused_state None on every turn, so state_survival --
    the experiment's primary metric -- was unmeasured while the cell looked
    healthy. The arm must call the detail form.
    """
    import sys, types
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_djinn import _LiveDjinn

    called = {}
    fake = types.ModuleType("djinn")
    fake.signal_phase = lambda *a, **k: called.setdefault("bool_form", True) or True
    fake.signal_phase_detail = lambda phase, **k: (
        called.setdefault("detail_form", True),
        {"status": "ok", "kv_action": "restored"})[1]
    saved = sys.modules.get("djinn")
    sys.modules["djinn"] = fake
    try:
        response = _LiveDjinn().signal("h", "COMPUTE", None)
    finally:
        if saved is None:
            sys.modules.pop("djinn", None)
        else:
            sys.modules["djinn"] = saved
    assert called.get("detail_form"), "arm used the bool form; kv_action is lost"
    assert "bool_form" not in called
    assert response["kv_action"] == "restored"


def test_a_build_without_the_detail_api_refuses_rather_than_reporting_unknown():
    import sys, types
    import pytest
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_djinn import _LiveDjinn, ArmFailure

    fake = types.ModuleType("djinn")
    fake.signal_phase = lambda *a, **k: True          # detail form absent
    saved = sys.modules.get("djinn")
    sys.modules["djinn"] = fake
    try:
        with pytest.raises(ArmFailure, match="state_survival would be unmeasurable"):
            _LiveDjinn().signal("h", "COMPUTE", None)
    finally:
        if saved is None:
            sys.modules.pop("djinn", None)
        else:
            sys.modules["djinn"] = saved


# --- teardown must reap what it created, however it detached ---------------

def test_teardown_reaps_a_worker_that_changed_session_and_outlived_its_parent():
    """The real orphan: start_new_session + a dead supervisor.

    The worker shares neither the process group nor the session of the pid we
    launched, and once its supervisor exits its ppid is 1. Teardown used to be
    gated on the supervisor still running, so it sent no signal at all and left
    22 GB on the card. Uses a harmless `sleep` standing in for the worker.
    """
    import os, subprocess, time, uuid
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_djinn import _LiveDjinn

    live = _LiveDjinn()
    live._run_token = "djinn-dormancy-" + uuid.uuid4().hex
    live._worker = None                     # supervisor already gone, as observed
    live._loop = None
    child = subprocess.Popen(
        ["sleep", "300"],
        env=dict(os.environ, DJINN_DORMANCY_RUN=live._run_token),
        start_new_session=True)             # exactly how the real worker detaches
    try:
        assert child.pid in live.owned_pids(), "token did not identify our own child"
        notes = live.stop()
        assert notes["reaped_clean"] is True, notes
        assert child.pid not in live.owned_pids()
        assert child.poll() is not None or child.wait(timeout=10) is not None
    finally:
        if child.poll() is None:
            child.kill(); child.wait(timeout=10)


def test_owned_pids_never_claims_a_process_it_did_not_stamp():
    """Identity is the token we generated, never a name or a heuristic."""
    import os, subprocess, uuid
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_djinn import _LiveDjinn

    live = _LiveDjinn()
    live._run_token = "djinn-dormancy-" + uuid.uuid4().hex
    other = subprocess.Popen(["sleep", "30"],
                             env=dict(os.environ, DJINN_DORMANCY_RUN="djinn-dormancy-someoneelse"))
    try:
        assert other.pid not in live.owned_pids()
        assert live.owned_pids() == []
    finally:
        other.kill(); other.wait(timeout=10)


# --- the arm must never measure a server it did not start -----------------

def test_a_stale_server_on_the_port_is_refused_not_measured():
    """A leaked supervisor from an earlier run sat on the fixed port for 68
    minutes respawning workers. A TCP probe cannot tell it from ours."""
    import socket, pytest
    from OSDI_Evaluation.resubmission_replay.dormancy import arm_djinn

    squatter = socket.socket()
    squatter.bind(("127.0.0.1", 0))
    squatter.listen(1)
    port = squatter.getsockname()[1]
    try:
        live = arm_djinn._LiveDjinn()
        # Force the arm to choose exactly the occupied port.
        with_patch = arm_djinn._free_port
        arm_djinn._free_port = lambda: port
        try:
            with pytest.raises(arm_djinn.ArmFailure, match="already accepting connections"):
                live.start(_smoke_workload())
        finally:
            arm_djinn._free_port = with_patch
    finally:
        squatter.close()


def test_each_run_gets_its_own_port():
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_djinn import _free_port, _listening
    a, b = _free_port(), _free_port()
    assert isinstance(a, int) and 1024 < a < 65536
    assert not _listening(a), "a port reported free must not already be serving"
    del b


def _smoke_workload():
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload
    return Workload(sessions=1, turns=2, think_seconds=1.0, prompt_tokens=8,
                    generated_tokens=2, model="m", revision="r", dtype="float16")


def test_the_park_answer_is_kept_not_discarded():
    """39% of resumable turns reported no_kv_state with no way to ask why.

    The server says whether it evicted anything, had nothing resident to
    evict, or could not park at all -- and go_idle threw all three away, so a
    session that was never parked looked identical to one whose park failed.
    """
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_djinn import DjinnArm
    from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload

    class FakeEndpoint:
        def __init__(self): self.signals = []
        def start(self, work): return ("model", [4242])
        def execute(self, model, handle, ids, n): return list(range(n))
        def signal(self, handle, phase, ms):
            self.signals.append((handle, phase))
            if phase == "IO_WAIT":
                return {"status": "ok", "phase": "IO_WAIT", "action": "no_resident_kv",
                        "kv_action": "no_resident_kv"}
            return {"status": "ok", "kv_action": "no_kv_state", "action": "no_kv_state"}
        def close(self, handle): return {}
        def stop(self): return {}

    arm = DjinnArm(endpoint=FakeEndpoint())
    arm.setup(Workload(sessions=1, turns=2, generated_tokens=2))
    handle = arm.open_session(0)
    arm.turn(handle, 0, [1, 2, 3])
    arm.go_idle(handle, 5.0)
    arm.wake(handle)
    outcome = arm.turn(handle, 1, [1, 2, 3, 4])

    assert outcome.reused_state is False
    assert outcome.detail["park"]["kv_action"] == "no_resident_kv", \
        "the park answer that explains the loss was discarded"
    assert outcome.detail["resume"]["kv_action"] == "no_kv_state"


def test_park_evidence_reaches_the_result_file():
    from OSDI_Evaluation.resubmission_replay.dormancy.driver import _resume_detail

    kept = _resume_detail({
        "park": {"status": "ok", "kv_action": "no_resident_kv", "action": "no_resident_kv"},
        "resume": {"status": "ok", "kv_action": "no_kv_state"},
        "seconds": 1.0})
    assert kept["park_kv_action"] == "no_resident_kv"
    assert kept["kv_action"] == "no_kv_state"
    assert "seconds" not in kept
