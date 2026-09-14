"""Arm B must not claim a reuse it did not get, nor be handed one it did not earn."""
import pytest

from OSDI_Evaluation.resubmission_replay.dormancy.arm_vllm import VllmArm
from OSDI_Evaluation.resubmission_replay.dormancy.arms import ArmFailure
from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload


class FakeVllm:
    """Scripted cached-token replies, so the reduction can be tested without a GPU."""

    def __init__(self, cached_sequence, connector_sequence=None, generated=32):
        self.cached = list(cached_sequence)
        self.connector = list(connector_sequence or [])
        self.generated = generated
        self.calls = []

    def start(self, work):
        self.calls.append(("start", work.model))
        return [7777]

    def generate(self, prompt_ids, generated_tokens):
        self.calls.append(("generate", len(prompt_ids)))
        cached = self.cached.pop(0) if self.cached else None
        hit = self.connector.pop(0) if self.connector else None
        return list(range(self.generated)), cached, hit

    def stop(self):
        return {"connector": None}


def drive(arm, prompts):
    work = Workload(sessions=1, turns=len(prompts), think_seconds=10.0, generated_tokens=32)
    arm.setup(work)
    handle = arm.open_session(0)
    out = []
    for turn, ids in enumerate(prompts):
        out.append(arm.turn(handle, turn, ids))
        arm.go_idle(handle, 10.0)
    return out


def test_a_full_prefix_hit_is_a_reuse():
    prompts = [list(range(100)), list(range(120))]
    fake = FakeVllm(cached_sequence=[0, 100])
    outcomes = drive(VllmArm(engine=fake), prompts)
    assert outcomes[0].reused_state is None        # nothing to resume
    assert outcomes[1].reused_state is True        # all 100 prior tokens cached


def test_a_partial_prefix_hit_is_not_a_reuse():
    """The turn still paid prefill for whatever was evicted."""
    prompts = [list(range(100)), list(range(120))]
    fake = FakeVllm(cached_sequence=[0, 99])
    assert drive(VllmArm(engine=fake), prompts)[1].reused_state is False


def test_an_engine_that_reports_nothing_is_unknown_not_a_miss():
    prompts = [list(range(100)), list(range(120))]
    fake = FakeVllm(cached_sequence=[None, None])
    assert drive(VllmArm(engine=fake), prompts)[1].reused_state is None


def test_the_connector_and_the_engine_must_agree():
    """B' has two sources; a disagreement fails the cell rather than picking one."""
    prompts = [list(range(100)), list(range(120))]
    fake = FakeVllm(cached_sequence=[0, 100], connector_sequence=[None, False])
    with pytest.raises(ArmFailure, match="disagree"):
        drive(VllmArm(engine=fake, connector="lmcache"), prompts)


def test_a_short_generation_fails_rather_than_being_truncated():
    """Silently accepting fewer tokens would make the arms incomparable."""
    fake = FakeVllm(cached_sequence=[0], generated=8)
    with pytest.raises(ArmFailure, match="generated 8 tokens"):
        drive(VllmArm(engine=fake), [list(range(100))])


def test_vllm_is_never_handed_a_dormancy_declaration():
    """go_idle must stay a no-op: the missing interface is the thing under test."""
    fake = FakeVllm(cached_sequence=[0, 100])
    arm = VllmArm(engine=fake)
    drive(arm, [list(range(100)), list(range(120))])
    assert not any(c[0] in ("signal", "idle") for c in fake.calls)


def test_a_turn_on_an_unopened_session_fails_loudly():
    arm = VllmArm(engine=FakeVllm(cached_sequence=[0]))
    arm.setup(Workload(sessions=1))
    with pytest.raises(ArmFailure, match="unopened session"):
        arm.turn("ghost", 0, [1, 2, 3])


def test_the_arm_names_which_incumbent_was_measured():
    assert VllmArm().name == "vllm_apc"
    assert VllmArm(connector="lmcache").name == "vllm_kv_lmcache"
