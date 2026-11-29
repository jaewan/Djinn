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
    """The turn still paid prefill for whatever was evicted.

    The hit is expressed in whole blocks, because that is the only thing vLLM
    can report: its prefix cache is block-granular. This test used to assert
    that 99 cached of a 100-token prior prefix was a miss, which is an engine
    report that cannot occur, and holding the engine to a token count no engine
    can reach scored a 99.8% hit as total state loss on every turn whose prefix
    was not block-aligned -- which, since the prompt grows by the tokens
    generated, is every turn after the first.
    """
    prompts = [list(range(100)), list(range(120))]
    fake = FakeVllm(cached_sequence=[0, 48])        # 3 of 6 reusable blocks
    assert drive(VllmArm(engine=fake), prompts)[1].reused_state is False


def test_reusing_every_block_the_engine_could_is_a_reuse():
    """The counterpart: the sub-block remainder is nobody's to cache."""
    prompts = [list(range(100)), list(range(120))]
    fake = FakeVllm(cached_sequence=[0, 96])        # all 6 reusable blocks
    assert drive(VllmArm(engine=fake), prompts)[1].reused_state is True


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


# --- B': the baseline gets the same host tier Djinn declares ---------------

def test_bprime_refuses_a_host_tier_that_silently_fell_back():
    """A tier that quietly reverts to LMCache's 5 GB default is the whole risk.

    B' exists to remove host memory as an explanation for the result. If it
    resolves to a twentieth of what Djinn was declared, the arm still runs,
    every number still looks plausible, and the comparison is back to being
    about who had somewhere to spill.
    """
    import sys, types, pytest
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_vllm import _LiveVllm, ArmFailure

    fake = types.ModuleType("lmcache"); v1 = types.ModuleType("lmcache.v1")
    cfg = types.ModuleType("lmcache.v1.config")
    class LMCacheEngineConfig:
        max_local_cpu_size = 5.0        # the default, not what we asked for
        local_cpu = True
        @classmethod
        def from_env(cls): return cls()
    cfg.LMCacheEngineConfig = LMCacheEngineConfig
    mods = {"lmcache": fake, "lmcache.v1": v1, "lmcache.v1.config": cfg}
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    try:
        live = _LiveVllm("lmcache", 0.9, host_tier_gb=96.0)
        with pytest.raises(ArmFailure, match="would not be comparable"):
            live._verify_host_tier()
        LMCacheEngineConfig.max_local_cpu_size = 96.0
        assert live._verify_host_tier() == 96.0
    finally:
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v


def test_bprime_refuses_a_disabled_host_tier():
    import sys, types, pytest
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_vllm import _LiveVllm, ArmFailure

    fake = types.ModuleType("lmcache"); v1 = types.ModuleType("lmcache.v1")
    cfg = types.ModuleType("lmcache.v1.config")
    class LMCacheEngineConfig:
        max_local_cpu_size = 96.0
        local_cpu = False               # tier configured but switched off
        @classmethod
        def from_env(cls): return cls()
    cfg.LMCacheEngineConfig = LMCacheEngineConfig
    mods = {"lmcache": fake, "lmcache.v1": v1, "lmcache.v1.config": cfg}
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    try:
        live = _LiveVllm("lmcache", 0.9, host_tier_gb=96.0)
        with pytest.raises(ArmFailure, match="no host tier"):
            live._verify_host_tier()
    finally:
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v


def test_bprime_builds_a_real_transfer_config_not_a_bare_string():
    """kv_transfer_config took the connector NAME, so B' could never start."""
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_vllm import _LiveVllm, ArmFailure
    import pytest

    live = _LiveVllm("lmcache", 0.9, host_tier_gb=96.0)
    try:
        config = live._kv_transfer_config()
    except ImportError:
        pytest.skip("vllm not importable in this interpreter")
    assert config.kv_connector == "LMCacheConnectorV1"
    assert not isinstance(config, str)
    with pytest.raises(ArmFailure, match="unknown kv connector"):
        _LiveVllm("not-a-connector", 0.9)._kv_transfer_config()


def test_bprime_declares_the_tier_before_the_engine_starts():
    """LMCache reads its configuration at import, so late is the same as never."""
    import os
    from OSDI_Evaluation.resubmission_replay.dormancy.arm_vllm import _LiveVllm

    saved = {k: os.environ.get(k) for k in ("LMCACHE_LOCAL_CPU", "LMCACHE_MAX_LOCAL_CPU_SIZE")}
    try:
        _LiveVllm("lmcache", 0.9, host_tier_gb=32.0)._declare_host_tier()
        assert os.environ["LMCACHE_LOCAL_CPU"] == "True"
        assert float(os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"]) == 32.0
        # Arm B (no connector) must NOT get a host tier -- that is the control.
        os.environ.pop("LMCACHE_MAX_LOCAL_CPU_SIZE")
        _LiveVllm(None, 0.9, host_tier_gb=32.0)._declare_host_tier()
        assert "LMCACHE_MAX_LOCAL_CPU_SIZE" not in os.environ
    finally:
        for k, v in saved.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
