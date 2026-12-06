"""Architecture step 3: the general launch thread (DJINN_LAUNCH_THREAD=1)."""
import pytest

import djinn.server.completion_safe_launch as launches
import djinn.server.gpu_serialization as serialization


class _Model:
    config = type("C", (), {"_name_or_path": "any-model", "_commit_hash": None})()


@pytest.fixture
def guard(monkeypatch):
    monkeypatch.setattr(serialization, "_lock", None)
    monkeypatch.setattr(serialization, "_owner_task", None)
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    monkeypatch.setattr(launches, "_completion_fault", None)
    monkeypatch.delenv("DJINN_OFFLOOP_MODEL_LAUNCH", raising=False)
    monkeypatch.delenv("DJINN_ENABLE_RING_TURNOVER", raising=False)


@pytest.mark.asyncio
async def test_plain_executions_launch_off_loop_without_the_ring_profile(guard, monkeypatch):
    assert not launches.offloop_enabled()
    async with serialization.gpu_execution_guard():
        assert launches.offloop_launch_requested(_Model(), {}, return_lazy=False) is False
    monkeypatch.setenv("DJINN_LAUNCH_THREAD", "1")
    assert launches.offloop_enabled()
    async with serialization.gpu_execution_guard():
        assert launches.offloop_launch_requested(_Model(), {"input_ids": 1}, return_lazy=False) is True
        # Activation directives qualify by default; the sub-flag restores inline.
        assert launches.offloop_launch_requested(_Model(), {"_activation_directives": {}}, return_lazy=False) is True
        monkeypatch.setenv("DJINN_LAUNCH_THREAD_ACTIVATIONS", "0")
        assert launches.offloop_launch_requested(_Model(), {"_activation_directives": {}}, return_lazy=False) is False
        # Outside the qualified subset: stay inline, never refused.
        for inputs, lazy in (({"_activation_directives": {}}, False), ({"_continuation": {}}, False),
                             ({}, True), ({"_generation_params": {"generation_projection": "x"}}, False)):
            assert launches.offloop_launch_requested(_Model(), inputs, return_lazy=lazy) is False
    with pytest.raises(RuntimeError, match="OFFLOOP_GPU_GUARD_REQUIRED"):
        launches.offloop_launch_requested(_Model(), {}, return_lazy=False)   # caller does not own the guard


@pytest.mark.asyncio
async def test_ring_turnover_keeps_its_profile_requirement(guard, monkeypatch):
    monkeypatch.setenv("DJINN_LAUNCH_THREAD", "1")
    monkeypatch.setenv("DJINN_ENABLE_RING_TURNOVER", "1")
    async with serialization.gpu_execution_guard():
        with pytest.raises(RuntimeError, match="OFFLOOP_PROFILE_REQUIRED"):
            launches.offloop_launch_requested(_Model(), {}, return_lazy=False)


def test_launch_thread_requires_v1_at_startup():
    from djinn.core.deployment_profile import configured_profile
    with pytest.raises(ValueError, match="requires DJINN_REQUEST_LIFETIME_V1"):
        configured_profile({"DJINN_LAUNCH_THREAD": "1"})
    assert configured_profile({"DJINN_LAUNCH_THREAD": "1", "DJINN_REQUEST_LIFETIME_V1": "1"})
