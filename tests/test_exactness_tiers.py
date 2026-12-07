"""Exactness tiers (user decision, 6 Dec 2026): bitwise / observation / tolerance.

bitwise: the worker runs the full output head and slices; the returned row is bit-identical to an
eager full forward's last row, and the worker reports the tier so the client can verify it.
observation (default): the one-row output head may run. tolerance: also eligible for batching.
"""
import asyncio

import pytest
import torch

import djinn
from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.frontend.core import response_contract as rc
from djinn.server import hybrid_executor as hx
from djinn.server.server import DjinnServer
from tests.test_model_step_protocol import model_step_fixture  # noqa: F401  (fixture)


# --- client contract -------------------------------------------------------------------------

def test_tier_context_nests_and_validates():
    assert rc.requested_exactness() is None
    with djinn.exactness("tolerance"):
        assert rc.requested_exactness() == "tolerance"
        with djinn.exactness("bitwise"):
            assert rc.requested_exactness() == "bitwise"
        assert rc.requested_exactness() == "tolerance"
    assert rc.requested_exactness() is None
    with pytest.raises(ValueError):
        with djinn.exactness("approximately"):
            pass
    assert "exactness" not in rc.describe_active_contract()
    with djinn.exactness("bitwise"):
        assert rc.describe_active_contract()["exactness"] == "bitwise"


def test_client_verifies_only_the_bitwise_tier():
    honoured = {"output_descriptor": {"exactness_tier": "bitwise"}}
    rc.verify_exactness(honoured, "bitwise")
    for metrics in ({}, {"output_descriptor": {}}, {"output_descriptor": {"exactness_tier": "observation"}}):
        with pytest.raises(rc.ResponseContractError):
            rc.verify_exactness(metrics, "bitwise")
    for tier in (None, "observation", "tolerance"):
        rc.verify_exactness({}, tier)


def test_tier_survives_the_metadata_allowlist():
    payload = ModelExecutionSerializer.serialize_execute_request(
        "fp", {"input_ids": torch.tensor([[1, 2]])}, extra_metadata={"exactness": "bitwise"})
    _fp, _inputs, _profile, options = ModelExecutionSerializer.deserialize_execute_request(payload)
    assert options["exactness"] == "bitwise"


# --- worker gating ---------------------------------------------------------------------------

def test_head_gate_follows_the_request_tier(monkeypatch):
    monkeypatch.delenv("DJINN_LAST_POSITION_HEAD", raising=False)
    assert hx.last_position_head_enabled()
    assert hx.last_position_head_enabled({})
    assert hx.last_position_head_enabled({"_exactness": "observation"})
    assert hx.last_position_head_enabled({"_exactness": "tolerance"})
    assert not hx.last_position_head_enabled({"_exactness": "bitwise"})
    monkeypatch.setenv("DJINN_LAST_POSITION_HEAD", "0")
    assert not hx.last_position_head_enabled({"_exactness": "observation"})


@pytest.mark.parametrize("request_fields,code", [
    ({}, None),
    ({"_exactness": "observation", "_patch_grid": {}}, None),
    ({"_exactness": "tolerance", "use_generate": True}, None),
    ({"_exactness": "bitwise"}, None),
    ({"_exactness": "nearly"}, "EXACTNESS_UNSUPPORTED"),
    ({"_exactness": "bitwise", "_patch_grid": {}}, "EXACTNESS_UNSUPPORTED"),
    ({"_exactness": "bitwise", "_continuation": {"op": "capture"}}, "EXACTNESS_UNSUPPORTED"),
    ({"_exactness": "bitwise", "use_generate": True}, "EXACTNESS_UNSUPPORTED"),
    ({"_exactness": "bitwise", "inputs": {"_generation_params": {"max_new_tokens": 2}}}, "EXACTNESS_UNSUPPORTED"),
    ({"_exactness": "bitwise", "_stage_options": {"parked_probe": {}}}, "EXACTNESS_UNSUPPORTED"),
])
@pytest.mark.parametrize("parked_probe_env", ["0", "1"])
def test_bitwise_is_refused_where_it_cannot_be_honoured(monkeypatch, request_fields, code, parked_probe_env):
    # The deployment-wide parked-probe switch routes ordinary requests to the ordinary
    # executor; only a request that asks for a parked probe is refused (review finding 2).
    monkeypatch.setenv("DJINN_PARKED_PROBE", parked_probe_env)
    refusal = DjinnServer._exactness_refusal(dict(request_fields))
    if code is None:
        assert refusal is None
    else:
        assert refusal["status"] == "error" and refusal["code"] == code
        assert refusal["step_executed"] is False


@pytest.mark.parametrize("tier", [None, "observation", "bitwise"])
def test_decode_cohort_batches_only_tolerance_tier(monkeypatch, tier):
    monkeypatch.setenv("DJINN_CPU_DECODE_COHORT", "1")
    request = {} if tier is None else {"_exactness": tier}
    server = DjinnServer.__new__(DjinnServer)
    assert asyncio.run(server._try_cpu_decode_cohort(request, None, None, {})) is None


# --- end to end through the worker's execute handler -----------------------------------------

def _last_token_step(harness, request, model, tier, values):
    seen = []
    handle = model.lm_head.register_forward_hook(lambda m, a, out: seen.append(a[0].shape[1]))
    try:
        packet = request(values, 1, 0)
        packet["_logits_reduction"] = "last_token"
        if tier is not None:
            packet["_exactness"] = tier
        answer = asyncio.run(harness.server._handle_execute_model(packet))
    finally:
        handle.remove()
    return answer, seen


def _finish(harness, caches):
    async def run():
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await caches.close_session("owner")
        await harness.server._drain_v1_output_charges()
    asyncio.run(run())


@pytest.mark.parametrize("tier", ["bitwise", "observation", None])
def test_worker_honours_and_reports_the_tier(model_step_fixture, monkeypatch, tier):  # noqa: F811
    monkeypatch.delenv("DJINN_LAST_POSITION_HEAD", raising=False)
    harness, caches, model, _calls, request = model_step_fixture
    harness.server._deployment_profile.check_configuration = lambda: None
    values = [3, 1, 4, 1, 5, 9, 2]
    answer, seen = _last_token_step(harness, request, model, tier, values)
    assert answer["status"] == "success", answer
    descriptor = answer["metrics"]["output_descriptor"]
    assert descriptor["payload_reduction"] == "last_token"
    with torch.inference_mode():
        native = model(torch.tensor([values])).logits[:, -1:, :]
    if tier == "bitwise":
        assert seen == [len(values)]                    # the head ran on every position
        assert descriptor["exactness_tier"] == "bitwise"
        assert torch.equal(answer["result"], native)    # bit-identical to the eager last row
        rc.verify_exactness(answer["metrics"], "bitwise")
    else:
        assert seen == [1]                              # one-row head (observation tier)
        assert descriptor.get("exactness_tier") == tier
        torch.testing.assert_close(answer["result"], native, atol=1e-5, rtol=1e-5)
    _finish(harness, caches)


def test_refused_bitwise_step_never_runs(model_step_fixture):  # noqa: F811
    harness, caches, model, calls, request = model_step_fixture
    harness.server._deployment_profile.check_configuration = lambda: None
    packet = request([1, 2, 3], 1, 0)
    packet.update(_exactness="bitwise", use_generate=True)
    answer = asyncio.run(harness.server._handle_execute_model(packet))
    assert answer["status"] == "error" and answer["code"] == "EXACTNESS_UNSUPPORTED", answer
    assert calls == []
    _finish(harness, caches)


# --- client APIs that cannot carry the tier fail closed (review finding 1) ------------------

def test_apis_without_a_tier_refuse_bitwise():
    from djinn.frontend.core import patch_grid
    with djinn.exactness("bitwise"):
        with pytest.raises(rc.ResponseContractError):
            rc.refuse_bitwise_for("x")
        with pytest.raises(rc.ResponseContractError):
            patch_grid._submit("fp", None, {}, ("s", 0))
    with djinn.exactness("observation"):
        rc.refuse_bitwise_for("x")


def test_continuation_and_checkpoint_clients_refuse_bitwise():
    from djinn.core.continuation_capture_client import ContinuationCaptureClient
    from djinn.core.coordinator import DjinnCoordinator
    with djinn.exactness("bitwise"):
        with pytest.raises(rc.ResponseContractError):
            asyncio.run(ContinuationCaptureClient.capture(object(), "fp", {}, cut=1, role="r"))
        with pytest.raises(rc.ResponseContractError):
            asyncio.run(DjinnCoordinator.resume_from_checkpoint(object(), "fp", "s", None, 0))
        with pytest.raises(rc.ResponseContractError):
            asyncio.run(DjinnCoordinator.execute_remote_model_with_breakpoint(object(), "fp", {}, 0))


def test_choice_reply_keeps_the_tier_tag(model_step_fixture):  # noqa: F811
    """Review finding 3: the choice rewrite replaced the descriptor and dropped the tag."""
    harness, caches, model, _calls, request = model_step_fixture
    harness.server._deployment_profile.check_configuration = lambda: None
    packet = request([1, 2, 3, 4], 1, 0)
    packet.update(_choice_ids=[9, 4, 2, 7], _logits_reduction="last_token", _exactness="bitwise")
    answer = asyncio.run(harness.server._handle_execute_model(packet))
    assert answer["status"] == "success", answer
    assert answer["metrics"]["output_descriptor"]["exactness_tier"] == "bitwise"
    with torch.inference_mode():
        scores = model(torch.tensor([[1, 2, 3, 4]])).logits[0, -1, [9, 4, 2, 7]]
    assert answer["result"].item() == [9, 4, 2, 7][scores.argmax().item()]
    _finish(harness, caches)
