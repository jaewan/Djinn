"""CPU regressions for the SDK's task scope, physical output shape, and async replay."""
import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from djinn.frontend.core import activation_patch as client
from djinn.server import gpu_reservation, model_cache_v23, persistent_state_store
from djinn.server import server as worker
from tests.test_model_step_protocol import model_step_fixture  # noqa: F401
from tests.test_v1_activation_directives import _server as activation_server


@pytest.mark.asyncio
async def test_sibling_activation_scopes_and_inline_values_are_isolated():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    outer, inner = torch.ones(1, 1, 4), torch.zeros(1, 1, 4)
    entered, release = asyncio.Event(), asyncio.Event()

    async def child():
        assert client.active_directive_count() == 1
        with client.capture_activation(model, "1", return_value=True) as captured:
            with client.patch_activation(model, "1", inner, inline=True):
                entered.set()
                await release.wait()
                assert client.active_directive_count() == 3
                assert [p["module"] for p in client.pending_directives()["patch"]] == ["0", "1"]
                assert len(client.pending_values()) == 2
                client.settle_returned_values({"output": outer, "activation:" + captured.state_id: inner}, {})
                assert torch.equal(captured.value, inner)

    with client.patch_activation(model, "0", outer, inline=True):
        task = asyncio.create_task(child())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            assert client.active_directive_count() == 1
            assert client.pending_directives()["capture"] == []
            only_value, = client.pending_values().values()
            assert torch.equal(only_value, outer)
        finally:
            release.set()
            await task
    assert client.pending_directives() is None
    assert client.pending_values() == {}


class FunctionalHead(LlamaForCausalLM):
    """A model can expose lm_head while invoking its weights without the module hook."""

    def forward(self, **inputs):
        hidden = self.model(**inputs).last_hidden_state
        return {"logits": torch.nn.functional.linear(hidden, self.lm_head.weight)}


@pytest.mark.parametrize("case,batch,rows,discount", [
    ("plain", 1, 1, True),
    ("guarded", 1, 1, True),
    ("switch_after_admission", 1, 1, True),
    ("tolerance", 1, 1, True),
    ("batch", 2, 128, False),
    ("patch", 1, 128, False),
    ("capture", 1, 128, False),
    ("bitwise", 1, 128, False),
    ("compact_off", 1, 128, False),
    ("partitioned", 1, 128, False),
    ("custom", 1, 128, False),
    ("wrapped", 1, 1, False),
])
def test_admission_prices_executed_logits(monkeypatch, model_step_fixture, case, batch, rows, discount):
    harness, _, _, _, _ = model_step_fixture
    server = harness.server
    monkeypatch.setenv("DJINN_PLAN_BEFORE_GUARD", "0" if case == "guarded" else "1")
    monkeypatch.setenv("DJINN_COMPACT_LAST_LOGITS", "0" if case == "compact_off" else "1")
    monkeypatch.setenv("DJINN_LAST_POSITION_HEAD", "1")
    monkeypatch.setenv("DJINN_IDLE_PARK", "0")
    server._deployment_profile = activation_server(monkeypatch, enabled=True)._deployment_profile
    store = persistent_state_store.PersistentStateStore(device="cpu", host_capacity_bytes=1 << 20,
                                                       session_manager=harness.manager)
    monkeypatch.setattr(persistent_state_store, "get_persistent_state_store", lambda: store)
    model_type = FunctionalHead if case == "custom" else LlamaForCausalLM
    model = model_type(LlamaConfig(
        vocab_size=4096, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa",
        pretraining_tp=2 if case == "partitioned" else 1,
    )).float().eval()
    if case == "wrapped":
        forward = model.forward
        model.forward = lambda **values: forward(**values)
    cache = SimpleNamespace(get_model=lambda _: model, placement_lease=lambda *a, **k: nullcontext())
    monkeypatch.setattr(model_cache_v23, "get_model_cache_v23", lambda: cache)
    controller = gpu_reservation.GpuReservationController(safety_margin_bytes=0)
    monkeypatch.setattr(gpu_reservation, "get_gpu_reservation_controller", lambda: controller)
    if case == "switch_after_admission":
        reserve = controller.reservation

        def switch_after_admission(**kwargs):
            monkeypatch.setenv("DJINN_LAST_POSITION_HEAD", "0")
            return reserve(**kwargs)

        monkeypatch.setattr(controller, "reservation", switch_after_admission)
    prices, computed = [], []
    plan_step = worker._plan_step_admission

    def price(*args, **kwargs):
        planned = plan_step(*args, **kwargs)
        full = plan_step(*args, **dict(kwargs, last_token_only=False))
        prices.append((planned.reservation_kwargs["required_bytes"], full.reservation_kwargs["required_bytes"]))
        return planned

    monkeypatch.setattr(worker, "_plan_step_admission", price)
    inputs = {"input_ids": torch.arange(128).repeat(batch, 1)}
    packet = {"session_id": "test", "epoch": 1, "fingerprint": "fp", "_binary_protocol": True,
              "inputs": inputs, "_logits_reduction": "last_token",
              "_exactness": case if case in {"bitwise", "tolerance"} else "observation"}
    if case in {"capture", "patch"}:
        binding = {"state_id": "s"} if case == "capture" else {"value": "s"}
        packet["_activation_directives"] = {case: [dict(binding, module="lm_head", positions=[-1],
                                                        session_id="test", output_index=0)]}
        if case == "patch":
            inputs["__djinn_activation_value__:s"] = torch.ones(1, 1, 4096)
    # The outer hook observes the actual logits even if the model bypasses lm_head.
    with model.register_forward_hook(lambda m, a, out: computed.append(tuple(out["logits"].shape))):
        reply = asyncio.run(server._handle_execute_model(packet))
    assert reply["status"] == "success", reply
    assert computed == [(batch, rows, 4096)]
    assert prices
    for admitted, full in prices:
        assert (admitted < full if discount else admitted == full), (admitted, full)


@pytest.mark.parametrize("family", ["gpt2", "opt"])
def test_direct_head_discount_matches_the_projection_on_each_family(monkeypatch, family):
    from transformers import GPT2Config, GPT2LMHeadModel, OPTConfig, OPTForCausalLM
    from djinn.server.hybrid_executor import OutputHeadPlan
    from tests.test_generation_projection_plumbing import executor

    if family == "gpt2":
        model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=8, n_layer=1, n_head=2))
    else:
        model = OPTForCausalLM(OPTConfig(vocab_size=32, hidden_size=8, ffn_dim=16, num_hidden_layers=1,
                                        num_attention_heads=2, word_embed_proj_dim=8))
    model.eval()
    inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
    with torch.inference_mode():
        reference = model(**inputs).logits[:, -1:, :]
    plan = OutputHeadPlan.for_request(model, inputs, {}, compact=True)
    assert plan.one_row_workspace
    seen = []
    with model.lm_head.register_forward_hook(lambda m, a, out: seen.append(out.shape[1])):
        output, metrics = asyncio.run(executor(monkeypatch).execute_with_lazy_outputs(
            model, inputs, return_lazy=False, output_head_plan=plan))
    try:
        assert metrics.success and seen == [1]
        torch.testing.assert_close(output["logits"], reference)
    finally:
        metrics._compact_output_lease.release()


@pytest.mark.parametrize("v1", [False, True], ids=["compatibility", "v1"])
@pytest.mark.parametrize("original,other", [(None, "bitwise"), ("bitwise", "observation")])
def test_async_retry_keeps_original_contract(monkeypatch, model_step_fixture, v1, original, other):
    harness, _, _, _, _ = model_step_fixture
    server = harness.server
    monkeypatch.setenv("DJINN_REQUEST_LIFETIME_V1", "1" if v1 else "0")
    monkeypatch.setenv("DJINN_IDLE_PARK", "0")
    server._deployment_profile.check_configuration = lambda: None

    async def schedule():
        release = asyncio.Event()
        calls = []

        async def body(packet):
            hold = packet.get("_v1_hold")
            if hold is not None:
                hold.grant_started()
            tier = packet.get("_exactness", "observation")
            calls.append(tier)
            await release.wait()
            return {"status": "success", "result": tier}

        server._run_with_qos = body
        request = {"execution_id": "r", "session_id": "test", "_binary_protocol": True,
                   "_async_mode": True, "_logits_reduction": "last_token", "fingerprint": "fp", "inputs": {}}
        if v1:
            request["epoch"] = 1
        if original is not None:
            request["_exactness"] = original
        key = ("test", 1, "r") if v1 else ("test", "r")
        tier = original or "observation"
        retry = dict(request, _exactness=tier)
        changed = dict(request, _exactness=other)
        reshaped = dict(request)
        del reshaped["_logits_reduction"]

        # All three callers queue for the same registry lock before admission.
        async with server._task_lock:
            waiting = [asyncio.create_task(server._handle_execute_model(dict(p)))
                       for p in (request, retry, changed)]
            await asyncio.sleep(0)
        try:
            first, same, conflict = await asyncio.wait_for(asyncio.gather(*waiting), 3)
            assert first["status"] == same["status"] == "queued"
            assert conflict["code"] == "EXECUTION_ID_CONFLICT"
            assert (await server._handle_execute_model(dict(reshaped)))["code"] == "EXECUTION_ID_CONFLICT"
            assert (await server._handle_query_result(request))["status"] == "pending"
        finally:
            release.set()
            if key in server._pending_tasks:
                await server._pending_tasks[key]
        receipt = await server._handle_query_result(request)
        assert receipt["result"] == tier
        assert (await server._handle_execute_model(dict(retry))) == receipt
        for incompatible in (reshaped, changed):
            assert (await server._handle_execute_model(dict(incompatible)))["code"] == "EXECUTION_ID_CONFLICT"
        assert calls == [tier]

        server.execution_result_retention_seconds = 0
        await server._cleanup_task(key)
        expired = await server._handle_execute_model(dict(changed))
        if v1:
            assert expired["code"] == "EXECUTION_RESULT_EXPIRED"
            assert calls == [tier]
        else:
            assert expired["status"] == "queued"
            await server._pending_tasks[key]
            assert calls == [tier, other]

    asyncio.run(schedule())
