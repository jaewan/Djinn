"""Admission estimator (statetenant v-*/w-* runs): a short step on a long context must not
inherit a long prefill's workspace peak; probes learn under their own key; logit rows follow
the request; the last-position head is the default."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from djinn.server.gpu_reservation import GpuReservationController
from djinn.server.server import _plan_step_admission
from djinn.server.workspace_floor import logits_bytes, sdpa_workspace_floor_fn, workspace_floor_fn

GB = 10 ** 9


@pytest.fixture
def llama():
    torch.manual_seed(1)
    cfg = LlamaConfig(vocab_size=4096, hidden_size=256, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=16384,
                      attn_implementation="sdpa")
    return LlamaForCausalLM(cfg).half().eval()


def controller(model):
    c = GpuReservationController(safety_margin_bytes=0)
    c._observe_boundary = lambda *a, **k: None
    c.register_workspace_floor("m", workspace_floor_fn(model))
    return c


def test_replacing_a_floor_invalidates_a_precomputed_plan(llama):
    c = controller(llama)
    initial = c.plan_version()
    c.register_workspace_floor("m", workspace_floor_fn(llama))
    assert c.plan_version() == initial
    for expected in (1 << 20, 1 << 30):
        prior = c.plan_version()
        c.register_workspace_floor("m", lambda *_, size=expected: size)
        assert c.plan_version() > prior
        assert c.workspace_estimate("probe", 8, 0) == expected


def test_pending_and_resident_turns_block_speculative_graph_capture():
    c = GpuReservationController(safety_margin_bytes=0)
    assert not c.has_stateful_commitments()
    pending = c.begin_session_step("s", "prefill", 8, 8)
    assert c.has_stateful_commitments()
    c.abort_session_step(pending)
    assert not c.has_stateful_commitments()
    assert c.commit_session_step(c.begin_session_step("s", "prefill", 8, 8))
    assert c.has_stateful_commitments()
    c.session_released("s")
    assert not c.has_stateful_commitments()


def test_a_short_step_on_a_long_context_does_not_inherit_a_long_prefill_peak(llama):
    c = controller(llama)
    c.observe_workspace_shape("prefill", 7168, 0, int(5.6 * GB))       # long prefill, full logits
    probe = c.workspace_estimate("probe", 512, 7168)
    turn = c.workspace_estimate("prefill", 256, 7168)
    floor = sdpa_workspace_floor_fn(llama)
    assert probe == floor(512, 7168) and turn == floor(256, 7168)
    assert probe < 0.1 * GB and turn < 0.1 * GB                       # not the 5.6 GB high-water


def test_probe_observations_neither_raise_nor_inherit_prefill_buckets(llama):
    c = controller(llama)
    c.observe_workspace_shape("prefill", 7168, 0, int(5.6 * GB))
    c.observe_workspace_shape("probe", 512, 7168, int(0.4 * GB))
    assert c.workspace_estimate("probe", 512, 7168) == int(0.4 * GB)
    assert c.workspace_estimate("prefill", 7168, 0) == int(5.6 * GB)
    assert c.workspace_bytes("prefill") == int(5.6 * GB)
    assert GpuReservationController.normalize_phase("probe") == "probe"


def test_logit_rows_follow_the_request(llama):
    c = controller(llama)
    ids = {"input_ids": torch.ones(1, 512, dtype=torch.long)}
    full = _plan_step_admission(c, llama, ids, "s", "prefill", "m", last_token_only=False)
    last = _plan_step_admission(c, llama, ids, "s", "prefill", "m", last_token_only=True)
    delta = full.reservation_kwargs["required_bytes"] - last.reservation_kwargs["required_bytes"]
    assert delta == logits_bytes(llama, 512) - logits_bytes(llama, 1)


def test_sdpa_floor_scales_with_tokens_and_context(llama):
    floor = sdpa_workspace_floor_fn(llama)
    assert floor(512, 7168) < floor(7168, 0) and floor(512, 0) < floor(512, 7168)
    assert sdpa_workspace_floor_fn(LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
        attn_implementation="eager"))) is None


def test_last_position_head_is_the_default(monkeypatch):
    from djinn.server.hybrid_executor import last_position_head_enabled
    monkeypatch.delenv("DJINN_LAST_POSITION_HEAD", raising=False)
    assert last_position_head_enabled()
    monkeypatch.setenv("DJINN_LAST_POSITION_HEAD", "0")
    assert not last_position_head_enabled()


def test_capture_bytes_are_admitted_as_durable_growth(llama):
    c = controller(llama)
    ids = torch.ones(1, 512, dtype=torch.long)
    plain = _plan_step_admission(c, llama, {"input_ids": ids}, "s", "probe", "m")
    hooked = _plan_step_admission(c, llama, {"input_ids": ids, "_activation_directives": {"capture": [
        {"module": "model.layers.1", "state_id": "a", "session_id": "s"},
        {"module": "model.layers.0", "state_id": "b", "session_id": "s", "positions": [0, 1, 2, 3]}]}},
        "s", "probe", "m")
    assert hooked.reservation_kwargs["persistent_bytes"] == plain.reservation_kwargs["persistent_bytes"]
    # Durable growth (never consumes a guarantee), rows x hidden x fp16.
    assert hooked.reservation_kwargs["durable_bytes"] == (512 + 4) * 256 * 2
    assert plain.reservation_kwargs["durable_bytes"] == 0
    assert (hooked.reservation_kwargs["required_bytes"] - plain.reservation_kwargs["required_bytes"]
            == hooked.reservation_kwargs["durable_bytes"])


def test_conditional_bank_reserves_its_temporary_snapshots(llama):
    c = controller(llama)
    inputs = {"input_ids": torch.ones(1, 8, dtype=torch.long)}
    plain = _plan_step_admission(c, llama, inputs, "s", "probe", "m")
    inputs["_activation_directives"] = {"capture": [
        {"module": f"model.layers.{i}", "state_id": f"row{i}", "session_id": "s",
         "positions": [0], "expected_version": -1} for i in range(2)]}
    plan = _plan_step_admission(c, llama, inputs, "s", "probe", "m")
    actual = plan.reservation_kwargs
    assert actual["durable_bytes"] == 2 * 256 * 2
    assert actual["required_bytes"] - plain.reservation_kwargs["required_bytes"] == actual["durable_bytes"]
