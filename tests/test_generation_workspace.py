"""CPU checks for the real known-output floor and conservative composition."""
from contextlib import nullcontext

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import djinn.server.gpu_reservation as reservation
from djinn.server.generation_workspace import generation_workspace_floor


GIB = 1024**3
VOCAB = 152_064
MODE = "qwen2_last_position_v1"
SAFETY = 5 * GIB // 2
OBSERVED_HIGHWATER = 8_002_798_080


@pytest.fixture(scope="module")
def qwen():
    # Real pinned class, actual vocabulary width, tiny CPU-only decoder. No
    # weights are loaded and no model forward is needed to inspect its geometry.
    config = Qwen2Config(vocab_size=VOCAB, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=1, max_position_embeddings=32)
    return Qwen2ForCausalLM(config).half().eval()


def inputs(length=8192, **extra):
    return {"input_ids": torch.empty((1, length), dtype=torch.long), **extra}


@pytest.mark.parametrize("mode,budget,stop,length,positions", [
    (None, 2, False, 8192, 8192),
    ("full", 2, False, 8192, 8192),
    (MODE, 2, False, 8192, 1),
    (MODE, 3, False, 8192, 1),
    (MODE, 1, False, 8192, 8192),
    (MODE, 2, True, 8192, 8192),
    (None, 2, False, 9, 9),
    (MODE, 2, False, 9, 1),
    (MODE, 1, False, 9, 9),
    (MODE, 2, True, 9, 9),
])
def test_actual_query_and_projection_contract_determine_logits_floor(qwen, mode, budget, stop, length, positions):
    params = {"max_new_tokens": budget, "stop_on_eos": stop}
    if mode is not None:
        params["generation_projection"] = mode
    assert generation_workspace_floor(qwen, inputs(length), params) == positions * VOCAB * 6


def test_cached_prefix_is_not_counted_again_as_output_rows(qwen):
    class UninspectableCache:
        def __getattribute__(self, name):
            raise AssertionError("the logits floor must not traverse cached KV")

    cached = inputs(9, past_key_values=UninspectableCache())
    assert generation_workspace_floor(qwen, cached, {"max_new_tokens": 2}) == 9 * VOCAB * 6
    assert generation_workspace_floor(qwen, cached, {"max_new_tokens": 2, "generation_projection": MODE}) == VOCAB * 6


@pytest.mark.parametrize("budget", [True, None, 0, -1, "2"])
def test_uncertain_budget_never_selects_smaller_projection_floor(qwen, budget):
    assert generation_workspace_floor(qwen, inputs(), {
        "max_new_tokens": budget, "generation_projection": MODE,
    }) == 8192 * VOCAB * 6


def test_unqualified_sampling_does_not_select_smaller_floor(qwen):
    assert generation_workspace_floor(qwen, inputs(), {
        "max_new_tokens": 2, "generation_projection": MODE, "do_sample": True,
    }) == 8192 * VOCAB * 6


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_other_head_dtypes_have_no_claimed_fp16_allocation_floor(qwen, monkeypatch, dtype):
    monkeypatch.setattr(qwen.lm_head, "weight", torch.nn.Parameter(qwen.lm_head.weight.to(dtype)))
    assert generation_workspace_floor(qwen, inputs(), {"max_new_tokens": 2}) is None


def test_default_other_model_is_not_given_qwen_geometry():
    assert generation_workspace_floor(torch.nn.Linear(8, 8).half().eval(), inputs(), {"max_new_tokens": 2}) is None


def test_changed_source_version_has_no_claimed_floor(qwen, monkeypatch):
    import transformers
    monkeypatch.setattr(transformers, "__version__", "unsupported")
    assert generation_workspace_floor(qwen, inputs(), {"max_new_tokens": 2}) is None


def test_unknown_projection_mode_is_rejected(qwen):
    with pytest.raises(ValueError):
        generation_workspace_floor(qwen, inputs(), {"generation_projection": "other"})


@pytest.mark.parametrize("bad_inputs", [
    {}, {"input_ids": torch.empty((2, 9), dtype=torch.long)},
    {"input_ids": torch.empty((1, 0), dtype=torch.long)},
    {"input_ids": torch.empty((1, 9), dtype=torch.float32)},
    inputs(9, attention_mask=torch.ones((1, 9), dtype=torch.long)),
])
def test_unsupported_input_shape_or_mask_has_no_claimed_floor(qwen, bad_inputs):
    assert generation_workspace_floor(qwen, bad_inputs, {"max_new_tokens": 2}) is None


@pytest.fixture
def mocked_cuda(monkeypatch):
    state = {"free": 6 * GIB, "reclaims": 0}
    monkeypatch.delenv("DJINN_DEFAULT_FORWARD_WORKSPACE_BYTES", raising=False)
    monkeypatch.setattr(reservation.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(reservation.torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(reservation.torch.cuda, "mem_get_info", lambda _device: (state["free"], 48 * GIB))
    monkeypatch.setattr(reservation.torch.cuda, "max_memory_allocated", lambda _device: 16 * GIB)
    monkeypatch.setattr(reservation.torch.cuda, "max_memory_reserved", lambda _device: 32 * GIB)

    def reclaim():
        state["reclaims"] += 1

    monkeypatch.setattr(reservation.torch.cuda, "empty_cache", reclaim)
    return state


def test_known_g1_logits_refuse_after_small_observed_history(qwen, mocked_cuda):
    controller = reservation.GpuReservationController(safety_margin_bytes=SAFETY)
    controller.observe_workspace("llm_prefill", GIB)
    floor = generation_workspace_floor(qwen, inputs(), {
        "generation_projection": MODE, "max_new_tokens": 1,
    })
    assert floor == 7_474_249_728
    # This is the pre-existing limitation: history alone admits the request.
    with controller.reservation(phase="llm_prefill"):
        pass  # No forward/allocation: admission here is not proof of fit.
    required = max(controller.workspace_bytes("llm_prefill"), floor)
    with pytest.raises(reservation.GpuReservationRejected) as caught:
        with controller.reservation(phase="llm_prefill", required_bytes=required):
            pytest.fail("known full-logit allocation exceeds headroom")
    assert caught.value.required_bytes == floor
    assert caught.value.safety_margin_bytes == SAFETY
    assert mocked_cuda["reclaims"] == 1


def test_optimized_floor_does_not_lower_previously_observed_phase_highwater(qwen, mocked_cuda):
    controller = reservation.GpuReservationController(safety_margin_bytes=SAFETY)
    controller.observe_workspace("llm_prefill", OBSERVED_HIGHWATER)
    mocked_cuda["free"] = 10_439_491_584
    floor = generation_workspace_floor(qwen, inputs(9), {
        "generation_projection": MODE, "max_new_tokens": 2,
    })
    assert floor == 912_384
    required = max(controller.workspace_bytes("llm_prefill"), floor)
    assert required == OBSERVED_HIGHWATER
    with pytest.raises(reservation.GpuReservationRejected) as caught:
        with controller.reservation(phase="llm_prefill", required_bytes=required):
            pytest.fail("a one-row head must not erase the phase high-water")
    assert caught.value.required_bytes == OBSERVED_HIGHWATER
    assert caught.value.safety_margin_bytes == SAFETY
    assert controller.workspace_bytes("llm_prefill") == OBSERVED_HIGHWATER
