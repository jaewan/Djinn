"""CPU contract/mechanism checks, not GPU numerical or performance qualification."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache

from djinn.server.hybrid_executor import run_generation_loop
from OSDI_Evaluation.resubmission_fleet.quick_pilot.projection import (
    qwen2_final_position_projection,
    run_generation_with_projection,
)


@pytest.fixture(autouse=True, scope="module")
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_qwen(dtype=torch.float32):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        config = Qwen2Config(
            vocab_size=73, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128, bos_token_id=1, eos_token_id=2,
            pad_token_id=0, tie_word_embeddings=True, attention_dropout=0.0,
        )
        config._attn_implementation = "sdpa"
        return Qwen2ForCausalLM(config).to(device="cpu", dtype=dtype).eval()


@contextmanager
def observed_final_vectors(model):
    vectors = []
    handle = model.register_forward_hook(
        lambda module, args, output: vectors.append(output.logits[:, -1:, :].detach().clone())
    )
    try:
        yield vectors
    finally:
        handle.remove()


def cache_pairs(cache):
    return cache.to_legacy_cache() if isinstance(cache, DynamicCache) else cache


def assert_generation_same(reference, candidate, *, atol=1e-5):
    assert candidate.keys() == reference.keys()
    for key in reference:
        if key == "past_key_values":
            assert type(candidate[key]) is type(reference[key])
            for original_layer, candidate_layer in zip(cache_pairs(reference[key]), cache_pairs(candidate[key]), strict=True):
                for original_tensor, candidate_tensor in zip(original_layer, candidate_layer, strict=True):
                    assert candidate_tensor.shape == original_tensor.shape
                    torch.testing.assert_close(candidate_tensor, original_tensor, rtol=0, atol=atol)
        elif key == "logits":
            assert candidate[key].shape == reference[key].shape
            assert candidate[key].dtype == reference[key].dtype == torch.float32
            torch.testing.assert_close(candidate[key], reference[key], rtol=0, atol=atol)
        elif torch.is_tensor(reference[key]):
            assert torch.equal(candidate[key], reference[key]), key
        else:
            assert candidate[key] == reference[key], key


@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_g1_g2_output_contract_and_every_final_vector(tokens, dtype):
    model = tiny_qwen(dtype)
    inputs = {"input_ids": torch.tensor([[1, 7, 11, 13, 17, 19, 23]])}
    params = {"max_new_tokens": tokens, "do_sample": False, "stop_on_eos": False}
    params_before = dict(params)
    with observed_final_vectors(model) as ordinary_vectors:
        ordinary = run_generation_loop(model, inputs, params)
    with observed_final_vectors(model) as candidate_vectors:
        with qwen2_final_position_projection(model, params, enabled=True) as run:
            candidate = run.run(inputs)
            stats = run.stats.as_dict()
    atol = 5e-4 if dtype == torch.float16 else 1e-5
    assert_generation_same(ordinary, candidate, atol=atol)
    assert len(ordinary_vectors) == len(candidate_vectors) == tokens
    for ordinary_vector, candidate_vector in zip(ordinary_vectors, candidate_vectors, strict=True):
        torch.testing.assert_close(candidate_vector, ordinary_vector, rtol=0, atol=atol)
        assert torch.equal(candidate_vector.argmax(-1), ordinary_vector.argmax(-1))
    assert candidate["logits"].shape == (1, 7 if tokens == 1 else 1, 73)
    assert cache_pairs(candidate["past_key_values"])[0][0].shape[-2] == 7 + tokens - 1
    assert candidate["pending_suffix"].data_ptr() == candidate["generated_ids"][..., -1:].data_ptr()
    assert stats["head_calls"] == tokens
    assert stats["input_positions"] == 7 + tokens - 1
    assert stats["projected_positions"] == (7 if tokens == 1 else 2)
    assert stats["final_projection_calls"] == (0 if tokens == 1 else 1)
    assert bool(stats["first_full_reason"]) == (tokens == 1)
    assert params == params_before


@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize("dynamic", [False, True])
def test_cached_pending_plus_eight_tool_tokens_preserves_cache_and_aliases(tokens, dynamic):
    model = tiny_qwen()
    prompt = torch.tensor([[1, 7, 11, 13, 17, 19, 23]])
    params = {"max_new_tokens": tokens, "stop_on_eos": False}

    def visits(enabled):
        cache = DynamicCache() if dynamic else None
        first = run_generation_with_projection(model, {"input_ids": prompt, "past_key_values": cache}, params, enabled=enabled)
        first_cache = first["past_key_values"]
        if dynamic:
            assert first_cache is cache
        initial_pairs = cache_pairs(first_cache)
        prefix = tuple((key.clone(), value.clone()) for key, value in initial_pairs)
        prefix_len = initial_pairs[0][0].shape[-2]
        suffix = torch.cat([first["pending_suffix"], torch.tensor([[3, 5, 7, 9, 11, 13, 15, 17]])], dim=-1)
        assert suffix.shape == (1, 9)
        supplied = {"input_ids": suffix, "past_key_values": first_cache}
        with observed_final_vectors(model) as final_vectors:
            with qwen2_final_position_projection(model, params, enabled=enabled) as run:
                second = run.run(supplied)
                stats = run.stats.as_dict()
        assert supplied["input_ids"] is suffix
        assert supplied["past_key_values"] is first_cache
        assert second["logits"].shape == (1, 9 if tokens == 1 else 1, 73)
        pairs = cache_pairs(second["past_key_values"])
        assert pairs[0][0].shape[-2] == prefix_len + 9 + tokens - 1
        if dynamic:
            assert second["past_key_values"] is first_cache is cache
        else:
            assert initial_pairs[0][0].shape[-2] == prefix_len
        for (key, value), (old_key, old_value) in zip(pairs, prefix, strict=True):
            assert torch.equal(key[..., :prefix_len, :], old_key)
            assert torch.equal(value[..., :prefix_len, :], old_value)
        return second, final_vectors, stats

    ordinary, ordinary_vectors, _ = visits(False)
    candidate, candidate_vectors, stats = visits(True)
    assert_generation_same(ordinary, candidate)
    for ordinary_vector, candidate_vector in zip(ordinary_vectors, candidate_vectors, strict=True):
        torch.testing.assert_close(candidate_vector, ordinary_vector, rtol=0, atol=1e-5)
        assert torch.equal(candidate_vector.argmax(-1), ordinary_vector.argmax(-1))
    assert stats["projected_positions"] == (9 if tokens == 1 else 2)


def test_forced_eos_preserves_full_first_logits_and_observation_only_still_runs_g2():
    model = tiny_qwen()
    with torch.no_grad():
        model.lm_head.weight.zero_()  # A complete tie deterministically selects id 0.
    inputs = {"input_ids": torch.tensor([[1, 7, 11, 13, 17]])}
    params = {"max_new_tokens": 2, "stop_on_eos": True, "eos_token_id": [0, 2]}
    ordinary = run_generation_loop(model, inputs, params)
    with qwen2_final_position_projection(model, params, enabled=True) as run:
        candidate = run.run(inputs)
        assert run.stats.projected_positions == 5
        assert run.stats.final_projection_calls == 0
        assert "EOS" in run.stats.first_full_reason
    assert_generation_same(ordinary, candidate, atol=0)
    assert candidate["logits"].shape == (1, 5, 73)
    assert candidate["generated_ids"].tolist() == [[0]]
    assert candidate["stop_reason"] == "eos"
    assert candidate["eos_position"] == 0
    assert candidate["cached_generated_tokens"] == 0
    params["stop_on_eos"] = False
    ordinary = run_generation_loop(model, inputs, params)
    candidate = run_generation_with_projection(model, inputs, params, enabled=True)
    assert_generation_same(ordinary, candidate, atol=0)
    assert candidate["generated_ids"].tolist() == [[0, 0]]
    assert candidate["stop_reason"] == "max_new_tokens"


def hook_snapshot(model):
    return tuple(dict(hooks) for hooks in (
        model._forward_pre_hooks, model._forward_pre_hooks_with_kwargs,
        model._forward_hooks, model._forward_hooks_with_kwargs, model._forward_hooks_always_called,
        model.lm_head._forward_pre_hooks, model.lm_head._forward_pre_hooks_with_kwargs,
    ))


@pytest.mark.parametrize("failure", ["none", "body", "decoder", "head", "installation"])
def test_restoration_on_success_and_failures_preserves_existing_hooks_and_weight_alias(failure):
    model = tiny_qwen()
    inputs = {"input_ids": torch.tensor([[1, 7, 11]])}
    params = {"max_new_tokens": 2}
    head = model.lm_head
    weight = head.weight
    assert weight is model.model.embed_tokens.weight
    old_forward = model.forward
    old_head_forward = head.forward
    with torch.no_grad():
        before = model(**inputs).logits.clone()
    observer = model.register_forward_hook(lambda module, args, output: None)
    snapshot = hook_snapshot(model)

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    try:
        if failure == "none":
            run_generation_with_projection(model, inputs, params, enabled=True)
        elif failure == "installation":
            with patch.object(head, "register_forward_pre_hook", side_effect=fail):
                with pytest.raises(RuntimeError, match="injected failure"):
                    with qwen2_final_position_projection(model, params, enabled=True):
                        pytest.fail("installation should fail")
        else:
            failure_handle = None
            if failure == "decoder":
                failure_handle = model.model.layers[0].register_forward_pre_hook(fail)
            elif failure == "head":
                failure_handle = head.register_forward_hook(fail)
            try:
                with pytest.raises(RuntimeError, match="injected failure"):
                    with qwen2_final_position_projection(model, params, enabled=True) as run:
                        if failure == "body":
                            fail()
                        run.run(inputs)
            finally:
                if failure_handle is not None:
                    failure_handle.remove()
        assert hook_snapshot(model) == snapshot
        assert "_quick_pilot_final_projection_context" not in model.__dict__
        assert model.forward == old_forward and head.forward == old_head_forward
        assert model.lm_head is head
        assert head.weight is weight is model.model.embed_tokens.weight
        with torch.no_grad():
            after = model(**inputs).logits
        assert after.shape == before.shape == (1, 3, 73)
        assert torch.equal(after, before)
    finally:
        observer.remove()


def test_context_refuses_direct_forward_reuse_nested_context_and_use_after_exit():
    model = tiny_qwen()
    other = tiny_qwen()
    inputs = {"input_ids": torch.tensor([[1, 7, 11]])}
    cache = DynamicCache()
    with qwen2_final_position_projection(model, {"max_new_tokens": 2}, enabled=True) as run:
        with torch.no_grad(), pytest.raises(RuntimeError, match="only accepts"):
            model(**inputs, past_key_values=cache, use_cache=True, labels=inputs["input_ids"])
        assert cache.get_seq_length() == 0
        with pytest.raises(RuntimeError, match="nested"):
            with qwen2_final_position_projection(model, {"max_new_tokens": 2}, enabled=True):
                pass
        with torch.no_grad():
            assert other(**inputs).logits.shape == (1, 3, 73)
        run.run(inputs)
        with pytest.raises(RuntimeError, match="exactly one"):
            run.run(inputs)
    with pytest.raises(RuntimeError, match="active context"):
        run.run(inputs)


@pytest.mark.parametrize("key,value", [("attention_mask", torch.ones((1, 3))), ("position_ids", torch.tensor([[0, 1, 2]])), ("cache_position", torch.tensor([0, 1, 2]))])
def test_invalid_generation_inputs_refused_before_cache_update_and_cleanup(key, value):
    model = tiny_qwen()
    cache = DynamicCache()
    snapshot = hook_snapshot(model)
    with pytest.raises(ValueError, match="GENERATION_INPUT_UNSUPPORTED"):
        run_generation_with_projection(model, {"input_ids": torch.tensor([[1, 7, 11]]), "past_key_values": cache, key: value}, {"max_new_tokens": 2}, enabled=True)
    assert cache.get_seq_length() == 0
    assert hook_snapshot(model) == snapshot


class NonQwen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(eos_token_id=None)

    def forward(self, input_ids, **kwargs):
        logits = torch.zeros((1, input_ids.shape[1], 3))
        logits[..., 1] = 1
        return SimpleNamespace(logits=logits, past_key_values=None)


def test_explicit_opt_in_disabled_non_qwen_delegate_and_scope_negative_controls():
    inputs = {"input_ids": torch.tensor([[1, 2, 1]])}
    params = {"max_new_tokens": 1}
    ordinary = NonQwen()
    assert run_generation_with_projection(ordinary, inputs, params)["logits"].shape == (1, 3, 3)
    with pytest.raises(TypeError, match="exact Qwen2"):
        run_generation_with_projection(ordinary, inputs, params, enabled=True)
    with pytest.raises(TypeError, match="explicit bool"):
        run_generation_with_projection(ordinary, inputs, params, enabled="true")
    model = tiny_qwen()
    with patch("OSDI_Evaluation.resubmission_fleet.quick_pilot.projection.transformers.__version__", "4.45.0"):
        with pytest.raises(ValueError, match="transformers==4.44.2"):
            run_generation_with_projection(model, inputs, params, enabled=True)
    model.train()
    with pytest.raises(ValueError, match="eval mode"):
        run_generation_with_projection(model, inputs, params, enabled=True)
    model.eval()
    with patch.object(model, "forward", wraps=model.forward):
        with pytest.raises(TypeError, match="ordinary Qwen2 forward"):
            run_generation_with_projection(model, inputs, params, enabled=True)
    with patch.object(model.lm_head, "forward", wraps=model.lm_head.forward):
        with pytest.raises(TypeError, match="ordinary nn.Linear"):
            run_generation_with_projection(model, inputs, params, enabled=True)


def test_negative_control_detects_an_unsafely_narrowed_g1_return():
    model = tiny_qwen()
    inputs = {"input_ids": torch.tensor([[1, 7, 11]])}
    params = {"max_new_tokens": 1}
    ordinary = run_generation_loop(model, inputs, params)
    broken = dict(ordinary)
    broken["logits"] = ordinary["logits"][:, -1:, :]
    assert torch.equal(broken["generated_ids"], ordinary["generated_ids"])
    with pytest.raises(AssertionError):
        assert_generation_same(ordinary, broken)
