"""CPU checks of the scoped runtime adapter and the real generation contract."""

from contextlib import contextmanager
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache

from djinn.server.generation_projection import (
    FULL_PROJECTION,
    QWEN2_LAST_POSITION_V1,
    _qwen2_projection_scope,
    generation_projection_mode,
    projection_first_full_reason,
    run_generation_with_projection,
    validate_generation_projection_request,
)
from djinn.server.hybrid_executor import run_generation_loop


@pytest.fixture(autouse=True, scope="module")
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_qwen(dtype=torch.float32, cls=Qwen2ForCausalLM):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        config = Qwen2Config(
            vocab_size=73, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128, bos_token_id=1, eos_token_id=2,
            pad_token_id=0, tie_word_embeddings=True, attention_dropout=0.0,
        )
        config._attn_implementation = "sdpa"
        return cls(config).to(device="cpu", dtype=dtype).eval()


def options(tokens=2, **extra):
    return {"max_new_tokens": tokens, "generation_projection": QWEN2_LAST_POSITION_V1, **extra}


@contextmanager
def observed_vectors(model):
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


def assert_same_generation(reference, candidate, *, atol=1e-5):
    assert candidate.keys() == reference.keys() | {"generation_projection"}
    for key in reference:
        if key == "past_key_values":
            assert type(candidate[key]) is type(reference[key])
            for left, right in zip(cache_pairs(reference[key]), cache_pairs(candidate[key]), strict=True):
                for original_tensor, candidate_tensor in zip(left, right, strict=True):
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
    diagnostics = candidate["generation_projection"]
    assert diagnostics["mode"] == QWEN2_LAST_POSITION_V1
    assert all(type(value) in (str, bool, int, type(None)) for value in diagnostics.values())
    json.dumps(diagnostics, allow_nan=False)


@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_g1_g2_shapes_ids_final_vectors_and_diagnostics(tokens, dtype):
    model = tiny_qwen(dtype)
    inputs = {"input_ids": torch.tensor([[1, 7, 11, 13, 17, 19, 23]])}
    params = options(tokens, do_sample=False, stop_on_eos=False)
    params_before = dict(params)
    with observed_vectors(model) as ordinary_vectors:
        ordinary = run_generation_loop(model, inputs, params)
    with observed_vectors(model) as candidate_vectors:
        candidate = run_generation_with_projection(model, inputs, params)
    atol = 5e-4 if dtype == torch.float16 else 1e-5
    assert_same_generation(ordinary, candidate, atol=atol)
    assert len(ordinary_vectors) == len(candidate_vectors) == tokens
    for left, right in zip(ordinary_vectors, candidate_vectors, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=atol)
        assert torch.equal(left.argmax(-1), right.argmax(-1))
    stats = candidate["generation_projection"]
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
def test_pending_plus_eight_tool_tokens_preserves_cache_coverage_and_aliases(tokens, dynamic):
    model = tiny_qwen()
    prompt = torch.tensor([[1, 7, 11, 13, 17, 19, 23]])

    def visits(enabled):
        params = options(tokens) if enabled else {"max_new_tokens": tokens}
        cache = DynamicCache() if dynamic else None
        first = run_generation_with_projection(model, {"input_ids": prompt, "past_key_values": cache}, params)
        first_cache = first["past_key_values"]
        if dynamic:
            assert first_cache is cache
        original_pairs = cache_pairs(first_cache)
        prefix = tuple((key.clone(), value.clone()) for key, value in original_pairs)
        prefix_len = original_pairs[0][0].shape[-2]
        suffix = torch.cat([first["pending_suffix"], torch.tensor([[3, 5, 7, 9, 11, 13, 15, 17]])], dim=-1)
        assert suffix.shape == (1, 9)
        inputs = {"input_ids": suffix, "past_key_values": first_cache}
        second = run_generation_with_projection(model, inputs, params)
        assert inputs["input_ids"] is suffix and inputs["past_key_values"] is first_cache
        assert second["logits"].shape == (1, 9 if tokens == 1 else 1, 73)
        pairs = cache_pairs(second["past_key_values"])
        assert pairs[0][0].shape[-2] == prefix_len + 9 + tokens - 1
        if dynamic:
            assert second["past_key_values"] is first_cache is cache
        else:
            assert original_pairs[0][0].shape[-2] == prefix_len
        for (key, value), (old_key, old_value) in zip(pairs, prefix, strict=True):
            assert torch.equal(key[..., :prefix_len, :], old_key)
            assert torch.equal(value[..., :prefix_len, :], old_value)
        return second

    ordinary, candidate = visits(False), visits(True)
    assert_same_generation(ordinary, candidate)
    assert candidate["generation_projection"]["projected_positions"] == (9 if tokens == 1 else 2)


def test_forced_eos_and_observation_only_keep_the_existing_return_contract():
    model = tiny_qwen()
    with torch.no_grad():
        model.lm_head.weight.zero_()  # A complete tie deterministically selects id 0.
    inputs = {"input_ids": torch.tensor([[1, 7, 11, 13, 17]])}
    params = options(stop_on_eos=True, eos_token_id=[0, 2])
    ordinary = run_generation_loop(model, inputs, params)
    candidate = run_generation_with_projection(model, inputs, params)
    assert_same_generation(ordinary, candidate, atol=0)
    stats = candidate["generation_projection"]
    assert stats["projected_positions"] == 5 and stats["final_projection_calls"] == 0
    assert "EOS" in stats["first_full_reason"]
    assert candidate["logits"].shape == (1, 5, 73)
    assert candidate["generated_ids"].tolist() == [[0]]
    assert candidate["stop_reason"] == "eos" and candidate["eos_position"] == 0
    assert candidate["cached_generated_tokens"] == 0
    params["stop_on_eos"] = False
    ordinary = run_generation_loop(model, inputs, params)
    candidate = run_generation_with_projection(model, inputs, params)
    assert_same_generation(ordinary, candidate, atol=0)
    assert candidate["generated_ids"].tolist() == [[0, 0]]
    assert candidate["stop_reason"] == "max_new_tokens"


class Counter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.config = SimpleNamespace(eos_token_id=None)

    def forward(self, input_ids, **kwargs):
        self.calls += 1
        logits = torch.zeros((1, input_ids.shape[1], 3))
        logits[..., 1] = 1
        return SimpleNamespace(logits=logits, past_key_values=None)


@pytest.mark.parametrize("mode", [None, FULL_PROJECTION])
def test_default_and_full_delegate_exact_result_without_model_validation_or_metadata(mode):
    model = Counter()
    inputs = {"input_ids": torch.tensor([[1, 2, 1]])}
    params = {"max_new_tokens": 1}
    if mode is not None:
        params["generation_projection"] = mode
    ordinary = run_generation_with_projection(model, inputs, params)
    assert ordinary["logits"].shape == (1, 3, 3)
    assert "generation_projection" not in ordinary
    with patch("djinn.server.generation_projection.validate_qwen2_projection_model", side_effect=AssertionError("unexpected check")):
        with patch("djinn.server.hybrid_executor.run_generation_loop", return_value=ordinary) as actual_loop:
            result = run_generation_with_projection(model, inputs, params)
    assert result is ordinary
    actual_loop.assert_called_once_with(model, inputs, params)
    assert validate_generation_projection_request(model, params) == FULL_PROJECTION


@pytest.mark.parametrize("mode", [None, True, 1, "", "last", [], {}])
def test_unknown_mode_refused_before_forward(mode):
    model = Counter()
    params = {"max_new_tokens": 2, "generation_projection": mode}
    with pytest.raises(ValueError, match="GENERATION_PROJECTION_UNSUPPORTED"):
        run_generation_with_projection(model, {"input_ids": torch.tensor([[1, 2]])}, params)
    assert model.calls == 0


def test_sampling_and_unsupported_models_are_refused_without_cache_mutation():
    model = tiny_qwen()
    cache = DynamicCache()
    inputs = {"input_ids": torch.tensor([[1, 7, 11]]), "past_key_values": cache}
    with pytest.raises(ValueError, match="greedy"):
        run_generation_with_projection(model, inputs, options(do_sample=True))
    assert cache.get_seq_length() == 0
    with pytest.raises(TypeError, match="exact Qwen2ForCausalLM"):
        run_generation_with_projection(Counter(), inputs, options())
    with patch("transformers.__version__", "4.45.0"):
        with pytest.raises(ValueError, match="transformers==4.44.2"):
            run_generation_with_projection(model, inputs, options())
    model.train()
    with pytest.raises(ValueError, match="eval mode"):
        run_generation_with_projection(model, inputs, options())
    model.eval()
    with patch.object(model, "forward", wraps=model.forward):
        with pytest.raises(TypeError, match="ordinary Qwen2 forward"):
            run_generation_with_projection(model, inputs, options())
    with patch.object(model.lm_head, "forward", wraps=model.lm_head.forward):
        with pytest.raises(TypeError, match="ordinary nn.Linear"):
            run_generation_with_projection(model, inputs, options())
    class QwenSubclass(Qwen2ForCausalLM):
        pass
    with pytest.raises(TypeError, match="exact Qwen2ForCausalLM"):
        run_generation_with_projection(tiny_qwen(cls=QwenSubclass), inputs, options())
    assert cache.get_seq_length() == 0


def hook_snapshot(model):
    return tuple(dict(hooks) for hooks in (
        model._forward_pre_hooks, model._forward_pre_hooks_with_kwargs,
        model._forward_hooks, model._forward_hooks_with_kwargs, model._forward_hooks_always_called,
        model.lm_head._forward_pre_hooks, model.lm_head._forward_pre_hooks_with_kwargs,
    ))


@pytest.mark.parametrize("failure", ["none", "body", "decoder", "head", "installation"])
def test_success_and_failures_restore_hooks_forwards_and_tied_weight_alias(failure):
    model = tiny_qwen()
    inputs = {"input_ids": torch.tensor([[1, 7, 11]])}
    head, weight = model.lm_head, model.lm_head.weight
    old_forward, old_head_forward = model.forward, head.forward
    assert weight is model.model.embed_tokens.weight
    with torch.no_grad():
        before = model(**inputs).logits.clone()
    observer = model.register_forward_hook(lambda module, args, output: None)
    snapshot = hook_snapshot(model)

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    try:
        if failure == "none":
            run_generation_with_projection(model, inputs, options())
        elif failure == "installation":
            with patch.object(head, "register_forward_pre_hook", side_effect=fail):
                with pytest.raises(RuntimeError, match="injected failure"):
                    run_generation_with_projection(model, inputs, options())
        else:
            handle = None
            if failure == "decoder":
                handle = model.model.layers[0].register_forward_pre_hook(fail)
            elif failure == "head":
                handle = head.register_forward_hook(fail)
            try:
                with pytest.raises(RuntimeError, match="injected failure"):
                    with _qwen2_projection_scope(model, options()) as run:
                        if failure == "body":
                            fail()
                        run.run(inputs)
            finally:
                if handle is not None:
                    handle.remove()
        assert hook_snapshot(model) == snapshot
        assert "_djinn_generation_projection_context" not in model.__dict__
        assert model.forward == old_forward and head.forward == old_head_forward
        assert model.lm_head is head and head.weight is weight is model.model.embed_tokens.weight
        with torch.no_grad():
            after = model(**inputs).logits
        assert before.shape == after.shape == (1, 3, 73)
        assert torch.equal(before, after)
    finally:
        observer.remove()


def test_scope_rejects_direct_forward_nested_context_reuse_and_use_after_exit():
    model, other = tiny_qwen(), tiny_qwen()
    inputs = {"input_ids": torch.tensor([[1, 7, 11]])}
    cache = DynamicCache()
    with _qwen2_projection_scope(model, options()) as run:
        with torch.no_grad(), pytest.raises(RuntimeError, match="only accepts"):
            model(**inputs, past_key_values=cache, use_cache=True, labels=inputs["input_ids"])
        assert cache.get_seq_length() == 0
        with pytest.raises(RuntimeError, match="nested"):
            with _qwen2_projection_scope(model, options()):
                pass
        with torch.no_grad():
            assert other(**inputs).logits.shape == (1, 3, 73)
        run.run(inputs)
        with pytest.raises(RuntimeError, match="exactly one"):
            run.run(inputs)
    with pytest.raises(RuntimeError, match="active context"):
        run.run(inputs)


@pytest.mark.parametrize("key,value", [
    ("attention_mask", torch.ones((1, 3))),
    ("position_ids", torch.tensor([[0, 1, 2]])),
    ("cache_position", torch.tensor([0, 1, 2])),
])
def test_invalid_generation_inputs_refused_before_cache_update_with_cleanup(key, value):
    model, cache = tiny_qwen(), DynamicCache()
    snapshot = hook_snapshot(model)
    with pytest.raises(ValueError, match="GENERATION_INPUT_UNSUPPORTED"):
        run_generation_with_projection(model, {"input_ids": torch.tensor([[1, 7, 11]]), "past_key_values": cache, key: value}, options())
    assert cache.get_seq_length() == 0
    assert hook_snapshot(model) == snapshot


def test_shared_mode_and_bypass_helpers_match_contract():
    assert generation_projection_mode({}) == FULL_PROJECTION
    assert generation_projection_mode(options()) == QWEN2_LAST_POSITION_V1
    assert projection_first_full_reason(options()) is None
    assert projection_first_full_reason(options(1)).startswith("G1")
    assert projection_first_full_reason(options(stop_on_eos=True)).startswith("EOS")


def test_negative_control_detects_silent_g1_shape_narrowing_despite_equal_ids():
    model = tiny_qwen()
    inputs = {"input_ids": torch.tensor([[1, 7, 11]])}
    ordinary = run_generation_loop(model, inputs, options(1))
    candidate = run_generation_with_projection(model, inputs, options(1))
    candidate["logits"] = candidate["logits"][:, -1:, :]
    assert torch.equal(candidate["generated_ids"], ordinary["generated_ids"])
    with pytest.raises(AssertionError):
        assert_same_generation(ordinary, candidate)
