"""Request-private cache metadata preserves the last published continuation.

These controls exercise actual pinned Qwen2/DynamicCache mutation and the real
KV publication method. Most run on CPU; the revoked-generation control also
has an explicit CUDA parameter, skipped when CUDA is hidden/unavailable.
No test downloads a checkpoint.
"""
import asyncio
from contextlib import contextmanager
from types import MethodType

import pytest
import torch
import transformers
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache

from djinn.server import gpu_serialization
from djinn.server.decode_cohort import DecodeMember, _validate
from djinn.server.hybrid_executor import run_generation_loop
from djinn.server.multi_tenant.kv_session_manager import (
    KVSession, KVSessionManager, kv_seq_length,
)
from djinn.server.server import _bind_session_kv, _request_private_session_kv
from djinn.server.session_manager import SessionLeaseInvalid


def _presents_without_copy(bound_cache, legacy):
    """A legacy session tuple is presented as-is, or wrapped (no copy) in a
    request-private DynamicCache carrying the append update."""
    if bound_cache is legacy:
        return True
    from transformers.cache_utils import DynamicCache
    return (type(bound_cache) is DynamicCache and len(bound_cache.key_cache) == len(legacy)
            and all(bound_cache.key_cache[i] is pair[0] and bound_cache.value_cache[i] is pair[1]
                    for i, pair in enumerate(legacy)))



@pytest.fixture
def model(request):
    device = getattr(request, "param", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA cache-transaction qualification requires an available GPU")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20260916)
        value = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=64, eos_token_id=None,
            attn_implementation="eager",
        )).eval()
    return value.to(device)


@pytest.fixture
def state(model):
    prompt = torch.tensor([[1, 2, 3]], device=next(model.parameters()).device)
    with torch.no_grad():
        cache = model(input_ids=prompt, past_key_values=DynamicCache(),
                      use_cache=True).past_key_values
    assert type(cache) is DynamicCache
    return KVSession("s", -1, kv_cache=cache, token_ids=prompt[0].cpu().clone())


def bind(state, ids=None, *, mode="delta"):
    inputs, error = _bind_session_kv(
        {"input_ids": torch.tensor([[4]]) if ids is None else ids}, state,
        restore_attempted=False, prompt_mode=mode,
    )
    assert error is None, error
    return {key: value for key, value in inputs.items()
            if not key.startswith("_djinn_")}


def snapshot(state):
    cache = state.kv_cache
    return (cache, cache._seen_tokens, state.token_ids.clone(),
            tuple((key, value, key.clone(), value.clone())
                  for key, value in zip(cache.key_cache, cache.value_cache)))


def assert_unchanged(state, before):
    cache, seen, history, layers = before
    assert state.kv_cache is cache
    assert cache._seen_tokens == seen
    assert torch.equal(state.token_ids, history)
    for index, (key, value, key_data, value_data) in enumerate(layers):
        assert cache.key_cache[index] is key
        assert cache.value_cache[index] is value
        assert torch.equal(key, key_data)
        assert torch.equal(value, value_data)


def test_binding_has_private_lists_but_no_prefix_tensor_copy(state):
    original = state.kv_cache
    private = bind(state)["past_key_values"]
    assert type(private) is DynamicCache
    assert private is not original
    assert private.key_cache is not original.key_cache
    assert private.value_cache is not original.value_cache
    assert private._seen_tokens == original._seen_tokens
    for kind in ("key_cache", "value_cache"):
        assert all(left is right for left, right in zip(
            getattr(private, kind), getattr(original, kind)))


@pytest.mark.parametrize("stop", ["deadline", "cancel"])
@pytest.mark.parametrize("model", ["cpu", "cuda"], indirect=True)
def test_revoked_generation_preserves_history_and_allows_clean_retry(model, state, stop):
    before = snapshot(state)
    candidate = bind(state)
    candidate["input_ids"] = candidate["input_ids"].to(next(model.parameters()).device)
    calls = 0

    def revoke():
        nonlocal calls
        calls += 1
        if calls == 1:
            return None
        if stop == "cancel":
            raise asyncio.CancelledError("cancel between generation steps")
        return "deadline"

    with torch.no_grad():
        if stop == "cancel":
            with pytest.raises(asyncio.CancelledError):
                run_generation_loop(model, candidate, {
                    "max_new_tokens": 2, "_revocation_check": revoke})
        else:
            result = run_generation_loop(model, candidate, {
                "max_new_tokens": 2, "_revocation_check": revoke})
            assert result["stop_reason"] == "deadline"
            assert result["past_key_values"] is candidate["past_key_values"]
    assert calls == 2
    assert kv_seq_length(candidate["past_key_values"]) == 4
    assert kv_seq_length(state.kv_cache) == 3
    assert_unchanged(state, before)

    # A retry starts from the same published prefix, including full-history
    # reconciliation. It does not append behind the cancelled private attempt.
    retry = bind(state, torch.tensor([[1, 2, 3, 4]]), mode="full")
    assert retry["input_ids"].tolist() == [[4]]
    reference = bind(state)
    for inputs in (retry, reference):
        inputs["input_ids"] = inputs["input_ids"].to(next(model.parameters()).device)
    with torch.no_grad():
        got = run_generation_loop(model, retry, {"max_new_tokens": 1})
        expected = run_generation_loop(model, reference, {"max_new_tokens": 1})
    torch.testing.assert_close(got["logits"], expected["logits"], rtol=0, atol=0)
    assert torch.equal(got["generated_ids"], expected["generated_ids"])
    assert_unchanged(state, before)


def test_failure_after_one_layer_does_not_publish_a_partial_cache(model, state, monkeypatch):
    before = snapshot(state)
    candidate = bind(state)

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure after the first layer appended KV")

    with monkeypatch.context() as patch:
        patch.setattr(model.model.layers[1], "forward", fail)
        with torch.no_grad(), pytest.raises(RuntimeError, match="first layer"):
            model(**candidate, use_cache=True)
    assert candidate["past_key_values"].key_cache[0].shape[-2] == 4
    assert candidate["past_key_values"].key_cache[1].shape[-2] == 3
    assert_unchanged(state, before)
    with torch.no_grad():
        result = model(**bind(state), use_cache=True)
    assert kv_seq_length(result.past_key_values) == 4
    assert_unchanged(state, before)


@pytest.mark.asyncio
async def test_only_successful_manager_publication_replaces_authoritative_cache(
        model, state, monkeypatch):
    before = snapshot(state)
    with torch.no_grad():
        candidate = model(**bind(state), use_cache=True).past_key_values
    assert_unchanged(state, before)
    manager = KVSessionManager()
    manager._sessions[state.session_id] = state
    state.bytes_used = manager._estimate_size_bytes(state.kv_cache)
    manager.stats["kv_bytes_pinned"] = state.bytes_used
    monkeypatch.setattr(gpu_serialization, "_lock", asyncio.Lock())
    monkeypatch.setattr(gpu_serialization, "_owner_task", None)

    @contextmanager
    def refused():
        raise SessionLeaseInvalid(state.session_id, "injected_publication_refusal")
        yield  # pragma: no cover -- establish a contextmanager function

    history = torch.tensor([1, 2, 3, 4])
    with pytest.raises(SessionLeaseInvalid):
        await manager.update_kv(state.session_id, candidate,
                                publication_guard=refused, absorbed_token_ids=history)
    assert_unchanged(state, before)
    await manager.update_kv(state.session_id, candidate, absorbed_token_ids=history)
    assert state.kv_cache is not before[0]
    assert kv_seq_length(state.kv_cache) == 4
    assert torch.equal(state.token_ids, history)
    # The previous authoritative wrapper is still unchanged even after commit.
    assert kv_seq_length(before[0]) == 3
    assert bind(state, torch.tensor([[1, 2, 3, 4, 5]]), mode="full")[
        "input_ids"].tolist() == [[5]]


def test_cohort_snapshot_accepts_the_private_wrapper_without_copying_prefix(model, state):
    bound = bind(state)
    private = bound["past_key_values"]
    legacy = private.to_legacy_cache()
    for layer, pair in enumerate(legacy):
        assert pair[0] is state.kv_cache.key_cache[layer]
        assert pair[1] is state.kv_cache.value_cache[layer]
    member = DecodeMember(state.session_id, 1, bound["input_ids"], legacy)
    input_bytes, final_bytes = _validate(model, (member,), 2, 1024**2)
    assert 0 < input_bytes < final_bytes
    assert kv_seq_length(state.kv_cache) == 3


def test_legacy_tensor_pair_tuples_keep_the_read_only_prefix_contract(state):
    legacy = state.kv_cache.to_legacy_cache()
    state.kv_cache = legacy
    snapshot = [tuple(t.clone() for t in pair) for pair in legacy]
    private = bind(state)["past_key_values"]
    assert _presents_without_copy(private, legacy)
    if private is not legacy:
        # An append through the private wrapper never writes the tuple's tensors.
        layer = legacy[0][0]
        private.update(torch.ones_like(layer[:, :, :1]), torch.ones_like(layer[:, :, :1]), 0)
    assert all(torch.equal(t, s) for pair, snap in zip(legacy, snapshot) for t, s in zip(pair, snap))


@pytest.mark.parametrize("kind", ["opaque", "outer_list", "mutable_layer", "subclass"])
def test_unknown_cache_mutation_semantics_refuse_before_model_use(state, kind):
    class InPlaceCache(DynamicCache):
        def update(self, *args, **kwargs):
            raise AssertionError("unsupported cache must never be executed")

    caches = {
        "opaque": object(),
        "outer_list": list(state.kv_cache.to_legacy_cache()),
        "mutable_layer": tuple(list(pair) for pair in state.kv_cache.to_legacy_cache()),
        "subclass": InPlaceCache(),
    }
    state.kv_cache = caches[kind]
    bound, error = _bind_session_kv(
        {"input_ids": torch.tensor([[4]])}, state, restore_attempted=False)
    assert bound is None
    assert error["code"] == "SESSION_CACHE_UNSUPPORTED"
    assert error["reason"] == "cache_isolation_unsupported"


def test_instance_update_override_is_not_treated_as_append_by_replacement(state):
    def unknown_update(self, *args, **kwargs):
        raise AssertionError("patched update must not run")

    state.kv_cache.update = MethodType(unknown_update, state.kv_cache)
    bound, error = _bind_session_kv(
        {"input_ids": torch.tensor([[4]])}, state, restore_attempted=False)
    assert bound is None
    assert error["code"] == "SESSION_CACHE_UNSUPPORTED"


def test_unqualified_dynamic_cache_version_refuses(state, monkeypatch):
    monkeypatch.setattr(transformers, "__version__", "unqualified-version")
    bound, error = _bind_session_kv(
        {"input_ids": torch.tensor([[4]])}, state, restore_attempted=False)
    assert bound is None
    assert error["code"] == "SESSION_CACHE_UNSUPPORTED"


def test_partially_updated_authoritative_cache_is_not_forked(state):
    state.kv_cache.update(torch.zeros(1, 1, 1, 8), torch.zeros(1, 1, 1, 8), 0)
    bound, error = _bind_session_kv(
        {"input_ids": torch.tensor([[4]])}, state, restore_attempted=False)
    assert bound is None
    assert error["code"] == "SESSION_STATE_INCONSISTENT"
    assert error["reason"] == "malformed_authoritative_cache"


def test_private_counter_and_list_replacement_do_not_touch_authoritative_metadata(state):
    before = snapshot(state)
    private = _request_private_session_kv(state.kv_cache)
    private.crop(1)
    assert private._seen_tokens == 1 and kv_seq_length(private) == 1
    assert_unchanged(state, before)
