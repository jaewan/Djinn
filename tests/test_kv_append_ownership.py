"""In-place KV append happens only into owned buffers at their write extent.

Also covers the admission arithmetic (learned workspace + forecast == peak)
and parking/restoring owned prefix views. All tensors are on CPU.
"""
import gc
import time
import weakref

import pytest
import torch
from transformers.cache_utils import DynamicCache

from djinn.server import kv_append
from djinn.server.gpu_reservation import GpuReservationController
from djinn.server.server import _request_private_session_kv, _workspace_from_peak

MIB = 1024 ** 2


@pytest.fixture(autouse=True)
def chunk(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "4")


def owned(value=1.0, length=4):
    tensor = kv_append.allocate_prefix((1, 1, length, 2), torch.float32, "cpu")
    return tensor.fill_(value)


def cache(key, value):
    result = DynamicCache()
    result.key_cache = [key]
    result.value_cache = [value]
    result._seen_tokens = key.shape[-2]
    return result


def step(candidate, key=2.0, value=9.0):
    return candidate.update(torch.full((1, 1, 1, 2), key), torch.full((1, 1, 1, 2), value), 0)


def same_storage(a, b):
    return a.untyped_storage()._cdata == b.untyped_storage()._cdata


def test_live_candidate_blocks_a_second_in_place_writer():
    original = cache(owned(), owned())
    first = _request_private_session_kv(original)
    second = _request_private_session_kv(original)
    first_key, _ = step(first, key=2.0)
    second_key, _ = step(second, key=8.0)
    assert same_storage(first_key, original.key_cache[0])            # at the extent
    assert not same_storage(second_key, original.key_cache[0])       # copied
    assert torch.equal(first_key[:, :, -1], torch.full((1, 1, 2), 2.0))
    assert torch.equal(second_key[:, :, -1], torch.full((1, 1, 2), 8.0))


def test_abandoned_extension_is_never_rewritten_and_retry_recovers():
    original = cache(owned(), owned())
    first = _request_private_session_kv(original)
    kept_key, _ = step(first, key=2.0)                    # e.g. held by a lingering view
    del first                                             # refusal/failure path
    second = _request_private_session_kv(original)
    key, _ = step(second, key=5.0)
    assert not same_storage(key, original.key_cache[0])   # one copy on retry
    assert torch.equal(kept_key[:, :, -1], torch.full((1, 1, 2), 2.0))
    assert original.key_cache[0].shape[-2] == 4
    again, _ = step(second, key=6.0)
    assert same_storage(again, key)                       # in place from then on


def test_published_candidate_continues_in_place_and_stale_authoritative_copies():
    stale = cache(owned(), owned())
    published = _request_private_session_kv(stale)
    step(published)                                       # length 5, extent 5
    nxt = _request_private_session_kv(published)
    key, _ = step(nxt, key=3.0)
    assert same_storage(key, published.key_cache[0]) and key.shape[-2] == 6
    del nxt
    # A candidate built from the older authoritative must not write position 4
    # (``published`` holds it) or 5 (abandoned by ``nxt``).
    from_stale = _request_private_session_kv(stale)
    key, _ = step(from_stale, key=7.0)
    assert not same_storage(key, stale.key_cache[0])
    assert torch.equal(published.key_cache[0][:, :, -1], torch.full((1, 1, 2), 2.0))


def test_copy_mode_candidate_owns_its_new_buffer_for_later_steps():
    original = cache(torch.ones(1, 1, 4, 2), torch.ones(1, 1, 4, 2))  # stock tensors
    candidate = _request_private_session_kv(original)
    first, _ = step(candidate)
    second, _ = step(candidate)
    assert not same_storage(first, original.key_cache[0])
    assert same_storage(first, second) and second.shape[-2] == 6
    assert kv_append.is_owned(second)


def test_update_binding_is_weak_and_reports_a_dead_target():
    original = cache(owned(), owned())
    candidate = _request_private_session_kv(original)
    update = candidate.__dict__["update"]
    assert isinstance(update, kv_append.AppendUpdate) and kv_append.bound_append(candidate)
    ref = weakref.ref(candidate)
    gc.disable()
    try:
        del candidate
        assert ref() is None
    finally:
        gc.enable()
    with pytest.raises(RuntimeError, match="outlived"):
        update(torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 1, 2), 0)


def test_publication_probe_installs_no_update():
    original = cache(owned(), owned())
    candidate = _request_private_session_kv(original)
    probe = _request_private_session_kv(original, lend_append=False)
    assert "update" not in probe.__dict__
    key, _ = step(candidate)
    assert same_storage(key, original.key_cache[0])


def test_disabled_append_keeps_the_stock_update(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "0")
    candidate = _request_private_session_kv(cache(owned(), owned()))
    assert "update" not in candidate.__dict__


def test_aliased_key_value_storage_never_corrupts_either():
    shared = owned()
    candidate = _request_private_session_kv(cache(shared, shared))
    assert kv_append.growth_bytes(candidate, 1, generation_steps=3) > 0   # value copies
    for i in range(3):
        key, value = step(candidate, key=float(i), value=-float(i))
        assert torch.equal(key[:, :, -1], torch.full((1, 1, 2), float(i)))
        assert torch.equal(value[:, :, -1], torch.full((1, 1, 2), -float(i)))


def test_foreign_update_on_an_authoritative_cache_is_refused():
    original = cache(owned(), owned())
    other = cache(owned(), owned())
    original.update = kv_append.AppendUpdate(other)       # bound to another cache
    with pytest.raises(TypeError):
        _request_private_session_kv(original)


@pytest.mark.parametrize("peak,forecast,learned", [
    (None, 10, None), (100, None, 100), (100, 30, 70), (100, 0, 100), (20, 30, 0),
])
def test_learned_workspace_excludes_the_reserved_forecast(peak, forecast, learned):
    assert _workspace_from_peak(peak, forecast) == learned


def test_same_shape_reservation_reproduces_the_observed_peak():
    controller = GpuReservationController()
    peak, forecast = 900 * MIB, 600 * MIB
    controller.observe_workspace_shape("decode", 1, 2048, _workspace_from_peak(peak, forecast))
    assert controller.workspace_estimate("decode", 1, 2048) + forecast == peak


def test_owned_prefix_parks_dense_and_unowned_prefix_is_refused():
    from djinn.server import host_swap_pool_v2 as pools
    layers = ((owned(1.0), owned(2.0)), (owned(3.0), owned(4.0)))
    pools._require_independent_kv_storage(layers, owned_prefix=True)
    with pytest.raises(TypeError, match="prefix"):
        pools._require_independent_kv_storage(layers)               # default: refuse
    external = torch.zeros(1, 1, 8, 2)
    with pytest.raises(TypeError, match="prefix"):
        pools._require_independent_kv_storage(((external[:, :, :4], owned()),), owned_prefix=True)
    shared = owned()
    with pytest.raises(TypeError, match="shared|aliased"):
        pools._require_independent_kv_storage(((shared, shared),), owned_prefix=True)


def test_restore_bytes_include_capacity_and_staging_for_prefix_layout(monkeypatch):
    from djinn.server import host_swap_pool_v2 as pools
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    key, value = torch.zeros(1, 2, 5, 3), torch.zeros(1, 2, 5, 3)   # dense host image
    logical = key.numel() * key.element_size()
    pool.swapped_sessions["s"] = pools.SwapMapping(
        "s", ((key, value),), 2 * logical, 0, time.time(), "tuple", prefix_layout=True)
    restored = kv_append.allocate_prefix((1, 2, 5, 3), torch.float32, "cpu")
    assert pool.restore_device_bytes("s") == (
        2 * restored.untyped_storage().nbytes() + logical, 5)


def test_managed_restore_accepts_owned_capacity_only_for_prefix_layout(monkeypatch):
    from djinn.server import host_swap_pool_v2 as pools
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(pools, "_require_restore_device", lambda *_: None)
    source = ((torch.ones(1, 1, 4, 2), torch.ones(1, 1, 4, 2)),)
    restored = cache(owned(), owned())
    for prefix_layout in (True, False):
        pool = pools.HostSwapPool(pool_size_gb=0.01)
        pool.swapped_sessions["s"] = pools.SwapMapping(
            "s", source, 64, 0, time.time(), "dynamic_cache", managed=True,
            park_token=object(), prefix_layout=prefix_layout)
        token = pool.begin_managed_restore("s")
        if prefix_layout:
            pool.validate_managed_restore("s", token, restored)
        else:
            with pytest.raises(RuntimeError):
                pool.validate_managed_restore("s", token, restored)
        pool.abort_managed_restore("s", token)


def test_host_image_of_an_owned_prefix_is_dense(monkeypatch):
    from djinn.server import host_swap_pool_v2 as pools
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self, raising=False)
    original = torch.empty
    monkeypatch.setattr(torch, "empty",
                        lambda *a, pin_memory=False, **k: original(*a, **k))
    image = pools._allocate_host_kv_tensor(owned())
    assert image.is_contiguous() and image.untyped_storage().nbytes() == 4 * 2 * 4


def test_real_llama_append_matches_stock_generation():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(3)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=128,
    )).eval()
    tokens = [7, 8, 9, 10, 11, 12, 13]
    with torch.no_grad():
        prompt = torch.tensor([[2, 3, 4, 5]])
        stock = DynamicCache.from_legacy_cache(model(input_ids=prompt, use_cache=True).past_key_values)
        session = DynamicCache.from_legacy_cache(model(input_ids=prompt, use_cache=True).past_key_values)
        stock_logits, append_logits = [], []
        for token in tokens:
            ids = torch.tensor([[token]])
            out = model(input_ids=ids, past_key_values=stock, use_cache=True)
            stock, _ = out.past_key_values, stock_logits.append(out.logits)
            out = model(input_ids=ids, past_key_values=_request_private_session_kv(session),
                        use_cache=True)
            session, _ = out.past_key_values, append_logits.append(out.logits)  # publish
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(stock_logits, append_logits))
    assert kv_append.is_owned(session.key_cache[0])
