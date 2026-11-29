"""KV append into reserved capacity (djinn.server.kv_append), CPU tensors."""
import pytest
import torch
from transformers.cache_utils import DynamicCache

from djinn.server import kv_append


@pytest.fixture(autouse=True)
def chunk(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "4")


def kv(length, fill=1.0):
    return torch.full((1, 2, length, 3), fill)


def storages(tensors):
    return {t.untyped_storage()._cdata for t in tensors}


def test_first_append_reserves_capacity_and_matches_cat():
    out = kv_append._append(None, kv(5))
    assert out.shape == (1, 2, 5, 3) and kv_append.prefix_capacity(out) == 9
    assert kv_append.is_prefix_view(out) and torch.equal(out, kv(5))


def test_append_within_capacity_writes_in_place_and_leaves_the_authoritative_view():
    authoritative = kv_append._append(None, kv(5))
    snapshot = authoritative.clone()
    new = kv(3, 2.0)
    longer = kv_append._append(authoritative, new)
    # The extent has moved past the authoritative view: a second append to it
    # must not overwrite ``longer``'s tokens.
    other = kv_append._append(authoritative, kv(3, 4.0))
    assert other.untyped_storage()._cdata != authoritative.untyped_storage()._cdata
    assert torch.equal(longer[:, :, 5:], new)
    assert storages([longer]) == storages([authoritative])          # no new allocation
    assert authoritative.shape[-2] == 5 and torch.equal(authoritative, snapshot)
    assert torch.equal(longer, torch.cat([snapshot, new], dim=-2))


def test_stock_cache_growth_counts_fresh_full_images():
    cache = DynamicCache()
    cache.key_cache = [kv_append._append(None, kv(5))]
    cache.value_cache = [kv_append._append(None, kv(5))]
    assert kv_append.growth_bytes(cache, 4) == 2 * (1 * 2 * (5 + 4) * 3 * 4)
    predicted = kv_append.growth_bytes(cache, 5)
    assert predicted == 2 * (1 * 2 * (5 + 5) * 3 * 4)
    grown = kv_append._append(cache.key_cache[0], kv(5, 3.0))
    # The experimental helper allocates slack; it is no longer the live path.
    assert grown.untyped_storage().nbytes() == 1 * 2 * (5 + 5 + 4) * 3 * 4
    assert torch.equal(grown, torch.cat([kv(5), kv(5, 3.0)], dim=-2))


def test_prefix_capacity_rejects_foreign_layouts():
    transposed = torch.zeros(1, 5, 2, 3).transpose(1, 2)            # a projection view
    assert kv_append.prefix_capacity(transposed) is None
    shared = torch.zeros(1, 2, 8, 3)
    assert kv_append.prefix_capacity(shared[:, :, 2:6]) is None       # offset != 0
    assert kv_append.prefix_capacity(torch.zeros(1, 2, 5, 3)) == 5    # dense: own prefix


def test_append_update_tracks_seen_tokens_and_layers():
    cache = DynamicCache()
    import types
    cache.update = types.MethodType(kv_append.append_update, cache)
    k, v = cache.update(kv(5), kv(5), 0)
    cache.update(kv(5), kv(5), 1)
    assert cache._seen_tokens == 5 and len(cache.key_cache) == 2 and k.shape[-2] == 5
    cache.update(kv(1, 2.0), kv(1, 2.0), 0)
    assert cache._seen_tokens == 6 and cache.key_cache[0].shape[-2] == 6


def test_private_wrapper_isolates_and_accepts_only_the_append_update():
    from djinn.server.server import _request_private_session_kv
    authoritative = DynamicCache()
    authoritative.key_cache = [kv_append._append(None, kv(5))]
    authoritative.value_cache = [kv_append._append(None, kv(5))]
    authoritative._seen_tokens = 5
    private = _request_private_session_kv(authoritative)
    private.update(kv(1, 2.0), kv(1, 2.0), 0)
    assert authoritative.key_cache[0].shape[-2] == 5 and authoritative._seen_tokens == 5
    assert private.key_cache[0].shape[-2] == 6
    # A published append-updated cache is accepted as the next authoritative.
    assert _request_private_session_kv(private).key_cache[0].shape[-2] == 6
    import types
    private.update = types.MethodType(lambda self, *a, **k: None, private)
    with pytest.raises(TypeError):
        _request_private_session_kv(private)


def test_pool_layout_checks_refuse_unqualified_prefix_views_and_shared_buffers():
    from djinn.server import host_swap_pool_v2 as pools
    layers = tuple((kv_append._append(None, kv(5, float(i))), kv_append._append(None, kv(5, -float(i))))
                   for i in range(3))
    with pytest.raises(TypeError, match='prefix'):
        pools._require_independent_kv_storage(layers)
    buffer = torch.zeros(1, 2, 9, 3)
    with pytest.raises(TypeError):
        pools._require_independent_kv_storage(((buffer[:, :, :5], buffer[:, :, :5]),))
    restored = tuple((kv_append.allocate_prefix((1, 2, 5, 3), torch.float32, "cpu"),
                      kv_append.allocate_prefix((1, 2, 5, 3), torch.float32, "cpu")) for _ in range(3))
    assert pools._kv_logical_signature(layers) == pools._kv_logical_signature(restored)
