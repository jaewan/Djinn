"""A tree-digest leaf must not drag the whole tensor in with it.

`tensor.detach().reshape(-1)[lo:hi]` reads as "slice this leaf's elements", and
for a contiguous tensor it is. For a NON-contiguous one, reshape materialises
the entire tensor before the slice is taken -- so each leaf copied all of it,
and with W workers the resident cost was W x tensor rather than the leaf. An
independent review measured a 64-byte leaf holding 4 MiB of backing storage,
the whole source.

The digest values themselves must not move: the tree mode is a distinct mode
with a distinct value, and changing how bytes are gathered must not change
which bytes are gathered.
"""

import torch
import pytest

import djinn.server.model_cache_v23 as cache


def _small_leaves(monkeypatch, nbytes=64 * 1024):
    """Shrink the leaf so a probe-sized tensor still splits.

    Leaves are 64 MiB in production; allocating a multi-hundred-MiB strided
    tensor to observe the behaviour would make this test a memory hog for no
    extra signal.
    """
    monkeypatch.setattr(cache, "_TREE_LEAF_BYTES", nbytes)


def _leaf_sources(state_dict, mode="full_tree"):
    """The distinct flat allocations the leaves were sliced out of."""
    seen = []
    original = cache._tensor_bytes

    def recording(tensor):
        try:
            seen.append(tensor.untyped_storage().data_ptr())
        except Exception:
            seen.append(None)
        return original(tensor)

    cache._tensor_bytes = recording
    try:
        digest = cache.digest_state_dict(state_dict, mode)
    finally:
        cache._tensor_bytes = original
    return digest, seen


def test_a_strided_tensors_leaves_share_one_flat_copy(monkeypatch):
    _small_leaves(monkeypatch)
    strided = torch.arange(512 * 512, dtype=torch.float32).reshape(512, 512).t()
    assert not strided.is_contiguous(), "premise: the tensor is not contiguous"

    _, sources = _leaf_sources({"w": strided})
    assert len(sources) > 1, f"premise: the tensor must split into leaves ({len(sources)})"
    assert len(set(sources)) == 1, (
        f"{len(set(sources))} separate full-tensor copies were made for "
        f"{len(sources)} leaves; each leaf is dragging the whole tensor in")


def test_a_contiguous_tensor_copies_nothing(monkeypatch):
    _small_leaves(monkeypatch)
    flat = torch.arange(512 * 512, dtype=torch.float32)
    _, sources = _leaf_sources({"w": flat})
    assert len(set(sources)) == 1
    assert sources[0] == flat.untyped_storage().data_ptr(), (
        "a contiguous tensor was copied; view(-1) should alias it")


def test_the_digest_value_is_unchanged_by_how_bytes_are_gathered():
    strided = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64).t()
    state = {"w": strided}
    once = cache.digest_state_dict(state, "full_tree")
    assert once == cache.digest_state_dict(state, "full_tree"), "tree digest is unstable"
    assert once != cache.digest_state_dict(state, "full"), (
        "tree and full are distinct modes and must not collide")
    # Same logical content, different layout, must agree under a given mode.
    assert cache.digest_state_dict({"w": strided.contiguous()}, "full_tree") == once, (
        "the digest now depends on the source tensor's layout")


def test_strided_normalization_is_admitted_before_allocating(monkeypatch):
    from djinn.backend.runtime import host_memory
    budget = host_memory.HostMemoryBudget(1)
    monkeypatch.setattr(host_memory, 'get_host_memory_budget', lambda: budget)
    state = {'w': torch.arange(64., dtype=torch.float32).reshape(8, 8).t()}
    with pytest.raises(host_memory.HostMemoryRejected):
        cache.digest_state_dict(state, 'full_tree')
    assert budget.snapshot()['reserved_bytes'] == 0


def test_normalization_charge_spans_hashing_and_then_releases(monkeypatch):
    from djinn.backend.runtime import host_memory
    budget = host_memory.HostMemoryBudget(1024)
    monkeypatch.setattr(host_memory, 'get_host_memory_budget', lambda: budget)
    state = {'w': torch.arange(64., dtype=torch.float32).reshape(8, 8).t()}
    original = cache._tensor_bytes
    observed = []
    def inspecting(tensor):
        observed.append(budget.snapshot()['reserved_bytes'])
        return original(tensor)
    monkeypatch.setattr(cache, '_tensor_bytes', inspecting)
    cache.digest_state_dict(state, 'full_tree')
    assert observed and all(n == 256 for n in observed)
    assert budget.snapshot()['reserved_bytes'] == 0


def test_verification_resource_refusal_does_not_poison_unchanged_weights(monkeypatch):
    from djinn.backend.runtime import host_memory
    from djinn.backend.runtime.host_weights import ImmutableHostWeights
    state = {'w': torch.arange(64., dtype=torch.float32).reshape(8, 8).t()}
    digest = cache.digest_state_dict(state, 'full_tree')
    source = ImmutableHostWeights(digest, state, digest_mode='full_tree',
                                  budget=host_memory.HostMemoryBudget(1024))
    monkeypatch.setattr(host_memory, 'get_host_memory_budget',
                        lambda: host_memory.HostMemoryBudget(1))
    with pytest.raises(host_memory.HostMemoryRejected):
        source.validate(verify_bytes=True)
    assert source.valid


def test_failed_leaf_joins_workers_before_releasing_normalization(monkeypatch):
    from djinn.backend.runtime import host_memory
    budget = host_memory.HostMemoryBudget(1024)
    monkeypatch.setattr(host_memory, 'get_host_memory_budget', lambda: budget)
    _small_leaves(monkeypatch, nbytes=16)
    def fail(_tensor):
        raise RuntimeError('injected leaf failure')
    monkeypatch.setattr(cache, '_tensor_bytes', fail)
    with pytest.raises(RuntimeError, match='injected leaf failure'):
        cache.digest_state_dict({'w': torch.arange(64.).reshape(8, 8).t()}, 'full_tree')
    assert budget.snapshot()['reserved_bytes'] == 0
