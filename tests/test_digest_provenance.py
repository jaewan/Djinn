"""A content digest must be re-checked with the mode that produced it.

`ImmutableHostWeights` accepted a digest and then inferred its algorithm from
the current environment. The docstring already stated the right rule --
"re-verification must use the mode that PRODUCED this digest" -- and the next
line read `full_content_mode()`, which is the environment's opinion today, not
the digest's provenance. A source digested under one mode and re-checked under
another reports IMMUTABLE_HOST_WEIGHTS_CHANGED for bytes that never moved, and
poisons a content that is perfectly intact.
"""

import os

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget
from djinn.backend.runtime.host_weights import ImmutableHostWeights
from djinn.server.model_cache_v23 import digest_state_dict


def _state():
    return {"weight": torch.ones(2, 2)}


def test_a_sequential_digest_survives_a_tree_mode_environment(monkeypatch):
    """The reported failure, as a property rather than an anecdote."""
    monkeypatch.setenv("DJINN_WEIGHT_DIGEST_MODE", "tree")
    state = _state()
    source = ImmutableHostWeights(digest_state_dict(state, "full"), state,
                                  digest_mode="full", budget=HostMemoryBudget(1 << 20))
    source.validate(verify_bytes=True)          # must not raise
    assert source.digest_mode == "full", (
        "the source re-verifies with the environment's mode instead of the "
        "one that produced its digest")


def test_a_tree_digest_survives_a_sequential_mode_environment(monkeypatch):
    monkeypatch.setenv("DJINN_WEIGHT_DIGEST_MODE", "full")
    state = _state()
    source = ImmutableHostWeights(digest_state_dict(state, "tree"), state,
                                  digest_mode="tree", budget=HostMemoryBudget(1 << 20))
    source.validate(verify_bytes=True)
    assert source.digest_mode == "tree"


def test_real_mutation_is_still_caught(monkeypatch):
    """The guard must keep working; provenance is not permission."""
    monkeypatch.setenv("DJINN_WEIGHT_DIGEST_MODE", "tree")
    state = _state()
    source = ImmutableHostWeights(digest_state_dict(state, "full"), state,
                                  digest_mode="full", budget=HostMemoryBudget(1 << 20))
    source.tensors["weight"].add_(1.0)          # the bytes really did change
    with pytest.raises(RuntimeError, match="IMMUTABLE_HOST_WEIGHTS_CHANGED"):
        source.validate(verify_bytes=True)


def test_the_caller_that_computes_the_digest_forwards_its_mode():
    """Pin the wiring: registration knows the mode and must pass it on."""
    import inspect

    import djinn.server.model_cache_v23 as cache
    source = inspect.getsource(cache)
    assert "digest_mode = full_content_mode()" in source
    assert "digest_state_dict(state_dict, digest_mode)" in source
    assert "digest_mode=digest_mode" in source, (
        "registration computes a digest under a known mode and hands it on "
        "without saying which; re-verification is then a guess")
