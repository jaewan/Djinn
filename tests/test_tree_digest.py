"""The tree digest must read every byte and must not depend on how it was scheduled.

It exists to make the registration digest parallel, and it is the key that decides
Text Segment sharing, so two properties carry everything: the value is a function
of content and identity alone, and no byte escapes it.
"""
import hashlib
import os

import pytest
import torch

from djinn.server import model_cache_v23 as cache


TREE = cache.DIGEST_MODE_FULL_TREE
FULL = cache.DIGEST_MODE_FULL
LEAF = cache._TREE_LEAF_BYTES


def state(**tensors):
    return dict(tensors)


def digest(sd, mode=TREE, threads=None, monkeypatch=None):
    if threads is not None:
        os.environ[cache.DIGEST_THREADS_ENV] = str(threads)
    try:
        return cache.digest_state_dict(sd, mode)
    finally:
        os.environ.pop(cache.DIGEST_THREADS_ENV, None)


def test_identical_content_digests_identically():
    a = state(w=torch.arange(1024, dtype=torch.float16))
    b = state(w=torch.arange(1024, dtype=torch.float16))
    assert digest(a) == digest(b)


@pytest.mark.parametrize("threads", [1, 2, 4, 8, 17])
def test_value_does_not_depend_on_worker_count(threads):
    """Scheduling must not reach the digest, or two workers would not share."""
    sd = state(**{f"t{i}": torch.arange(4096 + i, dtype=torch.float32) for i in range(12)})
    assert digest(sd, threads=threads) == digest(sd, threads=1)


def test_a_single_flipped_byte_changes_the_digest():
    sd = state(w=torch.zeros(8192, dtype=torch.float32))
    before = digest(sd)
    sd["w"][4000] = 1.0
    assert digest(sd) != before


def test_every_leaf_is_covered_including_past_the_first_chunk():
    """A byte in the SECOND leaf of one tensor must still reach the root."""
    count = (LEAF // 4) + 1024                      # float32, just over one leaf
    sd = state(w=torch.zeros(count, dtype=torch.float32))
    before = digest(sd)
    sd["w"][-1] = 7.0                               # last element, second leaf
    after = digest(sd)
    assert after != before
    sd["w"][-1] = 0.0
    sd["w"][LEAF // 4] = 3.0                        # first element of the second leaf
    assert digest(sd) not in (before, after)


def test_leaf_boundary_bytes_are_not_skipped():
    count = (LEAF // 2) * 3                         # float16, exactly three leaves
    sd = state(w=torch.zeros(count, dtype=torch.float16))
    base = digest(sd)
    seen = {base}
    for index in (LEAF // 2 - 1, LEAF // 2, LEAF, LEAF + 1):
        sd["w"][index] = 5.0
        value = digest(sd)
        assert value not in seen, f"byte at element {index} did not reach the digest"
        seen.add(value)
        sd["w"][index] = 0.0


def test_names_shapes_and_dtypes_are_folded_in():
    body = torch.arange(256, dtype=torch.float32)
    base = digest(state(w=body))
    assert digest(state(other=body)) != base                      # name
    assert digest(state(w=body.reshape(16, 16))) != base          # shape
    assert digest(state(w=body.to(torch.float64))) != base        # dtype


def test_swapping_two_tensors_contents_changes_the_digest():
    """Permutations must not collide -- the reason headers are per-leaf."""
    a, b = torch.arange(512, dtype=torch.float32), torch.arange(512, 1024, dtype=torch.float32)
    assert digest(state(x=a, y=b)) != digest(state(x=b, y=a))


def test_insertion_order_does_not_matter_but_membership_does():
    a, b = torch.arange(64, dtype=torch.float32), torch.ones(64, dtype=torch.float32)
    forward, backward = {}, {}
    forward["a"], forward["b"] = a, b
    backward["b"], backward["a"] = b, a
    assert digest(forward) == digest(backward)
    assert digest(state(a=a)) != digest(forward)


def test_tree_and_sequential_are_distinct_values():
    """Different modes must never be mistaken for one another as a sharing key."""
    sd = state(w=torch.arange(4096, dtype=torch.float16))
    assert digest(sd, mode=TREE) != digest(sd, mode=FULL)


def test_empty_tensors_and_non_tensor_entries_carry_identity():
    empty = state(w=torch.zeros(0, dtype=torch.float32))
    assert len(digest(empty)) == 64
    assert digest(empty) != digest(state(v=torch.zeros(0, dtype=torch.float32)))
    assert digest(state(n=3)) != digest(state(n=4))


def test_registration_never_selects_a_sampled_mode(monkeypatch):
    monkeypatch.setenv(cache.DIGEST_MODE_ENV, cache.DIGEST_MODE_SAMPLE)
    assert cache.full_content_mode() == FULL
    monkeypatch.setenv(cache.DIGEST_MODE_ENV, TREE)
    assert cache.full_content_mode() == TREE
    monkeypatch.setenv(cache.DIGEST_MODE_ENV, "nonsense")
    assert cache.full_content_mode() == FULL


def test_thread_count_is_bounded_and_positive(monkeypatch):
    monkeypatch.setenv(cache.DIGEST_THREADS_ENV, "0")
    assert cache._digest_threads() >= 1
    monkeypatch.setenv(cache.DIGEST_THREADS_ENV, "-4")
    assert cache._digest_threads() >= 1
    monkeypatch.setenv(cache.DIGEST_THREADS_ENV, "100000")
    assert cache._digest_threads() <= 64
    monkeypatch.setenv(cache.DIGEST_THREADS_ENV, "junk")
    assert cache._digest_threads() >= 1


def test_leaf_plan_covers_each_byte_exactly_once():
    """Coverage stated directly, not inferred from digest inequality."""
    sd = state(a=torch.zeros((LEAF // 4) + 500, dtype=torch.float32),
               b=torch.zeros(37, dtype=torch.float16),
               c=torch.zeros(0, dtype=torch.float32))
    spans = {}
    for header, raw, start, end in cache._tree_leaf_plan(sd):
        if raw is None:
            continue
        spans.setdefault(id(raw), []).append((start, end))
    for key, ranges in spans.items():
        ranges.sort()
        assert ranges[0][0] == 0
        for (_, prev_end), (next_start, _) in zip(ranges, ranges[1:]):
            assert prev_end == next_start, "leaves must tile without gap or overlap"
    covered = sum(end - start for ranges in spans.values() for start, end in ranges)
    expected = sum(v.numel() * v.element_size() for v in sd.values() if torch.is_tensor(v))
    assert covered == expected


def test_immutable_source_reverifies_with_the_mode_that_made_its_digest(monkeypatch):
    """A tree digest must not be re-verified as a sequential one, or a source
    whose bytes never changed gets poisoned."""
    from djinn.backend.runtime import host_weights

    monkeypatch.setenv(cache.DIGEST_MODE_ENV, TREE)
    sd = {"w": torch.arange(2048, dtype=torch.float16)}
    content = cache.digest_state_dict(sd, cache.full_content_mode())
    source = host_weights.ImmutableHostWeights(content, sd)
    assert source.digest_mode == TREE
    source.validate(verify_bytes=True)              # must not raise, must not poison
    assert source.valid is True


def test_immutable_source_still_detects_a_changed_byte_under_the_tree_mode(monkeypatch):
    from djinn.backend.runtime import host_weights

    monkeypatch.setenv(cache.DIGEST_MODE_ENV, TREE)
    sd = {"w": torch.arange(2048, dtype=torch.float16)}
    source = host_weights.ImmutableHostWeights(
        cache.digest_state_dict(sd, cache.full_content_mode()), sd)
    with torch.no_grad():
        source.tensors["w"].data[17] = 999.0        # raw write, bypasses the version counter
    with pytest.raises(RuntimeError, match="IMMUTABLE_HOST_WEIGHTS_CHANGED"):
        source.validate(verify_bytes=True)
    assert source.valid is False
