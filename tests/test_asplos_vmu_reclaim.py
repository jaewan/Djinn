"""ASPLOS: TextSegment must NOT reuse a freed slab region (use-after-free guard).

Slab reclamation was tried and reverted (review finding 3.1). get_model hands out
the nn.Module whose .data are views into the slab WITHOUT bumping usage_count, so
a holder can outlive usage_count->0. If unload freed the region and the next
allocate reused it, the still-held module would silently read a later model's
weights (use-after-free). The allocator is therefore bump-only: unload drops the
cache entries but leaves the bytes untouched (a benign leak). These tests fail if
region reuse is ever reintroduced.

Also guards tied-weight dedup keying on stride (review finding 2.4).

CPU-only.
"""
from unittest.mock import patch

import pytest
import torch

from djinn.backend.runtime.unified_vmu import TextSegment


@pytest.fixture(autouse=True)
def _force_cpu():
    """These are CPU-only slab tests. On a GPU-visible box load_model_weights would
    build a cuda.Stream on the CPU device and raise; pin it to the CPU path."""
    with patch("torch.cuda.is_available", return_value=False):
        yield


def _sd(v, n=1024):
    return {"w": torch.full((n,), float(v), dtype=torch.float16)}


def test_unload_does_not_reuse_region_a_held_module_stays_valid():
    """The core 3.1 guard: after unload, a view captured from the old model must
    NOT be overwritten by a later registration (bump-only allocator)."""
    seg = TextSegment(1 << 20, torch.device("cpu"))
    seg.load_model_weights("A", _sd(1.0))
    off_a = seg.loaded_models["A"]["base_offset"]
    after_a = seg.current_offset
    # A holder keeps A's weight view alive past unload (as get_model callers,
    # in-flight execute, and open ActivationSessions do).
    held_view = seg.loaded_models["A"]["param_views"]["w"]

    seg.unload_model("A")               # bump-only: region NOT freed/reused
    assert seg.current_offset == after_a, "bump pointer must not fall (no reclamation)"

    seg.load_model_weights("C", _sd(3.0))  # must NOT land on A's offset
    assert seg.loaded_models["C"]["base_offset"] != off_a, (
        "C reused A's freed region -> use-after-free (reclamation reintroduced)"
    )
    # The held view still reads A's weights, not C's.
    assert torch.equal(held_view, torch.full((1024,), 1.0, dtype=torch.float16)), (
        "held module's bytes were overwritten by a later registration"
    )


def test_churn_leaks_bump_pointer_but_stays_correct():
    """Bump-only leaks under register/unload churn -- documented and benign
    (bounded by distinct models). It must still serve correct bytes, and OOM only
    once the segment is genuinely full, never by corrupting a live model."""
    seg = TextSegment(1 << 20, torch.device("cpu"))
    first = None
    for i in range(8):
        seg.load_model_weights(f"m{i}", _sd(float(i % 7 + 1)))
        off = seg.loaded_models[f"m{i}"]["base_offset"]
        if first is None:
            first = off
        else:
            assert off != first, "distinct registrations must not share offsets"
        seg.unload_model(f"m{i}")
    # Bump pointer advanced monotonically (the benign leak), never rewound.
    assert seg.current_offset > 0


def test_tied_dedup_keys_on_stride_not_just_shape():
    """Finding 2.4: two entries sharing storage/shape/dtype but differing in
    stride (a square matrix and its transpose) must NOT collapse to one contiguous
    copy -- that would reorder the transpose's elements."""
    base = torch.arange(16, dtype=torch.float16).reshape(4, 4)
    sd = {"w": base, "w_t": base.t()}   # same storage, transposed stride
    seg = TextSegment(1 << 20, torch.device("cpu"))
    seg.load_model_weights("M", sd)
    views = seg.loaded_models["M"]["param_views"]
    # Both must be materialised correctly (the transpose is not aliased as w).
    assert torch.equal(views["w"], base)
    assert torch.equal(views["w_t"], base.t())
    assert not torch.equal(views["w"], views["w_t"]), (
        "transpose collapsed onto the contiguous copy (stride dropped from key)"
    )
