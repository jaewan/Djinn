"""ASPLOS capacity fix: tied weights must be stored ONCE in the Text Segment.

A tied parameter (e.g. distilgpt2 wte == lm_head) is one tensor object under two
state_dict keys. The pre-fix TextSegment.load_model_weights sized and copied
per-key, storing the shared embedding twice (~31% of distilgpt2's Text footprint).
The fix keys by underlying storage identity so tied aliases share one slab copy
while both names still resolve to correct views.

CPU-only (TextSegment on cpu). These assertions FAIL before the fix and PASS after.
"""
import pytest
import torch

from djinn.backend.runtime.unified_vmu import TextSegment


def _tied_state_dict():
    emb = torch.arange(64 * 8, dtype=torch.float16).reshape(64, 8)  # shared object
    other = torch.ones(8, dtype=torch.float16)
    sd = {
        "transformer.wte.weight": emb,
        "lm_head.weight": emb,      # tie: same object -> same storage
        "other": other,
    }
    emb_bytes = emb.numel() * emb.element_size()
    other_bytes = other.numel() * other.element_size()
    return sd, emb, other, emb_bytes, other_bytes


def test_tied_weight_stored_once():
    sd, emb, other, emb_bytes, other_bytes = _tied_state_dict()
    seg = TextSegment(1 << 20, torch.device("cpu"))
    seg.load_model_weights("m", sd)

    # Deduped footprint: ONE embedding + other, not two embeddings.
    assert seg.loaded_models["m"]["total_bytes"] == emb_bytes + other_bytes

    meta = seg.loaded_models["m"]["param_metadata"]
    # The two tied names occupy the SAME slab region.
    assert meta["lm_head.weight"]["offset"] == meta["transformer.wte.weight"]["offset"]
    assert meta["lm_head.weight"].get("tied_to") == "transformer.wte.weight"


def test_tied_views_alias_same_storage_and_correct_values():
    sd, emb, other, emb_bytes, other_bytes = _tied_state_dict()
    seg = TextSegment(1 << 20, torch.device("cpu"))
    seg.load_model_weights("m", sd)
    views = seg.loaded_models["m"]["param_views"]

    # Both tied views point at one copy...
    assert views["lm_head.weight"].data_ptr() == views["transformer.wte.weight"].data_ptr()
    # ...and hold the correct bytes.
    assert torch.equal(views["transformer.wte.weight"], emb)
    assert torch.equal(views["lm_head.weight"], emb)
    assert torch.equal(views["other"], other)


def test_untied_model_layout_unchanged():
    """A model with no shared storage must be byte-identical in layout to before:
    total_bytes is the plain sum and no 'tied_to' appears."""
    a = torch.ones(16, dtype=torch.float16)
    b = torch.zeros(16, dtype=torch.float16)  # distinct storage
    sd = {"a": a, "b": b}
    seg = TextSegment(1 << 20, torch.device("cpu"))
    seg.load_model_weights("m", sd)
    m = seg.loaded_models["m"]
    assert m["total_bytes"] == (a.numel() + b.numel()) * a.element_size()
    assert "tied_to" not in m["param_metadata"]["a"]
    assert "tied_to" not in m["param_metadata"]["b"]
    assert m["param_metadata"]["a"]["offset"] != m["param_metadata"]["b"]["offset"]
