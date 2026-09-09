"""Slot assignment and prefetch depth for block-granularity weight streaming.

Both behaviours here were fixed on 2026-09-05 and shipped without tests.

`slot_for_block` exists because the historical `block_idx % num_slots` mapping
is wrong whenever streamed blocks are not contiguous. In the configuration in
`OSDI_Evaluation/RESULTS_SLOT_LIFETIME_FIX_20260905.md` -- a 1.5 GB ring, 292
blocks of which 132 stream, 3 slots -- modulo over the *raw* index piled
67/65/0 blocks onto the three slots: one slot was unreachable regardless of ring
size, and consecutive streamed blocks collided (the record cites blocks 99 and
102, adjacent in stream order because 100 and 101 stayed resident, both landing
on slot 0). A prefetch then overwrote weights the next forward was about to
read, and logits went non-deterministic run to run (0.284 max delta). Keying on
position among *streamed* blocks restores the round-robin the ring assumes.

Note the bug needs scattered streamed blocks: over a contiguous run of streamed
indices, raw modulo happens to distribute evenly too, which is why the shape
below is reproduced rather than simplified.

`_prefetch_lookahead` refuses over-capacity overrides rather than clamping them,
so a misconfigured depth cannot look like it was honoured.
"""
import pytest

from djinn.backend.runtime.ring_buffer import ModelRegistration, TransformerBlock
from djinn.backend.runtime.weight_hooks import (
    PrefetchLookaheadError,
    _prefetch_lookahead,
)


def _bug_shape():
    """292 blocks, 132 streamed, scattered so that raw indices are never 2 mod 3
    -- the distribution that produced {slot 0: 67, slot 1: 65, slot 2: 0}."""
    streamed = sorted(
        [i for i in range(292) if i % 3 == 0][:67]
        + [i for i in range(292) if i % 3 == 1][:65]
    )
    assert len(streamed) == 132
    return [i not in set(streamed) for i in range(292)], streamed


def _registration(resident_flags):
    reg = ModelRegistration(model_id="m")
    reg.blocks = [
        TransformerBlock(block_idx=i, block_name=f"model.layers.{i}", param_names=[f"l{i}"], total_bytes=1)
        for i in range(len(resident_flags))
    ]
    for b, res in zip(reg.blocks, resident_flags):
        b.is_resident = res
    return reg


def test_streamed_blocks_round_robin_across_all_slots():
    flags, streamed = _bug_shape()
    reg = _registration(flags)
    slots = 3

    counts = [0] * slots
    for idx in streamed:
        counts[reg.slot_for_block(idx, slots)] += 1

    assert counts == [44, 44, 44], f"uneven slot load {counts}"

    # The property that actually protects correctness: no two CONSECUTIVE
    # streamed blocks share a slot, so a block being read is never the target
    # of the prefetch for the block right after it.
    assigned = [reg.slot_for_block(i, slots) for i in streamed]
    collisions = [
        (streamed[i], streamed[i + 1])
        for i in range(len(assigned) - 1)
        if assigned[i] == assigned[i + 1]
    ]
    assert not collisions, f"consecutive streamed blocks share a slot: {collisions[:3]}"


def test_naive_modulo_would_have_failed_this_shape():
    """Guards the test above: without it, a shape on which raw modulo happens to
    work would let slot_for_block regress undetected."""
    _flags, streamed = _bug_shape()
    counts = [0, 0, 0]
    for idx in streamed:
        counts[idx % 3] += 1
    assert counts == [67, 65, 0], f"bug shape not reproduced: {counts}"


def test_resident_blocks_keep_historical_mapping():
    reg = _registration([False, True, False])
    assert reg.slot_for_block(1, 3) == 1 % 3


@pytest.mark.parametrize("num_slots,expected", [(1, 0), (2, 1), (3, 2), (0, 0)])
def test_lookahead_default_leaves_the_binding_slot_alone(monkeypatch, num_slots, expected):
    monkeypatch.delenv("DJINN_PREFETCH_LOOKAHEAD", raising=False)
    assert _prefetch_lookahead(num_slots) == expected


def test_single_slot_pool_disables_prefetch(monkeypatch):
    """A one-slot pool must fall back to synchronous loads, not prefetch into
    the slot the binding block is reading."""
    monkeypatch.delenv("DJINN_PREFETCH_LOOKAHEAD", raising=False)
    assert _prefetch_lookahead(1) == 0


@pytest.mark.parametrize("bad", ["4", "-1", "notanint", "2.5"])
def test_over_capacity_or_malformed_override_is_refused(monkeypatch, bad):
    monkeypatch.setenv("DJINN_PREFETCH_LOOKAHEAD", bad)
    with pytest.raises(PrefetchLookaheadError):
        _prefetch_lookahead(3)   # ceiling is 2


def test_valid_override_is_honoured(monkeypatch):
    monkeypatch.setenv("DJINN_PREFETCH_LOOKAHEAD", "1")
    assert _prefetch_lookahead(3) == 1
