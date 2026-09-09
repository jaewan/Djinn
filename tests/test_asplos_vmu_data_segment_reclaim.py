"""ASPLOS capacity fix: DataSegment must reuse a freed session's arena even
when that session is NOT the bump-pointer tail.

Before this fix, ``DataSegment.free_session`` only shrank ``next_offset``
(the bump pointer) when the freed arena happened to be exactly at the tail;
freeing any other arena removed it from ``self.sessions`` but left its bytes
permanently unreachable -- ``next_offset`` never rewound to expose them
again, and there was no free-list to catch them either. Under real
multi-tenant churn, sessions almost never close in exact reverse-of-creation
order, so that dead space accumulated monotonically with the TOTAL number of
sessions ever hosted by the server, not the number concurrently live.

Measured symptom (2026-08-05, ASPLOS fleet-fanout crossover sweep): a
long-lived server serving a staggered-arrival agent fleet hit "Data Segment
cannot reserve N bytes" at a roughly constant *lifetime* session count for
BOTH the djinn (parking) and pinned (non-parking) arms alike -- i.e. it was a
shared allocator artifact, not a KV-density difference between the two arms.

CPU-only: DataSegment's reserve/free bookkeeping never touches CUDA (only
the lazily-allocated ``.slab`` buffer and ``get_session_view`` do, neither of
which these tests exercise), so a plain ``torch.device("cpu")`` instance
exercises the real allocator code with no GPU required.
"""
import torch

from djinn.backend.runtime.unified_vmu import DataSegment

ARENA = 64 * 1024 * 1024  # matches default_session_arena_mb


def _segment(n_arenas: int) -> DataSegment:
    """A segment sized to hold exactly n_arenas arenas of ARENA bytes, no more."""
    return DataSegment(capacity=n_arenas * ARENA, device=torch.device("cpu"))


def test_bump_only_would_exhaust_but_reclaim_does_not():
    """Regression guard for the exact production symptom: reserve up to
    capacity, free a NON-tail arena, and confirm a new reservation of the
    same size succeeds by reusing it -- this is precisely the case the old
    bump-only allocator raised 'Data Segment cannot reserve' on, even though
    the freed session had already fully released its bytes."""
    seg = _segment(3)
    seg.reserve_arena("A", ARENA)
    seg.reserve_arena("B", ARENA)
    seg.reserve_arena("C", ARENA)  # segment now exactly full

    b_offset = seg.sessions["B"].base_offset
    assert seg.free_session("B") is True

    # Under the old code this raises "Data Segment cannot reserve 67108864
    # bytes": next_offset is unchanged (B wasn't the tail) and there is no
    # free-list, so the segment looks permanently full.
    arena_d = seg.reserve_arena("D", ARENA)
    assert arena_d.base_offset == b_offset, (
        "expected D to reuse B's freed (non-tail) slot exactly"
    )


def test_lifetime_churn_exceeding_capacity_still_succeeds():
    """The production failure mode: total sessions EVER created exceeds the
    segment's raw capacity / arena size, but concurrency never does. All
    reservations must still succeed."""
    seg = _segment(4)  # room for 4 concurrent arenas
    live = []
    for i in range(50):  # far more than 4 sessions over the segment's lifetime
        sid = f"s{i}"
        seg.reserve_arena(sid, ARENA)  # must never raise
        live.append(sid)
        if len(live) > 2:  # keep concurrency low and non-LIFO
            victim = live.pop(0)
            assert seg.free_session(victim) is True
    assert seg.get_stats()["active_sessions"] == len(live)


def test_adjacent_frees_coalesce_into_one_reusable_block():
    """Freeing two adjacent (but non-contiguous-with-tail) arenas must merge
    into a single block usable by one larger reservation, not two smaller
    ones stuck in fragments."""
    seg = _segment(4)
    seg.reserve_arena("A", ARENA)
    seg.reserve_arena("B", ARENA)
    seg.reserve_arena("C", ARENA)
    seg.reserve_arena("D", ARENA)  # full

    a_offset = seg.sessions["A"].base_offset
    assert seg.free_session("A") is True
    assert seg.free_session("B") is True  # A and B adjacent, both non-tail

    big = seg.reserve_arena("E", 2 * ARENA)
    assert big.base_offset == a_offset, "expected the coalesced A+B block"
    assert seg.get_stats()["free_list_blocks"] == 0


def test_tail_free_still_shrinks_bump_pointer_and_absorbs_free_list():
    """Freeing strictly in reverse-of-creation order (the one case the old
    code handled) must still work, and a tail free must absorb any
    free-list block it becomes contiguous with instead of leaving it
    stranded."""
    seg = _segment(3)
    seg.reserve_arena("A", ARENA)
    seg.reserve_arena("B", ARENA)
    seg.reserve_arena("C", ARENA)

    assert seg.free_session("B") is True  # non-tail -> free-list gets (B, ARENA)
    assert seg.free_session("C") is True  # C was the tail; shrinks next_offset to B's
    # B's freed range is now contiguous with the shrunk tail and must be
    # absorbed, not left as a dangling free-list entry.
    stats = seg.get_stats()
    assert stats["free_list_blocks"] == 0
    assert seg.next_offset == seg.sessions["A"].base_offset + ARENA


def test_reserve_existing_session_still_raises():
    seg = _segment(2)
    seg.reserve_arena("A", ARENA)
    try:
        seg.reserve_arena("A", ARENA)
        assert False, "expected RuntimeError for a duplicate session_id"
    except RuntimeError:
        pass


def test_free_unknown_session_returns_false():
    seg = _segment(1)
    assert seg.free_session("nope") is False


def test_capacity_still_enforced_when_truly_exhausted():
    """No live or freed capacity anywhere: reservation must still raise."""
    seg = _segment(1)
    seg.reserve_arena("A", ARENA)
    try:
        seg.reserve_arena("B", ARENA)
        assert False, "expected exhaustion to still raise with no reclaimable space"
    except RuntimeError as exc:
        assert "cannot reserve" in str(exc)
