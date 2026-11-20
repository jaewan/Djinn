"""Accounting observations survive collection of owners during construction."""
import gc
import weakref

import pytest
import torch

import djinn.backend.runtime.host_memory as host_memory


@pytest.fixture
def manual_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def cycle(owner):
    # An otherwise unreachable quota/lease survives until the explicit
    # collection inside snapshot, instead of being finalized by refcounting.
    owner.snapshot_test_cycle = owner
    return weakref.ref(owner)


@pytest.mark.parametrize('kind', ['quota', 'pending', 'shared_storage'])
def test_snapshot_keeps_consistent_totals_when_gc_finalizes_a_captured_owner(
        monkeypatch, manual_gc, kind):
    budget = host_memory.HostMemoryBudget()
    if kind == 'quota':
        removed = budget.quota_account('removed', 'removed')
        survivor = budget.quota_account('survivor', 'survivor')
        removed.reserve(256)
        survivor.reserve(64)
        expected_total, expected_remaining = 320, 64
    elif kind == 'pending':
        removed = budget.reserve('removed', 'removed', 256)
        survivor = budget.reserve('survivor', 'survivor', 64)
        expected_total, expected_remaining = 320, 64
    else:
        backing = torch.zeros(16, dtype=torch.uint8)
        removed = budget.retain('removed', 'removed', [backing])
        survivor = budget.retain('survivor', 'survivor', [backing])
        expected_total = expected_remaining = 16
    removed_ref = cycle(removed)
    del removed
    builtin_dict = dict
    collected = []

    def category_row(*args, **kwargs):
        if 'pending_bytes' in kwargs and not collected:
            collected.append(True)
            gc.collect()
            assert removed_ref() is None
        return builtin_dict(*args, **kwargs)

    # This is the ordinary allocation boundary that can trigger automatic GC.
    # Force actual weakref finalization here to avoid probabilistic thresholds.
    monkeypatch.setattr(host_memory, 'dict', category_row, raising=False)
    snapshot = budget.snapshot()
    assert collected == [True]
    assert snapshot['reserved_bytes'] == expected_total
    assert snapshot['reserved_bytes'] == (
        snapshot['pending_bytes'] + snapshot['unique_storage_bytes']
        + snapshot['quota_reserved_bytes'])
    assert snapshot['pending_bytes'] == sum(
        row['pending_bytes'] for row in snapshot['categories'].values())
    assert snapshot['quota_reserved_bytes'] == sum(
        row['quota_reserved_bytes'] for row in snapshot['categories'].values())
    assert set(snapshot['categories']) == {'removed', 'survivor'}
    if kind == 'shared_storage':
        # The finalizer removed one live entry['owners'] member. The captured
        # view must still attribute that shared storage to both captured leases.
        assert snapshot['unique_storage_bytes'] == 16
        assert [snapshot['categories'][name]['owned_storage_bytes']
                for name in ('removed', 'survivor')] == [16, 16]
    assert budget.snapshot()['reserved_bytes'] == expected_remaining
    if kind == 'quota':
        survivor.release(64)
    else:
        survivor.release()
    assert budget.snapshot()['reserved_bytes'] == 0


def test_gc_between_registry_copies_cannot_leave_dangling_storage_owners(manual_gc):
    budget = host_memory.HostMemoryBudget()
    removed = budget.retain('removed', 'removed', [torch.zeros(16, dtype=torch.uint8)])
    survivor = budget.retain('survivor', 'survivor', [torch.zeros(8, dtype=torch.uint8)])
    removed_ref = cycle(removed)
    del removed
    captured = []

    class CollectBeforeLeaseCopy(dict):
        def copy(self):
            if not captured:
                captured.append(True)
                gc.collect()
                assert removed_ref() is None
            return super().copy()

    # Storage is frozen before lease membership. Collection in between removes
    # both live records, so the older storage snapshot has an unowned entry,
    # which must be excluded rather than reported or looked up through live data.
    budget._leases = CollectBeforeLeaseCopy(budget._leases)
    snapshot = budget.snapshot()
    assert captured == [True]
    assert snapshot['reserved_bytes'] == snapshot['unique_storage_bytes'] == 8
    assert set(snapshot['categories']) == {'survivor'}
    survivor.release()
    assert budget.snapshot()['reserved_bytes'] == 0
