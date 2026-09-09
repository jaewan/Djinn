"""Opt-in full-map scheduling through the real continuation/store path."""
from contextlib import ExitStack, contextmanager
import random

import pytest
import torch

from test_head_continuation import setup, capture_pair, call, backing
from head_patching_reference import capture, full_replay
from djinn.server.continuation_contract import SCHEMA, ContinuationError, validate_request


def full_map():
    patches = [[[l, h]] for l in range(3) for h in range(4)]
    random.Random(60911).shuffle(patches)
    return patches


def test_growing_full_permuted_map_restores_rows_and_preserves_originals():
    model, store, executor, clean, corrupt = setup()
    _, _, donors = capture(model, clean)
    _, prefixes, _ = capture(model, corrupt)
    patches = full_map()
    truth = full_replay(model, corrupt, prefixes, donors, patches, score_ids=[3, 7])
    donor, recipient = capture_pair(executor, model, clean, corrupt)
    before = backing(store); store.park_session('A'); visits = []
    with ExitStack() as hooks:
        for i, block in enumerate(model.transformer.h):
            hooks.callback(block.attn.c_attn.register_forward_pre_hook(
                lambda _m, args, i=i: visits.append([i, args[0].shape[0]])).remove)
        value, meta = call(executor, model, op='resume_heads', handle=recipient, donor=donor,
                          patches=patches, score_ids=[3, 7], schedule='growing')
    torch.testing.assert_close(value['logits'], truth, atol=1e-6, rtol=1e-5)
    assert visits == [[0, 4], [1, 8], [2, 12]]
    assert meta['schedule'] == 'growing' and meta['known_temporary_allocation_bytes'] > meta['working_copy_bytes']
    assert all(e.active_borrows == 0 for e in store._entries.values())
    assert all(torch.equal(t, backing(store)[key]) for key, t in before.items())
    fixed, _ = call(executor, model, op='resume_heads', handle=recipient, donor=donor,
                    patches=patches, score_ids=[3, 7], schedule='fixed')
    default, _ = call(executor, model, op='resume_heads', handle=recipient, donor=donor,
                      patches=patches, score_ids=[3, 7])
    assert torch.equal(fixed['logits'], default['logits'])
    executor.release_session_metadata('A'); store.release_session('A')
    assert not store._entries and not executor._records


@pytest.mark.parametrize('change', ['partial', 'duplicate', 'joint', 'empty', 'prefix', 'full_logits'])
def test_invalid_growing_refused_before_borrow_or_block(change, monkeypatch):
    model, store, executor, clean, corrupt = setup()
    donor, recipient = capture_pair(executor, model, clean, corrupt)
    patches = full_map(); scores = [3, 7]
    if change == 'partial': patches.pop()
    if change == 'duplicate': patches[-1] = patches[0]
    if change == 'joint': patches[0] += patches[1]
    if change == 'empty': patches[0] = []
    if change == 'prefix': del executor._records[recipient['id']].tree['checkpoints'][1]
    if change == 'full_logits': scores = None
    def forbidden(**_): raise AssertionError('invalid request borrowed')
    monkeypatch.setattr(store, 'borrow_many_for_execution', forbidden)
    with pytest.raises(ContinuationError):
        call(executor, model, op='resume_heads', handle=recipient, donor=donor,
             patches=patches, score_ids=scores, schedule='growing')


@pytest.mark.parametrize('failure', ['later_allocation', 'layer_failure'])
def test_mid_growing_failure_cleans_hooks_borrows_and_allows_retry(failure, monkeypatch):
    import djinn.server.head_continuation as head
    model, store, executor, clean, corrupt = setup()
    donor, recipient = capture_pair(executor, model, clean, corrupt)
    before = backing(store); counts = []
    original = head.device_allocation_preflight
    @contextmanager
    def preflight(device, size, *, phase):
        counts.append(phase)
        if phase == 'continuation_growing_rows' and counts.count(phase) == 2:
            raise RuntimeError('injected later allocation refusal')
        with original(device, size, phase=phase): yield
    def broken(*_a, **_kw): raise RuntimeError('injected later block failure')
    request = dict(op='resume_heads', handle=recipient, donor=donor, patches=full_map(),
                   score_ids=[3, 7], schedule='growing')
    with monkeypatch.context() as patch:
        if failure == 'later_allocation': patch.setattr(head, 'device_allocation_preflight', preflight)
        else: patch.setattr(model.transformer.h[1].attn.c_proj, 'forward', broken)
        with pytest.raises(RuntimeError, match='injected later'): call(executor, model, **request)
    assert all(e.active_borrows == 0 for e in store._entries.values())
    assert all(torch.equal(t, backing(store)[key]) for key, t in before.items())
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in model.modules())
    call(executor, model, **request)


@pytest.mark.parametrize('schedule', [None, [], {}, 0, True, 'wavefront'])
def test_unknown_schedule_is_typed(schedule):
    with pytest.raises(ContinuationError):
        validate_request(dict(schema=SCHEMA, op='resume_heads', handle={'schema': SCHEMA, 'id': 'a'},
                              donor={'schema': SCHEMA, 'id': 'b'}, patches=full_map(), schedule=schedule))


def test_schedule_not_allowed_on_capture():
    with pytest.raises(ContinuationError):
        validate_request(dict(schema=SCHEMA, op='capture_heads', role='recipient', layers=[0], schedule='growing'))


def test_growing_stale_prefix_is_refused_before_any_restore_or_block():
    from djinn.server.persistent_state_store import Residency, StateVersionConflict
    model, store, executor, clean, corrupt = setup()
    donor, recipient = capture_pair(executor, model, clean, corrupt)
    key = executor._records[recipient['id']].tree['checkpoints'][2].state_id
    store.persist(state_id=key, session_id='A', tensor=store._entries[key].device_tensor)
    store.park_session('A'); visits = []
    with ExitStack() as hooks:
        for block in model.transformer.h:
            hooks.callback(block.register_forward_pre_hook(lambda *_: visits.append(1)).remove)
        with pytest.raises(StateVersionConflict):
            call(executor, model, op='resume_heads', handle=recipient, donor=donor,
                 patches=full_map(), score_ids=[3, 7], schedule='growing')
    assert visits == []
    assert all(e.active_borrows == 0 and e.residency is Residency.PARKED for e in store._entries.values())
