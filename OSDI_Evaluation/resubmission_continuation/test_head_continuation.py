"""New producer reuses real store/metadata/borrow/region/close responsibilities."""
import copy
from contextlib import ExitStack, contextmanager

import pytest
import torch

from fixtures import tiny_model
from head_patching_reference import capture as reference_capture, full_replay
from djinn.server.continuation_contract import SCHEMA, ContinuationError, validate_request
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.persistent_state_store import PersistentStateStore, Residency, StateVersionConflict


def setup():
    model = tiny_model('gpt2', 17)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=4*1024**2)
    executor = ContinuationExecutor(store)
    clean = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    corrupt = torch.tensor([[1, 2, 3, 9, 5, 6, 7]])
    return model, store, executor, clean, corrupt


def call(executor, model, ids=None, owner='A', **request):
    inputs = {} if ids is None else {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}
    return executor.execute(model, inputs, owner=owner, fingerprint='pinned-model',
                            request={'schema': SCHEMA, **request})


def capture_pair(executor, model, clean, corrupt):
    _, d = call(executor, model, clean, op='capture_heads', layers=[0, 1, 2], role='donor')
    _, r = call(executor, model, corrupt, op='capture_heads', layers=[0, 1, 2], role='recipient')
    return d['handle'], r['handle']


def backing(store):
    return {k: (e.device_tensor if e.device_tensor is not None else e.host_tensor).clone()
            for k, e in store._entries.items()}


@pytest.mark.parametrize('patches', [[[[0, 1]]], [[[1, 0]], [[1, 2]], []],
                                    [[[2, 1]], [[1, 1], [2, 3]], []]])
@pytest.mark.parametrize('scores', [None, [3, 7]])
def test_shared_capture_batch_matches_cold_full_replay_and_skips_prefix(patches, scores):
    model, store, executor, clean, corrupt = setup()
    _, _, donors = reference_capture(model, clean)
    _, prefixes, _ = reference_capture(model, corrupt)
    expected = full_replay(model, corrupt, prefixes, donors, patches, score_ids=scores)
    donor, recipient = capture_pair(executor, model, clean, corrupt)
    record = executor._records[recipient['id']]
    for layer, member in record.tree['checkpoints'].items():
        assert torch.equal(store._entries[member.state_id].device_tensor, prefixes[layer])
    before = backing(store)
    store.park_session('A')
    visits = []
    with ExitStack() as hooks:
        for layer, block in enumerate(model.transformer.h):
            hooks.callback(block.register_forward_pre_hook(lambda _m, _a, layer=layer: visits.append(layer)).remove)
        actual, meta = call(executor, model, op='resume_heads', handle=recipient, donor=donor,
                            patches=patches, score_ids=scores)
    start = min(layer for patch in patches for layer, _ in patch)
    assert visits == list(range(start, 3)) and meta['start_layer'] == start
    assert meta['batch_size'] == len(patches) and meta['immutable']
    torch.testing.assert_close(actual['logits'], expected, atol=1e-6, rtol=1e-5)
    assert all(torch.equal(value, backing(store)[key]) for key, value in before.items())
    # The unrelated prefix stays parked: no whole-owner restore is hidden here.
    unused = [member.state_id for i, member in record.tree['checkpoints'].items() if i != start]
    assert all(store._entries[key].residency is Residency.PARKED for key in unused)
    executor.release_session_metadata('A'); store.release_session('A')
    assert not executor._records and not store._entries


def test_capture_score_endpoint_matches_full_output_without_client_state():
    model, store, executor, clean, _ = setup()
    expected, _, _ = reference_capture(model, clean)
    result, meta = call(executor, model, clean, op='capture_heads', layers=[1, 2],
                        role='donor', score_ids=[3, 7])
    torch.testing.assert_close(result['logits'], expected[:, -1, [3, 7]], atol=1e-6, rtol=1e-5)
    assert set(result) == {'logits'} and set(meta['handle']) == {'schema', 'id'}
    assert meta['layers'] == [1, 2] and meta['score_ids'] == [3, 7]


def test_known_batch_captures_only_required_prefix():
    model, store, executor, clean, corrupt = setup()
    _, _, donors = reference_capture(model, clean)
    _, prefixes, _ = reference_capture(model, corrupt)
    patches = [[[1, 0]], [[2, 1]], [[1, 2], [2, 3]]]
    expected = full_replay(model, corrupt, prefixes, donors, patches, score_ids=[3, 7])
    _, d = call(executor, model, clean, op='capture_heads', layers=[1, 2], role='donor', score_ids=[3, 7])
    _, r = call(executor, model, corrupt, op='capture_heads', layers=[1], role='recipient', score_ids=[3, 7])
    assert set(executor._records[r['handle']['id']].tree['checkpoints']) == {1}
    actual, _ = call(executor, model, op='resume_heads', handle=r['handle'], donor=d['handle'],
                     patches=patches, score_ids=[3, 7])
    torch.testing.assert_close(actual['logits'], expected, atol=1e-6, rtol=1e-5)


def test_old_and_new_producers_share_store_without_cross_owner_cleanup():
    model, store, executor, clean, corrupt = setup()
    old_output, old = call(executor, model, corrupt, owner='old', op='capture', cut=1, role='recipient')
    _, d = call(executor, model, clean, owner='heads', op='capture_heads', layers=[1, 2], role='donor')
    _, r = call(executor, model, corrupt, owner='heads', op='capture_heads', layers=[1], role='recipient')
    assert len(executor._records) == 3
    store.park_session('old'); store.park_session('heads')
    resumed, _ = call(executor, model, owner='old', op='resume', handle=old['handle'], update='identity')
    torch.testing.assert_close(resumed['logits'], old_output.logits, atol=0, rtol=0)
    executor.release_session_metadata('old'); store.release_session('old')
    assert len(executor._records) == 2 and all(e.session_id == 'heads' for e in store._entries.values())
    before = backing(store)
    patches = [[[1, 0]], [[2, 1]]]
    first, _ = call(executor, model, owner='heads', op='resume_heads', handle=r['handle'], donor=d['handle'], patches=patches)
    second, _ = call(executor, model, owner='heads', op='resume_heads', handle=r['handle'], donor=d['handle'], patches=patches)
    assert torch.equal(first['logits'], second['logits'])
    assert all(torch.equal(value, backing(store)[key]) for key, value in before.items())
    executor.release_session_metadata('heads'); store.release_session('heads')
    assert not executor._records and not store._entries


@pytest.mark.parametrize('mutation', ['owner', 'role', 'version', 'missing_prefix', 'head', 'score'])
def test_invalid_owned_resume_refuses_before_any_block(mutation):
    model, store, executor, clean, corrupt = setup()
    donor, recipient = capture_pair(executor, model, clean, corrupt)
    request = dict(op='resume_heads', handle=recipient, donor=donor, patches=[[[1, 2]]])
    owner = 'B' if mutation == 'owner' else 'A'
    if mutation == 'role': request['handle'] = donor
    if mutation == 'head': request['patches'] = [[[1, 4]]]
    if mutation == 'score': request['score_ids'] = [128]
    record = executor._records[recipient['id']]
    if mutation == 'missing_prefix': del record.tree['checkpoints'][1]
    if mutation == 'version':
        key = record.tree['checkpoints'][1].state_id
        store.persist(state_id=key, session_id='A', tensor=store._entries[key].device_tensor)
    visits = []
    with ExitStack() as hooks:
        for block in model.transformer.h:
            hooks.callback(block.register_forward_pre_hook(lambda *_: visits.append(1)).remove)
        with pytest.raises((ContinuationError, StateVersionConflict)):
            call(executor, model, owner=owner, **request)
    assert visits == []


def test_capture_and_resume_failures_preserve_other_records_and_remove_hooks(monkeypatch):
    model, store, executor, clean, corrupt = setup()
    donor, recipient = capture_pair(executor, model, clean, corrupt)
    before = backing(store)
    count = 0
    original = store.persist
    def fail_second(**kwargs):
        nonlocal count
        count += 1
        if count == 2: raise RuntimeError('injected capture failure')
        return original(**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(store, 'persist', fail_second)
        with pytest.raises(RuntimeError, match='injected'):
            call(executor, model, clean, op='capture_heads', layers=[0, 1, 2], role='recipient')
    assert set(backing(store)) == set(before) and len(executor._records) == 2
    projection = model.transformer.h[1].attn.c_proj
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs): raise RuntimeError('injected resume failure')
        patch.setattr(projection, 'forward', fail)
        with pytest.raises(RuntimeError, match='injected'):
            call(executor, model, op='resume_heads', handle=recipient, donor=donor, patches=[[[1, 2]]])
    assert not projection._forward_hooks and not projection._forward_pre_hooks
    assert all(e.active_borrows == 0 for e in store._entries.values())
    assert all(torch.equal(value, backing(store)[key]) for key, value in before.items())
    call(executor, model, op='resume_heads', handle=recipient, donor=donor, patches=[[[1, 2]]])


def test_batch_working_copy_uses_existing_admission_and_releases_borrows(monkeypatch):
    import djinn.server.gpu_reservation as reservation
    model, store, executor, clean, corrupt = setup()
    donor, recipient = capture_pair(executor, model, clean, corrupt)
    seen = []
    @contextmanager
    def refuse(device, size, *, phase):
        seen.append((size, phase))
        raise RuntimeError('working copy refused')
        yield
    monkeypatch.setattr(reservation, 'device_allocation_preflight', refuse)
    # The adapter imports the same common function; patch its binding as well.
    import djinn.server.head_continuation as head
    monkeypatch.setattr(head, 'device_allocation_preflight', refuse)
    with pytest.raises(RuntimeError, match='refused'):
        call(executor, model, op='resume_heads', handle=recipient, donor=donor,
             patches=[[[1, 0]], [[1, 1]], [[1, 2]]])
    assert seen and seen[-1][1] == 'continuation_working_copy'
    assert all(e.active_borrows == 0 for e in store._entries.values())


@pytest.mark.parametrize('schedule', ['fixed', 'growing'])
@pytest.mark.parametrize('refuse_patch', [False, True])
def test_actual_projection_clone_is_preflighted_and_failure_is_reusable(
        schedule, refuse_patch, monkeypatch):
    """Initial copies may succeed before a later hook allocation is refused.

    Observe the real c_proj input and its clone, not a copied hook or a source
    string. This is a CPU control-flow test, not physical-HBM qualification.
    """
    import djinn.server.head_continuation as head
    from djinn.server.gpu_reservation import GpuReservationRejected

    model, store, executor, clean, corrupt = setup()
    _, _, donors = reference_capture(model, clean)
    _, prefixes, _ = reference_capture(model, corrupt)
    patches = ([[[layer, h]] for layer in range(3) for h in range(4)]
               if schedule == 'growing' else [[[1, 0]], [[1, 2]], []])
    expected = full_replay(model, corrupt, prefixes, donors, patches, score_ids=[3, 7])
    donor, recipient = capture_pair(executor, model, clean, corrupt)
    before = backing(store)
    request = dict(op='resume_heads', handle=recipient, donor=donor,
                   patches=patches, score_ids=[3, 7], schedule=schedule)
    target = model.transformer.h[0 if schedule == 'growing' else 1].attn.c_proj
    observed, attempts, checks = [], [], []
    active_check = None
    original_clone = torch.Tensor.clone
    original_preflight = head.device_allocation_preflight

    def observe(_module, args):
        observed.append(args[0])

    def clone(tensor, *args, **kwargs):
        if observed and tensor is observed[0]:
            attempts.append(active_check)
        return original_clone(tensor, *args, **kwargs)

    @contextmanager
    def preflight(device, size, *, phase):
        nonlocal active_check
        checks.append((size, phase))
        if phase == 'continuation_head_patch' and refuse_patch:
            raise GpuReservationRejected(phase=phase, required_bytes=size,
                                         free_bytes=0, safety_margin_bytes=0)
        previous = active_check
        with original_preflight(device, size, phase=phase):
            active_check = (size, phase)
            try:
                yield
            finally:
                active_check = previous

    with monkeypatch.context() as patch, ExitStack() as hooks:
        patch.setattr(head, 'device_allocation_preflight', preflight)
        patch.setattr(torch.Tensor, 'clone', clone)
        hooks.callback(target.register_forward_pre_hook(observe).remove)
        if refuse_patch:
            with pytest.raises(GpuReservationRejected) as error:
                call(executor, model, **request)
            assert error.value.phase == 'continuation_head_patch'
        else:
            actual, _ = call(executor, model, **request)
            torch.testing.assert_close(actual['logits'], expected, atol=1e-6, rtol=1e-5)

    assert len(observed) == 1  # Earlier attention work reached the actual hook.
    size = observed[0].numel() * observed[0].element_size()
    assert checks[0][1] == 'continuation_working_copy'
    assert (size, 'continuation_head_patch') in checks
    assert attempts == ([] if refuse_patch else [(size, 'continuation_head_patch')])
    if refuse_patch:
        assert error.value.required_bytes == size
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in model.modules())
    assert all(e.active_borrows == 0 for e in store._entries.values())
    assert all(torch.equal(value, backing(store)[key]) for key, value in before.items())
    # Reuse the same immutable originals after either admission or refusal.
    actual, _ = call(executor, model, **request)
    torch.testing.assert_close(actual['logits'], expected, atol=1e-6, rtol=1e-5)
    executor.release_session_metadata('A')
    store.release_session('A')
    assert not executor._records and not store._entries


@pytest.mark.parametrize('extra', [{'layers': [1, 0]}, {'layers': [True]}, {'layers': []},
                                  {'score_ids': [[1]]}, {'score_ids': [False]}, {'score_ids': [1, 1]}])
def test_malformed_capture_contract_is_typed_refusal(extra):
    with pytest.raises(ContinuationError):
        validate_request({'schema': SCHEMA, 'op': 'capture_heads', 'layers': [0], 'role': 'recipient', **extra})
