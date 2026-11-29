"""CPU controls for the common KV/activation publication contract.

These check metadata identity/ownership and actual continuation integration;
they do not establish CUDA stream completion or performance.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from djinn.server.state_publication import (
    CompletedState, StateCompletion, StateIdentity, StatePublicationConflict,
    independently_owned_state, state_overlaps_vmu,
)
from djinn.server.persistent_state_store import PersistentStateStore


def test_receipt_binds_exact_manager_instance_version_and_tensor_generation():
    identity = StateIdentity(object(), 'owner', object(), 3, object(), 7)
    value = (torch.arange(4.),)
    receipt = CompletedState.capture(identity, value, owner=value,
                                     completion=StateCompletion.cpu())
    receipt.validate(identity, value, 'cpu')
    for wrong in (replace(identity, manager=object()),
                  replace(identity, instance=object()),
                  replace(identity, session_id='other'),
                  replace(identity, version=4), replace(identity, lease=object()),
                  replace(identity, epoch=8)):
        with pytest.raises(StatePublicationConflict):
            receipt.validate(wrong, value, 'cpu')
    with pytest.raises(StatePublicationConflict):
        receipt.validate(identity, (value[0].clone(),), 'cpu')
    value[0].add_(1)
    with pytest.raises(StatePublicationConflict, match='changed'):
        receipt.validate(identity, value, 'cpu')


def test_owned_backing_rejects_vmu_views_and_unknown_custom_trees():
    arena = torch.arange(16.)
    vmu = SimpleNamespace(text_segment=SimpleNamespace(buffer=arena),
                          data_segment=SimpleNamespace(buffer=None),
                          stack_segment=SimpleNamespace(buffer=None))
    assert not independently_owned_state((arena[4:8],), 'cpu', vmu)
    assert state_overlaps_vmu((arena[4:8],), vmu) is True
    assert independently_owned_state((arena[4:8].clone(),), 'cpu', vmu)
    assert state_overlaps_vmu((arena[4:8].clone(),), vmu) is False
    assert not independently_owned_state(SimpleNamespace(value=arena.clone()), 'cpu', vmu)
    assert state_overlaps_vmu(SimpleNamespace(value=arena.clone()), vmu) is None
    assert not independently_owned_state([], 'cpu', vmu)


def test_receipt_also_binds_container_structure():
    identity = StateIdentity(object(), 'owner', object(), 0)
    value = {'key': torch.ones(2)}
    receipt = CompletedState.capture(identity, value, owner=value,
                                     completion=StateCompletion.cpu())
    value['renamed'] = value.pop('key')
    with pytest.raises(StatePublicationConflict, match='changed'):
        receipt.validate(identity, value, 'cpu')


def test_completion_has_no_boolean_or_unrecorded_cpu_event_escape():
    with pytest.raises(ValueError):
        StateCompletion('cpu', event=SimpleNamespace(query=lambda: True))
    with pytest.raises(TypeError):
        StateCompletion.from_event(True, 'cpu')


def test_store_completed_publication_preserves_version_and_rejects_replacement():
    store = PersistentStateStore(device='cpu', host_capacity_bytes=4096)
    try:
        entry = store.persist(state_id='a', session_id='owner', tensor=torch.arange(8.))
        prepared = store.prepare_completed_publication(state_id='a', session_id='owner')
        receipt = store.complete_prepared_publication(prepared, StateCompletion.cpu())
        assert receipt.identity.instance is entry
        assert receipt.payload is entry.device_tensor
        assert entry.version == 0
        store.persist(state_id='a', session_id='owner', tensor=torch.zeros(8))
        with pytest.raises(StatePublicationConflict, match='identity/version'):
            store.complete_prepared_publication(prepared, StateCompletion.cpu())
    finally:
        store.release_session('owner')


def test_activation_preparation_cannot_adopt_recreated_lease():
    from djinn.server.session_manager import SessionManager
    manager = SessionManager(vmu=None, heartbeat_timeout_secs=600,
                             monitor_interval_secs=60)
    store = PersistentStateStore(device='cpu', session_manager=manager,
                                 host_capacity_bytes=4096)
    try:
        store.persist(state_id='a', session_id='owner', tensor=torch.ones(4))
        prepared = store.prepare_completed_publication(state_id='a', session_id='owner')
        old = manager.sessions['owner']
        # Deterministic adversarial identity substitution: leave the old store
        # entry intact, as if a delayed cleanup callback has not run yet.
        from copy import copy
        with manager.lock:
            manager.sessions['owner'] = copy(old)
        with pytest.raises(RuntimeError, match='incarnation'):
            store.complete_prepared_publication(prepared, StateCompletion.cpu())
    finally:
        store.release_session('owner')
        manager.close()


@pytest.mark.parametrize('heads', [False, True])
def test_real_continuation_capture_consumes_common_receipts_and_drops_pending_owners(monkeypatch, heads):
    from transformers import GPT2Config, GPT2LMHeadModel
    from djinn.server.continuation_contract import SCHEMA
    from djinn.server.continuation_executor import ContinuationExecutor
    config = GPT2Config(vocab_size=32, n_positions=16, n_embd=16, n_layer=2,
                        n_head=2, resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.)
    config._attn_implementation = 'eager'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        model = GPT2LMHeadModel(config).eval()
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    receipts = []
    complete = store.complete_prepared_publication
    def observe(prepared, completion):
        receipt = complete(prepared, completion)
        receipts.append((receipt.identity.kind, receipt.identity.version))
        return receipt
    monkeypatch.setattr(store, 'complete_prepared_publication', observe)
    request = ({'op': 'capture_heads', 'layers': [0], 'role': 'recipient'} if heads else
               {'op': 'capture', 'cut': 0, 'role': 'recipient'})
    try:
        _, meta = executor.execute(model, {'input_ids': torch.tensor([[1, 3, 5]])},
            owner='owner', fingerprint='tiny', request={'schema': SCHEMA, **request})
        record = executor._records[meta['handle']['id']]
        assert receipts and len(receipts) == len(record.versions)
        assert all(kind == 'activation' for kind, _ in receipts)
        assert record.publication_complete and not record.pending_publication
        store.park_session('owner')
        assert all(entry.device_tensor is None for entry in store._entries.values())
    finally:
        executor.release_session_metadata('owner')
        store.release_session('owner')
