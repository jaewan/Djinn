"""Shared admission for store-owned export payloads and retry evidence."""
import hashlib
import inspect
import json
import threading

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget, HostMemoryRejected
from djinn.server.persistent_state_store import PersistentStateStore, StateNotFound
from djinn.server import state_transfer


def parked_store(budget, size=32):
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1 << 20, host_budget=budget)
    store.persist(state_id='a', session_id='s', tensor=torch.ones(size, dtype=torch.uint8))
    assert store.park_session('s')['moved_bytes'] == size
    return store


def test_shared_export_limit_refuses_before_snapshot_and_unfreezes(monkeypatch):
    budget = HostMemoryBudget(32)
    store = parked_store(budget)
    monkeypatch.setattr(torch.Tensor, 'clone', lambda *a, **kw: pytest.fail('snapshot allocated before admission'))
    with pytest.raises(HostMemoryRejected):
        store.export_session('s', 1)
    assert not store._prepared_export_sessions
    assert store.stats()['export_reserved_bytes'] == 0
    assert budget.snapshot()['reserved_bytes'] == 32
    assert budget.snapshot()['peak_reserved_bytes'] == 32


def test_export_peak_shrinks_to_store_owned_payload_and_abort_releases():
    budget = HostMemoryBudget(128)
    store = parked_store(budget)
    bundle = store.export_session('s', 1)
    observed = budget.snapshot()
    assert observed['peak_reserved_bytes'] == 128  # old parked state + 3x export payload
    assert observed['reserved_bytes'] == 64
    assert observed['categories']['state_export']['quota_reserved_bytes'] == 32
    with pytest.raises(HostMemoryRejected):
        budget.reserve('other-model', 'model_swap', 65)
    store.abort_export('s', 1, bundle.digest)
    assert budget.snapshot()['reserved_bytes'] == 32
    store.release_session('s')
    assert budget.snapshot()['reserved_bytes'] == 0
    # Caller-owned wire results survive dropping store ownership. They are
    # explicitly outside this store's quota and remain covered by the RSS guard.
    assert len(bundle.payload) == 32


def test_failed_export_releases_common_pending_reservation(monkeypatch):
    budget = HostMemoryBudget(128)
    store = parked_store(budget)
    def fail(*args):
        assert budget.snapshot()['reserved_bytes'] == 128
        raise RuntimeError('injected encoder failure')
    monkeypatch.setattr(state_transfer, 'encode_bundle', fail)
    with pytest.raises(RuntimeError, match='encoder failure'):
        store.export_session('s', 1)
    assert budget.snapshot()['reserved_bytes'] == 32
    assert store.stats()['export_reserved_bytes'] == 0
    assert not store._prepared_export_sessions


def test_pending_export_keeps_shared_charge_across_session_close(monkeypatch):
    budget = HostMemoryBudget(128)
    store = parked_store(budget)
    started, resume = threading.Event(), threading.Event()
    original = state_transfer.encode_bundle
    def encode(*args):
        started.set()
        assert resume.wait(3)
        return original(*args)
    monkeypatch.setattr(state_transfer, 'encode_bundle', encode)
    errors = []
    def produce():
        try:
            store.export_session('s', 1)
        except StateNotFound as exc:
            errors.append(str(exc))
    thread = threading.Thread(target=produce)
    thread.start()
    try:
        assert started.wait(2)
        store.release_session('s')
        assert budget.snapshot()['reserved_bytes'] == 96
        assert store.stats()['export_reserved_bytes'] == 96
        with pytest.raises(HostMemoryRejected):
            budget.reserve('other', 'staging', 33)
    finally:
        resume.set()
        thread.join(3)
    assert not thread.is_alive() and errors
    assert budget.snapshot()['reserved_bytes'] == 0
    assert store.stats()['export_reserved_bytes'] == 0


def test_shared_receipt_refusal_is_effect_free_and_replay_has_one_charge():
    budget = HostMemoryBudget(16384)
    store = PersistentStateStore(device='cpu', host_budget=budget)
    store.persist(state_id='a', session_id='s', tensor=torch.tensor([1.]))
    other = budget.reserve('weight-loader', 'loader', 16000)
    request = dict(session_id='s', updates={'a': (0, torch.tensor([2.]))},
                   transition_id='t', transition_digest='d')
    with pytest.raises(HostMemoryRejected):
        store.compare_and_swap_many(**request)
    assert store.read_versioned(state_id='a', session_id='s')[1] == 0
    assert store.stats()['receipt_bytes'] == 0
    assert budget.snapshot()['reserved_bytes'] == 16000
    other.release()
    store.compare_and_swap_many(**request)
    charge = store.stats()['receipt_bytes']
    assert charge > 0 and budget.snapshot()['reserved_bytes'] == charge
    assert budget.snapshot()['categories']['state_receipts']['quota_reserved_bytes'] == charge
    assert store.compare_and_swap_many(**request)['replayed']
    assert budget.snapshot()['reserved_bytes'] == charge
    store.release_session('s')
    assert budget.snapshot()['reserved_bytes'] == 0


def test_export_commit_transfers_to_retry_quota_and_cleanup_releases():
    budget = HostMemoryBudget(16384)
    store = parked_store(budget)
    bundle = store.export_session('s', 1)
    store.commit_export('s', 1, bundle.digest)
    assert not store.has_session_entries('s')
    charge = store.stats()['receipt_bytes']
    assert charge > 0 and budget.snapshot()['reserved_bytes'] == charge
    assert store.stats()['export_reserved_bytes'] == 0
    assert store.commit_export('s', 1, bundle.digest)['replayed']
    assert budget.snapshot()['reserved_bytes'] == charge
    store.release_session('s')
    assert budget.snapshot()['reserved_bytes'] == 0


def test_export_commit_shared_refusal_preserves_abort_and_original():
    budget = HostMemoryBudget(128)
    store = parked_store(budget)
    bundle = store.export_session('s', 1)
    with pytest.raises(HostMemoryRejected):
        store.commit_export('s', 1, bundle.digest)
    assert not store._entries['a'].draining
    assert store.stats()['receipt_bytes'] == 0
    assert budget.snapshot()['reserved_bytes'] == 64
    store.abort_export('s', 1, bundle.digest)
    assert budget.snapshot()['reserved_bytes'] == 32
    assert store.read(state_id='a', session_id='s').sum().item() == 32


def test_export_commit_completion_failure_rolls_back_common_receipt(monkeypatch):
    budget = HostMemoryBudget(16384)
    store = parked_store(budget)
    bundle = store.export_session('s', 1)
    def fail(entry):
        assert budget.snapshot()['reserved_bytes'] > 64
        raise RuntimeError('injected drain failure')
    monkeypatch.setattr(store, '_drain_borrows_locked', fail)
    with pytest.raises(RuntimeError, match='drain failure'):
        store.commit_export('s', 1, bundle.digest)
    assert store.stats()['receipt_bytes'] == 0
    assert budget.snapshot()['reserved_bytes'] == 64
    assert not store._entries['a'].draining


def test_import_receipt_shared_admission_and_cleanup():
    source = PersistentStateStore(device='cpu', host_budget=HostMemoryBudget())
    source.persist(state_id='a', session_id='s', tensor=torch.tensor([1.]))
    bundle = source.export_session('s', 1)
    budget = HostMemoryBudget(0)
    target = PersistentStateStore(device='cpu', host_budget=budget)
    with pytest.raises(HostMemoryRejected):
        target.import_session(bundle)
    assert target.inventory() == [] and target.stats()['receipt_bytes'] == 0
    assert budget.snapshot()['reserved_bytes'] == 0
    target = PersistentStateStore(device='cpu', host_budget=HostMemoryBudget(16384))
    target.import_session(bundle)
    assert target.has_session_entries('s')
    charge = target.stats()['receipt_bytes']
    assert target._host_budget.snapshot()['reserved_bytes'] == charge > 0
    assert target.import_session(bundle)['replayed']
    assert target._host_budget.snapshot()['reserved_bytes'] == charge
    target.release_session('s')
    assert not target.has_session_entries('s')
    assert target._host_budget.snapshot()['reserved_bytes'] == 0


def test_import_publication_failure_rolls_back_common_receipt():
    source = PersistentStateStore(device='cpu', host_budget=HostMemoryBudget())
    source.persist(state_id='a', session_id='s', tensor=torch.tensor([1.]))
    bundle = source.export_session('s', 1)
    budget = HostMemoryBudget(16384)
    target = PersistentStateStore(device='cpu', host_budget=budget)
    class FailedPublication(dict):
        def update(self, value):
            assert budget.snapshot()['reserved_bytes'] > 0
            super().update(value)
            raise RuntimeError('injected partial dictionary publication')
    target._entries = FailedPublication()
    with pytest.raises(RuntimeError, match='partial dictionary publication'):
        target.import_session(bundle)
    assert not target.has_session_entries('s')
    assert target.inventory() == [] and target.stats()['receipt_bytes'] == 0
    assert budget.snapshot()['reserved_bytes'] == 0


def test_one_sessions_placement_and_cleanup_only_visit_its_entries():
    store = PersistentStateStore(device='cpu', host_budget=HostMemoryBudget(16384))
    tensor = torch.tensor([1.0])
    store.persist(session_id='bob', state_id='bob-x', tensor=tensor)
    store.persist(session_id='alice', state_id='alice-b', tensor=tensor)
    store.create_capture_bank('alice', [('alice-a', 'a', tensor, False)])
    store.persist(session_id='alice', state_id='alice-a', tensor=tensor, expected_version=0)

    class NoGlobalScan(dict):
        def values(self):
            pytest.fail("a session lookup scanned unrelated tenants")

    store._entries = NoGlobalScan(store._entries)
    assert [entry.state_id for entry in store._session_entries('alice')] == ['alice-a', 'alice-b']
    store.park_session('alice')
    assert store.session_stats('alice')['parked_states'] == 2
    assert store.session_stats('bob')['resident_states'] == 1
    store.restore_session('alice')
    assert store.release(state_id='alice-b', session_id='alice')
    assert store.has_session_entries('alice')
    assert store.release_session('alice') == 1
    assert not store.has_session_entries('alice')
    assert store.has_session_entries('bob')


def test_encoder_releases_last_raw_and_preserves_exact_wire_digest(monkeypatch):
    states = [state_transfer.TransferState('b', None, torch.tensor([1., 2.])),
              state_transfer.TransferState('a', 'first', torch.tensor([3], dtype=torch.int64))]
    original_sha256 = hashlib.sha256
    observed = []
    def hash_observer(data=b''):
        caller = inspect.currentframe().f_back
        if caller.f_code is state_transfer.encode_bundle.__code__ and 'canonical' in caller.f_locals:
            assert 'raw' not in caller.f_locals
            assert data == caller.f_locals['canonical']
            observed.append(True)
        return original_sha256(data)
    monkeypatch.setattr(state_transfer.hashlib, 'sha256', hash_observer)
    bundle = state_transfer.encode_bundle('s', 1, states)
    assert observed == [True]
    expected_payload = (torch.tensor([3], dtype=torch.int64).numpy().tobytes()
                        + torch.tensor([1., 2.]).numpy().tobytes())
    assert bundle.payload == expected_payload
    canonical = json.dumps(dict(schema=state_transfer.STATE_TRANSFER_SCHEMA, session_id='s',
        epoch=1, states=list(bundle.manifest)), sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    assert bundle.digest == original_sha256(canonical + expected_payload).hexdigest()
    decoded = state_transfer.decode_bundle(session_id='s', epoch=1, manifest=list(bundle.manifest),
        payload=bundle.payload, digest=bundle.digest)
    assert [item.state_id for item in decoded] == ['a', 'b']
    assert torch.equal(decoded[0].tensor, states[1].tensor)
    assert torch.equal(decoded[1].tensor, states[0].tensor)
