"""Owner observations are nonblocking, physical, qualified, and read-only."""
import gc
import threading
import time
from types import SimpleNamespace
import weakref

import pytest
import torch

from djinn.server.resource_report import ResourceReporter, inventory_totals, physical_backing_id
from djinn.server.persistent_state_store import PersistentStateStore
from tests.test_owner_resource_inventory import isolated as owner_inventory_environment


@pytest.fixture
def reporter(monkeypatch, owner_inventory_environment):
    import djinn.server.persistent_state_store as state
    import djinn.server.model_cache_v23 as models
    monkeypatch.setattr(state, 'peek_persistent_state_store', lambda: None)
    monkeypatch.setattr(models, '_global_cache', None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    return ResourceReporter('inventory-worker')


def sample(reporter):
    return reporter.sample(SimpleNamespace(_pending_tasks={}))


def row(tensor, *, parked=False, busy=False, reclaimable=0):
    size = tensor.untyped_storage().nbytes()
    return dict(physical_id=physical_backing_id(tensor), storage_ids=['state'],
                device=str(tensor.device), physical_bytes=size,
                residency='parked' if parked else 'resident', resident_bytes=0 if parked else size,
                parked_bytes=size if parked else 0, pinned_host_bytes=0, pageable_host_bytes=size,
                logical_view_bytes=tensor.numel() * tensor.element_size(), busy=busy,
                reclaimable_bytes=reclaimable)


def provider(rows, complete=True):
    return dict(schema='djinn.owner-inventory/1', complete=complete, busy=not complete,
                storages=rows, totals=inventory_totals(rows) if complete else None)


def test_physical_duplicates_count_once_and_busy_owner_vetoes_reclamation(reporter):
    backing = torch.ones(8)
    first = row(backing, reclaimable=32)
    second = row(backing.view(2, 4), busy=True, reclaimable=32)
    reporter.register_provider('first', lambda: provider([first]))
    reporter.register_provider('second', lambda: provider([second]))
    report = sample(reporter)
    inventory = report['storage_inventory']
    assert inventory['totals']['physical_storages'] == 1
    assert inventory['totals']['physical_bytes'] == 32
    assert inventory['totals']['resident_bytes'] == 32
    assert inventory['totals']['pageable_host_bytes'] == 32
    assert inventory['totals']['reclaimable_bytes'] == 0
    assert set(inventory['storages'][0]['providers']) == {'first', 'second'}
    assert report['pinned_host']['used_bytes'] == 0
    assert report['pinned_host']['capacity_bytes'] is None
    assert report['pinned_host']['free_bytes'] is None


def test_busy_missing_provider_is_unknown_not_empty(reporter):
    reporter.register_provider('busy', lambda: dict(complete=False, busy=True, storages=[], totals=None))
    result = sample(reporter)['storage_inventory']
    assert not result['complete'] and result['totals'] is None
    assert result['observed_totals']['physical_storages'] == 0
    assert not result['providers']['busy']['complete']


def test_provider_callback_can_register_without_registry_lock_deadlock(reporter):
    def callback():
        reporter.register_provider('later', lambda: provider([]))
        return provider([])
    reporter.register_provider('callback', callback)
    assert sample(reporter)['storage_inventory']['complete']
    assert 'later' in sample(reporter)['storage_inventory']['providers']


def test_observer_does_not_retain_storage_owner(reporter):
    class Owner:
        def inventory(self):
            return provider([])
    owner = Owner()
    reference = weakref.ref(owner)
    reporter.register_provider('temporary', owner.inventory)
    del owner
    gc.collect()
    assert reference() is None
    result = sample(reporter)['storage_inventory']
    assert not result['complete']
    assert result['providers']['temporary']['totals'] is None


def test_store_pages_are_reported_as_pageable_and_keep_legacy_metadata(reporter, monkeypatch):
    import djinn.server.persistent_state_store as state
    store = PersistentStateStore(device='cpu', session_manager=None)
    try:
        store.persist(state_id='private', session_id='tenant', name='example', tensor=torch.ones(8))
        store.park_session('tenant')
        monkeypatch.setattr(state, 'peek_persistent_state_store', lambda: store)
        report = sample(reporter)
        assert report['storage_inventory']['totals']['parked_bytes'] == 32
        assert report['pageable_host']['used_bytes'] == 32
        assert report['pinned_host']['used_bytes'] == 0
        assert report['private_states'][0]['state_id'] == 'private'
        assert 'tensor' not in report['private_states'][0]
        assert report['hbm']['reclaimable_bytes'] == 0
    finally:
        store.release_session('tenant')


def test_busy_store_entry_returns_without_waiting(reporter, monkeypatch):
    import djinn.server.persistent_state_store as state
    store = PersistentStateStore(device='cpu', session_manager=None)
    store.persist(state_id='private', session_id='tenant', name=None, tensor=torch.ones(8))
    monkeypatch.setattr(state, 'peek_persistent_state_store', lambda: store)
    entered, release = threading.Event(), threading.Event()

    def hold_entry():
        with store._entries['private'].lock:
            entered.set()
            release.wait(3)

    thread = threading.Thread(target=hold_entry)
    thread.start()
    try:
        assert entered.wait(1)
        start = time.monotonic()
        result = sample(reporter)['storage_inventory']
        assert time.monotonic() - start < .5
        assert not result['complete'] and result['totals'] is None
        assert result['providers']['persistent_state']['reason'] == 'entry_transition_busy'
    finally:
        release.set()
        thread.join(2)
        store.release_session('tenant')


def test_pending_borrow_is_busy_without_querying_cuda(reporter):
    class Event:
        def query(self):
            pytest.fail('resource observation must not query completion')
        def synchronize(self):
            pytest.fail('resource observation must not fence')
    store = PersistentStateStore(device='cpu', session_manager=None)
    store.persist(state_id='private', session_id='tenant', name=None, tensor=torch.ones(8))
    entry = store._entries['private']
    entry.pending_borrow_events.append(Event())
    try:
        result = store.resource_inventory()
        assert result['complete'] and result['busy']
        assert result['storages'][0]['busy']
        assert result['storages'][0]['reclaimable_bytes'] == 0
    finally:
        entry.pending_borrow_events.clear()
        store.release_session('tenant')


def test_absent_store_report_does_not_construct_owner(reporter, monkeypatch):
    import djinn.server.persistent_state_store as state
    monkeypatch.setattr(state, 'get_persistent_state_store', lambda: pytest.fail('constructed store'))
    assert sample(reporter)['storage_inventory']['providers']['persistent_state']['initialized'] is False


def test_malformed_provider_cannot_leave_partial_reclaimability(reporter):
    backing = torch.ones(8)
    candidate = row(backing, reclaimable=32)
    candidate.update(device='cuda:0', pinned_host_bytes=0, pageable_host_bytes=0)
    reporter.register_provider('malformed', lambda: provider([candidate, {'physical_id': ''}]))
    result = sample(reporter)
    assert not result['storage_inventory']['complete']
    assert result['storage_inventory']['storages'] == []
    assert result['hbm']['reclaimable_bytes'] == 0


def test_cross_provider_logical_metrics_are_explicitly_unknown(reporter):
    tensor = torch.ones(8)
    reporter.register_provider('a', lambda: provider([row(tensor)]))
    reporter.register_provider('b', lambda: provider([row(tensor)]))
    result = sample(reporter)['storage_inventory']
    assert result['complete']
    assert not result['logical_metrics_complete']
    assert result['totals']['physical_storages'] == 1
    assert result['totals']['logical_view_bytes'] is None
    assert result['storages'][0]['owners'] is None


def test_unknown_completion_marks_persistent_backing_busy(monkeypatch):
    import djinn.server.completion_safe_launch as completion
    store = PersistentStateStore(device='cpu', session_manager=None)
    store.persist(state_id='state', session_id='tenant', name=None, tensor=torch.ones(8))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(completion, '_completion_fault', RuntimeError('unknown completion'))
            report = store.resource_inventory()
            assert report['complete'] and report['busy']
            assert report['storages'][0]['busy']
            assert report['storages'][0]['reclaimable_bytes'] == 0
    finally:
        store.release_session('tenant')


@pytest.mark.parametrize('failure', ['availability', 'driver', 'allocator'])
def test_failed_hbm_observation_is_explicitly_unknown(reporter, monkeypatch, failure):
    def fail(*args):
        raise RuntimeError('injected ' + failure + ' query failure')
    monkeypatch.setattr(torch.cuda, 'is_available', fail if failure == 'availability' else lambda: True)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', fail if failure == 'driver' else lambda device: (100, 200))
    monkeypatch.setattr(torch.cuda, 'memory_allocated', fail if failure == 'allocator' else lambda device: 50)
    result = sample(reporter)['hbm']
    assert result['available'] is (None if failure == 'availability' else True)
    assert result['known'] is False
    assert result['error']['type'] == 'RuntimeError'
    assert failure in result['error']['message']
    assert (result['free_bytes'], result['total_bytes'], result['allocated_bytes']) == (0, 0, 0)


def test_successful_hbm_observation_is_qualified(reporter, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (100, 200))
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda device: 50)
    result = sample(reporter)['hbm']
    assert result['available'] is True and result['known'] is True
    assert result['error'] is None
    assert (result['free_bytes'], result['total_bytes'], result['allocated_bytes']) == (100, 200, 50)


def test_no_available_cuda_is_not_a_driver_error(reporter):
    result = sample(reporter)['hbm']
    assert result['available'] is False and result['known'] is False
    assert result['error'] is None


@pytest.mark.parametrize('mismatch', ['replaced_lease', 'publication_epoch', 'missing_lease'])
def test_store_inventory_requires_exact_publication_lease_and_epoch(mismatch):
    from dataclasses import replace
    from djinn.server.session_manager import SessionManager
    manager = SessionManager(vmu=None, monitor_interval_secs=60)
    store = PersistentStateStore(device='cpu', session_manager=manager)
    try:
        manager.create_session(session_id='tenant')
        lease = manager.sessions['tenant']
        lease.epoch = 1
        store.persist(state_id='state', session_id='tenant', name=None, tensor=torch.ones(8))
        entry = store._entries['state']
        entry.publication_lease = lease
        entry.publication_epoch = 1
        assert store.resource_inventory()['busy'] is False
        if mismatch == 'replaced_lease':
            manager.sessions['tenant'] = replace(lease)
        elif mismatch == 'publication_epoch':
            entry.publication_epoch = 2
        else:
            manager.sessions.pop('tenant')
        report = store.resource_inventory()
        assert report['complete'] and report['busy']
        assert report['storages'][0]['busy']
        assert report['storages'][0]['reclaimable_bytes'] == 0
    finally:
        # These are deliberately inconsistent metadata fixtures, with CPU-only
        # backing. Restore exact identity before normal owner cleanup.
        manager.sessions['tenant'] = lease
        entry.publication_epoch = 1
        store.release_session('tenant')
        manager.cleanup_all()
        manager.close()


@pytest.mark.parametrize('unavailable', ['exception', 'incomplete'])
def test_unavailable_provider_vetoes_aggregate_reclamation(reporter, unavailable):
    candidate = row(torch.ones(8), reclaimable=32)
    candidate.update(device='cuda:0', pinned_host_bytes=0, pageable_host_bytes=0)
    reporter.register_provider('known', lambda: provider([candidate]))
    def missing():
        if unavailable == 'exception':
            raise RuntimeError('owner unavailable')
        return provider([], complete=False)
    reporter.register_provider('unknown', missing)
    report = sample(reporter)
    inventory = report['storage_inventory']
    assert not inventory['complete'] and inventory['totals'] is None
    assert inventory['observed_totals']['resident_bytes'] == 32
    assert inventory['observed_totals']['reclaimable_bytes'] == 0
    assert inventory['storages'][0]['reclaimable_bytes'] == 0
    assert report['hbm']['reclaimable_bytes'] == 0
    assert inventory['providers']['known']['storages'][0]['reclaimable_bytes'] == 32


def test_malformed_merge_metadata_cannot_leave_a_provider_prefix(reporter):
    candidate = row(torch.ones(8), reclaimable=32)
    candidate.update(device='cuda:0', pinned_host_bytes=0, pageable_host_bytes=0)
    malformed = dict(candidate, storage_ids=[{}])
    reporter.register_provider('malformed', lambda: provider([candidate, malformed]))
    inventory = sample(reporter)['storage_inventory']
    assert not inventory['complete']
    assert inventory['storages'] == []
    assert inventory['observed_totals']['resident_bytes'] == 0
