"""Bounded CPU placement witnesses; no CUDA qualification is implied."""

from types import SimpleNamespace

import pytest
import torch

from djinn.server.persistent_state_store import StatePlacementPublicationError
from djinn.server.remote_tensor_residency import PlacementRefused
from djinn.server.remote_tensor_runtime import RemoteTensorRuntime, TensorSession
from djinn.server.session_manager import SessionManager


@pytest.fixture
def runtime():
    manager = SessionManager(vmu=None, monitor_interval_secs=60)
    result = RemoteTensorRuntime(manager, 'cpu', max_bytes=256, worker_capacity_bytes=64)
    yield result
    for record in tuple(result.sessions.values()):
        result.residency.release_record(record)
    result.sessions.clear()
    manager.close()


def record(runtime, key, storage, *, shared=False, count=8):
    value = torch.arange(count, dtype=torch.float32)
    owner = TensorSession(SimpleNamespace(), handles={'x': (storage, value),
        'view': (storage, value[1:])}, versions={storage: 0}, idle=True)
    runtime.sessions[key] = owner
    if shared:
        owner.shared.add(storage)
        if storage not in runtime.shared:
            runtime.shared[storage] = (value, set())
        else:
            value = runtime.shared[storage][0]
            owner.handles = {'x': (storage, value), 'view': (storage, value[1:])}
        runtime.shared[storage][1].add(id(owner.lease))
    return owner


def park(runtime, owner):
    return runtime.residency.prepare(owner, {'op': 'park'})


def test_restore_capacity_refuses_before_copy_then_exact_retry(runtime, monkeypatch):
    a = record(runtime, 'a', 'a')
    park(runtime, a)
    record(runtime, 'b', 'b', count=16)
    store = runtime.residency.store
    copies = []
    copy = store._copy_to_device
    monkeypatch.setattr(store, '_copy_to_device', lambda source: (copies.append(source), copy(source))[1])
    with pytest.raises(PlacementRefused, match='worker quota'):
        runtime.residency.restore('a')
    assert not copies
    assert store.stats()['host_reserved_bytes'] == 32
    runtime.sessions.pop('b')
    runtime.residency.restore('a')
    assert len(copies) == 1
    assert runtime.resident_bytes() == 32
    assert a.handles['x'][1].untyped_storage()._cdata == a.handles['view'][1].untyped_storage()._cdata


def test_positive_delta_counts_stale_alias_overlap(runtime):
    a = record(runtime, 'a', 'a')
    store = runtime.residency.store
    value = a.handles['x'][1]
    store._adopt_completed_backing(state_id='a', session_id='a', tensor=value)
    with pytest.raises(StatePlacementPublicationError):
        store._park_adopted_backing(state_id='a', session_id='a',
            install_placement=lambda: (_ for _ in ()).throw(MemoryError('cut')))
    runtime.worker_capacity_bytes = 32
    with pytest.raises(PlacementRefused):
        runtime.residency.restore('a')
    assert a.handles['x'][1] is value
    assert store.stats()['parked_bytes'] == 32


def test_resident_zero_delta_rebind_above_cap_without_copy(runtime, monkeypatch):
    a = record(runtime, 'a', 'a')
    store = runtime.residency.store
    store._adopt_completed_backing(state_id='a', session_id='a', tensor=a.handles['x'][1])
    a.handles = {'x': ('a', torch.empty(8, device='meta'))}
    runtime.worker_capacity_bytes = 0
    monkeypatch.setattr(store, '_copy_to_device', lambda _: pytest.fail('zero delta copied'))
    runtime.residency.restore('a')
    assert torch.equal(a.handles['x'][1], torch.arange(8.))
    assert not store.has_retained_backing()


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('partial', [False, True])
def test_parked_retry_is_metadata_only_without_second_host_charge(runtime, monkeypatch, shared, partial):
    a = record(runtime, 'a', 'a', shared=shared)
    b = record(runtime, 'b', 'a', shared=True) if shared else None
    residency = runtime.residency
    original = residency._prepare_rebind

    def fault(storage, flat, *, parked):
        install = original(storage, flat, parked=parked)
        def interrupted():
            if partial:
                # Exact first-owner publication cut, before remaining owners/shared/membership.
                a.handles = {h: (sid, flat.as_strided(v.shape, v.stride(), v.storage_offset()))
                             for h, (sid, v) in a.handles.items()}
            raise MemoryError('alias publication cut')
        return interrupted

    monkeypatch.setattr(residency, '_prepare_rebind', fault)
    with pytest.raises(StatePlacementPublicationError):
        park(runtime, a)
    monkeypatch.setattr(residency, '_prepare_rebind', original)
    store = residency.store
    entry = store._entries['a']
    host = entry.host_tensor
    before = (entry.parks, entry.restores, entry.version, entry.last_access,
              store.stats()['host_reserved_bytes'])
    for method in ('_copy_to_device', '_copy_to_host', '_adopt_completed_backing', '_reserve_host_bytes', '_adopt_host_reservation'):
        monkeypatch.setattr(store, method, lambda *a, **k: pytest.fail('metadata retry copied or charged'))
    assert residency.terminal_park_plan(a) == {}
    assert park(runtime, a)['moved_bytes'] == 0
    assert entry.host_tensor is host
    assert before == (entry.parks, entry.restores, entry.version, entry.last_access,
                      store.stats()['host_reserved_bytes'])
    assert 'a' in residency.parked
    assert all(v.device.type == 'meta' for _, v in a.handles.values())
    if b is not None:
        assert all(v.device.type == 'meta' for _, v in b.handles.values())
        assert runtime.shared['a'][0].device.type == 'meta'


@pytest.mark.parametrize('damage', ['draining', 'borrow', 'missing_host', 'residual_charge'])
def test_metadata_retry_refuses_damaged_authority(runtime, damage):
    a = record(runtime, 'a', 'a')
    park(runtime, a)
    store = runtime.residency.store
    entry = store._entries['a']
    old_host = entry.host_tensor
    if damage == 'draining':
        entry.draining = True
    elif damage == 'borrow':
        entry.active_borrows = 1
    elif damage == 'missing_host':
        entry.host_tensor = None
    else:
        entry.placement_host_reserved_bytes = 1
    try:
        with pytest.raises(RuntimeError):
            park(runtime, a)
        assert store.has_retained_backing('a')
        assert store.stats()['host_reserved_bytes'] == 32
    finally:
        entry.draining = False
        entry.active_borrows = 0
        entry.host_tensor = old_host
        entry.placement_host_reserved_bytes = 32


def test_partial_restore_progress_and_isolated_store_getter(runtime):
    a = record(runtime, 'a', 'a')
    b = record(runtime, 'b', 'b')
    park(runtime, a)
    park(runtime, b)
    store = runtime.residency.store
    assert all(key == entry.state_id == entry.session_id for key, entry in store._entries.items())
    runtime.worker_capacity_bytes = 32
    runtime.residency.restore('a')
    with pytest.raises(PlacementRefused):
        runtime.residency.restore('b')
    assert store.get_parked_size_bytes('a') == 0
    assert store.get_parked_size_bytes('b') == 32
    assert a.handles['x'][1].device.type == 'cpu'
    assert b.handles['x'][1].device.type == 'meta'


def test_metadata_retry_unknown_fence_preserves_host_and_charge(runtime):
    import djinn.server.completion_safe_launch as completion
    a = record(runtime, 'a', 'a')
    park(runtime, a)
    store = runtime.residency.store
    entry = store._entries['a']
    host = entry.host_tensor
    try:
        # Synthetic CPU protocol fault: no device work needs a recovery join.
        with pytest.raises(completion.GpuCompletionUnknown):
            completion.mark_gpu_completion_unknown(RuntimeError('synthetic unknown'), owners=(entry,))
        with pytest.raises(completion.GpuCompletionUnknown):
            park(runtime, a)
        assert entry.host_tensor is host
        assert store.stats()['host_reserved_bytes'] == 32
        assert store.has_retained_backing('a')
        assert completion._quarantine
    finally:
        with completion._fault_lock:
            completion._completion_fault = None
            completion._quarantine.clear()


def test_completed_host_reservation_is_not_transferred_again(runtime):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server.persistent_state_store import PersistentStateStore
    budget = HostMemoryBudget(64)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64, host_budget=budget)
    store._adopt_completed_backing(state_id='a', session_id='a', tensor=torch.arange(8.))
    lease = budget.reserve('phase', 'output', 64)
    try:
        with pytest.raises(StatePlacementPublicationError):
            store._park_adopted_backing(state_id='a', session_id='a', reservation_lease=lease,
                install_placement=lambda: (_ for _ in ()).throw(MemoryError('post-transfer install')))
        before = budget.snapshot()
        assert before['quota_reserved_bytes'] == before['pending_bytes'] == 32
        class NeverTransfer:
            def transfer_pending_to_quota(self, *args):
                pytest.fail('metadata repair transferred the output lease twice')
        store._park_adopted_backing(state_id='a', session_id='a',
            reservation_lease=NeverTransfer(), install_placement=lambda: None)
        assert budget.snapshot() == before
        assert store._entries['a'].parks == 1
    finally:
        store.release(state_id='a', session_id='a')
        lease.release()
    assert budget.snapshot()['reserved_bytes'] == 0

