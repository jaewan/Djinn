"""Real placement paths at allocation, publication and cleanup failure cuts."""

import asyncio

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget
from djinn.core.remote_tensor_contract import SCHEMA
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.server.persistent_state_store import PersistentStateStore, Residency
from tests.test_remote_tensor_rpc import worker  # noqa: F401


class SnapshotFault(dict):
    def __iter__(self):
        return super().__iter__()

    def keys(self):
        raise MemoryError('injected alias-table allocation')


def direct(worker, session, op, **fields):
    request = dict(schema=SCHEMA, session_id=session.session_id, epoch=session.epoch,
                   sequence=session._sequence, op=op, **session._credentials, **fields)
    session._sequence += 1
    return asyncio.run_coroutine_threadsafe(
        worker.runtime.handle(request), worker.transport._loop).result(timeout=5)


@pytest.mark.parametrize('direction', ['park', 'restore'])
@pytest.mark.parametrize('shared', [False, True])
def test_alias_allocation_failure_preserves_prior_placement_and_cleanup(worker, direction, shared):
    first = RemoteTensorSession(worker.address)
    second = RemoteTensorSession(worker.address)
    try:
        x = first.tensor(torch.arange(12.).reshape(3, 4), immutable=shared)
        view = x.t()
        other = second.tensor(torch.arange(12.).reshape(3, 4), immutable=shared)
        if direction == 'restore':
            first.park()
            if shared:
                second.park()
        elif shared:
            first.park()  # shared backing remains resident until the other owner idles
        # The second shared owner fails after the first owner's candidate table
        # was built. No candidate table may have become live at that point.
        target = second if shared else first
        record = worker.runtime.sessions[target.session_id]
        record.handles = SnapshotFault(record.handles)
        before_tables = {sid: owner.handles for sid, owner in worker.runtime.sessions.items()}
        result = direct(worker, second if shared and direction == 'park' else first, direction)
        assert result['status'] == 'error'
        assert 'alias-table allocation' in result['error']
        assert all(owner.handles is before_tables[sid]
                   for sid, owner in worker.runtime.sessions.items())
        stats = worker.runtime.residency.store.stats()
        if direction == 'park':
            assert stats['entries'] == stats['host_reserved_bytes'] == 0
        else:
            assert stats['parked_bytes'] == stats['host_reserved_bytes'] == 48
            assert stats['resident_bytes'] == 0
        record.handles = {h: value for h, value in record.handles.items()}
        assert torch.equal(view.materialize(), torch.arange(12.).reshape(3, 4).t())
        if shared:
            assert torch.equal(other.materialize(), torch.arange(12.).reshape(3, 4))
    finally:
        first.close()
        second.close()
    assert worker.runtime.residency.store.stats()['entries'] == 0
    assert worker.runtime.residency.store.stats()['host_reserved_bytes'] == 0


@pytest.mark.parametrize('direction', ['park', 'restore'])
@pytest.mark.parametrize('install_first', [False, True])
def test_unexpected_install_failure_keeps_actual_entry_and_recovers_without_value_replay(
        worker, monkeypatch, direction, install_first):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(8.))
        alias = x[2:6]
        if direction == 'restore':
            session.park()
        residency = worker.runtime.residency
        original = residency._prepare_rebind

        def fault(*args, **kwargs):
            install = original(*args, **kwargs)

            def interrupted():
                if install_first:
                    install()
                raise MemoryError('injected reference installation')
            return interrupted

        with monkeypatch.context() as patch:
            patch.setattr(residency, '_prepare_rebind', fault)
            result = direct(worker, session, direction)
        assert result['status'] == 'error'
        assert result['placement_state'] == 'unknown'
        assert residency.has_retained_backing()
        stats = session.stats()
        assert stats['unique_tensor_bytes'] >= 32
        assert stats['host_reserved_bytes'] == 32
        inventory = worker.runtime.inventory()
        if install_first:
            assert inventory['complete']
            assert inventory['totals']['physical_bytes'] == 32
            assert inventory['totals']['parked_bytes'] == (32 if direction == 'park' else 0)
        else:
            assert not inventory['complete']
            assert inventory['totals'] is None
            assert inventory['reason'] == 'placement_snapshot_changed'
        # This recovers placement from the existing entry. No value operation
        # is retried, and every alias must select the same authoritative value.
        assert torch.equal(alias.materialize(), torch.arange(8.)[2:6])
        assert torch.equal(x.materialize(), torch.arange(8.))
        assert not residency.has_retained_backing()
        assert session.stats()['host_reserved_bytes'] == 0
        assert worker.runtime.inventory()['complete']


def test_cleanup_keeps_record_until_actual_entry_retirement_succeeds(worker, monkeypatch):
    session = RemoteTensorSession(worker.address)
    session.tensor(torch.ones(4))
    session.park()
    record = worker.runtime.sessions[session.session_id]
    store = worker.runtime.residency.store
    original = store.release
    with monkeypatch.context() as patch:
        patch.setattr(store, 'release', lambda **kwargs: (_ for _ in ()).throw(
            RuntimeError('injected leaf retirement')))
        with pytest.raises(RuntimeError, match='leaf retirement'):
            worker.runtime.release_lease(record.lease)
        assert worker.runtime.sessions[session.session_id] is record
        assert store.stats()['entries'] == 1
        assert store.stats()['host_reserved_bytes'] == 16
    assert original is not None
    session.close()
    assert store.stats()['entries'] == store.stats()['host_reserved_bytes'] == 0


@pytest.mark.parametrize('direction', ['park', 'restore'])
def test_close_retires_entry_after_interrupted_install_without_recovery(worker, monkeypatch, direction):
    session = RemoteTensorSession(worker.address)
    session.tensor(torch.arange(4.))
    if direction == 'restore':
        session.park()
    residency = worker.runtime.residency
    with monkeypatch.context() as patch:
        patch.setattr(residency, '_prepare_rebind', lambda *args, **kwargs:
                      lambda: (_ for _ in ()).throw(MemoryError('interrupted install')))
        assert direct(worker, session, direction)['status'] == 'error'
    assert residency.store.stats()['entries'] == 1
    session.close()
    assert residency.store.stats()['entries'] == 0
    assert residency.store.stats()['host_reserved_bytes'] == 0
    assert not residency.parked


def test_shared_survivor_recovers_actual_backing_after_interrupted_park(worker, monkeypatch):
    first = RemoteTensorSession(worker.address)
    second = RemoteTensorSession(worker.address)
    try:
        first.tensor(torch.arange(4.), immutable=True)
        survivor = second.tensor(torch.arange(4.), immutable=True)
        first.park()
        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime.residency, '_prepare_rebind', lambda *args, **kwargs:
                          lambda: (_ for _ in ()).throw(MemoryError('interrupted shared install')))
            assert direct(worker, second, 'park')['status'] == 'error'
        first.close()
        assert worker.runtime.residency.store.stats()['host_reserved_bytes'] == 16
        assert torch.equal(survivor.materialize(), torch.arange(4.))
    finally:
        first.close()
        second.close()
    assert worker.runtime.residency.store.stats()['host_reserved_bytes'] == 0


def test_phase_restores_terminal_output_unused_by_nodes(worker):
    with RemoteTensorSession(worker.address) as session:
        changed = session.tensor(torch.ones(4))
        observed = session.tensor(torch.arange(8.))
        session.park()
        with session.phase(observed) as phase:
            changed.add_(2)
        assert torch.equal(phase.materialized, torch.arange(8.))
        assert torch.equal(changed.materialize(), torch.full((4,), 3.))


@pytest.mark.parametrize('after_effect', [False, True])
def test_leaf_quota_failure_keeps_entry_for_exact_retry(monkeypatch, after_effect):
    budget = HostMemoryBudget(64)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64, host_budget=budget)
    store._adopt_completed_backing(state_id='value', session_id='value', tensor=torch.ones(4))
    store._park_adopted_backing(state_id='value', session_id='value', install_placement=lambda: None)
    original = store._shared_host_quota.release

    def fail(nbytes):
        if after_effect:
            original(nbytes)
        raise MemoryError('quota retirement interrupted')

    with monkeypatch.context() as patch:
        patch.setattr(store._shared_host_quota, 'release', fail)
        with pytest.raises(MemoryError, match='quota retirement'):
            store.release(state_id='value', session_id='value')
    assert store.has_retained_backing('value')
    assert store.stats()['host_reserved_bytes'] == (0 if after_effect else 16)
    assert store.release(state_id='value', session_id='value')
    assert not store.has_retained_backing()
    assert budget.snapshot()['reserved_bytes'] == 0


def test_failed_copy_unknown_completion_retains_entry_and_charge(monkeypatch):
    import djinn.server.completion_safe_launch as completion

    budget = HostMemoryBudget(64)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64, host_budget=budget)
    store._adopt_completed_backing(state_id='value', session_id='value', tensor=torch.ones(4))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(store, '_copy_to_host', lambda value: (_ for _ in ()).throw(
                RuntimeError('synthetic copy failure before any device work')))
            # CPU-only fault protocol: no CUDA operation is issued. The fake
            # device selects the local failed-copy completion branch.
            patch.setattr(store, 'device', torch.device('cuda:0'))
            patch.setattr(torch.cuda, 'synchronize', lambda *args: (_ for _ in ()).throw(
                RuntimeError('synthetic unknown completion')))
            with pytest.raises(completion.GpuCompletionUnknown):
                store._park_adopted_backing(state_id='value', session_id='value',
                                           install_placement=lambda: None)
        assert store.has_retained_backing('value')
        assert store.stats()['resident_bytes'] == 16
        assert store.stats()['host_reserved_bytes'] == 16
        assert budget.snapshot()['reserved_bytes'] == 16
    finally:
        # Test-only recovery: the injected path issued no real device work.
        with completion._fault_lock:
            completion._completion_fault = None
            completion._quarantine.clear()
        store.release(state_id='value', session_id='value')
    assert budget.snapshot()['reserved_bytes'] == 0


def test_transfer_wrapper_failure_after_effect_reconciles_actual_quota():
    budget = HostMemoryBudget(64)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=64, host_budget=budget)
    store._adopt_completed_backing(state_id='value', session_id='value', tensor=torch.ones(4))
    lease = budget.reserve('phase', 'output', 64)

    class TransferFault:
        def transfer_pending_to_quota(self, account, nbytes):
            lease.transfer_pending_to_quota(account, nbytes)
            raise MemoryError('transfer observer failed after effect')

    with pytest.raises(MemoryError, match='after effect'):
        store._park_adopted_backing(state_id='value', session_id='value',
                                   install_placement=lambda: None, reservation_lease=TransferFault())
    assert store._entries['value'].residency is Residency.RESIDENT
    assert store.stats()['host_reserved_bytes'] == 0
    assert budget.snapshot()['quota_reserved_bytes'] == 0
    assert budget.snapshot()['pending_bytes'] == 48
    store.release(state_id='value', session_id='value')
    lease.release()
    assert budget.snapshot()['reserved_bytes'] == 0


def test_observer_failure_cannot_revoke_completed_move(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(4.))
        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime.residency.store, '_record',
                          lambda *args, **kwargs: (_ for _ in ()).throw(MemoryError('observer')))
            assert not session.park()['failed_storages']
            # Restore also releases its transient entry. Do not make the
            # separate release observer fail in this control.
        assert torch.equal(x.materialize(), torch.arange(4.))


def test_rebind_does_not_copy_unrelated_owner_tables(worker):
    with RemoteTensorSession(worker.address) as first, RemoteTensorSession(worker.address) as unrelated:
        x = first.tensor(torch.arange(4.))
        unrelated.tensor(torch.ones(4))
        record = worker.runtime.sessions[unrelated.session_id]
        class UnrelatedTraversalFault(dict):
            def values(self):
                raise AssertionError('unrelated handle inventory traversed')

        original = record.handles
        record.handles = UnrelatedTraversalFault(original)
        try:
            with worker.runtime.lock:
                # Exercise preparation alone: whole-worker diagnostic/budget
                # scans have a distinct contract from affected-owner rebinding.
                worker.runtime.residency._prepare_rebind(
                    x.storage_id, torch.empty(4, device='meta'), parked=True)
        finally:
            record.handles = original
        record.handles = SnapshotFault(record.handles)
        assert not first.park()['failed_storages']
        assert torch.equal(x.materialize(), torch.arange(4.))
        record.handles = {h: value for h, value in record.handles.items()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA qualification requires a device')
def test_cuda_placement_alias_fault_cuts():
    """Small actual CUDA copy/alias control; root owns GPU admission/launch."""
    from djinn.server.remote_tensor_runtime import RemoteTensorRuntime
    from djinn.server.session_manager import SessionManager

    async def scenario():
        manager = SessionManager(vmu=None, monitor_interval_secs=60)
        runtime = RemoteTensorRuntime(manager, 'cuda:0')
        base = dict(schema=SCHEMA, session_id='cuda-placement-repair', epoch=1)
        opened = await runtime.handle(dict(base, op='open'))
        credentials = {k: opened[k] for k in ('token', 'worker_epoch')}
        value = torch.arange(16.).reshape(4, 4)
        uploaded = await runtime.handle(dict(base, **credentials, op='upload', sequence=1,
                                            shape=[4, 4], data=value.numpy().tobytes()))
        assert uploaded['status'] == 'success'
        record = runtime.sessions[base['session_id']]
        handle = next(iter(record.handles))
        original = runtime.residency._prepare_rebind
        record.handles['alias'] = (record.handles[handle][0], record.handles[handle][1].t())
        record.handles = SnapshotFault(record.handles)
        failed = await runtime.handle(dict(base, **credentials, op='park', sequence=2))
        assert failed['status'] == 'error'
        assert runtime.residency.store.stats()['host_reserved_bytes'] == 0
        record.handles = {h: entry for h, entry in record.handles.items()}
        parked = await runtime.handle(dict(base, **credentials, op='park', sequence=3))
        assert parked['status'] == 'success'
        assert runtime.stats()['resident_tensor_bytes'] == 0
        assert runtime.stats()['host_reserved_bytes'] == 64
        record.handles = SnapshotFault(record.handles)
        failed = await runtime.handle(dict(base, **credentials, op='restore', sequence=4))
        assert failed['status'] == 'error'
        assert runtime.residency.store.stats()['parked_bytes'] == 64
        record.handles = {h: entry for h, entry in record.handles.items()}
        restored = await runtime.handle(dict(base, **credentials, op='restore', sequence=5))
        assert restored['status'] == 'success'
        assert torch.equal(record.handles['alias'][1].cpu(), value.t())
        assert record.handles['alias'][1].untyped_storage()._cdata == record.handles[handle][1].untyped_storage()._cdata
        assert runtime.residency._prepare_rebind == original
        await asyncio.to_thread(manager.kill_session, base['session_id'], expected_epoch=1)
        assert runtime.residency.store.stats()['entries'] == 0
        assert runtime.residency.store.stats()['host_reserved_bytes'] == 0
        manager.close()

    asyncio.run(scenario())
