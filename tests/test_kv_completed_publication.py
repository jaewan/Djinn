"""CPU ownership/interleaving controls for KV metadata-only publication."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
import threading

import pytest
import torch

from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
from djinn.server.state_publication import CompletedState, StateCompletion, StatePublicationConflict


@pytest.fixture
def manager(monkeypatch):
    from djinn.server import gpu_serialization
    monkeypatch.setattr(gpu_serialization, '_lock', None)
    monkeypatch.setattr(gpu_serialization, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    pool = SimpleNamespace(release_session=lambda _: 0)
    monkeypatch.setattr('djinn.server.host_swap_pool_v2._global_swap_pool', pool)
    monkeypatch.setattr('djinn.server.host_swap_pool_v2.get_swap_pool', lambda: pool)
    return KVSessionManager()


def receipt(identity, value):
    return CompletedState.capture(identity, value, owner=value,
                                  completion=StateCompletion.cpu())


@pytest.mark.asyncio
async def test_completed_publication_never_reenters_gpu_guard_or_copies(manager, monkeypatch):
    await manager.get_or_create('a', -1)
    identity = await manager.capture_publication_identity('a')
    value, history = (torch.arange(4.),), torch.tensor([1, 2, 3, 4])
    @asynccontextmanager
    async def forbidden_guard(**_):
        pytest.fail('completed-owned publication reentered GPU execution guard')
        yield
    monkeypatch.setattr('djinn.server.gpu_serialization.gpu_execution_guard', forbidden_guard)
    monkeypatch.setattr(manager, '_move_structure_to_device',
                        lambda *_: pytest.fail('completed-owned publication copied backing'))
    result = await manager.update_kv('a', value, expected_identity=identity,
                                    completed_state=receipt(identity, value),
                                    absorbed_token_ids=history)
    assert result.kv_cache is value and result.content_version == 1
    assert torch.equal(result.token_ids, history)
    assert manager.stats['kv_bytes_pinned'] == 16
    await manager.close_session('a')
    assert not manager._operation_gates and manager.stats['kv_bytes_pinned'] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('replacement', [False, True])
async def test_pre_forward_version_refuses_stale_fallback_before_any_copy(manager, monkeypatch, replacement):
    await manager.get_or_create('a', -1)
    stale = await manager.capture_publication_identity('a')
    if replacement:
        await manager.close_session('a')
        await manager.get_or_create('a', -1)
    else:
        value = (torch.ones(4),)
        await manager.update_kv('a', value, expected_identity=stale,
                                completed_state=receipt(stale, value))
    monkeypatch.setattr(manager, '_move_structure_to_device',
                        lambda *_: pytest.fail('stale producer reached transfer'))
    with pytest.raises(StatePublicationConflict):
        await manager.update_kv('a', (torch.zeros(4),), expected_identity=stale)
    await manager.close_session('a')


@pytest.mark.asyncio
async def test_invalid_issued_receipt_refuses_without_fallback(manager, monkeypatch):
    await manager.get_or_create('a', -1)
    identity = await manager.capture_publication_identity('a')
    value = (torch.ones(4),)
    completed = receipt(identity, value)
    value[0].add_(1)
    monkeypatch.setattr(manager, '_move_structure_to_device',
                        lambda *_: pytest.fail('invalid issued receipt fell back'))
    with pytest.raises(StatePublicationConflict, match='changed'):
        await manager.update_kv('a', value, expected_identity=identity,
                                completed_state=completed)
    assert manager._sessions['a'].content_version == 0
    assert manager._sessions['a'].kv_cache is None
    await manager.close_session('a')


@pytest.mark.asyncio
async def test_blocked_copy_and_same_session_close_do_not_block_other_publication(manager, monkeypatch):
    await manager.get_or_create('a', -1)
    await manager.get_or_create('b', -1)
    entered, release = threading.Event(), threading.Event()
    def blocked_copy(value, device):
        entered.set()
        assert release.wait(5), 'test failed to release copy'
        return value
    monkeypatch.setattr(manager, '_move_structure_to_device', blocked_copy)
    updater = asyncio.create_task(manager.update_kv('a', (torch.ones(4),)))
    closer = None
    try:
        async def wait_for_copy():
            while not entered.is_set():
                await asyncio.sleep(.001)
        await asyncio.wait_for(wait_for_copy(), 2)
        assert not manager._lock.locked()
        closer = asyncio.create_task(manager.close_session('a'))
        await asyncio.sleep(0)
        assert not closer.done()
        identity = await asyncio.wait_for(manager.capture_publication_identity('b'), 1)
        value = (torch.ones(4),)
        await asyncio.wait_for(manager.update_kv('b', value, expected_identity=identity,
                                               completed_state=receipt(identity, value)), 1)
        assert manager._sessions['b'].content_version == 1
        assert not updater.done() and not closer.done()
        release.set()
        await updater
        assert await closer == 16
    finally:
        release.set()
        await asyncio.gather(*(task for task in (updater, closer) if task), return_exceptions=True)
        await manager.close_session('a')
        await manager.close_session('b')
    assert not manager._operation_gates


@pytest.mark.asyncio
async def test_charge_retirement_is_outside_global_metadata_lock(manager):
    await manager.get_or_create('a', -1)
    retired = []
    class Charge:
        async def release(self):
            assert not manager._lock.locked()
            retired.append(True)
            await manager.get_or_create('independent', -1)
    manager._sessions['a'].retained_charge = Charge()
    identity = await manager.capture_publication_identity('a')
    value = (torch.ones(4),)
    await asyncio.wait_for(manager.update_kv('a', value, expected_identity=identity,
                                            completed_state=receipt(identity, value)), 2)
    assert retired == [True]
    await manager.close_session('a')
    await manager.close_session('independent')


@pytest.mark.asyncio
async def test_cancelled_charge_acquisition_keeps_prior_cache_version_and_charge(manager, monkeypatch):
    from djinn.server.kv_retention_charge import KVRetentionCharge
    await manager.get_or_create('a', -1)
    initial = await manager.capture_publication_identity('a')
    previous = (torch.ones(4),)
    await manager.update_kv('a', previous, expected_identity=initial,
                            completed_state=receipt(initial, previous))
    releases = []
    class OldCharge:
        async def release(self):
            releases.append('old')
    old_charge = OldCharge()
    manager._sessions['a'].retained_charge = old_charge
    identity = await manager.capture_publication_identity('a')
    entered, never = asyncio.Event(), asyncio.Event()
    cancelled = []
    async def acquire(cls, *_):
        entered.set()
        try:
            await never.wait()
        finally:
            cancelled.append(True)
    monkeypatch.setattr(KVRetentionCharge, 'acquire', classmethod(acquire))
    value = (torch.zeros(8),)
    task = asyncio.create_task(manager.update_kv('a', value, expected_identity=identity,
        completed_state=receipt(identity, value), retention_policy=object()))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        current = manager._sessions['a']
        assert current.kv_cache is previous and current.content_version == 1
        assert current.retained_charge is old_charge and releases == []
        assert cancelled == [True] and manager.stats['kv_bytes_pinned'] == 16
        assert not manager._operation_gates
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await manager.close_session('a')


@pytest.mark.asyncio
async def test_expired_lease_after_charge_acquisition_releases_new_charge_once(manager, monkeypatch):
    from djinn.server.kv_retention_charge import KVRetentionCharge
    from djinn.server.session_manager import SessionManager, SessionLeaseInvalid
    leases = SessionManager(vmu=None, heartbeat_timeout_secs=600,
                            monitor_interval_secs=60)
    leases.create_session(session_id='a')
    guard = leases.capture_request_publication_guard('a')
    releases = []
    class Charge:
        def __init__(self, name):
            self.name = name
        async def release(self):
            assert not manager._lock.locked()
            releases.append(self.name)
    try:
        await manager.get_or_create('a', -1, publication_guard=guard)
        initial = await manager.capture_publication_identity('a', publication_guard=guard)
        previous = (torch.ones(4),)
        await manager.update_kv('a', previous, expected_identity=initial,
            completed_state=receipt(initial, previous), publication_guard=guard)
        old = Charge('old')
        manager._sessions['a'].retained_charge = old
        identity = await manager.capture_publication_identity('a', publication_guard=guard)
        async def acquire(cls, *_):
            with leases.lock:
                guard.lease.last_heartbeat_monotonic -= 1000
            return Charge('new')
        monkeypatch.setattr(KVRetentionCharge, 'acquire', classmethod(acquire))
        value = (torch.zeros(8),)
        with pytest.raises(SessionLeaseInvalid):
            await manager.update_kv('a', value, expected_identity=identity,
                completed_state=receipt(identity, value), publication_guard=guard,
                retention_policy=object())
        current = manager._sessions['a']
        assert current.kv_cache is previous and current.content_version == 1
        assert current.retained_charge is old and releases == ['new']
        assert manager.stats['kv_bytes_pinned'] == 16
    finally:
        await manager.close_session('a')
        leases.close()


@pytest.mark.asyncio
async def test_idle_sweep_preserves_exact_borrow_until_release(manager):
    from contextlib import nullcontext
    import time
    from djinn.server.session_manager import SessionManager

    owners = SessionManager(vmu=None)
    hold = owners.admit_request('long', 1, 'req', time.monotonic() + 120)
    try:
        hold.grant_started()

        def guarded():
            return owners.request_publication_guard(hold)

        guarded.lease, guarded.manager = hold.lease, owners
        session = await manager.get_or_create('long', -1, publication_guard=guarded)
        unowned = await manager.get_or_create('idle', -1, publication_guard=nullcontext)
        session.last_access = unowned.last_access = time.time() - 120
        await manager._cleanup_idle_sessions()
        assert manager._sessions == {'long': session}
        assert manager.stats['cleanup_evictions'] == 1
        hold.release()
        await manager._cleanup_idle_sessions()
        # A completed request does not end the protected session: its lease,
        # rather than the short idle heuristic, owns retained state until close.
        assert manager._sessions == {'long': session}
        assert manager.stats['cleanup_evictions'] == 1
        await manager.close_session('long')
        assert not manager._sessions
    finally:
        hold.release()
        owners.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('intervening', ['refresh', 'swap', 'replace'])
async def test_idle_candidate_rechecks_identity_and_age_at_detach(manager, intervening):
    import time
    session = await manager.get_or_create('name', -1)
    session.last_access = time.time() - 120
    if intervening == 'refresh':
        current = await manager.get_or_create('name', -1)
    elif intervening == 'swap':
        current = session
        current.is_swapped = True
    else:
        await manager.close_session('name')
        current = await manager.get_or_create('name', -1)
        current.last_access = time.time() - 120
    assert await manager._close_session('name', idle_candidate=session) is None
    assert manager._sessions['name'] is current
