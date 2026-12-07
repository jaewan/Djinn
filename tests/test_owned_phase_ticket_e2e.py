"""Production-shaped round trip: owned IO_WAIT -> ticket -> guarded COMPUTE.

Real SessionManager lease and holds, real KVSessionManager bound to that lease,
real HostSwapPool with CPU doubles for CUDA. Covers the red-team gaps: the
guarded+ticket restore path (re-entrant lease lock), an epoch fence between park
and resume, and an idempotent lost-reply COMPUTE retry.
"""
import asyncio
import gc
import threading
import time
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from djinn.server.owned_phase import handle_owned_phase
import djinn.server.session_manager as leases


def _kv(value=1.0):
    return ((torch.full((1, 1, 2, 2), value), torch.full((1, 1, 2, 2), value)),)


@pytest.fixture(params=['mover_only_store', 'empty_store'])
def store_mode(request):
    return request.param


@pytest.fixture(params=['per_tensor_host', 'prepinned_slab'])
def rig(monkeypatch, request, store_mode):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools
    from djinn.server.multi_tenant import kv_session_manager as kvm

    monkeypatch.setattr(leases, 'get_memory_metrics', lambda: None)
    manager = leases.SessionManager(vmu=None, monitor_interval_secs=60)
    hold = manager.admit_request('s', 3, 'seed', time.monotonic() + 60)
    hold.release()
    monkeypatch.setattr(leases, 'get_session_manager', lambda: manager)

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    budget = HostMemoryBudget(1 << 22)
    pool = pools.HostSwapPool(pool_size_gb=0.01, host_budget=budget)
    if request.param == 'prepinned_slab':
        # Same managed park/restore path, host image served from slab regions.
        from djinn.server.pinned_kv_slab import PinnedKVSlab
        slab = PinnedKVSlab(1 << 20, pin=False)
        pool._slab, pool._slab_lease = slab, budget.retain('kv-host-slab', 'kv_host_slab', [slab._base])
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: pool)
    monkeypatch.setattr(pools, '_global_swap_pool', pool)
    monkeypatch.setattr(pools, '_require_cuda_source', lambda *a: None)
    monkeypatch.setattr(pools, '_require_restore_device', lambda *a: None)
    noop = lambda: None
    monkeypatch.setattr(pools, 'get_metrics', lambda: SimpleNamespace(
        record_swap_success=noop, record_swap_failure=noop,
        record_restore_success=noop, record_restore_failure=noop))
    monkeypatch.setattr(pools, '_allocate_host_kv_tensor', lambda d: torch.empty(d.shape, dtype=d.dtype))
    monkeypatch.setattr(pools, '_allocate_cuda_kv_tensor', lambda d, device: torch.empty_like(d))
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'Event', lambda: SimpleNamespace(record=lambda *_: None,
                                                                    synchronize=lambda: None))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *_: SimpleNamespace(wait_event=lambda *_: None))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *_: None)
    monkeypatch.setattr(kvm, '_swap_ttl_for', lambda sid: None)
    monkeypatch.setattr(kvm, '_swap_deadline_probe_for', lambda sid: None)
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **kw: nullcontext()))

    kv = kvm.KVSessionManager()
    lease = manager.sessions['s']
    session = kvm.KVSession('s', 0, kv_cache=_kv(), bytes_used=32, _publication_lease=lease)
    kv._sessions['s'] = session
    kv.stats['kv_bytes_pinned'] = 32
    monkeypatch.setattr(kvm, 'get_kv_session_manager', lambda: kv)
    store_calls = []
    result = dict(failed_states=[], moved_states=0, moved_bytes=0)
    store = SimpleNamespace(park_session=lambda sid: store_calls.append('park') or result,
                            restore_session=lambda sid: store_calls.append('restore') or result,
                            get_parked_size_bytes=lambda sid: 0)
    if store_mode == 'empty_store':
        # The real store's lean path: no entries, so no mover thread/guard/sync.
        store.has_session_entries = lambda sid: False
        store.empty_transition = lambda sid, op: store_calls.append('empty:' + op) or result
    monkeypatch.setattr('djinn.server.persistent_state_store._store', store)
    monkeypatch.setattr('djinn.server.persistent_state_store.get_persistent_state_store', lambda: store)
    server = SimpleNamespace(_v1_deadline=lambda req: time.monotonic() + 60)
    yield SimpleNamespace(manager=manager, kv=kv, session=session, pool=pool, server=server,
                          store_calls=store_calls, lease=lease)
    manager.close()


def phase(rig, name, epoch=3, **extra):
    return asyncio.run(handle_owned_phase(rig.server, dict(session_id='s', epoch=epoch,
                                                           phase=name, **extra)))


def test_auto_idle_reports_actual_kv_and_sync_still_parks(rig, monkeypatch):
    rig.server._deployment_profile = SimpleNamespace(placement_reads=True)
    keep = True
    controller = SimpleNamespace(can_retain_idle=lambda device, demand: keep and demand == 32,
                                 reservation=lambda **kw: nullcontext())
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller', lambda: controller)
    retained = phase(rig, 'IO_WAIT', kv_park='auto')
    assert retained['status'] == 'ok' and retained['action'] == retained['kv_action'] == 'retained'
    assert retained['kv_residency'] == 'resident' and retained['kv_bytes'] == 0
    assert 'kv_placement' not in retained and not rig.session.is_swapped
    assert rig.store_calls  # Explicit activation state was still processed.
    keep = False
    parked = phase(rig, 'IO_WAIT', kv_park='auto')
    assert parked['status'] == 'ok' and parked['kv_action'] == 'evicted'
    assert rig.session.park_origin == 'idle' and rig.session.is_swapped
    forced = phase(rig, 'IO_WAIT')
    assert forced['kv_placement']['ticket'] == parked['kv_placement']['ticket']
    assert rig.session.park_origin == 'client'


def test_public_ticket_round_trip_with_real_managers(rig):
    parked = phase(rig, 'IO_WAIT')
    assert parked['status'] == 'ok' and parked['kv_action'] == 'evicted'
    ticket = parked['kv_placement']['ticket']
    assert ticket['lease_epoch'] == 3 and rig.session.is_swapped
    assert rig.session.park_origin == 'client'
    resumed = phase(rig, 'COMPUTE', kv_ticket=ticket)
    assert resumed['status'] == 'ok' and resumed['kv_action'] == 'restored'
    assert rig.session.park_origin is None
    assert not rig.session.is_swapped and not rig.pool.swapped_sessions
    assert not rig.lease.resource_borrows


def test_lost_reply_compute_retry_is_idempotent(rig):
    ticket = phase(rig, 'IO_WAIT')['kv_placement']['ticket']
    assert phase(rig, 'COMPUTE', kv_ticket=ticket)['kv_action'] == 'restored'
    retry = phase(rig, 'COMPUTE', kv_ticket=ticket)
    assert retry['status'] == 'ok' and retry['kv_action'] == 'already_resident'
    assert retry['kv_ticket'] == 'consumed'


def test_consumed_ticket_is_stale_after_content_changes(rig):
    ticket = phase(rig, 'IO_WAIT')['kv_placement']['ticket']
    phase(rig, 'COMPUTE', kv_ticket=ticket)
    rig.session.content_version += 1  # a committed model step after the restore
    retry = phase(rig, 'COMPUTE', kv_ticket=ticket)
    assert retry['status'] == 'error' and retry['code'] == 'STALE_PARK_TICKET'


def test_epoch_fence_between_park_and_resume_reissues_ticket(rig):
    old = phase(rig, 'IO_WAIT')['kv_placement']['ticket']
    rig.manager.accept_epoch('s', 4)  # fences the same lease object to epoch 4
    again = phase(rig, 'IO_WAIT', epoch=4)
    assert again['kv_action'] == 'already_parked'
    new = again['kv_placement']['ticket']
    assert new['lease_epoch'] == 4 and new['park_id'] == old['park_id']
    # The old-epoch ticket can never be presented at the new epoch...
    assert phase(rig, 'COMPUTE', epoch=4, kv_ticket=old)['code'] == 'INVALID_KV_TICKET'
    # ...and the re-issued one restores.
    assert phase(rig, 'COMPUTE', epoch=4, kv_ticket=new)['kv_action'] == 'restored'


def test_fence_after_publication_guard_cannot_reissue_for_new_epoch(rig, monkeypatch):
    """A resumed old phase cannot publish or return a successor's ticket."""
    old = phase(rig, 'IO_WAIT')['kv_placement']['ticket']
    calls_before = list(rig.store_calls)
    original_guard = rig.manager.request_publication_guard
    failures = []

    @contextmanager
    def guard_with_fence_after_exit(hold):
        with original_guard(hold):
            yield

        # Exactly the interleaving in which another manager user acquires the
        # lock after this guard releases it, before the old task continues.
        def advance():
            try:
                rig.manager.accept_epoch('s', 4)
            except Exception as exc:
                failures.append(exc)

        thread = threading.Thread(target=advance)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive() and not failures

    monkeypatch.setattr(rig.manager, 'request_publication_guard', guard_with_fence_after_exit)
    result = phase(rig, 'IO_WAIT', epoch=3)
    assert result['status'] == 'error'
    assert result['progress']['kv_placement']['ticket'] == old
    assert rig.session.park_ticket.as_dict() == old
    assert rig.store_calls == calls_before

    # The new owner can still explicitly reissue and use the same park.
    monkeypatch.setattr(rig.manager, 'request_publication_guard', original_guard)
    current = phase(rig, 'IO_WAIT', epoch=4)['kv_placement']['ticket']
    assert current['lease_epoch'] == 4 and current['park_id'] == old['park_id']
    assert phase(rig, 'COMPUTE', epoch=4, kv_ticket=current)['kv_action'] == 'restored'


@pytest.mark.asyncio
async def test_park_releases_source_without_cyclic_collection(rig):
    """A committed park must not retain source tensors through a helper cycle."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        refs = [weakref.ref(t) for layer in rig.session.kv_cache for t in layer]
        result = await handle_owned_phase(rig.server, {'session_id': 's', 'epoch': 3, 'phase': 'IO_WAIT'})
        assert result['status'] == 'ok' and result['kv_action'] == 'evicted'
        await asyncio.sleep(0)
        assert all(ref() is None for ref in refs), 'parked GPU source held until cyclic GC'
    finally:
        if enabled:
            gc.enable()


@pytest.mark.asyncio
async def test_restored_tensors_release_on_close_without_cyclic_collection(rig):
    enabled = gc.isenabled()
    gc.disable()
    try:
        parked = await handle_owned_phase(rig.server, {'session_id': 's', 'epoch': 3, 'phase': 'IO_WAIT'})
        ticket = parked['kv_placement']['ticket']
        restored = await handle_owned_phase(
            rig.server, {'session_id': 's', 'epoch': 3, 'phase': 'COMPUTE', 'kv_ticket': ticket})
        assert restored['status'] == 'ok' and restored['kv_action'] == 'restored'
        refs = [weakref.ref(t) for layer in rig.session.kv_cache for t in layer]
        await rig.kv.close_session('s')
        await asyncio.sleep(0)
        assert all(ref() is None for ref in refs), 'restored GPU destination held until cyclic GC'
    finally:
        if enabled:
            gc.enable()


def test_persistent_movers_run_only_without_the_lean_store(rig, store_mode):
    ticket = phase(rig, 'IO_WAIT')['kv_placement']['ticket']
    assert phase(rig, 'COMPUTE', kv_ticket=ticket)['kv_action'] == 'restored'
    if store_mode == 'empty_store':
        assert rig.store_calls == ['empty:park_session', 'empty:restore_session']
    else:
        assert rig.store_calls == ['park', 'restore']


def test_stale_ticket_moves_nothing_on_either_path(rig):
    ticket = phase(rig, 'IO_WAIT')['kv_placement']['ticket']
    phase(rig, 'COMPUTE', kv_ticket=ticket)
    phase(rig, 'IO_WAIT')                      # a newer park of the same session
    before = list(rig.store_calls)
    stale = phase(rig, 'COMPUTE', kv_ticket=ticket)
    assert stale['status'] == 'error' and stale['code'] == 'STALE_PARK_TICKET'
    assert rig.session.is_swapped               # the newer park is untouched
    assert rig.store_calls == before            # no persistent action for a stale ticket


def test_resident_residency_does_not_consult_the_pool(rig, monkeypatch):
    calls = []
    original = rig.pool.mapping_state
    monkeypatch.setattr(rig.pool, 'mapping_state', lambda sid: calls.append(sid) or original(sid))
    assert asyncio.run(rig.kv.phase_residency('s')) == 'resident' and calls == []
    phase(rig, 'IO_WAIT')
    calls.clear()
    assert asyncio.run(rig.kv.phase_residency('s')) == 'swapped' and calls == ['s']


# -- background park (IO_WAIT kv_park="background") ----------------------------

async def aphase(rig, name, epoch=3, **extra):
    return await handle_owned_phase(rig.server, dict(session_id='s', epoch=epoch, phase=name, **extra))


async def settle(rig):
    while rig.kv._background_parks:
        await asyncio.gather(*list(rig.kv._background_parks), return_exceptions=True)


def test_background_park_round_trip(rig, store_mode):
    async def main():
        parked = await aphase(rig, 'IO_WAIT', kv_park='background')
        assert parked['status'] == 'ok'
        if store_mode == 'mover_only_store':
            # No lean store interface: falls back to the synchronous park.
            assert parked['kv_park_mode'] == 'sync_fallback' and parked['kv_action'] == 'evicted'
            ticket = parked['kv_placement']['ticket']
        else:
            assert parked['kv_park_mode'] == 'background' and parked['kv_action'] == 'parking'
            assert parked['kv_placement']['outcome'] == 'parking'
            ticket = parked['kv_placement']['ticket']
        # COMPUTE immediately: it waits on the session gate for the park.
        resumed = await aphase(rig, 'COMPUTE', kv_ticket=ticket)
        assert resumed['status'] == 'ok' and resumed['kv_action'] == 'restored'
        if store_mode == 'empty_store':
            assert resumed['kv_background_park']['outcome'] == 'moved'
        assert not rig.session.is_swapped and not rig.pool.swapped_sessions
    asyncio.run(main())


def test_background_ticket_is_the_committed_park(rig, store_mode):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')

    async def main():
        parked = await aphase(rig, 'IO_WAIT', kv_park='background')
        await settle(rig)
        assert rig.session.is_swapped
        assert rig.session.park_ticket.as_dict() == parked['kv_placement']['ticket']
        assert rig.pool.committed_park_id('s') == parked['kv_placement']['ticket']['park_id']
        assert not getattr(rig.server, '_v1_phase_owners', {})
    asyncio.run(main())


def test_refused_background_park_reports_resident(rig, store_mode):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')
    rig.pool.pool_size_gb = 1e-9  # every park is refused for capacity

    async def main():
        parked = await aphase(rig, 'IO_WAIT', kv_park='background')
        assert parked['kv_action'] == 'parking'
        resumed = await aphase(rig, 'COMPUTE', kv_ticket=parked['kv_placement']['ticket'])
        assert resumed['status'] == 'ok' and resumed['kv_action'] == 'already_resident'
        assert resumed['kv_ticket'] == 'consumed'
        assert resumed['kv_background_park']['outcome'] == 'refused'
        assert not rig.session.is_swapped and rig.session.kv_cache is not None
    asyncio.run(main())


def test_fence_during_background_copy_leaves_kv_resident(rig, store_mode, monkeypatch):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')
    original = rig.pool.allocate_and_swap

    def fenced(*args, **kwargs):
        rig.manager.accept_epoch('s', 4)  # a fence lands while the copy runs
        return original(*args, **kwargs)

    monkeypatch.setattr(rig.pool, 'allocate_and_swap', fenced)

    async def main():
        parked = await aphase(rig, 'IO_WAIT', kv_park='background')
        ticket = parked['kv_placement']['ticket']
        await settle(rig)
        assert not rig.session.is_swapped and rig.session.kv_cache is not None
        assert rig.session.background_park[1] == 'stale' and not rig.pool.swapped_sessions
        assert (await aphase(rig, 'COMPUTE', epoch=4, kv_ticket=ticket))['code'] == 'INVALID_KV_TICKET'
        monkeypatch.setattr(rig.pool, 'allocate_and_swap', original)
        again = await aphase(rig, 'IO_WAIT', epoch=4)
        assert again['kv_action'] == 'evicted'
    asyncio.run(main())


def test_close_drains_a_background_park(rig, store_mode):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')
    from djinn.server.owned_phase import drain_owned_phases

    async def main():
        parked = await aphase(rig, 'IO_WAIT', kv_park='background')
        assert getattr(rig.server, '_v1_phase_owners', {})  # registered before the reply
        await drain_owned_phases(rig.server, rig.lease)
        assert not rig.kv._background_parks and not rig.server._v1_phase_owners
        assert rig.session.park_ticket.as_dict() == parked['kv_placement']['ticket']
    asyncio.run(main())


def test_repeated_background_io_wait_returns_the_same_park(rig, store_mode):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')

    async def main():
        first = await aphase(rig, 'IO_WAIT', kv_park='background')
        second = await aphase(rig, 'IO_WAIT', kv_park='background')
        assert second['kv_action'] == 'already_parked'
        assert second['kv_placement']['ticket'] == first['kv_placement']['ticket']
    asyncio.run(main())


def test_background_mode_is_validated(rig):
    bad = phase(rig, 'COMPUTE', kv_park='background')
    assert bad['code'] == 'INVALID_KV_PARK_MODE'
    assert phase(rig, 'IO_WAIT', kv_park='later')['code'] == 'INVALID_KV_PARK_MODE'



# -- review regressions (C1, C2, I1, I2, I3 and minor items) -------------------

def _fault(monkeypatch):
    from djinn.server import completion_safe_launch as completion
    monkeypatch.setattr(completion, '_completion_fault', RuntimeError('fence failed'))


def test_faulted_worker_never_hands_out_a_parking_ticket(rig, store_mode, monkeypatch):
    _fault(monkeypatch)
    reply = phase(rig, 'IO_WAIT', kv_park='background')
    assert reply['status'] == 'error' and reply['code'] == 'KV_PARK_INDETERMINATE'
    assert reply.get('kv_action') != 'parking'


def test_fence_failure_during_background_copy_is_not_success(rig, store_mode, monkeypatch):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')

    def failed_fence(*_):
        raise RuntimeError('cuda fence failed')

    async def main():
        monkeypatch.setattr(torch.cuda, 'synchronize', failed_fence)
        parked = await aphase(rig, 'IO_WAIT', kv_park='background')
        assert parked['kv_action'] == 'parking'
        await settle(rig)
        assert rig.session.background_park[1] == 'indeterminate'
        resumed = await aphase(rig, 'COMPUTE', kv_ticket=parked['kv_placement']['ticket'])
        assert resumed['status'] == 'error'
        assert resumed.get('kv_action') != 'already_resident' and resumed.get('kv_ticket') != 'consumed'
    asyncio.run(main())


def test_lean_compute_refuses_on_a_faulted_worker(rig, store_mode, monkeypatch):
    _fault(monkeypatch)
    reply = phase(rig, 'COMPUTE')
    assert reply['status'] == 'error'  # identical refusal for both store shapes


def test_failure_after_mint_is_reported_explicitly(rig, store_mode, monkeypatch):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')

    def boom(*_args, **_kwargs):
        raise RuntimeError('pool exploded')

    monkeypatch.setattr(rig.pool, 'allocate_and_swap', boom)

    async def main():
        parked = await aphase(rig, 'IO_WAIT', kv_park='background')
        await settle(rig)
        assert rig.session.background_park[1] == 'failed' and rig.session.kv_cache is not None
        resumed = await aphase(rig, 'COMPUTE', kv_ticket=parked['kv_placement']['ticket'])
        assert resumed['code'] == 'KV_BACKGROUND_PARK_FAILED', resumed
        assert resumed['progress']['kv_background_park']['outcome'] == 'failed'
    asyncio.run(main())


def test_state_lost_background_park_is_not_success(rig, store_mode, monkeypatch):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')
    # A stray host mapping makes the gated park report state_lost.
    from djinn.server import host_swap_pool_v2 as pools
    rig.pool.swapped_sessions['s'] = pools.SwapMapping(
        's', ((torch.zeros(1),),), 4, 0, time.time(), 'tuple')

    async def main():
        parked = await aphase(rig, 'IO_WAIT', kv_park='background')
        await settle(rig)
        assert rig.session.background_park[1] == 'state_lost'
        resumed = await aphase(rig, 'COMPUTE', kv_ticket=parked['kv_placement']['ticket'])
        assert resumed['status'] == 'error' and resumed.get('kv_ticket') != 'consumed'
    asyncio.run(main())


def test_close_started_before_the_background_task_waits_for_it(rig, store_mode, monkeypatch):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')
    from djinn.server.owned_phase import drain_owned_phases
    original = rig.pool.allocate_and_swap

    def slow(*args, **kwargs):
        time.sleep(0.2)
        return original(*args, **kwargs)

    monkeypatch.setattr(rig.pool, 'allocate_and_swap', slow)

    async def main():
        release = asyncio.Event()

        async def holder():  # another operation holds the session gate
            async with rig.kv._session_operation('s'):
                await release.wait()

        held = asyncio.create_task(holder())
        await asyncio.sleep(0)
        io_wait = asyncio.create_task(aphase(rig, 'IO_WAIT', kv_park='background'))
        await asyncio.sleep(0.05)  # IO_WAIT is waiting for the gate
        drain = asyncio.create_task(drain_owned_phases(rig.server, rig.lease))
        await asyncio.sleep(0.01)
        release.set()
        await drain
        assert not rig.kv._background_parks and rig.session.is_swapped
        await io_wait
        await held
    asyncio.run(main())


def test_refused_ticket_is_stale_after_a_newer_park(rig, store_mode):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')

    async def main():
        size = rig.pool.pool_size_gb
        rig.pool.pool_size_gb = 1e-9
        refused = await aphase(rig, 'IO_WAIT', kv_park='background')
        await settle(rig)
        assert rig.session.background_park[1] == 'refused'
        rig.pool.pool_size_gb = size
        newer = await aphase(rig, 'IO_WAIT')               # a newer park commits
        await aphase(rig, 'COMPUTE', kv_ticket=newer['kv_placement']['ticket'])
        late = await aphase(rig, 'COMPUTE', kv_ticket=refused['kv_placement']['ticket'])
        assert late['code'] == 'STALE_PARK_TICKET'
    asyncio.run(main())


def test_capacity_refused_resume_keeps_the_park_and_its_ticket(rig, monkeypatch):
    from contextlib import contextmanager
    from djinn.server.gpu_reservation import GpuReservationRejected
    attempts = []

    class Controller:
        def turn_workspace(self, session_id, context=None):
            return 0

        @contextmanager
        def reservation(self, **kwargs):
            if kwargs.get('phase') != 'restore':
                yield
                return
            attempts.append(kwargs)
            if len(attempts) == 1:
                raise GpuReservationRejected(phase="restore", required_bytes=10, free_bytes=1,
                                             safety_margin_bytes=0)
            yield

    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller', lambda: Controller())
    ticket = phase(rig, 'IO_WAIT')['kv_placement']['ticket']
    refused = phase(rig, 'COMPUTE', kv_ticket=ticket)
    assert refused['code'] == 'RESOURCE_EXHAUSTED' and rig.session.is_swapped
    assert attempts[0]['persistent_bytes'] > 0 and attempts[0]['session_id'] == 's'
    retried = phase(rig, 'COMPUTE', kv_ticket=ticket)
    assert retried['status'] == 'ok' and retried['kv_action'] == 'restored'


# -- idle parks (G2): server-initiated background parks label only their own park

def test_an_idle_background_park_is_labelled_idle_when_its_ticket_is_minted(rig, store_mode):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')

    async def main():
        rig.session.park_origin = None
        parked = await handle_owned_phase(rig.server, dict(session_id='s', epoch=3, phase='IO_WAIT',
                                                           kv_park='background'), origin='idle')
        assert parked['kv_action'] == 'parking' and rig.session.park_origin == 'idle'
        await settle(rig)
        assert rig.session.is_swapped and rig.session.park_origin == 'idle'
    asyncio.run(main())


def test_an_idle_park_never_relabels_a_park_the_client_asked_for(rig, store_mode):
    if store_mode != 'empty_store':
        pytest.skip('background requires the lean store interface')

    async def main():
        client = await aphase(rig, 'IO_WAIT', kv_park='background')     # copy still in flight
        assert client['kv_action'] == 'parking' and rig.session.park_origin == 'client'
        idle = await handle_owned_phase(rig.server, dict(session_id='s', epoch=3, phase='IO_WAIT',
                                                         kv_park='background'), origin='idle')
        await settle(rig)
        assert idle['status'] == 'ok' and idle['kv_action'] != 'parking'
        assert rig.session.is_swapped and rig.session.park_origin == 'client'
    asyncio.run(main())


def test_a_wire_request_cannot_choose_the_park_origin(rig, store_mode):
    async def main():
        await aphase(rig, 'IO_WAIT', kv_park='background', origin='idle')
        await settle(rig)
        assert rig.session.park_origin == 'client'
    asyncio.run(main())



def test_an_idle_park_moves_only_the_kv_and_leaves_persistent_state(rig, store_mode):
    """v2 (DESIGN_idle_park_v2): with persistent state (the mover-only store reports
    entries) an idle park still runs in the background and never runs the persistent
    mover; COMPUTE then restores the KV. Failed at d308123 (synchronous fallback that
    parked the persistent state)."""
    if store_mode != 'mover_only_store':
        pytest.skip('the empty store has no persistent state (lean path)')

    async def main():
        parked = await handle_owned_phase(rig.server, dict(session_id='s', epoch=3, phase='IO_WAIT',
                                                           kv_park='background'), origin='idle')
        assert parked['kv_action'] == 'parking', parked
        assert parked['persistent_state']['reason'] == 'kv_only_idle_park'
        await settle(rig)
        assert rig.session.is_swapped and rig.session.park_origin == 'idle'
        assert 'park' not in rig.store_calls
        resumed = await aphase(rig, 'COMPUTE', kv_ticket=parked['kv_placement']['ticket'])
        assert resumed['status'] == 'ok' and resumed['kv_action'] == 'restored', resumed
        assert not rig.session.is_swapped
    asyncio.run(main())


def test_a_client_background_park_with_persistent_state_still_moves_it(rig, store_mode):
    if store_mode != 'mover_only_store':
        pytest.skip('the empty store has no persistent state (lean path)')

    async def main():
        parked = await aphase(rig, 'IO_WAIT', kv_park='background')
        assert parked['kv_park_mode'] == 'sync_fallback' and 'park' in rig.store_calls
    asyncio.run(main())
