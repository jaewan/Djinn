"""Contain stale semantic-session publication using actual server and QoS bodies.

Model execution and DMA use bounded CPU fixtures. These controls check exact
lease identity, publication refusal, and cleanup after detected staleness; they
do not claim to keep the session alive throughout model execution.
"""
import asyncio
from contextlib import nullcontext
import threading
from types import SimpleNamespace

import pytest
import torch

import djinn.server.server as service
import djinn.server.session_manager as leases
import djinn.server.multi_tenant.kv_session_manager as kv_module
import djinn.server.semantic_idle_detector as activity_module
import djinn.server.hybrid_executor as executors
import djinn.server.model_cache_v23 as caches
import djinn.server.gpu_reservation as reservations
from djinn.server.qos import BasicQosScheduler, QoSClass


pytestmark = pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="CPU fixtures; run with CUDA_VISIBLE_DEVICES=''",
)

@pytest.fixture
def system(monkeypatch):
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH', '0')
    manager = leases.SessionManager(vmu=None, heartbeat_timeout_secs=600,
                                    monitor_interval_secs=60)
    kv = kv_module.KVSessionManager()
    tracker = activity_module.SemanticActivityTracker(enabled=True)
    model = object()
    state = SimpleNamespace(manager=manager, kv=kv, tracker=tracker,
                            executed=[], charged=[], finalized=[], on_execute=None)

    async def execute(**kwargs):
        state.executed.append(kwargs['session_id'])
        if state.on_execute is not None:
            result = state.on_execute(kwargs['session_id'])
            if result is not None:
                await result
        return ({'logits': torch.tensor([1.0, 2.0]),
                 'past_key_values': ((torch.ones(1), torch.zeros(1)),)},
                SimpleNamespace(memory_peak_mb=0, duration_ms=0))

    monkeypatch.setattr(service, 'get_session_manager', lambda: manager)
    monkeypatch.setattr(service, 'get_kv_session_manager', lambda: kv)
    monkeypatch.setattr(activity_module, 'get_activity_tracker', lambda: tracker)
    monkeypatch.setattr(executors, 'get_hybrid_executor',
                        lambda: SimpleNamespace(execute_with_lazy_outputs=execute))
    monkeypatch.setattr(caches, 'get_model_cache_v23', lambda: SimpleNamespace(
        get_model=lambda _: model, placement_lease=lambda *a, **k: nullcontext()))
    monkeypatch.setattr(service, 'get_vmu', lambda: SimpleNamespace(get_stats=lambda: {}))
    monkeypatch.setattr(reservations, 'get_gpu_reservation_controller',
                        lambda: SimpleNamespace(workspace_bytes=lambda _: 0,
                            reservation=lambda **_: nullcontext(),
                            observe_workspace=lambda *a: None))
    monkeypatch.setattr(kv, '_move_structure_to_device', lambda value, device: value)
    server = service.DjinnServer.__new__(service.DjinnServer)
    server.capabilities = SimpleNamespace(gpu_indices=[0])
    server._estimate_vram_usage = lambda *a: .01
    server._classify_qos = lambda _: QoSClass.INTERACTIVE
    server._default_qos_class = QoSClass.INTERACTIVE
    server.qos_scheduler = BasicQosScheduler(1)
    server._build_generation_contract = lambda *a: None
    server._sanitize_result_payload = lambda value: value['logits']
    server._describe_result_payload = lambda *a: {}
    server._apply_logits_reduction = lambda value, desc, mode: (value, desc)

    async def admit(tenant, amount, **kwargs):
        state.charged.append(tenant)
        return True, 'ok'

    async def release(tenant, amount):
        state.charged.remove(tenant)

    async def usage(tenant):
        return {'vram_used_gb': 0}

    async def finalize(sid):
        state.finalized.append(sid)
        return {}

    server.tenant_resource_policy = SimpleNamespace(admit_and_reserve=admit,
        release_resources=release, get_current_usage=usage)
    server._close_session_resources = finalize
    state.server = server
    yield state
    manager.close()


def request(sid='owner', finalize=False):
    return {'fingerprint': 'fp', '_session_id': sid, '_execution_phase': 'llm_prefill',
            'inputs': {'input_ids': torch.ones(1, 1, dtype=torch.long)},
            '_session_finalize': finalize}


def expire(manager, sid, *, replace=False):
    with manager.lock:
        manager.sessions[sid].last_heartbeat_monotonic -= 1000
    manager.kill_session(sid, only_if_expired=True)
    if replace:
        manager.create_session(session_id=sid)


def assert_terminal(system):
    assert not system.charged
    assert system.server.qos_scheduler._inflight_total == 0


@pytest.mark.asyncio
async def test_actual_server_healthy_roundtrip(system):
    result = await system.server._run_with_qos(request())
    assert result['status'] == 'success'
    assert system.kv._sessions['owner'].had_authoritative_kv
    assert torch.equal(result['result'], torch.tensor([1., 2.]))
    assert_terminal(system)


@pytest.mark.asyncio
@pytest.mark.parametrize('replace', [False, True])
async def test_actual_server_stale_after_model_is_typed_and_never_finalizes_replacement(system, replace):
    system.on_execute = lambda sid: expire(system.manager, sid, replace=replace)
    result = await system.server._run_with_qos(request(finalize=True))
    assert result['status'] == 'error'
    assert result['code'] == 'SESSION_LEASE_INVALID'
    assert 'result' not in result
    assert not system.kv._sessions['owner'].had_authoritative_kv
    assert 'owner' not in system.tracker._sessions
    assert not system.finalized
    assert_terminal(system)


@pytest.mark.asyncio
async def test_actual_server_cleaned_tombstone_refuses_before_model(system):
    system.manager.create_session(session_id='owner')
    expire(system.manager, 'owner')
    result = await system.server._run_with_qos(request())
    assert result['code'] == 'SESSION_LEASE_INVALID'
    assert not system.executed
    assert 'owner' not in system.kv._sessions
    assert_terminal(system)


@pytest.mark.asyncio
async def test_actual_server_expiry_inside_real_kv_transfer_is_not_swallowed(system, monkeypatch):
    def move(value, device):
        expire(system.manager, 'owner')
        return value
    monkeypatch.setattr(system.kv, '_move_structure_to_device', move)
    result = await system.server._run_with_qos(request())
    assert result['code'] == 'SESSION_LEASE_INVALID'
    assert not system.kv._sessions['owner'].had_authoritative_kv
    assert system.kv.stats['kv_bytes_pinned'] == 0
    assert 'owner' not in system.tracker._sessions
    assert_terminal(system)


@pytest.mark.asyncio
async def test_actual_server_threaded_expiry_during_blocking_model_remains_possible(system):
    freed = threading.Event()
    system.manager.register_cleanup_callback(lambda _: freed.set())
    def blocking(sid):
        thread = threading.Thread(target=lambda: expire(system.manager, sid))
        thread.start()
        assert freed.wait(2)
        thread.join(2)
        assert not thread.is_alive()
        assert system.manager.sessions[sid].state == leases.SessionState.CLEANED
    system.on_execute = blocking
    result = await system.server._run_with_qos(request())
    assert result['status'] == 'error'
    assert freed.is_set()  # Containment does NOT claim to prevent this cleanup.
    assert_terminal(system)


@pytest.mark.asyncio
async def test_guarded_transfer_repeated_cancel_joins_and_preserves_old_kv(system, monkeypatch):
    system.manager.create_session(session_id='owner')
    guard = system.manager.capture_request_publication_guard('owner')
    sess = await system.kv.get_or_create('owner', 0, publication_guard=guard)
    original = object()
    sess.kv_cache = original
    entered, release = threading.Event(), threading.Event()
    def move(value, device):
        entered.set()
        assert release.wait(2)
        return value
    monkeypatch.setattr(system.kv, '_move_structure_to_device', move)
    task = asyncio.create_task(system.kv.update_kv('owner', torch.ones(1), publication_guard=guard))
    try:
        while not entered.is_set():
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sess.kv_cache is original


def test_activity_resume_callback_runs_outside_lease_lock(system):
    system.manager.create_session(session_id='owner')
    guard = system.manager.capture_request_publication_guard('owner')
    system.tracker.record_operation('owner', publication_guard=guard)
    system.tracker._sessions['owner'].state = activity_module.SessionIdleState.IDLE
    observed = []
    def resumed(_sid):
        assert not system.manager.lock._is_owned()
        observed.append(True)
    system.tracker.register_resume_callback(resumed)
    system.tracker.record_operation('owner', publication_guard=guard)
    assert observed == [True]


def test_exact_epoch_and_replacement_guard_is_not_a_renewal(system):
    system.manager.create_session(session_id='owner')
    lease = system.manager.sessions['owner']
    before = lease.last_heartbeat_monotonic
    guard = system.manager.capture_request_publication_guard('owner')
    with guard():
        pass
    assert lease.last_heartbeat_monotonic == before
    system.manager.accept_epoch('owner', 1)
    with pytest.raises(leases.SessionLeaseInvalid, match='session_epoch_changed'):
        with guard():
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize('stale', [False, True])
async def test_actual_server_restore_publication_and_stale_refusal(system, monkeypatch, stale):
    import djinn.server.host_swap_pool_v2 as pools
    system.manager.create_session(session_id='owner')
    options = {
        'publication_guard': system.manager.capture_request_publication_guard('owner'),
    }
    sess = await system.kv.get_or_create('owner', 0, **options)
    sess.is_swapped = True
    events = []
    cache = ((torch.ones(1, 1, 1, 2), torch.zeros(1, 1, 1, 2)),)

    class Event:
        def synchronize(self):
            events.append('joined')

    class Pool:
        def get_swapped_size_bytes(self, _sid):
            return 16
        def begin_managed_restore(self, sid):
            return object()
        def restore_and_copy(self, sid, device, copy_events, *, retain_mapping, restore_token, chunk_hook=None):
            assert retain_mapping and restore_token is not None
            copy_events.append(Event())
            if stale:
                expire(system.manager, sid)
            return cache
        def validate_managed_restore(self, sid, token, restored):
            assert sid and token is not None and restored is not None

        def finish_managed_restore(self, sid, token, publish):
            publish()
            owner = self
            class Mapping:
                @property
                def cpu_data(self):
                    return True
                @cpu_data.setter
                def cpu_data(self, _value):
                    owner.release_session(sid)
            return Mapping()
        def abort_managed_restore(self, sid, token):
            assert stale
        def release_session(self, sid):
            assert not system.manager.lock._is_owned()
            assert events == ['joined']
            events.append('released')
            return 16

    monkeypatch.setattr(pools, 'get_swap_pool', lambda: Pool())
    req = request()
    req['_execution_phase'] = 'llm_decode'
    response = await system.server._run_with_qos(req)
    if stale:
        assert response['code'] == 'SESSION_LEASE_INVALID'
        assert events == ['joined']
        assert sess.is_swapped and sess.kv_cache is None
        assert not system.executed
    else:
        assert response['status'] == 'success'
        assert events == ['joined', 'released']
        assert system.executed == ['owner']
    assert_terminal(system)


@pytest.mark.asyncio
async def test_queued_gpu_admission_rechecks_exact_lease(system):
    from djinn.server.gpu_serialization import gpu_execution_guard
    async with gpu_execution_guard():
        task = asyncio.create_task(system.server._run_with_qos(request()))
        while 'owner' not in system.kv._sessions:
            await asyncio.sleep(0)
        expire(system.manager, 'owner')
    response = await task
    assert response['code'] == 'SESSION_LEASE_INVALID'
    assert not system.executed
    assert_terminal(system)


@pytest.mark.asyncio
async def test_old_kv_last_owner_destruction_is_outside_lease_lock(system):
    system.manager.create_session(session_id='owner')
    guard = system.manager.capture_request_publication_guard('owner')
    sess = await system.kv.get_or_create('owner', 0, publication_guard=guard)
    destroyed = []
    class OldOwner:
        def __del__(self):
            destroyed.append(system.manager.lock._is_owned())
    sess.kv_cache = OldOwner()
    await system.kv.update_kv('owner', torch.ones(1), publication_guard=guard)
    assert destroyed == [False]


def test_invalid_activity_guard_does_not_mutate_or_invoke_callback(system):
    system.manager.create_session(session_id='owner')
    guard = system.manager.capture_request_publication_guard('owner')
    system.tracker.record_operation('owner', publication_guard=guard)
    activity = system.tracker._sessions['owner']
    activity.state = activity_module.SessionIdleState.IDLE
    before = activity.last_op_time
    calls = []
    system.tracker.register_resume_callback(lambda _: calls.append(True))
    expire(system.manager, 'owner')
    with pytest.raises(leases.SessionLeaseInvalid):
        system.tracker.record_operation('owner', publication_guard=guard)
    assert not calls and activity.last_op_time == before
    assert activity.state == activity_module.SessionIdleState.IDLE


@pytest.mark.asyncio
async def test_default_parent_cancel_still_detaches_but_stale_child_cannot_publish(system):
    entered, release = asyncio.Event(), asyncio.Event()
    async def block(sid):
        entered.set()
        await release.wait()
    system.on_execute = block
    parent = asyncio.create_task(system.server._run_with_qos(request()))
    await entered.wait()
    parent.cancel()
    with pytest.raises(asyncio.CancelledError):
        await parent
    # Preserved scope limitation: default cancellation is still not a work join.
    assert system.server.qos_scheduler._inflight_total == 1
    expire(system.manager, 'owner')
    release.set()
    while system.server.qos_scheduler._inflight_total:
        await asyncio.sleep(0)
    assert system.kv._sessions['owner'].had_authoritative_kv is False
    assert_terminal(system)


@pytest.mark.asyncio
async def test_actual_server_new_live_lease_cannot_adopt_old_queued_cleanup_kv(system):
    import queue
    first = await system.server._run_with_qos(request())
    assert first['status'] == 'success'
    old_lease = system.manager.sessions['owner']
    old_kv = system.kv._sessions['owner']
    old_cache = old_kv.kv_cache
    cleanup = queue.SimpleQueue()
    system.manager.register_cleanup_callback(cleanup.put)
    system.manager.kill_session('owner')
    assert cleanup.get_nowait() == 'owner'  # Do not drain the actual KV close.
    system.manager.create_session(session_id='owner')
    new_lease = system.manager.sessions['owner']
    assert old_lease is not new_lease and old_lease.epoch == new_lease.epoch
    second = await system.server._run_with_qos(request(finalize=True))
    assert second['code'] == 'SESSION_LEASE_INVALID'
    assert second['reason'] == 'kv_session_lease_mismatch'
    assert system.executed == ['owner']
    assert system.kv._sessions['owner'] is old_kv
    assert old_kv.kv_cache is old_cache
    assert system.manager.sessions['owner'] is new_lease and new_lease.is_alive
    assert not system.finalized
    assert_terminal(system)


@pytest.mark.asyncio
async def test_actual_server_refuses_unbound_incumbent_but_direct_api_still_works(system):
    system.manager.create_session(session_id='owner')
    direct = await system.kv.get_or_create('owner', 0)
    await system.kv.update_kv('owner', ((torch.ones(1), torch.zeros(1)),))
    assert direct.had_authoritative_kv
    assert await system.kv.get_or_create('owner', 0) is direct
    result = await system.server._run_with_qos(request())
    assert result['code'] == 'SESSION_LEASE_INVALID'
    assert result['reason'] == 'kv_session_lease_mismatch'
    assert not system.executed
    assert_terminal(system)


@pytest.mark.asyncio
async def test_same_live_lease_new_epoch_can_retain_its_kv(system):
    first = await system.server._run_with_qos(request())
    assert first['status'] == 'success'
    lease = system.manager.sessions['owner']
    system.manager.accept_epoch('owner', 2)
    second = await system.server._run_with_qos(request())
    assert second['status'] == 'success'
    assert system.manager.sessions['owner'] is lease
    assert system.kv._sessions['owner'].had_authoritative_kv
    assert_terminal(system)


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['update', 'restore'])
async def test_guarded_other_owner_refuses_before_dma(system, monkeypatch, method):
    system.manager.create_session(session_id='owner')
    guard_a = system.manager.capture_request_publication_guard('owner')
    sess = await system.kv.get_or_create('owner', 0, publication_guard=guard_a)
    sess.is_swapped = method == 'restore'
    system.manager.kill_session('owner')
    system.manager.create_session(session_id='owner')
    guard_b = system.manager.capture_request_publication_guard('owner')
    def must_not_move(*args):
        raise AssertionError('other-owner request reached DMA')
    monkeypatch.setattr(system.kv, '_move_structure_to_device', must_not_move)
    import djinn.server.host_swap_pool_v2 as pools
    monkeypatch.setattr(pools, 'get_swap_pool', must_not_move)
    with pytest.raises(leases.SessionLeaseInvalid, match='kv_session_lease_mismatch'):
        if method == 'update':
            await system.kv.update_kv('owner', torch.ones(1), publication_guard=guard_b)
        else:
            await system.kv.restore_kv_from_host('owner', publication_guard=guard_b)
