"""CPU service/admission controls; public/CUDA qualification is separate."""
import asyncio
from contextlib import contextmanager
from types import SimpleNamespace
import threading

import pytest

from djinn.server import gpu_serialization as gs
from djinn.server import model_turnover as mt
from djinn.server import model_cache_v23 as mc
from djinn.server import session_manager as sm
from djinn.server import persistent_state_store as ps
from djinn.server.multi_tenant import kv_session_manager as kv
from djinn.wire.transport.protocol import MessageType as M


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setenv('DJINN_ENABLE_RING_TURNOVER', '1')
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setenv('DJINN_RING_TURNOVER_ALLOWED_MODELS', 'fixture-A,fixture-B')
    monkeypatch.setattr(gs, '_lock', None)
    monkeypatch.setattr(gs, '_owner_task', None)
    server = SimpleNamespace(_pending_tasks={})
    sessions = SimpleNamespace(lock=threading.RLock(), sessions={})
    cache = SimpleNamespace(models={'a': SimpleNamespace(config=SimpleNamespace(_name_or_path='fixture-A', _commit_hash='a' * 40))},
                            _retired_ring_models={})
    monkeypatch.setattr(sm, 'get_session_manager', lambda: sessions)
    monkeypatch.setattr(mc, 'get_model_cache_v23', lambda: cache)
    monkeypatch.setattr(kv, '_global_kv_session_manager', None)
    monkeypatch.setattr(ps, 'peek_persistent_state_store', lambda: None)
    return server, cache, sessions


def test_guard_ownership_not_just_locked_or_inherited_by_child(rig):
    async def run():
        assert not gs.gpu_guard_owned_by_current_task()
        async with gs.gpu_execution_guard():
            assert gs.gpu_guard_owned_by_current_task()
            async def child():
                assert gs.get_gpu_execution_lock().locked()
                assert not gs.gpu_guard_owned_by_current_task()
            await asyncio.create_task(child())
        assert not gs.gpu_guard_owned_by_current_task()
    asyncio.run(run())


def test_manually_acquired_lock_is_not_a_guard_permit(rig):
    async def run():
        async with gs.get_gpu_execution_lock():
            assert not gs.gpu_guard_owned_by_current_task()
            with pytest.raises(mt.RingTurnoverRefused, match='ownership'):
                mt.assert_quiescent(*rig[:2], 'a')
    asyncio.run(run())


def test_guard_owner_clears_after_failure_and_cancellation(rig):
    async def run():
        async def owner(entered):
            async with gs.gpu_execution_guard():
                entered.set()
                await asyncio.Event().wait()
        entered = asyncio.Event()
        task = asyncio.create_task(owner(entered))
        await entered.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert gs._owner_task is None
        assert not gs.get_gpu_execution_lock().locked()
        with pytest.raises(ValueError):
            async with gs.gpu_execution_guard():
                raise ValueError('sentinel')
        assert gs._owner_task is None
        assert not gs.get_gpu_execution_lock().locked()
    asyncio.run(run())


def test_disabled_guard_never_authorizes_turnover(rig, monkeypatch):
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '0')
    async def run():
        async with gs.gpu_execution_guard():
            assert not gs.gpu_guard_owned_by_current_task()
            with pytest.raises(mt.RingTurnoverRefused):
                mt.assert_quiescent(*rig[:2], 'a')
    asyncio.run(run())


def test_control_own_request_allowed_but_another_request_refused(rig):
    server, cache, _ = rig
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        async def other():
            with mt.wire_request_scope(server, M.EXECUTE_MODEL):
                entered.set()
                await release.wait()
        task = asyncio.create_task(other())
        await entered.wait()
        with mt.wire_request_scope(server, M.REGISTER_MODEL):
            async with gs.gpu_execution_guard():
                with pytest.raises(mt.RingTurnoverRefused, match='outstanding'):
                    mt.assert_quiescent(server, cache, 'a')
                release.set()
                await task
                mt.assert_quiescent(server, cache, 'a')
        assert server._ring_turnover_requests == {}
    asyncio.run(run())


@pytest.mark.parametrize('kind', [M.EXECUTE_SUBGRAPH, M.EXECUTE_STAGE,
    M.EXECUTE_WITH_BREAKPOINT, M.RESUME_FROM_CHECKPOINT, M.EXECUTE_BATCH,
    M.TENSOR_PROCESS_EXECUTE, M.PERSIST_STATE, M.REGISTER_MODEL_CHUNK])
def test_unsupported_mutating_paths_fail_closed(rig, kind):
    with pytest.raises(mt.RingTurnoverRefused, match='outside'):
        with mt.wire_request_scope(rig[0], kind):
            pytest.fail('unsupported body executed')


def test_default_profile_does_not_restrict_existing_protocol(rig, monkeypatch):
    monkeypatch.delenv('DJINN_ENABLE_RING_TURNOVER')
    with mt.wire_request_scope(rig[0], M.EXECUTE_SUBGRAPH):
        pass
    assert mt.execution_refusal({'_async_mode': True}) is None


@pytest.mark.parametrize('state,refs,cleanup', [
    ('active', set(), False), ('idle', set(), False), ('dead', set(), False),
    ('cleaned', {'x'}, False), ('cleaned', set(), True)])
def test_live_or_incompletely_cleaned_owner_blocks(rig, state, refs, cleanup):
    server, cache, sessions = rig
    sessions.sessions['owner'] = SimpleNamespace(state=SimpleNamespace(value=state),
        refs=refs, reference_count={}, cleanup_in_progress=cleanup)
    async def run():
        async with gs.gpu_execution_guard():
            with pytest.raises(mt.RingTurnoverRefused, match='close every session'):
                mt.assert_quiescent(server, cache, 'a')
    asyncio.run(run())


def test_clean_tombstone_permits_turnover(rig):
    server, cache, sessions = rig
    sessions.sessions['owner'] = SimpleNamespace(state=SimpleNamespace(value='cleaned'),
        refs=set(), reference_count={}, cleanup_in_progress=False)
    async def run():
        async with gs.gpu_execution_guard():
            mt.assert_quiescent(server, cache, 'a')
    asyncio.run(run())


@pytest.mark.parametrize('remaining', ['kv', 'persistent', 'continuation', 'pending'])
def test_orphaned_store_or_queued_work_blocks(rig, monkeypatch, remaining):
    server, cache, _ = rig
    if remaining == 'kv':
        monkeypatch.setattr(kv, '_global_kv_session_manager', SimpleNamespace(_sessions={'orphan': object()}))
    if remaining in {'persistent', 'continuation'}:
        store = SimpleNamespace(_lock=threading.RLock(),
            _entries={'orphan': object()} if remaining == 'persistent' else {},
            _continuation_executor=SimpleNamespace(_records={'orphan': object()} if remaining == 'continuation' else {}))
        monkeypatch.setattr(ps, 'peek_persistent_state_store', lambda: store)
    async def run():
        if remaining == 'pending':
            server._pending_tasks['queued'] = asyncio.get_running_loop().create_future()
        async with gs.gpu_execution_guard():
            with pytest.raises(mt.RingTurnoverRefused):
                mt.assert_quiescent(server, cache, 'a')
    asyncio.run(run())


@pytest.mark.parametrize('actual,allow', [('wrong-model', 'fixture-A'), ('fixture-A', '')])
def test_model_roster_is_worker_identity_not_request_label(rig, monkeypatch, actual, allow):
    server, cache, _ = rig
    cache.models['a'].config._name_or_path = actual
    monkeypatch.setenv('DJINN_RING_TURNOVER_ALLOWED_MODELS', allow)
    async def run():
        async with gs.gpu_execution_guard():
            with pytest.raises(mt.RingTurnoverRefused) as error:
                mt.assert_quiescent(server, cache, 'a')
            assert error.value.code == 'RING_TURNOVER_UNKNOWN'
    asyncio.run(run())


def test_retired_execution_and_implicit_registration_refused(rig):
    server, cache, _ = rig
    cache._retired_ring_models['a'] = cache.models.pop('a')
    assert mt.execution_refusal({'fingerprint': 'a'})['code'] == 'RING_MODEL_RETIRED'
    async def body(request):
        pytest.fail('retired model implicitly loaded')
    response = asyncio.run(mt.run_registration(server, {'fingerprint': 'a'}, body))
    assert response['code'] == 'RING_MODEL_RETIRED'


def test_registration_runs_inside_actual_guard(rig):
    rig[1].get_placement_identity = lambda fp: {'test_placement': fp}
    async def body(request):
        assert gs.gpu_guard_owned_by_current_task()
        return {'status': 'success'}
    assert asyncio.run(mt.run_registration(rig[0], {'fingerprint': 'b', 'model_id': 'fixture-B', 'revision': 'b' * 40}, body))['status'] == 'success'


@pytest.mark.parametrize('revision', [None, 'main', 'a09a3545', '', 123])
def test_unpinned_registration_never_loads(rig, revision):
    async def body(payload):
        pytest.fail('unpinned model loaded')
    reply = asyncio.run(mt.run_registration(rig[0], {'fingerprint': 'b',
        'model_id': 'fixture-B', 'revision': revision}, body))
    assert reply['code'] == 'RING_TURNOVER_UNKNOWN'


@pytest.mark.parametrize('fields', [{'weights_binary': b''}, {'architecture_data': b'module'}])
def test_binary_or_fallback_registration_outside_profile(rig, fields):
    async def body(payload):
        pytest.fail('fallback registration executed')
    reply = asyncio.run(mt.run_registration(rig[0], {'fingerprint': 'b',
        'model_id': 'fixture-B', 'revision': 'b' * 40, **fields}, body))
    assert reply['code'] == 'RING_TURNOVER_PROFILE_UNSUPPORTED'


def test_unresolved_worker_identity_blocks_retirement(rig):
    rig[1].models['a'].config._commit_hash = None
    async def run():
        async with gs.gpu_execution_guard():
            with pytest.raises(mt.RingTurnoverRefused, match='immutable checkpoint'):
                mt.assert_quiescent(rig[0], rig[1], 'a')
    asyncio.run(run())


@pytest.mark.parametrize('location', ['active', 'retired'])
def test_poisoned_model_neither_registers_nor_executes(rig, location):
    server, cache, _ = rig
    model = cache.models['a']
    model._djinn_ring_turnover_failed = True
    if location == 'retired':
        cache._retired_ring_models['a'] = cache.models.pop('a')
    assert mt.execution_refusal({'fingerprint': 'a'})['code'] == 'RING_TURNOVER_RESTART_REQUIRED'
    async def body(payload):
        pytest.fail('poisoned registration accepted')
    reply = asyncio.run(mt.run_registration(server, {'fingerprint': 'a'}, body))
    assert reply['code'] == 'RING_TURNOVER_RESTART_REQUIRED'


def test_control_invokes_cache_with_live_permit_and_charges_elapsed(rig):
    server, cache, _ = rig
    active = []
    @contextmanager
    def scope(fingerprint, *, assert_quiescent):
        assert_quiescent()
        active.append(object())
        try:
            yield active[-1]
        finally:
            active.clear()
    def retire(fingerprint, *, permit):
        assert permit is active[-1] and gs.gpu_guard_owned_by_current_task()
        return {'retired': True}
    cache.ring_turnover_scope = scope
    cache.retire_ring_model = retire
    result = asyncio.run(mt.handle_control(server, {'model_cache_action': 'retire', 'fingerprint': 'a'}))
    assert result['status'] == 'success' and result['turnover']['retired']
    assert result['turnover_elapsed_ms'] > 0 and not active


@pytest.mark.parametrize('control', [{}, {'model_cache_action': 'unknown', 'fingerprint': 'a'},
                                   {'model_cache_action': 'retire', 'fingerprint': ''}])
def test_malformed_control_refuses_before_cache(rig, control):
    assert asyncio.run(mt.handle_control(rig[0], control))['status'] == 'error'


def test_disabled_control_not_silently_treated_as_registration(rig, monkeypatch):
    monkeypatch.delenv('DJINN_ENABLE_RING_TURNOVER')
    async def body(request):
        pytest.fail('control fell through to normal registration')
    result = asyncio.run(mt.run_registration(rig[0], {'model_cache_action': 'retire', 'fingerprint': 'a'}, body))
    assert result['code'] == 'RING_TURNOVER_DISABLED'
