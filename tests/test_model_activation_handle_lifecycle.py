"""Activation handles through the same model-v1 control ingress used by notebook kernels."""
import asyncio
from contextlib import asynccontextmanager
import time
from types import SimpleNamespace

import pytest
import torch

from djinn.core import persistent_state, session_lease
from djinn.core.coordinator import DjinnCoordinator
from djinn.core.deployment_profile import configure_launch_profile
from djinn.wire.control_frame import model_activation_control
from djinn.core.secure_serializer import SecureSerializer
from djinn.errors import RemoteExecutionError, StaleEpochError, StateNotFoundError, StateTransferError, StateVersionConflictError
from djinn.server import persistent_state_store, session_manager
from djinn.server.activation_hooks import ActivationSession
from djinn.server.flow_control import FlowController
from djinn.server.server import DjinnServer
from djinn.wire.transport.protocol import LEASE_RENEW_STATE_ID, MessageType


@asynccontextmanager
async def worker(monkeypatch, *, ttl=15, interval=1, model_v1=True):
    name = 'model-v1' if model_v1 else 'compatibility'
    monkeypatch.setenv('DJINN_DEPLOYMENT_PROFILE', name)
    monkeypatch.setenv('DJINN_REQUEST_LIFETIME_V1', '1' if model_v1 else '0')
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setenv('DJINN_REMOTE_TENSOR', '0')
    monkeypatch.setenv('DJINN_V1_ACTIVATION_DIRECTIVES', '1')
    monkeypatch.setenv('DJINN_PATCH_GRID', '1')
    server = object.__new__(DjinnServer)
    server._deployment_profile = configure_launch_profile(name)
    server.flow_controller = FlowController()
    server._v1_requests = {}
    server._task_lock = asyncio.Lock()
    server._pending_tasks = {}
    manager = session_manager.SessionManager(vmu=None, heartbeat_timeout_secs=ttl, monitor_interval_secs=.02)
    store = persistent_state_store.PersistentStateStore(device='cpu', session_manager=manager)
    monkeypatch.setattr(session_manager, '_global_session_manager', manager)
    monkeypatch.setattr(persistent_state_store, '_store', store)
    renewer = session_lease.SessionLeaseRenewer(interval_seconds=interval, rpc_timeout_seconds=1)
    monkeypatch.setattr(session_lease, '_renewer', renewer)
    coordinator = object.__new__(DjinnCoordinator)
    coordinator._central_config = SimpleNamespace(performance=SimpleNamespace(operation_timeout=3))
    monkeypatch.setattr(persistent_state, '_require_coordinator', lambda: coordinator)
    listener = await asyncio.start_server(server._handle_connection, '127.0.0.1', 0)
    port = listener.sockets[0].getsockname()[1]
    coordinator._get_server_address = lambda: f'127.0.0.1:{port}'
    try:
        yield SimpleNamespace(manager=manager, store=store, coordinator=coordinator, renewer=renewer, server=server)
    finally:
        await asyncio.to_thread(renewer.shutdown)
        listener.close()
        await listener.wait_closed()
        manager.close()


def owner_hold(w, sid, epoch, key):
    hold = w.manager.admit_request(sid, epoch, key, time.monotonic() + 10, uses_vmu_arena=False)
    hold.grant_started()
    return hold


def capture(w, sid='reader', epoch=0, state_id='donor', *, previous=-1, origin=None):
    hold = owner_hold(w, sid, epoch, f'capture-{state_id}-{previous}')
    try:
        with w.store.request_scope(hold):
            t = torch.full((1, 1, 12), float(previous + 2))
            if origin is not None:
                entry = w.store.create_capture_bank(sid, [(state_id, None, t, True)], origins={state_id: origin})[state_id]
                version = entry.version
            else:
                model = torch.nn.Sequential(torch.nn.Identity())
                capture = dict(module='0', state_id=state_id, session_id=sid, positions=[0], expected_version=previous)
                with ActivationSession(model, {'capture': [capture]}, store=w.store) as execution:
                    model(t)
                version = execution.captures[0]['version']
        return persistent_state.adopt_remote_state(
            state_id=state_id, session_id=sid, epoch=epoch, name=None, shape=t.shape,
            dtype=t.dtype, version=version)
    finally:
        hold.release()


@pytest.mark.asyncio
async def test_live_idle_handle_renews_on_wire_until_explicit_close(monkeypatch):
    async with worker(monkeypatch, ttl=.5, interval=.04) as w:
        handle = capture(w)
        t0 = time.monotonic()
        await asyncio.sleep(.3)
        # Bob commits, uses, and individually closes his own state while Alice
        # has no foreground activity beyond the client lease renewer.
        bob = capture(w, 'bob', state_id='peer-donor')
        await asyncio.to_thread(bob.close)
        await asyncio.sleep(max(0, t0 + .75 - time.monotonic()))
        assert time.monotonic() - t0 >= .7
        assert w.renewer.stats()['renewals_acknowledged'] >= 3
        assert w.manager.sessions['reader'].is_alive
        hold = owner_hold(w, 'reader', 0, 'resume-notebook')
        try:
            with w.store.request_scope(hold), w.store.borrow_many_for_execution(
                    session_id='reader', expected_versions={'donor': handle.version}) as rows:
                assert torch.equal(rows['donor'], torch.ones(1, 1, 12))
        finally:
            hold.release()
        await asyncio.to_thread(handle.close)
        assert handle.is_closed and w.store.session_stats('reader')['entries'] == 0
        assert w.renewer.stats()['registered_handles'] == 0
        # Remove the peer's completed retirement record before testing Alice's expiry.
        await w.coordinator.close_remote_session('bob',epoch=0)
        # Failed or lost release acknowledgments are safe to replay.
        await w.coordinator.release_remote_state(state_id='donor', session_id='reader', epoch=0, expected_version=0)
        with pytest.raises(persistent_state_store.StateOwnershipViolation, match='cannot be reused'):
            capture(w)
        deadline = time.monotonic() + 2
        while w.manager.sessions['reader'].state != session_manager.SessionState.CLEANED:
            assert time.monotonic() < deadline, 'last close must let the lease expire'
            await asyncio.sleep(.025)
        assert w.store.stats()['receipt_entries'] == 0
        with pytest.raises(StateNotFoundError):
            await w.coordinator.renew_remote_state_session('reader', epoch=0)
        fresh = capture(w, epoch=1)
        with pytest.raises(StaleEpochError):
            await w.coordinator.release_remote_state(state_id='donor',session_id='reader',epoch=0,expected_version=0)
        assert w.store.session_stats('reader')['entries'] == 1
        await asyncio.to_thread(fresh.close)


@pytest.mark.asyncio
async def test_old_revision_close_preserves_replacement_and_busy_close_is_retryable(monkeypatch):
    async with worker(monkeypatch) as w:
        old = capture(w)
        new = capture(w, previous=0)
        with pytest.raises(StateVersionConflictError):
            await asyncio.to_thread(old.close)
        assert old.is_closed and not new.is_closed
        assert w.renewer.stats()['registered_handles'] == 1
        with w.store.borrow_many_for_execution(session_id='reader',expected_versions={'donor':1}) as values:
            assert torch.all(values['donor'] == 2)
        hold = owner_hold(w, 'reader', 0, 'concurrent-model-request')
        try:
            with pytest.raises(RemoteExecutionError, match='BUSY'):
                await asyncio.to_thread(new.close)
            assert not new.is_closed and w.renewer.stats()['registered_handles'] == 1
            assert await w.coordinator.renew_remote_state_session('reader', epoch=0)
        finally:
            hold.release()
        await asyncio.to_thread(new.close)
        assert w.store.session_stats('reader')['entries'] == 0


@pytest.mark.asyncio
async def test_control_cannot_create_fence_claim_another_bank_or_drop_private_cuts(monkeypatch):
    async with worker(monkeypatch) as w:
        for sid, epoch in [('missing', 0), ('missing', 999)]:
            with pytest.raises(StateNotFoundError):
                await w.coordinator.renew_remote_state_session(sid, epoch=epoch)
        assert not w.manager.sessions
        donor = capture(w)
        other = capture(w, 'other', state_id='other-donor')
        private = capture(w, state_id='private', origin='model+input')
        with pytest.raises(StaleEpochError):
            await w.coordinator.renew_remote_state_session('reader', epoch=1)
        for sid, state_id in [('other', 'donor'), ('reader','private')]:
            with pytest.raises(StateTransferError, match='another session|not an activation handle'):
                await w.coordinator.release_remote_state(state_id=state_id,session_id=sid,epoch=0,expected_version=0)
        assert private.is_closed is False
        assert w.manager.sessions['reader'].epoch == 0
        assert w.store.session_stats('reader')['entries'] == 2
        await asyncio.to_thread(donor.close)
        await asyncio.to_thread(other.close)


@pytest.mark.asyncio
async def test_whole_session_ack_retires_only_same_epoch_registrations(monkeypatch):
    async with worker(monkeypatch) as w:
        older = capture(w)
        second = capture(w, state_id='second')
        assert not second.is_closed and w.renewer.stats()['registered_handles'] == 2
        response = await w.coordinator.close_remote_session('reader', epoch=0)
        assert response['status'] == 'success'
        assert w.renewer.stats()['registered_handles'] == 0
        assert w.store.session_stats('reader')['entries'] == 0
        new = capture(w, epoch=1)
        with pytest.raises(StaleEpochError):
            await asyncio.to_thread(older.close)
        assert w.renewer.stats()['registered_handles'] == 1
        await asyncio.to_thread(new.close)


@pytest.mark.parametrize('fields', [
    dict(type='LEASE_RENEW', state_id=LEASE_RENEW_STATE_ID, session_id='s'),
    dict(type='LEASE_RENEW', state_id='donor', session_id='s', epoch=1),
    dict(type='LEASE_RENEW', state_id=LEASE_RENEW_STATE_ID, session_id='s', epoch=True),
    dict(type='RELEASE_STATE', state_id='donor', session_id='s', epoch=0),
    dict(type='RELEASE_ACTIVATION', state_id='donor', session_id='s', epoch=0, expected_version=-1),
    dict(type='RELEASE_ACTIVATION', state_id='donor', session_id='s', epoch=0, expected_version=0, tensor=torch.ones(1)),
    dict(type='RELEASE_STATE', state_id=LEASE_RENEW_STATE_ID, session_id='s', epoch=0, expected_version=0),
    dict(type='PERSIST_STATE', state_id='donor', session_id='s', epoch=0, expected_version=0),
])
def test_model_handle_decoder_refuses_other_frames(fields):
    assert model_activation_control(SecureSerializer.serialize_request(fields), MessageType.RELEASE_ACTIVATION) is None
    assert model_activation_control(SecureSerializer.serialize_request(fields), MessageType.RELEASE_STATE) is None


def test_model_only_route_is_feature_gated():
    for name, enabled in [('model-v1', '0'), ('managed-tensor-v1','1'), ('model-v1','1')]:
        profile=configure_launch_profile(name, {'DJINN_V1_ACTIVATION_DIRECTIVES':enabled})
        assert profile.allows(MessageType.RELEASE_STATE) == (name == 'model-v1' and enabled == '1')
        assert profile.allows(MessageType.RELEASE_ACTIVATION) == (name == 'model-v1' and enabled == '1')
        assert not profile.allows(MessageType.PERSIST_STATE)
        assert not profile.allows(MessageType.WRITE_STATE)


@pytest.mark.asyncio
async def test_receipt_quota_admits_reclaim_before_a_public_bank_is_acknowledged(monkeypatch):
    async with worker(monkeypatch) as w:
        w.store.max_receipt_entries = 2
        alice = capture(w, 'alice', state_id='a')
        bob = capture(w, 'bob', state_id='b')
        assert w.store.stats()['receipt_entries'] == 2
        with pytest.raises(MemoryError, match='receipt quota'):
            capture(w, 'charlie', state_id='c')
        assert w.store.session_stats('charlie')['entries'] == 0
        with w.store.borrow_many_for_execution(session_id='alice', expected_versions={'a': 0}) as rows:
            assert torch.equal(rows['a'], torch.ones(1, 1, 12))
        await asyncio.to_thread(bob.close)
        await asyncio.to_thread(alice.close)
        assert w.store.stats()['resident_bytes'] == 0
        assert w.store.stats()['receipt_entries'] == 2
        await w.coordinator.close_remote_session('alice', epoch=0)
        assert w.store.stats()['receipt_entries'] == 1
        charlie = capture(w, 'charlie', state_id='c')
        await asyncio.to_thread(charlie.close)


@pytest.mark.asyncio
async def test_refused_private_checkpoint_release_preserves_real_resume(monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM
    from djinn.server.continuation_executor import ContinuationExecutor, SCHEMA

    async with worker(monkeypatch) as w:
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)
        config._attn_implementation = 'eager'
        model = LlamaForCausalLM(config).eval()
        executor = ContinuationExecutor(w.store)

        def execute(inputs, op):
            hold = owner_hold(w, 'reader', 0, op['op'])
            try:
                with torch.no_grad(), w.store.request_scope(hold):
                    return executor.execute(model, inputs, owner='reader', fingerprint='f',
                                            request=dict(schema=SCHEMA, **op), request_hold=hold)
            finally:
                hold.release()

        original, info = execute({'input_ids': torch.tensor([[1, 2, 3]])},
                                 dict(op='capture', cut=0, role='recipient'))
        member = next(iter(w.store._entries))
        with pytest.raises(StateTransferError, match='not an activation handle'):
            await w.coordinator.release_remote_state(session_id='reader', epoch=0, state_id=member, expected_version=0)
        restored, _ = execute({}, dict(op='resume', handle=info['handle'], update='identity'))
        assert torch.equal(restored["logits"], original.logits)


@pytest.mark.asyncio
async def test_exact_release_compatibility_and_unversioned_legacy_release(monkeypatch):
    async with worker(monkeypatch, model_v1=False) as w:
        t = torch.ones(1, 1, 12)
        initial = w.store.persist_activation(state_id='row', session_id='legacy', tensor=t)
        old = persistent_state.adopt_remote_state(state_id='row',session_id='legacy',name=None,
                                                shape=t.shape,dtype=t.dtype,version=initial.version)
        w.store.persist_activation(state_id='row', session_id='legacy', tensor=2*t, expected_version=0)
        with pytest.raises(StateVersionConflictError):
            await asyncio.to_thread(old.close)
        # Even an explicitly conditional request from a raw 0x16 client is honored.
        with pytest.raises(StateVersionConflictError):
            await w.coordinator._state_request(MessageType.RELEASE_STATE, dict(type='RELEASE_STATE',
                state_id='row', session_id='legacy', expected_version=0))
        assert torch.equal(w.store.read(state_id='row', session_id='legacy'), 2*t)
        await w.coordinator.release_remote_state(state_id='row',session_id='legacy')
        assert not w.store.session_stats('legacy')['entries']


@pytest.mark.asyncio
async def test_dropped_or_mismatched_exact_release_ack_is_retryable(monkeypatch):
    async with worker(monkeypatch) as w:
        h = capture(w)
        transport = w.coordinator._send_tcp_request
        async def lose_reply(addr, opcode, body, **kwargs):
            assert opcode == MessageType.RELEASE_ACTIVATION
            await transport(addr, opcode, body, **kwargs)
            raise ConnectionError('dropped reply')
        monkeypatch.setattr(w.coordinator, '_send_tcp_request', lose_reply)
        with pytest.raises(ConnectionError, match='dropped reply'):
            await asyncio.to_thread(h.close)
        assert not h.is_closed and w.renewer.stats()['registered_handles'] == 1
        assert not w.store.session_stats('reader')['entries']
        async def mismatch(addr, opcode, body, **kwargs):
            kind, payload = await transport(addr, opcode, body, **kwargs)
            response = SecureSerializer.deserialize_response(payload)
            response['expected_version'] = 7
            return kind, SecureSerializer.serialize_response(response)
        monkeypatch.setattr(w.coordinator, '_send_tcp_request', mismatch)
        with pytest.raises(RemoteExecutionError, match='acknowledge this activation'):
            await asyncio.to_thread(h.close)
        assert not h.is_closed
        monkeypatch.setattr(w.coordinator, '_send_tcp_request', transport)
        await asyncio.to_thread(h.close)
        assert h.is_closed and not w.renewer.stats()['registered_handles']


@pytest.mark.asyncio
async def test_ordinary_ingress_pressure_keeps_heartbeat_available_and_close_retryable(monkeypatch):
    from djinn.server.request_admission import RequestBudget
    async with worker(monkeypatch) as w:
        h = capture(w)
        w.server._request_budget = RequestBudget(capacity=2 * 1024**2 + 4096)
        debt = w.server._request_budget.reserve(1024)
        try:
            assert await w.coordinator.renew_remote_state_session('reader',epoch=0)
            with pytest.raises(RemoteExecutionError, match='budget exhausted'):
                await asyncio.to_thread(h.close)
            assert not h.is_closed and w.renewer.stats()['registered_handles'] == 1
        finally:
            w.server._request_budget.release(debt)
        await asyncio.to_thread(h.close)


@pytest.mark.asyncio
async def test_collected_handle_stops_renewal_without_releasing_another_handle(monkeypatch):
    import gc
    async with worker(monkeypatch) as w:
        first = capture(w)
        other = capture(w, state_id='second')
        assert w.renewer.stats()['registered_handles'] == 2
        del first
        gc.collect()
        assert w.renewer.stats()['registered_handles'] == 1
        assert w.store.session_stats('reader')['entries'] == 2
        await asyncio.to_thread(other.close)


@pytest.mark.asyncio
async def test_model_renewal_opcode_cannot_dispatch_legacy_or_versioned_deletion(monkeypatch):
    async with worker(monkeypatch) as w:
        h = capture(w)
        for extra in ({}, {'expected_version': 0}):
            with pytest.raises(RemoteExecutionError, match='bounded session control'):
                await w.coordinator._state_request(MessageType.RELEASE_STATE, dict(
                    type='RELEASE_STATE', session_id='reader', state_id='donor', epoch=0, **extra))
        assert w.store.session_stats('reader')['resident_bytes'] == 48
        await asyncio.to_thread(h.close)
