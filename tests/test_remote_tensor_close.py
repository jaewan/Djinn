"""Exact-lease close receipts and honest client disposal through real ingress."""
import asyncio
import concurrent.futures
from dataclasses import replace
import threading
import hashlib
import time
from types import SimpleNamespace

import pytest
import torch

from djinn.core.remote_tensor_contract import SCHEMA, CLOSE_SCHEMA
from djinn.core.secure_serializer import SecureSerializer
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from djinn.server.session_manager import SessionState
from tests.test_remote_tensor_rpc import worker


def production_close(worker, monkeypatch):
    import djinn.server.server as server_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    import djinn.server.persistent_state_store as state_module
    server = worker.transport.server
    del server._close_session_resources
    server._v1_requests = {}
    monkeypatch.setattr(server_module, 'get_session_manager', lambda: worker.manager)
    async def close_kv(_):
        return 0
    kv_owner = SimpleNamespace(close_session=close_kv)
    state_owner = SimpleNamespace(release_session=lambda _: 0)
    monkeypatch.setattr(kv_module, '_global_kv_session_manager', kv_owner)
    monkeypatch.setattr(kv_module, 'get_kv_session_manager', lambda: kv_owner)
    monkeypatch.setattr(state_module, '_store', state_owner)
    monkeypatch.setattr(state_module, 'get_persistent_state_store', lambda: state_owner)
    return server


def test_lost_close_ack_reuses_coordinator_without_retaining_tensor_record(worker, monkeypatch):
    import djinn.frontend.core.remote_tensor_rpc as rpc
    production_close(worker, monkeypatch)
    session = RemoteTensorSession(worker.address)
    x = session.tensor(torch.ones(8))
    lease = worker.manager.sessions[session.session_id]
    token = session._credentials['token']
    assert lease.remote_close_auth == (worker.runtime.worker_epoch, session.epoch,
                                       hashlib.sha256(token.encode()).digest())
    assert token not in repr(lease)
    calls = []
    original_release = worker.runtime.release_lease
    def release(exact):
        calls.append(exact)
        return original_release(exact)
    monkeypatch.setattr(worker.runtime, 'release_lease', release)
    exchange = rpc._exchange
    def lose_ack(address, body, *args, **kwargs):
        response = exchange(address, body, *args, **kwargs)
        if SecureSerializer.deserialize_request(body).get('op') == 'close':
            raise OSError('lost close acknowledgement')
        return response
    with monkeypatch.context() as patch:
        patch.setattr(rpc, '_exchange', lose_ack)
        with pytest.raises(OSError, match='lost close'):
            session.close()
    assert lease.state is SessionState.CLEANED
    coordinator = worker.manager.close_coordinator_for(lease)
    assert coordinator.phase2_done.is_set()
    assert session.session_id not in worker.runtime.sessions
    assert session.disposal_state == 'DISPOSED_UNCONFIRMED'
    assert not session._closed and session._ambiguous
    assert session._lease_endpoint.terminal and not session._lease_finalizer.alive
    assert not session._views
    with pytest.raises(RemoteTensorV2Error, match='closed|stale'):
        x.materialize()
    session.close()
    assert session.disposal_state == 'CLOSED_CONFIRMED'
    assert worker.manager.close_coordinator_for(lease) is coordinator
    assert calls == [lease]


def test_dispose_then_expiry_can_be_confirmed_without_reactivating_renewal(worker):
    session = RemoteTensorSession(worker.address)
    session.tensor(torch.ones(2))
    lease = worker.manager.sessions[session.session_id]
    session.dispose()
    assert session.disposal_state == 'DISPOSED_UNCONFIRMED'
    assert session.session_id in worker.runtime.sessions  # disposal is local only
    with pytest.raises(RemoteTensorV2Error, match='closed or ambiguous'):
        session.stats()
    with worker.manager.lock:
        lease.last_heartbeat_monotonic = time.monotonic() - lease.timeout_secs - 1
    worker.manager.kill_session(session.session_id, only_if_expired=True)
    assert lease.state is SessionState.CLEANED
    session.close()
    assert session.disposal_state == 'CLOSED_CONFIRMED'
    assert session._lease_endpoint.terminal


def test_old_close_cannot_touch_replacement_or_reopen_retired_epoch(worker):
    old = RemoteTensorSession(worker.address, session_id='close-reuse', epoch=1)
    old.dispose()
    worker.manager.kill_session(old.session_id, expected_epoch=old.epoch)
    old_lease = worker.manager.sessions[old.session_id]
    with pytest.raises(RemoteTensorV2Error, match='high-water'):
        RemoteTensorSession(worker.address, session_id=old.session_id, epoch=1)
    with RemoteTensorSession(worker.address, session_id=old.session_id, epoch=2) as current:
        value = current.tensor(torch.ones(4))
        current_lease = worker.manager.sessions[current.session_id]
        assert worker.manager.close_coordinator_for(old_lease) is None
        with pytest.raises(RemoteTensorV2Error, match='unavailable|stale'):
            old.close()
        assert old.disposal_state == 'DISPOSED_UNCONFIRMED'
        assert not current_lease.hard_revoked
        assert torch.equal(value.materialize(), torch.ones(4))


@pytest.mark.parametrize('field,value', [('token', '0' * 32), ('worker_epoch', 'replacement-worker')])
def test_close_wrong_credentials_never_confirm_or_revoke(worker, field, value):
    session = RemoteTensorSession(worker.address)
    lease = worker.manager.sessions[session.session_id]
    original = session._credentials[field]
    session._credentials[field] = value
    try:
        with pytest.raises(RemoteTensorV2Error, match='stale|foreign|unavailable'):
            session.close()
        assert session.disposal_state == 'DISPOSED_UNCONFIRMED'
        assert lease.state is SessionState.ACTIVE and not lease.hard_revoked
    finally:
        session._credentials[field] = original
        session.close()


@pytest.mark.parametrize('corruption', ['schema', 'epoch_type', 'worker', 'disposition'])
def test_malformed_close_success_remains_unconfirmed_and_retryable(worker, monkeypatch, corruption):
    session = RemoteTensorSession(worker.address)
    serialize = SecureSerializer.serialize_response
    def corrupt(response, *args, **kwargs):
        if response.get('close_schema') == CLOSE_SCHEMA:
            response = dict(response, close_identity=dict(response['close_identity']))
            if corruption == 'schema':
                response.pop('close_schema')
            elif corruption == 'epoch_type':
                response['close_identity']['epoch'] = True  # compares equal to 1
            elif corruption == 'worker':
                response['close_identity']['worker_epoch'] = 'other'
            else:
                response['close_disposition'] = 'state_drained'
        return serialize(response, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(SecureSerializer, 'serialize_response', staticmethod(corrupt))
        with pytest.raises(RemoteTensorV2Error, match='close|cleanup'):
            session.close()
    assert session.disposal_state == 'DISPOSED_UNCONFIRMED'
    assert session._lease_endpoint.terminal
    session.close()
    assert session.disposal_state == 'CLOSED_CONFIRMED'


def test_presend_close_failure_disposes_and_context_preserves_application_error(worker, monkeypatch):
    session = RemoteTensorSession(worker.address)
    serialize = SecureSerializer.serialize_request
    def fail(request, *args, **kwargs):
        if request.get('op') == 'close':
            raise ValueError('close serialization failed')
        return serialize(request, *args, **kwargs)
    application_error = RuntimeError('original application failure')
    with monkeypatch.context() as patch:
        patch.setattr(SecureSerializer, 'serialize_request', staticmethod(fail))
        with pytest.raises(RuntimeError) as caught:
            with session:
                raise application_error
    assert caught.value is application_error
    assert any('cleanup unconfirmed' in note for note in application_error.__notes__)
    assert session.disposal_state == 'DISPOSED_UNCONFIRMED'
    assert session._lease_endpoint.terminal and not session._lease_finalizer.alive
    session.close()


def test_close_proof_does_not_survive_worker_generation_change(worker, monkeypatch):
    session = RemoteTensorSession(worker.address)
    session.dispose()
    worker.manager.kill_session(session.session_id, expected_epoch=session.epoch)
    with monkeypatch.context() as patch:
        patch.setattr(worker.runtime, 'worker_epoch', 'new-worker')
        with pytest.raises(RemoteTensorV2Error, match='unavailable|stale'):
            session.close()
    assert session.disposal_state == 'DISPOSED_UNCONFIRMED'
    session.close()


def test_close_credential_is_bound_to_open_epoch_even_if_legacy_fence_advances_lease(worker):
    session = RemoteTensorSession(worker.address)
    lease = worker.manager.sessions[session.session_id]
    worker.manager.accept_epoch(session.session_id, 2)
    request = dict(session_id=session.session_id, epoch=2, **session._credentials)
    with pytest.raises(ValueError, match='credential'):
        worker.runtime.authenticate_close(request)
    assert not lease.hard_revoked
    session.dispose()
    worker.manager.kill_session(session.session_id, expected_epoch=2)


def test_close_metadata_uses_existing_session_cap_and_keeps_replay_barrier(worker, monkeypatch):
    monkeypatch.setenv('DJINN_REQUEST_SESSION_MAX_ENTRIES', '1')
    first = RemoteTensorSession(worker.address, session_id='bounded')
    first.close()
    with pytest.raises(RemoteTensorV2Error, match='SESSION_CAPACITY'):
        RemoteTensorSession(worker.address, session_id='new-identifier')
    with RemoteTensorSession(worker.address, session_id='bounded', epoch=2):
        pass
    assert len(worker.manager.sessions) == 1


def test_detached_cpu_snapshot_remains_owned_after_confirmed_close(worker):
    session = RemoteTensorSession(worker.address)
    tensor = session.tensor(torch.arange(4.))
    request = dict(schema=SCHEMA, op='materialize', session_id=session.session_id,
                   epoch=session.epoch, sequence=session._sequence,
                   handle=tensor.handle_id, **session._credentials)
    response = asyncio.run_coroutine_threadsafe(
        worker.runtime.handle(request), worker.transport._loop).result(timeout=5)
    output = response['_remote_tensor_output_lease']
    try:
        assert output._state['remaining'] > 0
        session.close()
        assert session.disposal_state == 'CLOSED_CONFIRMED'
        assert output._state['remaining'] > 0
        assert torch.equal(torch.frombuffer(bytearray(response['data']), dtype=torch.float32),
                           torch.arange(4.))
    finally:
        output.release()
    assert output._state['remaining'] == 0


@pytest.mark.parametrize('cancel_first', [False, True])
def test_duplicate_close_waits_for_existing_phase_two_obligations(worker, monkeypatch, cancel_first):
    server = production_close(worker, monkeypatch)
    session = RemoteTensorSession(worker.address)
    session.tensor(torch.ones(4))
    lease = worker.manager.sessions[session.session_id]
    hold = worker.manager.admit_request(session.session_id, session.epoch,
                                        'retained-outcome', time.monotonic() + 30,
                                        uses_vmu_arena=False)
    worker.manager.register_terminal_obligation(hold)
    hold.release()
    request = dict(schema=SCHEMA, close_schema=CLOSE_SCHEMA, op='close',
                   session_id=session.session_id, epoch=session.epoch,
                   **session._credentials)
    first = asyncio.run_coroutine_threadsafe(server._handle_remote_tensor(request), worker.transport._loop)
    second = asyncio.run_coroutine_threadsafe(server._handle_remote_tensor(dict(request)), worker.transport._loop)
    try:
        deadline = time.monotonic() + 5
        while lease.state is not SessionState.STATE_DRAINED and time.monotonic() < deadline:
            time.sleep(.001)
        assert lease.state is SessionState.STATE_DRAINED
        assert not first.done() and not second.done()
        coordinator = worker.manager.close_coordinator_for(lease)
        assert coordinator.phase1_done.is_set() and not coordinator.phase2_done.is_set()
        if cancel_first:
            first.cancel()
            assert not second.done()
        worker.manager.discharge_terminal_obligation(hold)
        for future in ((second,) if cancel_first else (first, second)):
            response = future.result(timeout=5)
            assert response['close_disposition'] == 'cleaned'
            assert response['close_identity']['epoch'] == session.epoch
        assert worker.manager.close_coordinator_for(lease) is coordinator
    finally:
        worker.manager.discharge_terminal_obligation(hold)
        session.close()


def test_generic_success_without_phase_two_cannot_confirm_remote_close(worker, monkeypatch):
    session = RemoteTensorSession(worker.address)
    async def incomplete(*args, **kwargs):
        return {'status': 'success'}
    with monkeypatch.context() as patch:
        patch.setattr(worker.transport.server, '_handle_close_session', incomplete)
        with pytest.raises(RemoteTensorV2Error, match='not confirmed'):
            session.close()
    assert session.disposal_state == 'DISPOSED_UNCONFIRMED'
    session.close()


def test_missing_close_negotiation_is_refused(worker, monkeypatch):
    serialize = SecureSerializer.serialize_response
    def old_worker(response, *args, **kwargs):
        if 'token' in response:
            response = dict(response)
            response.pop('close_schema', None)
        return serialize(response, *args, **kwargs)
    monkeypatch.setattr(SecureSerializer, 'serialize_response', staticmethod(old_worker))
    with pytest.raises(RemoteTensorV2Error, match='negotiate authenticated'):
        RemoteTensorSession(worker.address)


def test_cleanup_failure_never_confirms_and_keeps_exact_backing(worker, monkeypatch):
    production_close(worker, monkeypatch)
    session = RemoteTensorSession(worker.address)
    tensor = session.tensor(torch.ones(4))
    handle = tensor.handle_id
    lease = worker.manager.sessions[session.session_id]
    def refuse(_):
        raise RuntimeError('injected cleanup refusal')
    with monkeypatch.context() as patch:
        patch.setattr(worker.runtime, 'release_lease', refuse)
        with pytest.raises(RemoteTensorV2Error, match='cleanup refusal'):
            session.close()
    assert session.disposal_state == 'DISPOSED_UNCONFIRMED'
    assert lease.state is not SessionState.CLEANED
    assert handle in worker.runtime.sessions[session.session_id].handles
    session.close()
    assert session.disposal_state == 'CLOSED_CONFIRMED'


def test_unknown_completion_refuses_close_proof_and_retains_quarantine(worker, monkeypatch):
    import djinn.server.completion_safe_launch as completion
    import djinn.server.remote_tensor_runtime as module
    production_close(worker, monkeypatch)
    session = RemoteTensorSession(worker.address)
    tensor = session.tensor(torch.ones(4))
    lease = worker.manager.sessions[session.session_id]
    handle = tensor.handle_id
    original = module.run_completion_safe
    async def fail_fence(launch, synchronize, **kwargs):
        def fence():
            synchronize()  # CPU control: physical completion is known to test.
            raise RuntimeError('synthetic terminal fence failure')
        return await original(launch, fence, **kwargs)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(module, 'run_completion_safe', fail_fence)
            with pytest.raises(RemoteTensorV2Error, match='GPU_COMPLETION_UNKNOWN'):
                tensor.add_(1)
        with pytest.raises(RemoteTensorV2Error, match='GPU_COMPLETION_UNKNOWN'):
            session.close()
        assert session.disposal_state == 'DISPOSED_UNCONFIRMED'
        assert lease.state is not SessionState.CLEANED
        assert lease.resource_borrows == 1
        assert completion._quarantine
        assert torch.equal(worker.runtime.sessions[session.session_id].handles[handle][1], torch.ones(4))
    finally:
        # CPU-only injected failure after real synchronize; production has no
        # permission to reset an unknown-completion worker this way.
        with completion._fault_lock:
            completion._completion_fault = None
            retained = list(completion._quarantine)
            completion._quarantine.clear()
        for item in retained:
            if isinstance(item, tuple) and len(item) == 3 and item[0] is worker.runtime:
                item[1].release()
        session.close()


def _close_request(session):
    return dict(schema=SCHEMA, close_schema=CLOSE_SCHEMA, op='close',
                session_id=session.session_id, epoch=session.epoch,
                **session._credentials)


def test_rollover_between_close_authentication_and_coordinator_dispatch(worker, monkeypatch):
    server = production_close(worker, monkeypatch)
    old = RemoteTensorSession(worker.address, session_id='auth-race', epoch=1)
    old.tensor(torch.ones(2))
    old_lease = worker.manager.sessions[old.session_id]
    entered, release = threading.Event(), threading.Event()
    original = server._handle_close_session
    count = 0
    async def paused(request, *, expected_lease=None):
        nonlocal count
        count += 1
        if count == 1:
            assert expected_lease is old_lease
            entered.set()
            while not release.is_set():
                await asyncio.sleep(.001)
        return await original(request, expected_lease=expected_lease)
    monkeypatch.setattr(server, '_handle_close_session', paused)
    delayed = asyncio.run_coroutine_threadsafe(server._handle_remote_tensor(_close_request(old)), worker.transport._loop)
    try:
        assert entered.wait(5)
        direct = asyncio.run_coroutine_threadsafe(original(_close_request(old), expected_lease=old_lease), worker.transport._loop)
        assert direct.result(timeout=5)['status'] == 'success'
        old.dispose()
        with RemoteTensorSession(worker.address, session_id=old.session_id, epoch=2) as current:
            tensor = current.tensor(torch.full((2,), 7.))
            lease = worker.manager.sessions[current.session_id]
            release.set()
            response = delayed.result(timeout=5)
            assert response['status'] == 'error'
            assert 'INCARNATION_CHANGED' in response['message']
            assert not lease.hard_revoked
            assert torch.equal(tensor.materialize(), torch.full((2,), 7.))
    finally:
        release.set()
        old.dispose()


def test_initiating_close_cancel_does_not_abandon_active_request_cleanup(worker, monkeypatch):
    server = production_close(worker, monkeypatch)
    session = RemoteTensorSession(worker.address)
    tensor = session.tensor(torch.ones(2))
    lease = worker.manager.sessions[session.session_id]
    entered, release = threading.Event(), threading.Event()
    original = worker.runtime._prepare
    def prepare(record, request, **kwargs):
        prepared = original(record, request, **kwargs)
        def delayed():
            result = prepared.operation()
            entered.set()
            assert release.wait(5)
            return result
        return replace(prepared, operation=delayed)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime, '_prepare', prepare)
            operation = pool.submit(tensor.add_, 1)
            try:
                assert entered.wait(5)
                closer = asyncio.run_coroutine_threadsafe(server._handle_remote_tensor(_close_request(session)), worker.transport._loop)
                deadline = time.monotonic() + 5
                while not lease.hard_revoked and time.monotonic() < deadline:
                    time.sleep(.001)
                assert lease.hard_revoked and lease.resource_borrows == 1
                closer.cancel()
                time.sleep(.01)
                assert server._v1_close_tasks
                assert session.session_id in worker.runtime.sessions
            finally:
                release.set()
            with pytest.raises(RemoteTensorV2Error):
                operation.result(timeout=5)
        deadline = time.monotonic() + 5
        while lease.state is not SessionState.CLEANED and time.monotonic() < deadline:
            time.sleep(.001)
        assert lease.state is SessionState.CLEANED
        assert lease.resource_borrows == 0
        assert session.session_id not in worker.runtime.sessions
    session.close()
    assert session.disposal_state == 'CLOSED_CONFIRMED'
