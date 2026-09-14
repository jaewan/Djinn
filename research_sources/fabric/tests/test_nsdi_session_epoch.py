import asyncio
import types

import pytest

from djinn.core.coordinator import DjinnCoordinator
from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.core.secure_serializer import SecureSerializer
from djinn.errors import StaleEpochError
from djinn.server.server import DjinnServer
from djinn.server.session_manager import SessionManager
from djinn.wire.transport.protocol import MessageType


@pytest.fixture
def session_manager():
    manager = SessionManager(
        vmu=None,
        heartbeat_timeout_secs=60,
        monitor_interval_secs=60,
    )
    try:
        yield manager
    finally:
        manager.close()


def _server():
    return object.__new__(DjinnServer)


@pytest.mark.asyncio
async def test_fence_then_stale_session_operation_is_typed_and_not_executed(
    monkeypatch, session_manager
):
    import djinn.server.server as server_module
    import djinn.server.persistent_state_store as store_module

    monkeypatch.setattr(server_module, 'get_session_manager', lambda: session_manager)
    server = _server()
    fenced = await server._handle_fence({'session_id': 'tenant-a', 'epoch': 2})
    assert fenced == {'status': 'success', 'session_id': 'tenant-a', 'epoch': 2}

    class StoreMustNotRun:
        def read(self, **_kwargs):
            raise AssertionError('stale operation reached persistent state store')

    monkeypatch.setattr(
        store_module, 'get_persistent_state_store', lambda: StoreMustNotRun()
    )
    stale = await server._handle_persistent_state(
        MessageType.READ_STATE,
        {'state_id': 'state-a', 'session_id': 'tenant-a', 'epoch': 1},
    )

    assert stale['status'] == 'error'
    assert stale['code'] == 'STALE_EPOCH'
    assert stale['reason'] == 'stale_epoch'


@pytest.mark.asyncio
async def test_newer_epoch_is_accepted_and_scoped_per_session(
    monkeypatch, session_manager
):
    import djinn.server.server as server_module

    monkeypatch.setattr(server_module, 'get_session_manager', lambda: session_manager)
    server = _server()

    await server._handle_fence({'session_id': 'tenant-a', 'epoch': 2})
    newer = await server._handle_fence({'session_id': 'tenant-a', 'epoch': 3})
    independent = await server._handle_fence({'session_id': 'tenant-b', 'epoch': 1})

    assert newer['epoch'] == 3
    assert independent['epoch'] == 1
    assert session_manager.get_session_info('tenant-a')['epoch'] == 3
    assert session_manager.get_session_info('tenant-b')['epoch'] == 1


def test_fence_survives_cleaned_session_id_reuse(session_manager):
    session_manager.create_session(session_id='tenant-reused')
    session_manager.accept_epoch('tenant-reused', 8)
    session_manager.kill_session('tenant-reused')
    assert session_manager.get_session_info('tenant-reused')['state'] == 'cleaned'

    session_manager.create_session(session_id='tenant-reused')
    assert session_manager.get_session_info('tenant-reused')['epoch'] == 8
    with pytest.raises(StaleEpochError):
        session_manager.accept_epoch('tenant-reused', 7)


@pytest.mark.asyncio
async def test_epochless_execute_preserves_existing_behavior(monkeypatch):
    import djinn.server.server as server_module

    def manager_must_not_be_consulted():
        raise AssertionError('epochless request unexpectedly consulted fence state')

    monkeypatch.setattr(server_module, 'get_session_manager', manager_must_not_be_consulted)
    server = _server()
    calls = 0

    async def run(_self, _request):
        nonlocal calls
        calls += 1
        return {'status': 'success', 'result': 11}

    server._run_with_qos = types.MethodType(run, server)
    response = await server._handle_execute_model({'session_id': 'legacy'})

    assert response == {'status': 'success', 'result': 11}
    assert calls == 1


@pytest.mark.asyncio
async def test_client_fence_sends_0x17_and_maps_stale_error():
    coordinator = object.__new__(DjinnCoordinator)
    requests = []
    coordinator._get_server_address = lambda: 'worker:5555'

    async def send(_address, message_type, payload):
        request = SecureSerializer.deserialize_request(payload)
        requests.append((message_type, request))
        if request['epoch'] == 1:
            return message_type, SecureSerializer.serialize_response({
                'status': 'error',
                'code': 'STALE_EPOCH',
                'reason': 'stale_epoch',
                'message': 'current epoch is 2',
            })
        return message_type, SecureSerializer.serialize_response({
            'status': 'success', 'session_id': request['session_id'], 'epoch': request['epoch']
        })

    coordinator._send_tcp_request = send
    assert await coordinator.fence_remote_session('tenant-a', 2) == 2
    with pytest.raises(StaleEpochError, match='current epoch is 2'):
        await coordinator.fence_remote_session('tenant-a', 1)

    assert all(item[0] == MessageType.FENCE for item in requests)
    assert int(MessageType.FENCE) == 0x17


def test_binary_execute_request_preserves_session_epoch():
    import torch

    payload = ModelExecutionSerializer.serialize_execute_request(
        'fingerprint',
        {'input_ids': torch.tensor([[1]])},
        extra_metadata={'session_id': 'tenant-a', 'epoch': 4},
    )
    _, _, _, extras = ModelExecutionSerializer.deserialize_execute_request(payload)

    assert extras['session_id'] == 'tenant-a'
    assert extras['epoch'] == 4
