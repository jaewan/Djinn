import asyncio
import types

import pytest

from djinn.core.coordinator import DjinnCoordinator
from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.core.secure_serializer import SecureSerializer
from djinn.server.server import DjinnServer
from djinn.wire.transport.protocol import MessageType


def _server(run, *, retention=0.01):
    server = object.__new__(DjinnServer)
    server._pending_tasks = {}
    server._task_results = {}
    server._task_lock = asyncio.Lock()
    server.execution_result_retention_seconds = retention
    server._run_with_qos = types.MethodType(run, server)
    return server


@pytest.mark.asyncio
async def test_duplicate_execution_id_replays_without_running_twice():
    calls = 0
    release = asyncio.Event()

    async def run(_self, _request):
        nonlocal calls
        calls += 1
        await release.wait()
        return {'status': 'success', 'result': 'first-outcome'}

    server = _server(run)
    request = {'_async_mode': True, 'execution_id': 'exec-stable'}

    first = await server._handle_execute_model(request)
    duplicate_while_pending = await server._handle_execute_model(request)
    assert first['status'] == duplicate_while_pending['status'] == 'queued'
    assert first['execution_id'] == duplicate_while_pending['execution_id'] == 'exec-stable'

    release.set()
    await server._pending_tasks[(None, 'exec-stable')]
    replay = await server._handle_execute_model(request)

    assert calls == 1
    assert replay == {'status': 'success', 'result': 'first-outcome'}
    await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_execution_result_expires_with_typed_not_found_result():
    async def run(_self, _request):
        return {'status': 'success', 'result': 7}

    server = _server(run)
    request = {'_async_mode': True, 'execution_id': 'exec-expiring'}
    await server._handle_execute_model(request)
    await server._pending_tasks[(None, 'exec-expiring')]

    assert (await server._handle_query_result(request))['result'] == 7
    await asyncio.sleep(0.02)
    expired = await server._handle_query_result(request)

    assert expired['status'] == 'error'
    assert expired['code'] == 'EXECUTION_NOT_FOUND'
    assert expired['reason'] == 'not_found_or_expired'


@pytest.mark.asyncio
async def test_same_execution_id_is_isolated_between_sessions():
    calls = []

    async def run(_self, request):
        calls.append(request['session_id'])
        return {'status': 'success', 'result': request['session_id']}

    server = _server(run)
    tenant_a = {
        '_async_mode': True,
        'execution_id': 'same-id',
        'session_id': 'tenant-a',
    }
    tenant_b = {
        '_async_mode': True,
        'execution_id': 'same-id',
        'session_id': 'tenant-b',
    }

    await server._handle_execute_model(tenant_a)
    await server._handle_execute_model(tenant_b)
    await asyncio.gather(*tuple(server._pending_tasks.values()))

    result_a = await server._handle_query_result(tenant_a)
    result_b = await server._handle_query_result(tenant_b)
    assert result_a['result'] == 'tenant-a'
    assert result_b['result'] == 'tenant-b'
    assert sorted(calls) == ['tenant-a', 'tenant-b']
    await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_client_query_sends_query_result_with_execution_id():
    coordinator = object.__new__(DjinnCoordinator)
    observed = {}

    coordinator._get_server_address = lambda: 'worker:5555'

    async def send(server_address, message_type, payload):
        observed['server_address'] = server_address
        observed['message_type'] = message_type
        observed['request'] = SecureSerializer.deserialize_request(payload)
        return message_type, SecureSerializer.serialize_response({
            'status': 'pending',
            'execution_id': 'exec-client',
        })

    coordinator._send_tcp_request = send
    response = await coordinator.query_execution_result('exec-client')

    assert response['status'] == 'pending'
    assert observed['server_address'] == 'worker:5555'
    assert observed['message_type'] == MessageType.QUERY_RESULT
    assert observed['request']['execution_id'] == 'exec-client'


def test_binary_execute_request_preserves_async_identity():
    import torch

    payload = ModelExecutionSerializer.serialize_execute_request(
        'fingerprint',
        {'input_ids': torch.tensor([[1, 2]])},
        extra_metadata={
            'async_mode': True,
            'execution_id': 'exec-wire',
        },
    )
    _, _, _, extras = ModelExecutionSerializer.deserialize_execute_request(payload)

    assert extras['async_mode'] is True
    assert extras['execution_id'] == 'exec-wire'
