"""Production TCP dispatch, ownership, and pre-buffer admission regressions."""

import asyncio
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from djinn.core.coordinator import DjinnCoordinator
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core.secure_serializer import SecureSerializer
from djinn.server.request_admission import RequestBudget
from djinn.server.server import DjinnServer
from djinn.wire.owned_response import OwnedModelResponse
from djinn.wire.transport.tcp_transport import TCPTransport
from djinn.wire.transport.protocol import MessageType


def bare_server(monkeypatch):
    monkeypatch.delenv("DJINN_ENABLE_RING_TURNOVER", raising=False)
    monkeypatch.delenv("DJINN_TRAFFIC_RECEIPTS_PATH", raising=False)
    server = object.__new__(DjinnServer)
    server.node_id = "rpc-test"
    server.flow_controller = SimpleNamespace(
        acquire=AsyncMock(return_value=True), release=AsyncMock())
    server._request_budget = RequestBudget(capacity=16 * 1024**2, max_body=1024**2)
    return server


@pytest.mark.asyncio
async def test_production_server_coordinator_publishes_five_independent_results(monkeypatch):
    server = bare_server(monkeypatch)
    source = torch.arange(1024 * 1024, dtype=torch.float32)
    calls = 0

    async def execute(request):
        nonlocal calls
        calls += 1
        # HybridExecutor establishes independent completed server outputs.
        return {"status": "success", "result": source + calls}

    server._handle_execute_model = execute
    monkeypatch.setattr(Codec, "serialize_execute_response", lambda *a, **k: pytest.fail("legacy serialization"))
    monkeypatch.setattr(Codec, "deserialize_execute_response", lambda *a, **k: pytest.fail("legacy decode"))
    listener = await asyncio.start_server(server._handle_connection, "127.0.0.1", 0)
    coordinator = object.__new__(DjinnCoordinator)
    retained = []
    async with listener:
        target = f"127.0.0.1:{listener.sockets[0].getsockname()[1]}"
        for call in range(1, 6):
            kind, result = await coordinator._send_tcp_request(
                target, 6, SecureSerializer.serialize_request({"_request_id": f"call-{call}"}))
            assert kind == 6 and isinstance(result, OwnedModelResponse)
            assert result.status == "success"
            assert torch.equal(result.result, source + call)
            retained.append(result.result)
        # Observe server cleanup after the final client has received and closed.
        for _ in range(100):
            if not server._request_budget.used:
                break
            await asyncio.sleep(0.001)
    assert not server._request_budget.used
    assert len({x.untyped_storage().data_ptr() for x in retained}) == 5
    retained[0].zero_()
    assert all(torch.equal(x, source + i) for i, x in enumerate(retained[1:], 2))
    assert not hasattr(server, "_last_request")


@pytest.mark.asyncio
async def test_declared_size_is_refused_without_waiting_for_body(monkeypatch):
    server = bare_server(monkeypatch)
    server._handle_execute_model = AsyncMock()
    listener = await asyncio.start_server(server._handle_connection, "127.0.0.1", 0)
    async with listener:
        reader, writer = await asyncio.open_connection("127.0.0.1", listener.sockets[0].getsockname()[1])
        writer.write(b"\x06" + (1024**2 + 1).to_bytes(8, "big"))
        await writer.drain()
        header = await asyncio.wait_for(reader.readexactly(9), 2)
        assert header[0] == 255
        body = await reader.readexactly(int.from_bytes(header[1:], "big"))
        assert b"admission limit" in body
        writer.close()
        await writer.wait_closed()
    server._handle_execute_model.assert_not_awaited()
    assert server._request_budget.used == server._request_budget.peak == 0


def test_budget_accounts_concurrent_bodies_and_refuses_without_leaking_charge():
    budget = RequestBudget(capacity=5 * 1024**2, max_body=1024**2)
    first = budget.reserve(512 * 1024)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        budget.reserve(512 * 1024)
    assert budget.used == first
    budget.release(first)
    assert budget.used == 0
    with pytest.raises(ValueError):
        budget.reserve(0)


@pytest.mark.asyncio
async def test_cancelled_body_read_releases_admission(monkeypatch):
    server = bare_server(monkeypatch)
    read_started = asyncio.Event()

    class Reader:
        async def readexactly(self, n):
            if n == 8:
                return (100).to_bytes(8, "big")
            read_started.set()
            await asyncio.Future()

    task = asyncio.create_task(server._handle_message_type_protocol(
        Reader(), object(), 6, ("127.0.0.1", 4000)))
    await asyncio.wait_for(read_started.wait(), 2)
    assert server._request_budget.used > 0
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert server._request_budget.used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["send", "send_multi_tensor"])
async def test_unsupported_legacy_tensor_sender_refuses_before_inspecting_tensor(method):
    transport = object.__new__(TCPTransport)
    with pytest.raises(NotImplementedError, match="unsupported"):
        await getattr(transport, method)(object(), "unreachable:1", "id", {})


class BodyReader:
    def __init__(self, body):
        self.parts = iter([len(body).to_bytes(8, 'big'), body])
    async def readexactly(self, count):
        part = next(self.parts)
        assert len(part) == count
        return part


class BodyWriter:
    def __init__(self, *, stalled=False):
        self.data = []
        self.aborted = False
        self.stalled = stalled
        self.blocked = asyncio.Event()
        self.transport = self
    def write(self, data): self.data.append(bytes(data))
    def get_write_buffer_limits(self): return (256 * 1024, 1024 * 1024)
    def set_write_buffer_limits(self, **kwargs): pass
    def get_write_buffer_size(self): return 0
    def abort(self): self.aborted = True
    def is_closing(self): return self.aborted
    def close(self): self.aborted = True
    async def drain(self):
        if self.stalled:
            self.blocked.set()
            await asyncio.Future()
    async def wait_closed(self): pass


def queue_backend(server):
    server._registration_queue = asyncio.Queue()
    server._registration_workers = []
    server._registration_executor = None
    server._registration_locks = {}


def queued_registration_body():
    return SecureSerializer.serialize_request({
        'type': 'REGISTER_MODEL',
        'fingerprint': 'queued', 'model_id': 'fixture', 'model_class': 'fixture.Tiny',
        'weights_binary': b'owned-by-queued-registration',
    })


@pytest.mark.asyncio
async def test_idle_registration_worker_drops_finished_request_ownership(monkeypatch):
    server = bare_server(monkeypatch)
    queue_backend(server)
    probes = []
    async def register(request):
        request['_lifetime_probe'] = torch.ones(16)
        probes.append(weakref.ref(request['_lifetime_probe']))
        return {'status': 'success'}
    server._handle_register_model_binary = register
    worker = asyncio.create_task(server._registration_worker('probe'))
    server._registration_workers.append(worker)
    try:
        await server._handle_message_type_protocol(
            BodyReader(queued_registration_body()), BodyWriter(), MessageType.REGISTER_MODEL,
            ('127.0.0.1', 1))
        assert not server._request_budget.used
        assert probes and probes[0]() is None, 'idle worker retained an uncharged completed body'
    finally:
        await server._stop_registration_backend()


@pytest.mark.asyncio
async def test_worker_cancellation_resolves_charged_connection_and_queued_stop(monkeypatch):
    server = bare_server(monkeypatch)
    queue_backend(server)
    started = asyncio.Event()
    async def register(request):
        started.set()
        await asyncio.Future()
    server._handle_register_model_binary = register
    worker = asyncio.create_task(server._registration_worker('probe'))
    server._registration_workers.append(worker)
    writer = BodyWriter()
    connection = asyncio.create_task(server._handle_message_type_protocol(
        BodyReader(queued_registration_body()), writer, MessageType.REGISTER_MODEL,
        ('127.0.0.1', 1)))
    pending = None
    try:
        await asyncio.wait_for(started.wait(), 1)
        pending = worker.get_coro().cr_frame.f_locals['response_future']
        assert server._request_budget.used > 0
        queued = asyncio.get_running_loop().create_future()
        await server._registration_queue.put({'request': {'large': 'queued'}, 'future': queued})
        await server._stop_registration_backend()
        assert pending.done() and queued.done()
        assert queued.result()['code'] == 'REGISTRATION_STOPPED'
        done, _ = await asyncio.wait({connection}, timeout=.5)
        assert connection in done, 'worker cancellation orphaned its connection future'
        await connection
        assert not server._request_budget.used
        frame = b''.join(writer.data)
        assert SecureSerializer.deserialize_response(frame[9:])['code'] == 'REGISTRATION_CANCELLED'
    finally:
        if pending is not None and not pending.done(): pending.cancel()
        if not connection.done(): connection.cancel()
        await asyncio.gather(connection, return_exceptions=True)
        if server._registration_workers:
            await server._stop_registration_backend()


@pytest.mark.parametrize('kind', [MessageType.EXECUTE_MODEL, MessageType.REGISTER_MODEL_CHUNKED,
                                 MessageType.REGISTER_MODEL_CHUNK, MessageType.REGISTER_MODEL_FINALIZE])
@pytest.mark.asyncio
async def test_detached_ingress_routes_refuse_before_scheduling_effects(monkeypatch, kind):
    server = bare_server(monkeypatch)
    handlers = [AsyncMock() for _ in range(4)]
    (server._handle_execute_model, server._handle_register_model_chunked,
     server._handle_register_model_chunk, server._handle_register_model_finalize) = handlers
    request = {'_async_mode': True, '_fire_and_forget': True, 'execution_id': 'x'}
    writer = BodyWriter()
    await server._handle_message_type_protocol(
        BodyReader(SecureSerializer.serialize_request(request)), writer, kind, ('127.0.0.1', 1))
    for handler in handlers:
        handler.assert_not_awaited()
    frame = b''.join(writer.data)
    assert frame and not server._request_budget.used
    if kind == MessageType.EXECUTE_MODEL:
        _result, metrics, status, _message = Codec.deserialize_execute_response(frame[9:])
        assert status == 'error' and metrics['error_code'] == 'UNSUPPORTED_ASYNC_INGRESS'
    else:
        assert SecureSerializer.deserialize_response(frame[9:])['code'] == 'UNSUPPORTED_CHUNKED_REGISTRATION'


@pytest.mark.asyncio
async def test_cancelled_framed_cas_retains_charge_until_thread_completion(monkeypatch):
    from djinn.core.state_transition import state_transition_digest
    from djinn.server.persistent_state_store import PersistentStateStore
    from djinn.server.session_manager import SessionManager
    server = bare_server(monkeypatch)
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    store = PersistentStateStore(device='cpu', session_manager=sessions)
    store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    sessions.accept_epoch('s', 1)
    monkeypatch.setattr('djinn.server.server.get_session_manager', lambda: sessions)
    monkeypatch.setattr('djinn.server.persistent_state_store.get_persistent_state_store', lambda: store)
    started, finish = threading.Event(), threading.Event()
    original = store._copy_to_device
    def stage(value):
        copied = original(value)
        started.set()
        assert finish.wait(2)
        return copied
    monkeypatch.setattr(store, '_copy_to_device', stage)
    request = {
        'session_id': 's', 'epoch': 1, 'transition_id': 'tx',
        'tensors': {'x': torch.tensor([2.])}, 'expected_versions': {'x': 0},
    }
    request['transition_digest'] = state_transition_digest(
        session_id='s', transition_id='tx', tensors=request['tensors'], expected_versions={'x': 0})
    task = asyncio.create_task(server._handle_message_type_protocol(
        BodyReader(SecureSerializer.serialize_request(request)), BodyWriter(),
        MessageType.COMPARE_AND_SWAP_STATE, ('127.0.0.1', 1)))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        await asyncio.sleep(.02)
        assert not task.done() and server._request_budget.used > 0
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert server._request_budget.used == 0
        assert store.read_versioned(state_id='x', session_id='s')[1] == 1
    finally:
        finish.set()
        if not task.done(): task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        sessions.cleanup_all()
        sessions.close()


@pytest.mark.parametrize('malformed', [False, True])
@pytest.mark.asyncio
async def test_small_and_error_response_drains_have_total_deadline(monkeypatch, malformed):
    monkeypatch.setattr('djinn.wire.response_framing.RESPONSE_WRITE_TIMEOUT_SECONDS', .02)
    server = bare_server(monkeypatch)
    server._handle_get_capabilities = AsyncMock(return_value={'status': 'success'})
    body = b'{' if malformed else SecureSerializer.serialize_request({'_request_id': 'small'})
    writer = BodyWriter(stalled=True)
    task = asyncio.create_task(server._handle_message_type_protocol(
        BodyReader(body), writer, MessageType.GET_CAPABILITIES, ('127.0.0.1', 1)))
    try:
        done, _ = await asyncio.wait({task}, timeout=.3)
        assert task in done, 'small/error response escaped the total write deadline'
        await task
        assert writer.aborted and not server._request_budget.used
    finally:
        if not task.done(): task.cancel()
        await asyncio.gather(task, return_exceptions=True)
