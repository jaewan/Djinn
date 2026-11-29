"""Completed worker replies are bounded client deliveries, not worker failures.

Exercise the real supervisor handler and framing helper with deterministic
transport backpressure. No subprocesses, tensors or GPU are required.
"""
import asyncio
import struct
from types import SimpleNamespace

import pytest

from djinn.core.secure_serializer import SecureSerializer
from djinn.server.worker_supervisor import WorkerSupervisor
from djinn.wire import response_framing as framing
from djinn.wire.transport.protocol import MessageType
from tests.test_response_framing import Writer


def frame(body, kind=MessageType.GET_CAPABILITIES):
    return bytes([kind]) + struct.pack('>Q', len(body)) + body


def rig(monkeypatch, response, *, request_kind=MessageType.GET_CAPABILITIES,
        request_body=b'request', eof=True):
    supervisor = WorkerSupervisor(public_host='127.0.0.1', public_port=0,
                                  child_arguments=[], request_timeout=1)
    generation = SimpleNamespace(number=3, epoch='original-generation',
                                 process=SimpleNamespace(poll=lambda: None))
    supervisor._generation = generation
    fences = []

    async def ensure():
        return generation

    async def fence(owner, *, reason):
        assert owner is generation
        fences.append(reason)
        supervisor._generation = None

    monkeypatch.setattr(supervisor, 'ensure_generation', ensure)
    monkeypatch.setattr(supervisor, 'fence_generation', fence)
    request_reader, backend_reader = asyncio.StreamReader(), asyncio.StreamReader()
    request_reader.feed_data(frame(request_body, request_kind))
    request_reader.feed_eof()
    backend_reader.feed_data(response)
    if eof:
        backend_reader.feed_eof()
    backend_writer = Writer()

    async def connect(*args, **kwargs):
        return backend_reader, backend_writer

    monkeypatch.setattr(asyncio, 'open_connection', connect)
    return SimpleNamespace(supervisor=supervisor, generation=generation, fences=fences,
        reader=request_reader, backend_reader=backend_reader, backend_writer=backend_writer)


@pytest.mark.asyncio
async def test_completed_phase_retains_response_charge_through_client_drain(monkeypatch):
    request = SecureSerializer.serialize_request({'op': 'phase', 'materialize_bytes': 4})
    response = frame(SecureSerializer.serialize_response({'status': 'success'}),
                     MessageType.REMOTE_TENSOR)
    h = rig(monkeypatch, response, request_kind=MessageType.REMOTE_TENSOR,
            request_body=request)
    entered = asyncio.Event()

    async def blocked_delivery(*args, **kwargs):
        entered.set()
        await asyncio.Future()

    monkeypatch.setattr(h.supervisor, '_write_completed_reply', blocked_delivery)
    task = asyncio.create_task(h.supervisor._handle_connection(h.reader, Writer()))
    await entered.wait()
    assert h.supervisor.response_budget.used > 0
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert h.supervisor.response_budget.used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('size', [0, 31, 3 * framing.RESPONSE_CHUNK_BYTES + 73])
async def test_completed_frame_is_exact_and_transport_queue_is_bounded(monkeypatch, size):
    response = frame(b'x' * size)
    h = rig(monkeypatch, response)
    writer = Writer()
    await h.supervisor._handle_connection(h.reader, writer)
    assert writer.transport.delivered == response
    assert writer.transport.peak <= framing.RESPONSE_MAX_QUEUED_BYTES
    assert all(len(part) <= framing.RESPONSE_CHUNK_BYTES for part in writer.writes)
    assert not writer.transport.aborted and not h.fences
    assert h.supervisor.generation is h.generation


@pytest.mark.asyncio
async def test_incomplete_backend_reply_publishes_nothing_until_complete(monkeypatch):
    response = frame(b'x' * (2 * framing.RESPONSE_CHUNK_BYTES))
    cut = len(response) // 2
    h = rig(monkeypatch, response[:cut], eof=False)
    writer = Writer()
    task = asyncio.create_task(h.supervisor._handle_connection(h.reader, writer))
    try:
        for _ in range(10):
            await asyncio.sleep(0)
        assert h.backend_writer.writes, 'request must reach backend first'
        assert not task.done() and not writer.writes
        h.backend_reader.feed_data(response[cut:])
        h.backend_reader.feed_eof()
        await asyncio.wait_for(task, 1)
        assert writer.transport.delivered == response and not h.fences
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_truncated_worker_reply_is_typed_before_publication(monkeypatch):
    h = rig(monkeypatch, frame(b'never publish this success')[:-5])
    writer = Writer()
    await h.supervisor._handle_connection(h.reader, writer)
    delivered = bytes(writer.transport.delivered)
    assert delivered[0] == MessageType.ERROR
    assert len(delivered) == 9 + struct.unpack('>Q', delivered[1:9])[0]
    error = SecureSerializer.deserialize_response(delivered[9:])
    assert error['code'] == 'WORKER_GENERATION_FAILED'
    assert error['reason'] == 'worker_connection_lost'
    assert h.fences == ['worker_connection_lost']


@pytest.mark.asyncio
async def test_backend_deadline_is_typed_and_fences_worker_before_publication(monkeypatch):
    h = rig(monkeypatch, b'', eof=False)
    h.supervisor.request_timeout = .02
    writer = Writer()
    await asyncio.wait_for(h.supervisor._handle_connection(h.reader, writer), .5)
    delivered = bytes(writer.transport.delivered)
    assert delivered[0] == MessageType.ERROR
    assert len(delivered) == 9 + struct.unpack('>Q', delivered[1:9])[0]
    error = SecureSerializer.deserialize_response(delivered[9:])
    assert error['code'] == 'WORKER_GENERATION_FAILED'
    assert error['reason'] == 'worker_deadline_exceeded'
    assert h.fences == ['worker_deadline_exceeded']


@pytest.mark.asyncio
@pytest.mark.parametrize('error', [ConnectionResetError('client left'),
                                 BrokenPipeError('client left'),
                                 RuntimeError('client writer failed')])
async def test_client_delivery_failure_aborts_without_fencing_or_appending(monkeypatch, error):
    response = frame(b'x' * (3 * framing.RESPONSE_CHUNK_BYTES))
    h = rig(monkeypatch, response)
    writer = Writer(failure=error, fail_drain=3)
    # Connection handlers may report or propagate the delivery exception; both
    # must preserve the healthy worker and abandon the partial public frame.
    try:
        await h.supervisor._handle_connection(h.reader, writer)
    except type(error):
        pass
    assert writer.transport.aborted and not writer.transport.pending
    assert not h.fences and h.supervisor.generation is h.generation
    written = b''.join(writer.writes)
    assert 9 < len(written) < len(response)
    assert written == response[:len(written)]


@pytest.mark.asyncio
async def test_slow_client_deadline_is_not_a_worker_deadline(monkeypatch):
    monkeypatch.setattr(framing, 'RESPONSE_WRITE_TIMEOUT_SECONDS', .02)
    h = rig(monkeypatch, frame(b'x' * (3 * framing.RESPONSE_CHUNK_BYTES)))
    writer = Writer(block_drain=3)
    # The helper's own .02s deadline must finish the handler; an outer watchdog
    # cancellation would otherwise hide a missing delivery timeout.
    await asyncio.wait_for(h.supervisor._handle_connection(h.reader, writer), .5)
    assert writer.blocked.is_set() and writer.transport.aborted
    assert not h.fences and h.supervisor.generation is h.generation
    assert len(writer.writes) == 2  # header, first payload chunk; no error frame


@pytest.mark.asyncio
@pytest.mark.parametrize('close_error', [False, True])
async def test_cancelled_client_delivery_aborts_without_fencing(monkeypatch, close_error):
    h = rig(monkeypatch, frame(b'x' * (3 * framing.RESPONSE_CHUNK_BYTES)))
    writer = Writer(block_drain=3)
    if close_error:
        async def broken_close():
            raise ConnectionResetError('socket already lost during cleanup')
        monkeypatch.setattr(writer, 'wait_closed', broken_close)
        monkeypatch.setattr(h.backend_writer, 'wait_closed', broken_close)
    task = asyncio.create_task(h.supervisor._handle_connection(h.reader, writer))
    try:
        await asyncio.wait_for(writer.blocked.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert writer.transport.aborted and not writer.transport.pending
        assert not h.fences and h.supervisor.generation is h.generation
        assert len(writer.writes) == 2
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_poisoned_worker_is_fenced_before_any_response_bytes(monkeypatch):
    body = SecureSerializer.serialize_response(dict(status='error', message='illegal memory access'))
    h = rig(monkeypatch, frame(body, MessageType.ERROR))
    writer = Writer()
    original_fence = h.supervisor.fence_generation

    async def fence(owner, *, reason):
        assert not writer.writes
        await original_fence(owner, reason=reason)

    monkeypatch.setattr(h.supervisor, 'fence_generation', fence)
    await h.supervisor._handle_connection(h.reader, writer)
    delivered = bytes(writer.transport.delivered)
    error = SecureSerializer.deserialize_response(delivered[9:])
    assert error['reason'] == 'poisoned_cuda_context'
    assert h.fences == ['poisoned_cuda_context']


@pytest.mark.asyncio
async def test_legacy_subgraph_self_framing_is_unchanged(monkeypatch):
    response = b'legacy self-framed subgraph result'
    h = rig(monkeypatch, response, request_kind=MessageType.EXECUTE_SUBGRAPH)
    writer = Writer()
    await h.supervisor._handle_connection(h.reader, writer)
    assert writer.transport.delivered == response
    assert not h.fences
