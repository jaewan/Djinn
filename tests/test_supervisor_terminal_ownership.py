"""Terminal handler aliases must not pin response backing through native errors."""
import asyncio
import socket
import struct
from types import SimpleNamespace
import weakref

import pytest

from djinn.core.secure_serializer import SecureSerializer
from djinn.server import worker_supervisor as module
from djinn.wire import response_framing as framing
from djinn.wire.transport.protocol import MessageType
from tests.test_response_framing import Writer
from tests.test_supervisor_bounded_delivery import frame, rig


async def wait_until(predicate, seconds=10):
    async with asyncio.timeout(seconds):
        while not predicate():
            await asyncio.sleep(.005)


def traceback_functions(error):
    """Return diagnostic scalars without retaining traceback/frame objects."""
    names = []
    traceback = error.__traceback__
    while traceback is not None:
        names.append(traceback.tb_frame.f_code.co_name)
        traceback = traceback.tb_next
    return tuple(names)


@pytest.mark.asyncio
async def test_native_reset_exception_does_not_own_terminal_response(monkeypatch):
    """Keep the real socket exception alive, without a response-owning proxy."""
    payload_bytes = 16 * 1024**2
    frames, errors, fences = [], [], []
    error_identity = []
    handlers, backend_handlers = set(), set()
    references = {}
    terminal = dict(handler=False, public_close=False, backend_close=False)
    callback_errors = []
    backend_sent = asyncio.Event()
    backend_released = asyncio.Event()
    expected_length = []

    class Frame(bytearray):
        def __init__(self, size):
            super().__init__(size)
            frames.append(weakref.ref(self))

    # Change only the supervisor's allocation lookup; no payload/write wrappers.
    monkeypatch.setattr(module, 'bytearray', Frame, raising=False)
    supervisor = module.WorkerSupervisor(public_host='127.0.0.1', public_port=0,
                                         child_arguments=[], request_timeout=10)
    generation = SimpleNamespace(number=1, epoch='unchanged',
                                 process=SimpleNamespace(poll=lambda: None))
    supervisor._generation = generation

    async def ensure():
        return generation

    async def fence(owner, *, reason):
        fences.append(reason)

    monkeypatch.setattr(supervisor, 'ensure_generation', ensure)
    monkeypatch.setattr(supervisor, 'fence_generation', fence)

    async def backend(reader, writer):
        task = asyncio.current_task()
        backend_handlers.add(task)
        body = None
        try:
            header = await reader.readexactly(9)
            await reader.readexactly(int.from_bytes(header[1:], 'big'))
            body = SecureSerializer.serialize_response_segments(dict(status='success', data=b'z'*payload_bytes))
            expected_length.append(len(body))
            await framing.write_bounded_response(writer, MessageType.GET_CAPABILITIES, body)
            backend_sent.set()
        finally:
            await framing.close_bounded_writer(writer)
            body = None
            backend_released.set()
            backend_handlers.discard(task)

    backend_server = await asyncio.start_server(backend, '127.0.0.1', 0)
    supervisor.internal_port = backend_server.sockets[0].getsockname()[1]

    def public_closed(future):
        error = future.exception()
        if error is not None:
            errors.append(error)  # Intentional exception root, not a payload root.
            error_identity.append((id(error), type(error).__name__, str(error)))
        terminal['public_close'] = True

    def backend_closed(future):
        if future.exception() is not None:
            callback_errors.append('backend close error')
        terminal['backend_close'] = True

    def done(task):
        handlers.discard(task)
        if task.cancelled() or task.exception() is not None:
            callback_errors.append('handler failed or cancelled')
        terminal['handler'] = True

    def observe_task(protocol_ref):
        task = protocol_ref()._task
        handlers.add(task)
        references['task'] = weakref.ref(task)
        task.add_done_callback(done)

    def connected(reader, writer):
        references.update(protocol=weakref.ref(writer._protocol), transport=weakref.ref(writer.transport))
        writer._protocol._closed.add_done_callback(public_closed)
        asyncio.get_running_loop().call_soon(observe_task, references['protocol'])
        return supervisor._handle_connection(reader, writer)

    def blocked():
        protocol = references.get('protocol', lambda: None)()
        transport = references.get('transport', lambda: None)()
        task = references.get('task', lambda: None)()
        return (backend_sent.is_set() and protocol is not None and protocol._paused
                and any(not waiter.done() for waiter in protocol._drain_waiters)
                and transport.get_write_buffer_size() > 0 and task is not None and not task.done())

    def observe_backend_close():
        for transport in asyncio.get_running_loop()._transports.values():
            peer = transport.get_extra_info('peername')
            if not transport.is_closing() and peer is not None and peer[1] == supervisor.internal_port:
                transport.get_protocol()._closed.add_done_callback(backend_closed)
                references['backend_transport'] = weakref.ref(transport)
                return True
        return False

    public_server = await asyncio.start_server(connected, '127.0.0.1', 0)
    client_writer = None
    try:
        client_reader, client_writer = await asyncio.open_connection('127.0.0.1', public_server.sockets[0].getsockname()[1])
        client_writer.write(bytes([MessageType.GET_CAPABILITIES]) + (2).to_bytes(8, 'big') + b'{}')
        await client_writer.drain()
        header = await asyncio.wait_for(client_reader.readexactly(9), 10)
        assert header[0] == MessageType.GET_CAPABILITIES
        assert int.from_bytes(header[1:], 'big') == expected_length[0] > payload_bytes
        await wait_until(blocked)
        assert observe_backend_close()
        assert len(frames) == 1 and frames[0]() is not None
        assert supervisor.response_budget.used > 0
        client_writer.get_extra_info('socket').setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
        client_writer.transport.abort()
        await wait_until(lambda: all(terminal.values()) and not handlers and backend_released.is_set())
        assert not callback_errors
        assert len(errors) == 1 and isinstance(errors[0], ConnectionResetError) and errors[0].__traceback__ is not None
        assert error_identity == [(id(errors[0]), type(errors[0]).__name__, str(errors[0]))]
        assert supervisor.generation is generation and not fences
        assert all(getattr(supervisor, key+'_budget').used == 0 for key in ('request','response','control'))
        assert all(references[key]() is None or references[key]().get_write_buffer_size() == 0
                   for key in ('transport','backend_transport'))
        # Scalar assertion avoids pytest retaining/rendering the 16-MiB object.
        frame_alive = frames[0]() is not None
        assert not frame_alive, 'terminal response backing is retained through the real native reset exception'
        assert isinstance(errors[0], ConnectionResetError) and errors[0].__traceback__ is not None
        assert '_handle_connection' in traceback_functions(errors[0])
    finally:
        if client_writer is not None:
            client_writer.transport.abort()
            try:
                await client_writer.wait_closed()
            except OSError:
                pass
        public_server.close()
        backend_server.close()
        await public_server.wait_closed()
        await backend_server.wait_closed()
        for task in tuple(handlers | backend_handlers):
            task.cancel()
        if handlers or backend_handlers:
            await asyncio.gather(*tuple(handlers | backend_handlers), return_exceptions=True)


def terminal_rig(monkeypatch):
    """Existing deterministic fixture, with copying rather than owning logs."""
    frames, payloads = [], []

    class Frame(bytearray):
        def __init__(self, size):
            super().__init__(size)
            frames.append(weakref.ref(self))

    class Payload(bytearray):
        pass

    class RequestReader:
        def __init__(self):
            payload = Payload(b'input payload')
            payloads.append(weakref.ref(payload))
            self.parts = [bytes([MessageType.GET_CAPABILITIES])+len(payload).to_bytes(8,'big'), payload]

        async def readexactly(self, count):
            result = self.parts.pop(0)
            assert len(result) == count
            return result

    class CopyingWriter(Writer):
        def write(self, data):
            # The existing Writer intentionally keeps original views in its log;
            # that independent owner would invalidate these retirement assertions.
            return super().write(bytes(data))

    monkeypatch.setattr(module, 'bytearray', Frame, raising=False)
    h = rig(monkeypatch, frame(b'x'*(2*framing.RESPONSE_CHUNK_BYTES+31)))
    h.reader = RequestReader()
    h.backend_writer = CopyingWriter()
    h.public_writer = CopyingWriter()
    h.frames, h.payloads = frames, payloads

    async def connect(*args, **kwargs):
        return h.backend_reader, h.backend_writer

    monkeypatch.setattr(asyncio, 'open_connection', connect)
    return h


def assert_terminal_released(h):
    assert len(h.frames) == len(h.payloads) == 1
    frame_alive = h.frames[0]() is not None
    payload_alive = h.payloads[0]() is not None
    assert not frame_alive and not payload_alive
    assert all(getattr(h.supervisor, key+'_budget').used == 0 for key in ('request','response','control'))
    assert not h.fences and h.supervisor.generation is h.generation


@pytest.mark.asyncio
async def test_close_error_preserves_exception_and_retires_terminal_aliases(monkeypatch):
    h = terminal_rig(monkeypatch)
    errors = []

    async def broken_close():
        error = ConnectionResetError('native-style terminal close failure')
        errors.append(error)
        raise error

    monkeypatch.setattr(h.public_writer, 'wait_closed', broken_close)
    await h.supervisor._handle_connection(h.reader, h.public_writer)
    assert len(errors) == 1 and errors[0].__traceback__ is not None
    assert str(errors[0]) == 'native-style terminal close failure'
    assert_terminal_released(h)


@pytest.mark.asyncio
async def test_repeated_cancellation_retires_aliases_only_after_close_attempts(monkeypatch):
    h = terminal_rig(monkeypatch)
    backend_close, public_close = asyncio.Event(), asyncio.Event()

    async def blocked_backend_close():
        backend_close.set()
        await asyncio.Future()

    async def blocked_public_close():
        public_close.set()
        await asyncio.Future()

    monkeypatch.setattr(h.backend_writer, 'wait_closed', blocked_backend_close)
    monkeypatch.setattr(h.public_writer, 'wait_closed', blocked_public_close)
    task = asyncio.create_task(h.supervisor._handle_connection(h.reader, h.public_writer))
    try:
        await asyncio.wait_for(backend_close.wait(), 1)
        assert h.payloads[0]() is not None and h.frames[0]() is not None
        assert h.supervisor.request_budget.used > 0 and h.supervisor.response_budget.used > 0
        task.cancel()
        await asyncio.wait_for(public_close.wait(), 1)
        assert h.payloads[0]() is not None and h.frames[0]() is not None
        assert h.supervisor.request_budget.used > 0 and h.supervisor.response_budget.used > 0
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert_terminal_released(h)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_terminal_local_retirement_preserves_transport_owned_ingress_view(monkeypatch):
    h = terminal_rig(monkeypatch)
    borrowed = []
    original_write = h.backend_writer.write

    def retaining_write(data):
        if isinstance(data, memoryview):
            borrowed.append(data)
        return original_write(data)

    monkeypatch.setattr(h.backend_writer, 'write', retaining_write)
    await h.supervisor._handle_connection(h.reader, h.public_writer)
    assert len(borrowed) == 1 and bytes(borrowed[0]) == b'input payload'
    assert h.payloads[0]() is not None  # Independent transport owner remains valid.
    assert h.frames[0]() is None
    assert h.supervisor.request_budget.used == h.supervisor.response_budget.used == 0
    borrowed.clear()  # Simulate this adapter's distinct terminal borrow callback.
    assert_terminal_released(h)
