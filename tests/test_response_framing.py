"""CPU wire, ownership and failure contracts for bounded response writes."""

import asyncio
from collections import deque
from types import SimpleNamespace

import pytest

from djinn.wire import response_framing as framing


class Transport:
    def __init__(self):
        self.low, self.high = 16 * 1024, 64 * 1024
        self.original_limits = (self.low, self.high)
        self.limit_changes = []
        self.pending = deque()
        self.queued = 0
        self.peak = 0
        self.aborted = False
        self.closed = False
        self.delivered = bytearray()
        self.partial_sends = 0

    def get_write_buffer_limits(self):
        return self.low, self.high

    def set_write_buffer_limits(self, high=None, low=None):
        assert 0 <= low <= high
        self.low, self.high = low, high
        self.limit_changes.append((low, high))

    def get_write_buffer_size(self):
        return self.queued

    def write(self, data):
        if self.closed:
            raise ConnectionResetError("closed")
        self.pending.append(memoryview(data))
        self.queued += len(data)
        self.peak = max(self.peak, self.queued)

    def flush_to(self, retained_bytes):
        # A transport owns the cursor when its socket accepts only a prefix.
        # Deliberately make every socket send short relative to a body chunk.
        while self.queued > retained_bytes:
            data = self.pending[0]
            count = min(len(data), 4093, self.queued - retained_bytes)
            self.delivered.extend(data[:count])
            self.partial_sends += 1
            self.queued -= count
            if count == len(data):
                self.pending.popleft()
            else:
                self.pending[0] = data[count:]

    def abort(self):
        self.aborted = self.closed = True
        self.pending.clear()
        self.queued = 0


class Writer:
    def __init__(self, *, failure=None, fail_drain=None, block_drain=None):
        self.transport = Transport()
        self.writes = []
        self.drains = 0
        self.failure = failure
        self.fail_drain = fail_drain
        self.block_drain = block_drain
        self.blocked = asyncio.Event()
        self.release = asyncio.Event()
        self.wait_closed_calls = 0

    def write(self, data):
        self.writes.append(data)
        self.transport.write(data)
        # This is deliberately misleading: StreamWriter.write is not a raw
        # socket send, and the framing helper must not retry using its return.
        return 1

    async def drain(self):
        self.drains += 1
        if self.drains == self.fail_drain:
            raise self.failure
        if self.drains == self.block_drain:
            self.blocked.set()
            await self.release.wait()
        if self.transport.queued > self.transport.high:
            self.transport.flush_to(self.transport.low)

    def is_closing(self):
        return self.transport.closed

    def close(self):
        if not self.transport.aborted:
            self.transport.flush_to(0)
        self.transport.closed = True

    async def wait_closed(self):
        self.wait_closed_calls += 1

    def get_extra_info(self, name):
        return ("127.0.0.1", 40000) if name == "peername" else None


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [0, 1, 1024 * 1024, 2 * 1024 * 1024 + 73])
async def test_exact_wire_immutable_owner_bounded_queue_and_partial_send_cursor(size):
    body = (bytes(range(251)) * (size // 251 + 1))[:size]
    writer = Writer()
    await framing.write_bounded_response(writer, 0x03, body)

    assert writer.writes[0] == b"\x03" + size.to_bytes(8, "big")
    assert type(writer.writes[0]) is bytes
    chunks = writer.writes[1:]
    assert len(chunks) == (size + framing.RESPONSE_CHUNK_BYTES - 1) // framing.RESPONSE_CHUNK_BYTES
    assert all(isinstance(chunk, memoryview) and chunk.readonly and chunk.obj is body
               and 0 < len(chunk) <= framing.RESPONSE_CHUNK_BYTES for chunk in chunks)
    # Each write has one drain, plus the initial and restored-watermark drains.
    assert writer.drains == len(writer.writes) + 2
    assert writer.transport.peak <= framing.RESPONSE_MAX_QUEUED_BYTES
    assert writer.transport.limit_changes == [
        (framing.RESPONSE_WRITE_LOW_WATER, framing.RESPONSE_WRITE_HIGH_WATER),
        writer.transport.original_limits,
    ]
    assert not writer.transport.aborted

    # drain is not completion. The queued slices still own the original bytes,
    # and closing the transport flushes their remaining bytes exactly once.
    assert all(part.obj is body or part.obj is writer.writes[0]
               for part in writer.transport.pending)
    writer.close()
    assert writer.transport.delivered == b"\x03" + size.to_bytes(8, "big") + body
    if size > framing.RESPONSE_CHUNK_BYTES:
        assert writer.transport.partial_sends > len(writer.writes)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [bytearray(b"mutable"), memoryview(b"view")])
async def test_refuses_non_bytes_before_writing(body):
    writer = Writer()
    with pytest.raises(TypeError, match="immutable"):
        await framing.write_bounded_response(writer, 1, body)
    assert writer.writes == []
    assert writer.transport.limit_changes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectionResetError("reset"), BrokenPipeError("broken"),
                                   RuntimeError("unexpected drain failure")])
async def test_disconnect_or_failure_aborts_and_restores_without_retry(error):
    writer = Writer(failure=error, fail_drain=3)
    with pytest.raises(type(error), match=str(error)):
        await framing.write_bounded_response(writer, 2, b"x" * (2 * framing.RESPONSE_CHUNK_BYTES))
    assert len(writer.writes) == 2  # Header and first body chunk only.
    assert writer.transport.aborted and not writer.transport.pending
    assert writer.transport.get_write_buffer_limits() == writer.transport.original_limits


@pytest.mark.asyncio
async def test_write_exception_after_accepting_a_prefix_never_retries(monkeypatch):
    writer = Writer()
    original_write = writer.write

    def ambiguous_write(data):
        original_write(data)
        if len(writer.writes) == 2:
            raise RuntimeError("write accepted an unknown prefix")

    monkeypatch.setattr(writer, "write", ambiguous_write)
    with pytest.raises(RuntimeError, match="unknown prefix"):
        await framing.write_bounded_response(writer, 2, b"x" * (2 * framing.RESPONSE_CHUNK_BYTES))
    assert len(writer.writes) == 2
    assert writer.transport.aborted and not writer.transport.pending
    assert writer.transport.get_write_buffer_limits() == writer.transport.original_limits


@pytest.mark.asyncio
async def test_cancellation_aborts_pending_body_and_preserves_cancellation():
    writer = Writer(block_drain=3)
    task = asyncio.create_task(framing.write_bounded_response(
        writer, 2, b"x" * (2 * framing.RESPONSE_CHUNK_BYTES)
    ))
    await asyncio.wait_for(writer.blocked.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert writer.transport.aborted and not writer.transport.pending
    assert len(writer.writes) == 2
    assert writer.transport.get_write_buffer_limits() == writer.transport.original_limits


@pytest.mark.asyncio
async def test_one_total_deadline_aborts_a_stalled_reader(monkeypatch):
    monkeypatch.setattr(framing, "RESPONSE_WRITE_TIMEOUT_SECONDS", 0.02)
    writer = Writer(block_drain=3)
    with pytest.raises(TimeoutError):
        await framing.write_bounded_response(writer, 2, b"x" * (2 * framing.RESPONSE_CHUNK_BYTES))
    assert writer.transport.aborted and not writer.transport.pending
    assert len(writer.writes) == 2
    assert writer.transport.get_write_buffer_limits() == writer.transport.original_limits


@pytest.mark.asyncio
async def test_progress_does_not_restart_the_total_deadline(monkeypatch):
    monkeypatch.setattr(framing, "RESPONSE_WRITE_TIMEOUT_SECONDS", 0.05)
    writer = Writer()
    original_drain = writer.drain

    async def slow_progress():
        await original_drain()
        await asyncio.sleep(0.01)

    monkeypatch.setattr(writer, "drain", slow_progress)
    with pytest.raises(TimeoutError):
        await framing.write_bounded_response(writer, 2, b"x" * (8 * framing.RESPONSE_CHUNK_BYTES))
    assert 2 <= writer.drains < 11
    assert len(writer.writes) < 9
    assert writer.transport.aborted
    assert writer.transport.get_write_buffer_limits() == writer.transport.original_limits


@pytest.mark.asyncio
async def test_queue_bound_is_checked_and_violation_aborts(monkeypatch):
    writer = Writer()
    original_write = writer.write

    def oversize_queue(data):
        original_write(data)
        writer.transport.queued = framing.RESPONSE_MAX_QUEUED_BYTES + 1

    monkeypatch.setattr(writer, "write", oversize_queue)
    with pytest.raises(RuntimeError, match="bounded write queue"):
        await framing.write_bounded_response(writer, 2, b"body")
    assert writer.transport.aborted
    assert len(writer.writes) == 1
    assert writer.transport.get_write_buffer_limits() == writer.transport.original_limits


@pytest.mark.asyncio
async def test_profile_writer_proxy_observes_exact_schedule_without_body_conversion():
    from OSDI_Evaluation.resubmission_replay.response_attribution.service_tracing import WriterProxy
    from OSDI_Evaluation.resubmission_replay.response_attribution.tracing import Recorder

    recorder = Recorder("worker")
    writer = Writer()
    proxy = WriterProxy(writer, recorder, "worker", {"connection": 1})
    body = b"x" * (framing.RESPONSE_CHUNK_BYTES + 1)
    await framing.write_bounded_response(proxy, 2, body)
    writes = [event for event in recorder.events if event["name"] == "worker_write"]
    drains = [event for event in recorder.events if event["name"] == "worker_drain"]
    assert [event["bytes"] for event in writes] == [9, framing.RESPONSE_CHUNK_BYTES, 1]
    assert len(drains) == len(writes) + 2
    assert all(event["write_buffer_after"] <= framing.RESPONSE_MAX_QUEUED_BYTES
               for event in writes)
    assert all(view.obj is body for view in writer.writes[1:])
    writer.close()
    assert writer.transport.delivered == b"\x02" + len(body).to_bytes(8, "big") + body


@pytest.mark.asyncio
async def test_real_asyncio_loopback_preserves_exact_frame_for_slow_reads():
    body = bytes(range(251)) * 9000
    finished = asyncio.get_running_loop().create_future()

    async def serve(reader, writer):
        try:
            await framing.write_bounded_response(writer, 5, body)
            writer.close()
            await writer.wait_closed()
            finished.set_result(None)
        except BaseException as error:
            framing.abort_response(writer)
            finished.set_exception(error)

    listener = await asyncio.start_server(serve, "127.0.0.1", 0)
    async with listener:
        reader, writer = await asyncio.open_connection("127.0.0.1", listener.sockets[0].getsockname()[1])
        try:
            assert await reader.readexactly(9) == b"\x05" + len(body).to_bytes(8, "big")
            received = bytearray()
            while True:
                part = await asyncio.wait_for(reader.read(17011), 2)
                if not part:
                    break
                received.extend(part)
                await asyncio.sleep(0)
            assert received == body
            await asyncio.wait_for(finished, 2)
        finally:
            writer.close()
            await writer.wait_closed()


class Reader:
    def __init__(self, data):
        self.data = data
        self.position = 0

    async def readexactly(self, size):
        result = self.data[self.position:self.position + size]
        self.position += len(result)
        if len(result) != size:
            raise asyncio.IncompleteReadError(result, size)
        return result


def server_fixture(monkeypatch, body, *, keep_alive=False):
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.server.server import DjinnServer, ModelExecutionSerializer
    from djinn.wire.transport.protocol import MessageType

    monkeypatch.delenv("DJINN_TRAFFIC_RECEIPTS_PATH", raising=False)
    monkeypatch.delenv("DJINN_ENABLE_RING_TURNOVER", raising=False)
    server = object.__new__(DjinnServer)
    server.node_id = "test-worker"
    lifecycle = []

    async def acquire(**kwargs):
        lifecycle.append("acquire")
        return True

    async def release(*args, **kwargs):
        lifecycle.append("release")

    async def execute(request):
        lifecycle.append("execute")
        return {"status": "success", "result": None}

    server.flow_controller = SimpleNamespace(acquire=acquire, release=release)
    server._handle_execute_model = execute
    monkeypatch.setattr(ModelExecutionSerializer, "serialize_execute_response_segments", lambda **kwargs: body)
    payload = SecureSerializer.serialize_request({
        "_request_id": "framing-test", "_keep_alive": keep_alive,
    })
    request = bytes([MessageType.EXECUTE_MODEL]) + len(payload).to_bytes(8, "big") + payload
    return server, request, lifecycle, int(MessageType.EXECUTE_MODEL)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [47, 1024 * 1024, 1024 * 1024 + 1])
async def test_server_preserves_small_writes_large_views_and_legacy_connection_policy(monkeypatch, size):
    body = b"x" * size
    monkeypatch.setenv("DJINN_MODEL_KEEP_ALIVE", "0")
    server, request, lifecycle, kind = server_fixture(monkeypatch, body, keep_alive=True)
    writer = Writer()
    reader = Reader(request + request)
    await server._handle_connection(reader, writer)
    assert lifecycle == ["acquire", "execute", "release"]
    assert reader.position == len(request)  # With keep-alive off, EXECUTE_MODEL never reuses.
    assert writer.is_closing() and writer.wait_closed_calls == 1
    assert writer.transport.delivered == bytes([kind]) + size.to_bytes(8, "big") + body
    if size <= framing.RESPONSE_CHUNK_BYTES:
        assert writer.writes == [bytes([kind]), size.to_bytes(8, "big"), body]
        assert writer.writes[-1] is body
        assert writer.drains == 2  # Original response drain and connection-finally drain.
        assert not writer.transport.limit_changes
    else:
        assert [len(data) for data in writer.writes] == [9, framing.RESPONSE_CHUNK_BYTES, 1]
        assert all(data.obj is body for data in writer.writes[1:])
        assert writer.drains == len(writer.writes) + 3  # Helper plus connection-finally.


@pytest.mark.asyncio
async def test_server_serves_consecutive_model_requests_on_one_connection(monkeypatch):
    body = b"x" * 47
    monkeypatch.delenv("DJINN_MODEL_KEEP_ALIVE", raising=False)
    server, request, lifecycle, kind = server_fixture(monkeypatch, body)
    writer = Writer()
    reader = Reader(request + request)
    await server._handle_connection(reader, writer)
    # Each complete exchange leaves a message boundary; a clean EOF ends the loop.
    assert lifecycle == ["acquire", "execute", "release"] * 2
    assert reader.position == 2 * len(request)
    frame = bytes([kind]) + len(body).to_bytes(8, "big") + body
    assert writer.transport.delivered == frame + frame
    assert writer.is_closing() and writer.wait_closed_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("send failed"), ConnectionResetError("lost peer")])
@pytest.mark.parametrize("large", [False, True])
async def test_server_never_appends_error_after_response_started(monkeypatch, error, large):
    body = b"x" * (framing.RESPONSE_CHUNK_BYTES + 1 if large else 13)
    server, request, lifecycle, kind = server_fixture(monkeypatch, body)
    writer = Writer(failure=error, fail_drain=3 if large else 1)
    await server._handle_connection(Reader(request), writer)
    assert lifecycle == ["acquire", "execute", "release"]
    expected = [9, framing.RESPONSE_CHUNK_BYTES] if large else [1, 8, len(body)]
    assert [len(data) for data in writer.writes] == expected
    assert writer.writes[0][0] == kind
    assert writer.transport.aborted and not writer.transport.pending
    assert writer.wait_closed_calls == 1


@pytest.mark.asyncio
async def test_server_preserves_error_reply_before_response_started(monkeypatch):
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.server.server import ModelExecutionSerializer
    from djinn.wire.transport.protocol import MessageType

    server, request, lifecycle, _ = server_fixture(monkeypatch, b"unused")

    def cannot_serialize(**kwargs):
        raise ValueError("cannot serialize output")

    monkeypatch.setattr(ModelExecutionSerializer, "serialize_execute_response_segments", cannot_serialize)
    writer = Writer()
    await server._handle_connection(Reader(request), writer)
    assert lifecycle == ["acquire", "execute", "release"]
    assert len(writer.writes) == 3 and writer.writes[0] == bytes([MessageType.ERROR])
    assert int.from_bytes(writer.writes[1], "big") == len(writer.writes[2])
    assert SecureSerializer.deserialize_response(writer.writes[2]) == {
        "status": "error", "message": "cannot serialize output",
    }
    assert not writer.transport.aborted and writer.wait_closed_calls == 1


@pytest.mark.asyncio
async def test_server_does_not_execute_after_failed_overload_reply(monkeypatch):
    from djinn.wire.transport.protocol import MessageType

    server, request, lifecycle, _ = server_fixture(monkeypatch, b"unused")

    async def refuse(**kwargs):
        lifecycle.append("refuse")
        return False

    server.flow_controller.acquire = refuse
    writer = Writer(failure=RuntimeError("failed overload frame"), fail_drain=1)
    await server._handle_connection(Reader(request), writer)
    assert lifecycle == ["refuse"]
    assert len(writer.writes) == 3 and writer.writes[0] == bytes([MessageType.ERROR])
    assert writer.transport.aborted and writer.wait_closed_calls == 1


@pytest.mark.asyncio
async def test_server_cancellation_aborts_and_waits_for_connection_close(monkeypatch):
    server, request, lifecycle, kind = server_fixture(monkeypatch, b"x" * (framing.RESPONSE_CHUNK_BYTES + 1))
    writer = Writer(block_drain=3)
    task = asyncio.create_task(server._handle_connection(Reader(request), writer))
    await asyncio.wait_for(writer.blocked.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert lifecycle == ["acquire", "execute", "release"]
    assert [len(data) for data in writer.writes] == [9, framing.RESPONSE_CHUNK_BYTES]
    assert writer.transport.aborted and writer.wait_closed_calls == 1


@pytest.mark.asyncio
async def test_connection_cleanup_closes_even_if_final_drain_fails(monkeypatch):
    server, request, _, _ = server_fixture(monkeypatch, b"small")
    writer = Writer(failure=ConnectionResetError("cleanup"), fail_drain=2)
    await server._handle_connection(Reader(request), writer)
    assert writer.is_closing() and writer.transport.aborted
    assert writer.wait_closed_calls == 0  # Abort immediately; do not enter another await.
    assert len(writer.writes) == 3


@pytest.mark.asyncio
async def test_connection_close_has_a_bounded_deadline(monkeypatch):
    import djinn.server.server as server_module

    monkeypatch.setattr(server_module, "RESPONSE_CLOSE_TIMEOUT_SECONDS", 0.02)
    server, request, _, _ = server_fixture(monkeypatch, b"small")
    writer = Writer()

    async def never_closed():
        writer.wait_closed_calls += 1
        await asyncio.Event().wait()

    monkeypatch.setattr(writer, "wait_closed", never_closed)
    await server._handle_connection(Reader(request), writer)
    assert writer.transport.aborted and writer.wait_closed_calls == 1
    assert len(writer.writes) == 3


@pytest.mark.asyncio
async def test_cleanup_deadline_covers_both_stalled_drain_and_close(monkeypatch):
    import djinn.server.server as server_module

    monkeypatch.setattr(server_module, "RESPONSE_CLOSE_TIMEOUT_SECONDS", 0.02)
    server, request, _, _ = server_fixture(monkeypatch, b"small")
    writer = Writer(block_drain=2)

    async def never_closed():
        writer.wait_closed_calls += 1
        await asyncio.Event().wait()

    monkeypatch.setattr(writer, "wait_closed", never_closed)
    task = asyncio.create_task(server._handle_connection(Reader(request), writer))
    try:
        # wait_for would cancel the task a second time and mask a consumed
        # timeout cancellation followed by an unbounded wait_closed.
        done, _ = await asyncio.wait({task}, timeout=0.2)
        assert task in done, "cleanup exceeded its total deadline"
        await task
        assert writer.is_closing() and writer.transport.aborted
        assert writer.wait_closed_calls == 0
        assert len(writer.writes) == 3
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
