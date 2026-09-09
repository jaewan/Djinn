import asyncio
import struct

import pytest

from djinn.core.coordinator import CoordinatorConfig, DjinnCoordinator
from djinn.core.secure_serializer import SecureSerializer
from djinn.server.server import DjinnServer
from djinn.wire.transport.protocol import MessageType


def _response_frame(message_type: int, response: dict) -> bytes:
    payload = SecureSerializer.serialize_response(response)
    return struct.pack("B", message_type) + struct.pack(">Q", len(payload)) + payload


class _Reader:
    def __init__(self, frames: list[bytes]):
        self._data = bytearray().join(frames)

    async def readexactly(self, size: int) -> bytes:
        if len(self._data) < size:
            partial = bytes(self._data)
            self._data.clear()
            raise asyncio.IncompleteReadError(partial, size)
        result = bytes(self._data[:size])
        del self._data[:size]
        return result


class _Writer:
    def __init__(self):
        self.data = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        self.data.extend(data)

    async def drain(self) -> None:
        pass

    def is_closing(self) -> bool:
        return self.closed

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        pass

    def get_extra_info(self, name):
        assert name == "peername"
        return ("127.0.0.1", 40000)


@pytest.mark.asyncio
async def test_state_program_requests_reuse_one_serialized_connection(monkeypatch):
    message_type = int(MessageType.EXECUTE_STATE_PROGRAM)
    reader = _Reader([
        _response_frame(message_type, {"status": "success", "sequence": 1}),
        _response_frame(message_type, {"status": "success", "sequence": 2}),
    ])
    writer = _Writer()
    opens = 0

    async def open_connection(host, port):
        nonlocal opens
        assert (host, port) == ("worker", 5556)
        opens += 1
        return reader, writer

    monkeypatch.setattr(asyncio, "open_connection", open_connection)
    coordinator = DjinnCoordinator(CoordinatorConfig(
        node_id="client", server_address="worker:5556"
    ))

    first = await coordinator._send_tcp_request("worker:5556", message_type, b"one")
    second = await coordinator._send_tcp_request("worker:5556", message_type, b"two")

    assert opens == 1
    assert first[0] == second[0] == message_type
    assert SecureSerializer.deserialize_response(first[1])["sequence"] == 1
    assert SecureSerializer.deserialize_response(second[1])["sequence"] == 2
    assert bytes(writer.data) == (
        struct.pack("B", message_type) + struct.pack(">Q", 3) + b"one"
        + struct.pack("B", message_type) + struct.pack(">Q", 3) + b"two"
    )
    assert not writer.closed
    await coordinator.stop()
    assert writer.closed


@pytest.mark.asyncio
async def test_failed_state_program_channel_is_evicted_without_hidden_retry(monkeypatch):
    message_type = int(MessageType.EXECUTE_STATE_PROGRAM)
    writer = _Writer()

    async def open_connection(host, port):
        return _Reader([]), writer

    monkeypatch.setattr(asyncio, "open_connection", open_connection)
    coordinator = DjinnCoordinator(CoordinatorConfig(
        node_id="client", server_address="worker:5556"
    ))

    with pytest.raises(asyncio.IncompleteReadError):
        await coordinator._send_tcp_request("worker:5556", message_type, b"request")

    assert "worker:5556" not in coordinator._state_program_connections
    assert writer.closed


@pytest.mark.asyncio
async def test_state_request_marks_only_program_execution_for_keepalive():
    coordinator = DjinnCoordinator(CoordinatorConfig(
        node_id="client", server_address="worker:5556"
    ))
    observed = []

    async def send(address, message_type, payload):
        observed.append((message_type, SecureSerializer.deserialize_request(payload)))
        response = {"status": "success", "_request_id": observed[-1][1]["_request_id"]}
        return message_type, SecureSerializer.serialize_response(response)

    coordinator._send_tcp_request = send
    await coordinator._state_request(
        MessageType.EXECUTE_STATE_PROGRAM, {"session_id": "s", "epoch": 1}
    )
    await coordinator._state_request(
        MessageType.FENCE, {"session_id": "s", "epoch": 1}
    )

    assert observed[0][1]["_keep_alive"] is True
    assert "_keep_alive" not in observed[1][1]


@pytest.mark.asyncio
async def test_server_connection_loop_accepts_multiple_opted_in_frames():
    message_type = int(MessageType.EXECUTE_STATE_PROGRAM)
    server = object.__new__(DjinnServer)
    reader = _Reader([struct.pack("B", message_type), struct.pack("B", message_type)])
    writer = _Writer()
    calls = 0

    async def handle(reader_arg, writer_arg, received_type, addr):
        nonlocal calls
        assert reader_arg is reader
        assert writer_arg is writer
        assert received_type == message_type
        calls += 1
        return calls == 1

    server._handle_message_type_protocol = handle
    await server._handle_connection(reader, writer)

    assert calls == 2
    assert writer.closed
