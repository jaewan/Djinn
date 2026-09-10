"""Joined socket/codec ownership, compatibility and refusal regressions."""
import asyncio
import contextlib
import json
import socket
import struct
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from djinn.core.coordinator import DjinnCoordinator
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.wire.owned_response import OwnedModelResponse, request_owned_model
from djinn.wire.response_framing import write_bounded_response, close_bounded_writer
from djinn.wire.traffic_accounting import frame_payload_sha256


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", ["binary", "identified", "unidentified"])
@pytest.mark.parametrize("response_kind", [6, 255])
async def test_model_receipts_preserve_control_correlation_and_error_tags(
        monkeypatch, tmp_path, request_kind, response_kind):
    from djinn.core.secure_serializer import SecureSerializer
    path = tmp_path / "receipts.jsonl"
    monkeypatch.setenv("DJINN_TRAFFIC_RECEIPTS_PATH", str(path))
    fields = {"_request_id": "model-receipt-id"} if request_kind == "identified" else {}
    request = b"\x02binary" if request_kind == "binary" else SecureSerializer.serialize_request(fields)
    response = (Codec.serialize_execute_response(torch.ones(2)) if response_kind == 6
                else SecureSerializer.serialize_response({"status": "error", "message": "test"}))
    async with peer(response, outer_kind=response_kind) as address:
        kind, _ = await object.__new__(DjinnCoordinator)._send_tcp_request(address, 6, request)
    assert kind == response_kind
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2
    for row, payload, direction in zip(rows, (request, response), ("client_to_server", "server_to_client")):
        assert row["request_id"] == fields.get("_request_id", "transport:6")
        assert row["message_type"] == 6  # Canonical generic receipts name the request.
        assert row["direction"] == direction
        assert row["serialized_frame_bytes"] == 9 + len(payload)
        assert row["frame_sha256"] == frame_payload_sha256(payload)


@pytest.mark.asyncio
async def test_raw_model_socket_matches_asyncio_tcp_nodelay(monkeypatch):
    loop = asyncio.get_running_loop()
    connect = loop.sock_connect
    observed = []

    async def checked(sock, address):
        observed.append(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
        return await connect(sock, address)

    monkeypatch.setattr(loop, "sock_connect", checked)
    async with peer(Codec.serialize_execute_response(torch.ones(2), {})) as address:
        _, response = await request_owned_model(address, b"request")
    assert observed == [1]
    assert torch.equal(response.result, torch.ones(2))


@contextlib.asynccontextmanager
async def peer(body, *, split=False, outer_kind=6, declared=None):
    errors, tasks = [], set()
    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            header = await reader.readexactly(9)
            assert header[0] == 6
            await reader.readexactly(int.from_bytes(header[1:], 'big'))
            if split:
                frame = bytes([outer_kind]) + (len(body) if declared is None else declared).to_bytes(8, 'big') + body
                for offset in range(0, len(frame), 7):
                    writer.write(frame[offset:offset + 7])
                    await writer.drain()
                    await asyncio.sleep(0)
            elif declared is not None or outer_kind != 6:
                writer.write(bytes([outer_kind]) + (len(body) if declared is None else declared).to_bytes(8, 'big'))
                writer.write(body)
                await writer.drain()
            else:
                await write_bounded_response(writer, 6, body)
        except (ConnectionResetError, BrokenPipeError):
            pass  # A rejecting receiver deliberately closes early.
        except BaseException as exc:
            errors.append(exc)
        finally:
            writer.transport.abort()
            tasks.discard(task)
    server = await asyncio.start_server(handle, '127.0.0.1', 0)
    try:
        yield '127.0.0.1:' + str(server.sockets[0].getsockname()[1])
    finally:
        server.close()
        await server.wait_closed()
        if tasks:
            await asyncio.wait_for(asyncio.gather(*tuple(tasks)), 2)
        assert not errors, errors


def bits(value):
    if not value.numel():
        return torch.empty(0, dtype=torch.uint8)
    return value.detach().contiguous().reshape(-1).view(torch.uint8)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64, torch.float16, torch.bfloat16,
                                  torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool])
@pytest.mark.parametrize('shape', [(), (0, 3), (2, 3)])
@pytest.mark.asyncio
async def test_old_wire_to_owned_storage_exact(dtype, shape):
    source = torch.ones(shape, dtype=dtype)
    body = Codec.serialize_execute_response(source, {'duration_ms': 1.25})
    async with peer(body, split=True) as address:
        kind, response = await request_owned_model(address, b'request', hash_frame=True)
    assert kind == 6 and response.status == 'success'
    assert response.metrics == {'duration_ms': 1.25}
    assert response.frame_sha256 == frame_payload_sha256(body)
    assert response.result.dtype == dtype and response.result.shape == source.shape
    assert torch.equal(bits(response.result), bits(source))
    if source.numel():
        assert response.result.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
        response.result.zero_()
        assert torch.all(source == 1)


@pytest.mark.parametrize('shape', [(), (0,), (3, 4)])
def test_segments_match_independent_existing_codec_and_retain_owner(shape):
    value = torch.arange(12., dtype=torch.float32).reshape(3, 4).t() if shape == (3, 4) else torch.ones(shape)
    body = Codec.serialize_execute_response(value, {'x': 3})
    segments = Codec.serialize_execute_response_segments(value, {'x': 3})
    assert b''.join(segments.parts) == body
    assert segments.frame_sha256() == frame_payload_sha256(body)
    assert segments.owners and all(part.readonly for part in segments.parts if isinstance(part, memoryview))
    recovered, metrics, status, message = Codec.deserialize_execute_response(b''.join(segments.parts))
    assert torch.equal(recovered, value) and metrics == {'x': 3} and status == 'success' and message is None


@pytest.mark.parametrize('result', [None, {}, (), {'a': torch.ones(2), 'b': torch.zeros(())},
                                  (torch.ones(3, dtype=torch.bfloat16), torch.empty(0))])
@pytest.mark.asyncio
async def test_structures_compatibility(result):
    segments = Codec.serialize_execute_response_segments(result)
    assert b''.join(segments.parts) == Codec.serialize_execute_response(result)
    async with peer(segments) as address:
        _, response = await request_owned_model(address, b'')
    expected, _, _, _ = Codec.deserialize_execute_response(b''.join(segments.parts))
    if result is None:
        assert response.result is None
    else:
        assert type(response.result) is type(expected)
        values = list(response.result.values()) if isinstance(response.result, dict) else list(response.result)
        references = list(expected.values()) if isinstance(expected, dict) else list(expected)
        assert len(values) == len(references)
        for value, reference in zip(values, references):
            assert torch.equal(bits(value), bits(reference))


@pytest.mark.asyncio
async def test_segmented_coordinator_result_has_no_payload_codec_copies_and_retains_five_outputs():
    source = torch.arange(4096, dtype=torch.float32)
    segments = Codec.serialize_execute_response_segments(source)
    assert segments.owners[0].data_ptr() == source.data_ptr()
    responses = []
    with (patch.object(Codec, '_serialize_tensor', side_effect=AssertionError('payload tobytes')),
          patch.object(Codec, '_deserialize_tensor', side_effect=AssertionError('owning decode copy'))):
        async with peer(segments) as address:
            for _ in range(5):
                kind, value = await object.__new__(DjinnCoordinator)._send_tcp_request(address, 6, b'')
                assert kind == 6 and isinstance(value, OwnedModelResponse)
                responses.append(value.result)
    assert len({value.data_ptr() for value in responses}) == 5
    responses[0].zero_()
    assert all(torch.equal(value, source) for value in responses[1:])
    source.fill_(-1)
    assert all(float(value[-1]) == 4095 for value in responses[1:])


def body_for(shape=(2,), dtype='torch.float32', size=8, payload=b'12345678', metadata=None):
    meta = json.dumps(metadata or {'status':'success','metrics':{},'result_structure':None}).encode()
    shape_bytes, dtype_bytes = json.dumps(shape).encode(), dtype.encode()
    return b''.join((struct.pack('>BIB',2,len(meta),1),meta,struct.pack('>I',len(shape_bytes)),shape_bytes,
                     struct.pack('>I',len(dtype_bytes)),dtype_bytes,struct.pack('>Q',size),payload))


@pytest.mark.parametrize('body', [body_for(shape=[-1]), body_for(shape=[True]), body_for(size=4),
                                 body_for(dtype='torch.unknown'), body_for(shape=[2**45]),
                                 body_for()+b'extra', b'\x03'+body_for()[1:],
                                 b'\x02\xff\xff\xff\xff\x01'])
@pytest.mark.asyncio
async def test_malformed_frames_refuse_before_publication(body):
    async with peer(body) as address:
        with pytest.raises((ValueError, EOFError)):
            await request_owned_model(address,b'',timeout=1)


@pytest.mark.asyncio
async def test_truncated_tensor_never_published():
    body = body_for()
    async with peer(body[:-3], declared=len(body)) as address:
        with pytest.raises(EOFError):
            await request_owned_model(address,b'',timeout=1)


@pytest.mark.asyncio
async def test_oversized_frame_refuses_without_tensor_allocation():
    async with peer(b'',declared=1024**3+1) as address:
        with patch('djinn.wire.owned_response.allocate_tensor_buffer',side_effect=AssertionError('allocated')):
            with pytest.raises(ValueError):
                await request_owned_model(address,b'',timeout=1)


@pytest.mark.parametrize('cancel', [False, True])
@pytest.mark.asyncio
async def test_nonreading_peer_timeout_and_cancel_finish_without_flush(cancel):
    writers, handlers = [], set()
    release = asyncio.Event()
    async def hold(reader, writer):
        task = asyncio.current_task()
        handlers.add(task); writers.append(writer)
        try:
            await release.wait()
        finally:
            writer.transport.abort(); handlers.discard(task)
    server = await asyncio.start_server(hold,'127.0.0.1',0,limit=1024)
    address = '127.0.0.1:'+str(server.sockets[0].getsockname()[1])
    start=time.monotonic()
    task=asyncio.create_task(request_owned_model(address,b'x'*(8*1024**2),timeout=.05 if not cancel else 2))
    try:
        if cancel:
            await asyncio.sleep(.03); task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await asyncio.wait_for(task,.4)
        assert time.monotonic()-start < .5
    finally:
        for writer in writers: writer.transport.abort()
        release.set(); server.close(); await server.wait_closed()
        if handlers: await asyncio.gather(*tuple(handlers))


@pytest.mark.asyncio
async def test_cleanup_cancellation_aborts_without_detached_waiter():
    aborted=[]
    class Writer:
        transport=SimpleNamespace(abort=lambda:aborted.append(True))
        def close(self): pass
        async def wait_closed(self): await asyncio.Event().wait()
    task=asyncio.create_task(close_bounded_writer(Writer()))
    await asyncio.sleep(0); task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert aborted
