import asyncio
from contextlib import asynccontextmanager
import copy
import json
import time
from types import SimpleNamespace

import pytest
import torch

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.wire import owned_response as wire
from .owned_capture import ReceiveCapture, owned_responses
from .owned_reduce import owned_wire_loader


@asynccontextmanager
async def peer(body, *, truncate=False, chunk=7):
    tasks = set()
    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            header = await reader.readexactly(9)
            await reader.readexactly(int.from_bytes(header[1:], "big"))
            data = b"\x06" + len(body).to_bytes(8, "big") + (body[:-1] if truncate else body)
            for i in range(0, len(data), chunk):
                writer.write(data[i:i+chunk])
                await writer.drain()
                await asyncio.sleep(0)
        finally:
            writer.close()
            await writer.wait_closed()
            tasks.discard(task)
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield "127.0.0.1:" + str(server.sockets[0].getsockname()[1])
    finally:
        server.close()
        await server.wait_closed()
        if tasks:
            await asyncio.gather(*tuple(tasks))


@pytest.mark.asyncio
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.bool])
async def test_capture_actual_fragmented_bytes_and_ownership(tmp_path, dtype):
    tensor = torch.ones((1, 1, 32), dtype=dtype)
    body = Codec.serialize_execute_response(tensor, {"owner": "A"})
    before = wire._BodyReader.into, wire.request_owned_model
    capture = ReceiveCapture()
    with capture.install():
        async with peer(body) as address:
            _, response = await wire.request_owned_model(address, b"request")
        receipt = capture.save(response, tmp_path, "one")
        assert (tmp_path / receipt["file"]).read_bytes() == body
        assert not capture.pending
        response.result.zero_()
        assert (tmp_path / receipt["file"]).read_bytes() == body
    assert (wire._BodyReader.into, wire.request_owned_model) == before


@pytest.mark.asyncio
async def test_mutated_receive_buffer_refused(tmp_path):
    capture = ReceiveCapture()
    with capture.install():
        async with peer(Codec.serialize_execute_response(torch.ones(3))) as address:
            _, response = await wire.request_owned_model(address, b"request")
        response.result.zero_()
        with pytest.raises(RuntimeError, match="changed before"):
            capture.save(response, tmp_path, "mutated")
        assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_incomplete_receive_never_publish(tmp_path):
    capture = ReceiveCapture()
    with capture.install():
        async with peer(Codec.serialize_execute_response(torch.ones(3)), truncate=True) as address:
            with pytest.raises(EOFError):
                await wire.request_owned_model(address, b"request")
    assert not capture.pending and capture.failed_requests == 1


@pytest.mark.asyncio
async def test_next_request_and_duplicate_save_refused(tmp_path):
    capture = ReceiveCapture()
    with capture.install():
        async with peer(Codec.serialize_execute_response(torch.ones(3))) as address:
            _, response = await wire.request_owned_model(address, b"request")
        with pytest.raises(RuntimeError, match="before next"):
            await wire.request_owned_model(address, b"request")
        capture.save(response, tmp_path, "one")
        with pytest.raises(RuntimeError, match="no received"):
            capture.save(response, tmp_path, "two")


@pytest.mark.asyncio
async def test_large_complete_body(tmp_path):
    tensor = torch.ones((1, 2048, 32000), dtype=torch.float32)
    body = Codec.serialize_execute_response(tensor, {})
    capture = ReceiveCapture()
    with capture.install():
        async with peer(body, chunk=1024**2) as address:
            _, response = await wire.request_owned_model(address, b"request")
        receipt = capture.save(response, tmp_path, "large")
        assert torch.equal(response.result, tensor)
        import hashlib
        assert receipt["sha256"] == hashlib.sha256(body).hexdigest()
        assert receipt["bytes"] == len(body) > 250 * 1024**2


@pytest.mark.asyncio
async def test_cancellation_and_concurrent_refusal(monkeypatch):
    entered = asyncio.Event()
    async def stalled(*args, **kwargs):
        entered.set()
        await asyncio.Future()
    monkeypatch.setattr(wire, "request_owned_model", stalled)
    capture = ReceiveCapture()
    with capture.install():
        first = asyncio.create_task(wire.request_owned_model("unused", b"request"))
        await entered.wait()
        with pytest.raises(RuntimeError, match="before next"):
            await wire.request_owned_model("unused", b"second")
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    assert not capture.pending and not capture.active_request and capture.failed_requests == 2


@pytest.mark.asyncio
async def test_unconsumed_response_fails_context_and_restores(tmp_path):
    before = wire._BodyReader.into, wire.request_owned_model
    with pytest.raises(RuntimeError, match="incomplete"):
        with owned_responses(tmp_path):
            async with peer(Codec.serialize_execute_response(torch.ones(3))) as address:
                await wire.request_owned_model(address, b"request")
    receipt = json.loads((tmp_path / "owned_response_capture.json").read_text())
    assert receipt["pending_responses"] == 1 and receipt["failure"] and receipt["adapters_restored"]
    assert (wire._BodyReader.into, wire.request_owned_model) == before


async def acquire(tmp_path, monkeypatch):
    from djinn.core import enhanced_model_manager as managers
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    async def send(address, kind, payload):
        return await wire.request_owned_model(address, payload)
    coordinator = SimpleNamespace(_send_tcp_request=send)
    monkeypatch.setattr(managers, "get_model_manager", lambda: SimpleNamespace(coordinator=coordinator))
    tensor = torch.arange(32, dtype=torch.float32).reshape(1, 1, 32)
    body = Codec.serialize_execute_response(tensor, {"owner": "A"})
    original_decode, original_encode = Codec.deserialize_execute_response, public._encode_complete
    with owned_responses(tmp_path):
        manager = managers.get_model_manager()
        async with peer(body) as address:
            kind, payload = await manager.coordinator._send_tcp_request(address, 6, b"request")
        close = time.monotonic_ns()
        value, metrics, status, message = Codec.deserialize_execute_response(payload)
        encoded = public._encode_complete(dict(message_type=kind, result=value,
            metrics=metrics, status=status, message=message), tmp_path, "wire_000")
        after = time.monotonic_ns()
    assert coordinator._send_tcp_request is send
    assert Codec.deserialize_execute_response is original_decode and public._encode_complete is original_encode
    row = dict(complete_decoded_response=encoded, service_cycle_end_ns=close, after={"monotonic_ns": after})
    return {"requests": [row]}, tensor, body


@pytest.mark.asyncio
async def test_public_adapter_independent_reader(tmp_path, monkeypatch):
    report, expected, body = await acquire(tmp_path, monkeypatch)
    load, receipts = owned_wire_loader(tmp_path, report)
    value, metadata = load(report["requests"][0], {"config": {"vocab_size": 32}})
    assert torch.equal(value, expected) and metadata["metrics"] == {"owner": "A"}
    assert (tmp_path / receipts["responses"][0]["file"]).read_bytes() == body


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["schema", "pending", "restoration", "failure", "hash_disabled",
    "failed_request", "duplicate", "empty", "digest", "frame_digest", "window", "escape", "file_mutation"])
async def test_reader_mutations_fail(tmp_path, monkeypatch, fault):
    report, _, _ = await acquire(tmp_path, monkeypatch)
    path = tmp_path / "owned_response_capture.json"
    capture = json.loads(path.read_text())
    receipt = report["requests"][0]["complete_decoded_response"]["owned_wire_receipt"]
    if fault == "schema": capture["schema"] = "r9ak-complete-wire-capture/1"
    elif fault == "pending": capture["pending_responses"] = 1
    elif fault == "restoration": capture["adapters_restored"] = False
    elif fault == "failure": capture["failure"] = "cancelled"
    elif fault == "hash_disabled": capture["hash_during_receive"] = False
    elif fault == "failed_request": capture["failed_requests"] = 1
    elif fault == "duplicate":
        report["requests"].append(copy.deepcopy(report["requests"][0]))
        capture["responses"].append(copy.deepcopy(capture["responses"][0]))
    elif fault == "empty": report["requests"] = []; capture["responses"] = []
    elif fault in {"digest", "frame_digest", "escape"}:
        field, value = {"digest": ("sha256", "0"*64), "frame_digest": ("received_frame_sha256", "0"*64),
                        "escape": ("file", "../outside")}[fault]
        receipt[field] = value
        capture["responses"][0][field] = value
    elif fault == "window": report["requests"][0]["service_cycle_end_ns"] = receipt["end_ns"] + 1
    else: (tmp_path / receipt["file"]).write_bytes(b"altered")
    path.write_text(json.dumps(capture))
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        load, _ = owned_wire_loader(tmp_path, report)
        load(report["requests"][0], {"config": {"vocab_size": 32}})
