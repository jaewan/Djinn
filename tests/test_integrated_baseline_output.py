"""CPU sockets and mocked CUDA copy boundaries, never GPU qualification."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import socket
import struct
import threading

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import retained, wire
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.test_retained import (
    model, scope, service_spec,
)


def test_cpu_materialization_snapshots_noncontiguous_full_precision_logits():
    source = torch.arange(12.0).reshape(3, 4).T
    expected = source.clone()
    first = retained._owned_cpu_logits(source)
    second = retained._owned_cpu_logits(source)
    source.add_(99)
    assert first.dtype == torch.float32 and first.is_contiguous()
    assert torch.equal(first, expected) and torch.equal(second, expected)
    assert first.untyped_storage()._cdata != second.untyped_storage()._cdata
    first.zero_()
    assert torch.equal(second, expected)


def test_wrong_precision_refused_before_allocating(monkeypatch):
    def forbidden_empty(*args, **kwargs):
        pytest.fail("must reject a non-FP32 result before output allocation")
    monkeypatch.setattr(torch, "empty", forbidden_empty)
    with pytest.raises(ValueError, match="already be"):
        retained._owned_cpu_logits(torch.ones(2, dtype=torch.float16))


@pytest.mark.parametrize("fail_enqueue", [False, True])
def test_cuda_copy_requests_pinned_backing_and_joins_its_producer_stream(monkeypatch, fail_enqueue):
    # Only the scheduling surface is mocked. The destination remains a real
    # CPU Tensor, and no CUDA initialization or claim of actual pinning occurs.
    expected = torch.arange(8.0).reshape(1, 2, 4)
    writes, allocated = [], []
    pending = []
    real_empty, real_copy = torch.empty, torch.Tensor.copy_
    class GPUResult:
        shape = expected.shape
        dtype = torch.float32
        device = torch.device("cuda:0")
        def detach(self):
            return self
    source = GPUResult()
    class Stream:
        def synchronize(self):
            writes.append("stream_failure_fence")
            for target in pending:
                real_copy(target, expected)
    producer = Stream()
    class Event:
        def record(self, stream):
            assert stream is producer
            writes.append("record_after_copy")
        def synchronize(self):
            assert writes[-1] == "leave_stream"
            writes.append("completion_fence")
            for target in pending:
                real_copy(target, expected)
    @contextmanager
    def stream_context(stream):
        assert stream is producer
        writes.append("enter_stream")
        try:
            yield
        finally:
            writes.append("leave_stream")
    def current_stream(device):
        assert device == source.device
        return producer
    def empty(shape, **kwargs):
        assert tuple(shape) == tuple(source.shape)
        assert kwargs == dict(dtype=torch.float32, device="cpu", pin_memory=True)
        writes.append("pinned_requested")
        result = real_empty(shape, dtype=torch.float32, device="cpu")
        allocated.append(result)
        return result
    def copy(target, value, **kwargs):
        assert value is source and kwargs == {"non_blocking": True}
        assert writes[-1] == "enter_stream"
        writes.append("copy_enqueued")
        pending.append(target)
        if fail_enqueue:
            raise RuntimeError("injected enqueue failure")
        return target
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    if fail_enqueue:
        with pytest.raises(RuntimeError, match="enqueue failure"):
            retained._owned_cpu_logits(source)
        assert writes[-1] == "stream_failure_fence"
        assert "record_after_copy" not in writes
    else:
        result = retained._owned_cpu_logits(source)
        assert result is allocated[0]  # No clone after the owning destination.
        assert writes == ["pinned_requested", "enter_stream", "copy_enqueued",
                          "record_after_copy", "leave_stream", "completion_fence"]
        assert torch.equal(result, expected)
    assert len(allocated) == 1
    assert not torch.cuda.is_initialized()


class _FragmentedReceiver:
    def __init__(self, sock, max_bytes):
        self.sock, self.max_bytes = sock, max_bytes
        self.body_destination_ids = set()
    def recv_into(self, view):
        self.body_destination_ids.add(id(view.obj))
        return self.sock.recv_into(view[:self.max_bytes])


def _old_packet(metadata, tensor):
    header = dict(metadata, _tensor={"shape": list(tensor.shape), "dtype": "float32",
                                    "bytes": tensor.numel() * 4})
    raw = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
    return struct.pack("!I", len(raw)) + raw + tensor.numpy().tobytes()


def test_receiver_accepts_old_wire_bytes_into_one_final_storage(monkeypatch):
    values = [torch.arange(24.0).reshape(1, 3, 8) + index for index in range(5)]
    left, right = socket.socketpair()
    left.settimeout(5)
    right.settimeout(5)
    errors = []
    def sender():
        try:
            with left:
                for index, value in enumerate(values):
                    left.sendall(_old_packet({"index": index}, value))
        except BaseException as error:
            errors.append(error)
    real_empty = torch.empty
    final_storage = []
    def empty(*args, **kwargs):
        value = real_empty(*args, **kwargs)
        final_storage.append(value)
        return value
    def forbidden_frombuffer(*args, **kwargs):
        pytest.fail("baseline receiver must fill final tensor storage directly")
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch, "frombuffer", forbidden_frombuffer)
    thread = threading.Thread(target=sender)
    thread.start()
    received = []
    with right:
        wrapped = _FragmentedReceiver(right, 7)
        for index, expected in enumerate(values):
            metadata, result = wire.recv_packet(wrapped)
            assert metadata == {"index": index}
            assert result is final_storage[index]
            assert result._base is None
            assert torch.equal(result, expected)
            received.append(result)
    thread.join(5)
    assert not thread.is_alive() and not errors
    assert len(final_storage) == 5
    assert len({value.untyped_storage()._cdata for value in received}) == 5
    received[-1].zero_()
    for value, expected in zip(received[:-1], values[:-1]):
        assert torch.equal(value, expected)


def test_sender_wire_bytes_remain_compatible():
    value = torch.arange(8.0).reshape(1, 2, 4)
    expected = _old_packet({"owner": "same-wire"}, value)
    left, right = socket.socketpair()
    try:
        wire.send_packet(left, {"owner": "same-wire"}, value)
        left.shutdown(socket.SHUT_WR)
        chunks = []
        while data := right.recv(13):
            chunks.append(data)
        assert b"".join(chunks) == expected
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("body", [b"", b"\x00" * 3, b"\x00" * 31])
def test_incomplete_body_never_returns_partial_final_tensor(body):
    value = torch.arange(8.0).reshape(1, 2, 4)
    packet = _old_packet({}, value)
    left, right = socket.socketpair()
    try:
        left.sendall(packet[:-32] + body)
        left.close()
        with pytest.raises(EOFError, match="incomplete"):
            wire.recv_packet(_FragmentedReceiver(right, 3))
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("arm", ["retained", "recompute"])
def test_all_five_episode_outputs_cross_same_owning_boundary_through_close(scope, model, arm, monkeypatch):
    service = retained.Service(model, service_spec(scope), arm)
    real_materialize = retained._owned_cpu_logits
    calls = []
    def materialize(value):
        result = real_materialize(value)
        calls.append((tuple(value.shape), value.dtype, result.data_ptr()))
        return result
    monkeypatch.setattr(retained, "_owned_cpu_logits", materialize)
    server_sock, client_sock = socket.socketpair()
    server_sock.settimeout(10)
    client_sock.settimeout(10)
    transport = retained.Transport(client_sock, service_spec(scope))
    received, expected = [], []
    async def client():
        transport.diagnostic({"op": "mode", "mode": "qualify"})
        handles = {}
        async def execute(**kwargs):
            value, metadata = await transport.execute("five", **kwargs)
            assert metadata["raw_output_dtype"] == "torch.float32"
            assert metadata["output_materialization"] == "fresh_cpu_fp32_copy"
            assert metadata["output_cpu_is_pinned"] is False
            assert metadata["model_returned_ns"] <= metadata["cpu_materialized_ns"]
            received.append(value)
            expected.append(value.clone())
            return metadata
        for role in ("recipient", "donor"):
            metadata = await execute(ids=scope["inputs"][role + "_ids"],
                                     op="capture", cut=9, role=role)
            handles[role] = metadata["continuation"]["handle"]
        await transport.phase("five", "IO_WAIT")
        await transport.phase("five", "COMPUTE")
        for update in ("identity", "donor_all_channels", "identity"):
            await execute(op="resume", handle=handles["recipient"], update=update,
                          **({"donor": handles["donor"]} if update != "identity" else {}))
        await transport.close("five")
        stats = transport.diagnostic({"op": "stats", "owner": "five", "stage": "closed"})
        assert stats["live_output_refs"] == 0
        assert stats["live_owned_tensor_refs"] == 0
        transport.diagnostic({"op": "stop"})
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            worker = executor.submit(retained.serve_connection, server_sock, service)
            asyncio.run(client())
            worker.result(timeout=10)
    finally:
        transport.disconnect()
        server_sock.close()
    assert len(calls) == len(received) == 5
    assert all(shape == tuple(scope["expected_output_shape"]) and dtype == torch.float32
               for shape, dtype, _ in calls)
    assert len({value.untyped_storage()._cdata for value in received}) == 5
    assert all(torch.equal(a, b) for a, b in zip(received, expected))
    torch.testing.assert_close(received[0], received[2], rtol=0, atol=0)
    torch.testing.assert_close(received[0], received[4], rtol=0, atol=0)
    assert not torch.equal(received[0], received[3])
    received[-1].zero_()
    assert all(torch.equal(a, b) for a, b in zip(received[:-1], expected[:-1]))
