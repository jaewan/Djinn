"""Owned managed receive buffers preserve framing and writable CPU outputs."""
import gc
import json
import struct

import pytest
import torch

from djinn.core.secure_serializer import SecureSerializer
from djinn.frontend.core.owned_output import owned_cpu_tensor
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from tests.test_remote_tensor_rpc import worker  # noqa: F401
from tests.test_remote_tensor_receive import FragmentedSocket, connect


def encoded():
    return SecureSerializer.serialize_response(dict(status="success", data=bytes(range(256)) * 8))


def test_owned_decoder_retains_writable_frame_and_legacy_decoder_copies():
    frame = bytearray(encoded())
    decoded = SecureSerializer.deserialize_response_owned(frame)
    legacy = SecureSerializer.deserialize_response(bytes(frame))
    assert isinstance(decoded["data"], memoryview)
    assert decoded["data"].obj is frame and not decoded["data"].readonly
    assert type(legacy["data"]) is bytes
    value = owned_cpu_tensor(decoded["data"], torch.uint8, [2048])
    del decoded, frame
    gc.collect()
    value[0] = 42
    assert value[0].item() == 42 and legacy["data"][0] == 0


def test_owned_decoder_requires_mutable_complete_frame():
    with pytest.raises(TypeError, match="bytearray"):
        SecureSerializer.deserialize_response_owned(encoded())
    with pytest.raises(ValueError, match="trailing"):
        SecureSerializer.deserialize_response_owned(bytearray(encoded() + b"unexpected"))
    with pytest.raises(ValueError, match="missing data"):
        SecureSerializer.deserialize_response_owned(bytearray(encoded()[:-1]))


def test_owned_decoder_rejects_duplicate_binary_data():
    frame = bytearray(encoded())
    length = struct.unpack(">I", frame[1:5])[0]
    count = 5 + length
    entry = bytes(frame[count + 4:])
    frame[count:count + 4] = struct.pack(">I", 2)
    frame.extend(entry)
    with pytest.raises(ValueError, match="duplicate"):
        SecureSerializer.deserialize_response_owned(frame)


def test_owned_decoder_rejects_counted_undeclared_binary_entry():
    frame = bytearray(encoded())
    length = struct.unpack(">I", frame[1:5])[0]
    count = 5 + length
    frame[count:count + 4] = struct.pack(">I", 2)
    frame.extend(struct.pack(">I", 4) + b"junk" + struct.pack(">Q", 1) + b"x")
    with pytest.raises(ValueError, match="undeclared"):
        SecureSerializer.deserialize_response_owned(frame)


def test_owned_decoder_checks_declared_binary_length():
    frame = encoded()
    length = struct.unpack(">I", frame[1:5])[0]
    metadata = json.loads(frame[5:5 + length])
    metadata["data"]["size"] += 1
    header = json.dumps(metadata).encode()
    corrupt = bytearray(frame[:1] + struct.pack(">I", len(header)) + header + frame[5 + length:])
    with pytest.raises(ValueError, match="size mismatch"):
        SecureSerializer.deserialize_response_owned(corrupt)


def test_fragmented_owned_exchange_keeps_one_writable_payload(monkeypatch):
    import djinn.frontend.core.remote_tensor_rpc as rpc
    frame = encoded()
    sock = FragmentedSocket(bytes([rpc.MessageType.REMOTE_TENSOR]) + struct.pack(">Q", len(frame)) + frame)
    connect(monkeypatch, sock)
    response, _, _ = rpc._exchange("127.0.0.1:1", b"request", 10, owned_response=True)
    assert isinstance(response["data"], memoryview) and not response["data"].readonly
    assert response["data"].tobytes() == bytes(range(256)) * 8
    assert sock.closed


def test_unaligned_dense_output_and_immutable_fallback():
    expected = torch.arange(4, dtype=torch.int64)
    frame = bytearray(b"\x01" + expected.numpy().tobytes())
    value = owned_cpu_tensor(memoryview(frame)[1:], torch.int64, [4])
    assert torch.equal(value, expected)
    value[0] = 99
    assert frame[0] == 1
    immutable = expected.numpy().tobytes()
    independent = owned_cpu_tensor(immutable, torch.int64, [4])
    independent[0] = 88
    assert torch.equal(torch.frombuffer(bytearray(immutable), dtype=torch.int64), expected)
    with pytest.raises(ValueError, match="length"):
        owned_cpu_tensor(frame, torch.int64, [4])


def test_materialized_frame_survives_remote_mutation_and_close(worker):
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.arange(4096.0))
        first = value.materialize()
        value.add_(10)
        second = value.materialize()
    assert torch.equal(first, torch.arange(4096.0))
    assert torch.equal(second, torch.arange(4096.0) + 10)
    first.fill_(7)
    assert second[0].item() == 10
