"""Behavioral bf16 round-trip tests through the REAL serializers (H1/M3/M4).

Unlike the earlier inline tests, these call production code paths so a
regression in the serializers is actually caught.
"""
import pytest
import torch


def test_model_execution_serializer_bf16_roundtrip():
    """H1: ModelExecutionSerializer (primary RPC path) must round-trip bf16."""
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as S
    original = torch.randn(3, 5, dtype=torch.bfloat16)
    blob = S._serialize_tensor(original)
    restored = S._deserialize_tensor(blob, tuple(original.shape), str(original.dtype))
    assert restored.dtype == torch.bfloat16
    assert torch.equal(original, restored)


def test_model_execution_serializer_unknown_dtype_fails_closed():
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as S
    with pytest.raises(ValueError):
        S._deserialize_tensor(b"\x00\x00\x00\x00", (2,), "torch.complex64")


def test_serialization_from_dict_bf16_roundtrip():
    """M3: deserialize_tensor_from_dict must handle bf16, not coerce to fp32."""
    from djinn.server.serialization import deserialize_tensor_from_dict
    original = torch.randn(4, 4, dtype=torch.bfloat16)
    raw = original.view(torch.uint16).numpy().tobytes()
    restored = deserialize_tensor_from_dict({
        'data': raw,
        'shape': [4, 4],
        'dtype': 'torch.bfloat16',
    })
    assert restored.dtype == torch.bfloat16
    assert torch.equal(original, restored)


def test_serialization_from_dict_unknown_dtype_fails_closed():
    from djinn.server.serialization import deserialize_tensor_from_dict
    with pytest.raises(ValueError):
        deserialize_tensor_from_dict({
            'data': b"\x00\x00\x00\x00",
            'shape': [2],
            'dtype': 'torch.complex64',
        })


def test_deserialize_tensor_rejects_torch_load_formats():
    """M1: FORMAT_TORCH / headerless payloads must be rejected (no torch.load)."""
    from djinn.server import serialization
    # A torch.save payload has no FORMAT_NUMPY header -> must raise, not load.
    import io
    buf = io.BytesIO()
    torch.save(torch.randn(2, 2), buf)
    with pytest.raises(Exception):
        serialization.deserialize_tensor(buf.getvalue())


def test_secure_serializer_bf16_roundtrip():
    """M4: secure_serializer _is_tensor channel must round-trip bf16."""
    from djinn.core.secure_serializer import SecureSerializer
    original = torch.randn(2, 3, dtype=torch.bfloat16)
    blob = SecureSerializer.serialize_request({'x': original})
    restored = SecureSerializer.deserialize_request(blob)
    assert 'x' in restored
    rx = restored['x']
    assert rx.dtype == torch.bfloat16, f"got {rx.dtype}"
    assert torch.equal(original, rx)


def test_fast_serialization_no_eval():
    """M2: eval(dtype_str) must be gone from fast_serialization."""
    import inspect
    from djinn.server.optimizations import fast_serialization
    src = inspect.getsource(fast_serialization)
    assert "eval(dtype_str)" not in src
