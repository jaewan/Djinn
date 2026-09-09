"""Weight-transfer codec round-trip, including bfloat16 (Fix #2).

The direct binary weight path (djinn.core.weight_serializer /
weight_deserializer) previously called ``tensor.numpy()`` (raises TypeError on
bf16) and, on the read side, defaulted unknown dtypes to float32 -- silently
misreading a 2-byte bf16 buffer as 4-byte float32. Both now route through the
single bf16-safe codec in djinn.core.dtype_registry. These tests pin that.

CPU-only; no GPU required.
"""
import numpy as np
import pytest
import torch

from djinn.core.weight_serializer import serialize_weights_binary
from djinn.core.weight_deserializer import deserialize_weights_binary


def _roundtrip(weights):
    return deserialize_weights_binary(serialize_weights_binary(weights))


def test_bf16_weights_roundtrip_bit_exact():
    # Values chosen to be exactly representable in bf16 so equality is exact
    # regardless of rounding (the codec must be bit-preserving anyway).
    w = {"layer.weight": torch.tensor([1.0, -2.0, 0.5, 3.5], dtype=torch.bfloat16)}
    out = _roundtrip(w)
    assert out["layer.weight"].dtype == torch.bfloat16
    assert out["layer.weight"].shape == w["layer.weight"].shape
    # Bit-exact: compare the raw uint16 views.
    assert torch.equal(
        out["layer.weight"].view(torch.uint16),
        w["layer.weight"].view(torch.uint16),
    )


def test_bf16_random_weights_bit_exact():
    torch.manual_seed(0)
    w = {"a": torch.randn(16, 8).to(torch.bfloat16), "b": torch.randn(4).to(torch.bfloat16)}
    out = _roundtrip(w)
    for k in w:
        assert out[k].dtype == torch.bfloat16
        assert torch.equal(out[k].view(torch.uint16), w[k].view(torch.uint16)), k


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int64, torch.int32, torch.uint8])
def test_other_dtypes_still_roundtrip(dtype):
    if dtype.is_floating_point:
        t = torch.randn(6, 3).to(dtype)
    else:
        t = torch.randint(0, 100, (6, 3), dtype=dtype)
    out = _roundtrip({"w": t})
    assert out["w"].dtype == dtype
    assert out["w"].shape == t.shape
    assert torch.equal(out["w"], t)


def test_multi_tensor_and_names_preserved():
    w = {
        "transformer.h.0.attn.weight": torch.randn(3, 3).to(torch.bfloat16),
        "transformer.h.0.mlp.bias": torch.randn(3).to(torch.float32),
    }
    out = _roundtrip(w)
    assert set(out.keys()) == set(w.keys())
    assert out["transformer.h.0.attn.weight"].dtype == torch.bfloat16
    assert out["transformer.h.0.mlp.bias"].dtype == torch.float32
