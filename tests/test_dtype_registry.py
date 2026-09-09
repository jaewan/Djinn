"""Unit tests for the canonical dtype registry (P3 consolidation)."""
import pytest
import torch
from djinn.core.dtype_registry import (
    tensor_to_bytes, tensor_from_bytes, resolve_torch_dtype,
    UnsupportedDtypeError, BIT_PRESERVE_DTYPES,
)


@pytest.mark.parametrize("dtype", [
    torch.float32, torch.float16, torch.float64, torch.bfloat16,
    torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool,
])
def test_roundtrip_all_dtypes(dtype):
    if dtype == torch.bool:
        original = torch.tensor([[True, False], [False, True]], dtype=dtype)
    elif dtype in (torch.float32, torch.float16, torch.float64, torch.bfloat16):
        original = torch.randn(2, 3, dtype=dtype)
    else:
        original = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    blob = tensor_to_bytes(original)
    restored = tensor_from_bytes(blob, tuple(original.shape), str(original.dtype))
    assert restored.dtype == dtype
    assert torch.equal(original, restored)


def test_resolve_accepts_both_spellings():
    assert resolve_torch_dtype("torch.bfloat16") == torch.bfloat16
    assert resolve_torch_dtype("bfloat16") == torch.bfloat16
    assert resolve_torch_dtype(torch.float32) == torch.float32
    assert resolve_torch_dtype("nonsense") is None


def test_unknown_dtype_fails_closed():
    with pytest.raises(UnsupportedDtypeError):
        tensor_from_bytes(b"\x00\x00\x00\x00", (2,), "torch.complex64")


def test_bf16_in_bit_preserve_set():
    assert torch.bfloat16 in BIT_PRESERVE_DTYPES
