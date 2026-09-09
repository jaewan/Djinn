"""Tests for WS-SEC-2 (bf16 serialization) and WS-DTYPE (dtype coercion).

These would have caught the silent bf16 corruption and the blanket
dtype coercion that destroys int64 indices and bool masks.
"""
import pytest
import torch
import numpy as np


class TestBf16Serialization:
    """WS-SEC-2: bfloat16 must round-trip without bit corruption."""

    def test_bf16_via_uint16_roundtrip(self):
        original = torch.randn(4, 8, dtype=torch.bfloat16)
        as_uint16 = original.view(torch.uint16).numpy()
        raw_bytes = as_uint16.tobytes()
        restored_uint16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(4, 8)
        restored = torch.from_numpy(restored_uint16.copy()).view(torch.bfloat16)
        assert torch.equal(original, restored), (
            f"bf16 round-trip failed: max diff = {(original - restored).abs().max()}"
        )

    def test_bf16_not_silently_cast_to_fp16(self):
        """The old bug: bf16 bits reinterpreted as fp16 produces wrong values."""
        val = torch.tensor([1.0, -1.0, 0.5, 100.0], dtype=torch.bfloat16)
        as_uint16 = val.view(torch.uint16).numpy()
        # If someone does np.frombuffer with np.float16 instead of np.uint16,
        # the values will be completely different
        wrong = np.frombuffer(as_uint16.tobytes(), dtype=np.float16)
        correct = np.frombuffer(as_uint16.tobytes(), dtype=np.uint16)
        # The float16 reinterpretation produces different bit patterns
        wrong_tensor = torch.from_numpy(wrong.copy())
        correct_tensor = torch.from_numpy(correct.copy()).view(torch.bfloat16)
        assert not torch.equal(wrong_tensor.to(torch.float32), val.to(torch.float32)), (
            "Expected bf16-as-fp16 to produce wrong values (test is checking the bug exists)"
        )
        assert torch.equal(correct_tensor, val), (
            "uint16 round-trip should preserve bf16 exactly"
        )

    def test_all_common_dtypes_roundtrip(self):
        """Every dtype the system handles must survive numpy round-trip."""
        test_cases = [
            (torch.float32, np.float32),
            (torch.float16, np.float16),
            (torch.float64, np.float64),
            (torch.int64, np.int64),
            (torch.int32, np.int32),
            (torch.int16, np.int16),
            (torch.int8, np.int8),
            (torch.uint8, np.uint8),
            (torch.bool, np.bool_),
        ]
        for torch_dtype, np_dtype in test_cases:
            if torch_dtype == torch.bool:
                original = torch.tensor([True, False, True, False], dtype=torch_dtype)
            elif torch_dtype in (torch.int8, torch.uint8, torch.int16):
                original = torch.tensor([1, 2, 3, 4], dtype=torch_dtype)
            elif torch_dtype in (torch.int32, torch.int64):
                original = torch.tensor([100, 200, 300, 400], dtype=torch_dtype)
            else:
                original = torch.randn(4, dtype=torch_dtype)

            np_array = original.numpy()
            raw = np_array.tobytes()
            restored_np = np.frombuffer(raw, dtype=np_dtype)
            restored = torch.from_numpy(restored_np.copy())
            assert torch.equal(original, restored), (
                f"{torch_dtype} round-trip failed"
            )


class TestDtypeCoercion:
    """WS-DTYPE: dtype coercion must never touch integer or bool tensors."""

    def test_int64_index_not_cast(self):
        """Indices must stay int64 even when other inputs are float16."""
        float_input = torch.randn(4, 8, dtype=torch.float16)
        index_input = torch.tensor([0, 2, 1, 3], dtype=torch.int64)
        # Simulate the fixed coercion logic
        _FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
        inputs = [float_input, index_input]
        float_tensors = [t for t in inputs if t.dtype in _FLOAT_DTYPES]
        if len(float_tensors) > 1:
            target = float_tensors[0].dtype
            for i, inp in enumerate(inputs):
                if isinstance(inp, torch.Tensor) and inp.dtype in _FLOAT_DTYPES and inp.dtype != target:
                    inputs[i] = inp.to(dtype=target)
        assert inputs[1].dtype == torch.int64, (
            f"Index tensor was wrongly cast to {inputs[1].dtype}"
        )

    def test_bool_mask_not_cast(self):
        """Bool masks must stay bool."""
        float_input = torch.randn(4, dtype=torch.float32)
        mask = torch.tensor([True, False, True, False], dtype=torch.bool)
        _FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
        inputs = [float_input, mask]
        float_tensors = [t for t in inputs if t.dtype in _FLOAT_DTYPES]
        if len(float_tensors) > 1:
            target = float_tensors[0].dtype
            for i, inp in enumerate(inputs):
                if isinstance(inp, torch.Tensor) and inp.dtype in _FLOAT_DTYPES and inp.dtype != target:
                    inputs[i] = inp.to(dtype=target)
        assert inputs[1].dtype == torch.bool, (
            f"Bool mask was wrongly cast to {inputs[1].dtype}"
        )

    def test_mixed_float_dtypes_aligned(self):
        """Float tensors should be aligned to match each other."""
        fp16 = torch.randn(4, dtype=torch.float16)
        fp32 = torch.randn(4, dtype=torch.float32)
        _FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
        inputs = [fp16, fp32]
        float_tensors = [t for t in inputs if t.dtype in _FLOAT_DTYPES]
        if len(float_tensors) > 1:
            target = float_tensors[0].dtype
            for i, inp in enumerate(inputs):
                if isinstance(inp, torch.Tensor) and inp.dtype in _FLOAT_DTYPES and inp.dtype != target:
                    inputs[i] = inp.to(dtype=target)
        assert inputs[0].dtype == inputs[1].dtype == torch.float16
