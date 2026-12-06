"""Single source of truth for tensor dtype (de)serialization.

Before this module, torch<->numpy dtype maps and the bf16 handling were
duplicated across at least four serializers (secure_serializer,
fast_serialization, model_execution_serializer, server/serialization). That
duplication is exactly why the bf16 fix had to land in multiple disconnected
places and still missed the primary RPC path on the first pass. All tensor
serialization should go through the primitives here.

Key rules encoded here:
- bfloat16 has NO numpy equivalent, so it is serialized bit-preserving via
  uint16 and reconstructed with ``.view(torch.bfloat16)``.
- Unknown dtypes FAIL CLOSED (raise) rather than silently defaulting to
  float32, which would misread the byte buffer (wrong element size / numel).
"""
from __future__ import annotations

import numpy as np
import torch

# torch.dtype -> numpy dtype for tensors that have a native numpy equivalent.
TORCH_TO_NUMPY_DTYPE = {
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.float16: np.float16,
    torch.int64: np.int64,
    torch.int32: np.int32,
    torch.int16: np.int16,
    torch.int8: np.int8,
    torch.uint8: np.uint8,
    torch.bool: np.bool_,
    # bfloat16 intentionally absent: handled via BIT_PRESERVE below.
}

# Accept both bare ('float32') and torch-prefixed ('torch.float32') spellings.
_STR_TO_TORCH_DTYPE = {
    'float32': torch.float32, 'torch.float32': torch.float32,
    'float64': torch.float64, 'torch.float64': torch.float64,
    'float16': torch.float16, 'torch.float16': torch.float16,
    'bfloat16': torch.bfloat16, 'torch.bfloat16': torch.bfloat16,
    'int64': torch.int64, 'torch.int64': torch.int64,
    'int32': torch.int32, 'torch.int32': torch.int32,
    'int16': torch.int16, 'torch.int16': torch.int16,
    'int8': torch.int8, 'torch.int8': torch.int8,
    'uint8': torch.uint8, 'torch.uint8': torch.uint8,
    'bool': torch.bool, 'torch.bool': torch.bool,
    'bool_': torch.bool,
}

# Dtypes with no numpy equivalent: serialized bit-preserving via uint16.
BIT_PRESERVE_DTYPES = {torch.bfloat16}

# torch.empty as PyTorch defines it, independent of whether Djinn's factory
# interceptor has since replaced the torch.empty attribute with its wrapper.
_native_empty = torch._C._VariableFunctions.empty


class UnsupportedDtypeError(ValueError):
    """Raised when a dtype cannot be (de)serialized safely."""


def resolve_torch_dtype(dtype_str):
    """Resolve a dtype string ('torch.float32' or 'float32') to a torch.dtype
    WITHOUT eval(). Returns None if unknown (callers decide whether to raise)."""
    if isinstance(dtype_str, torch.dtype):
        return dtype_str
    if not isinstance(dtype_str, str):
        return None
    return _STR_TO_TORCH_DTYPE.get(dtype_str)


def tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    """Serialize a tensor's raw buffer to bytes, bf16-safe.

    Caller is responsible for recording the dtype/shape out-of-band so
    ``tensor_from_bytes`` can reconstruct it.
    """
    t = tensor
    if t.requires_grad:
        t = t.detach()
    if t.device.type != 'cpu':
        t = t.cpu()
    if not t.is_contiguous():
        t = t.contiguous()
    if t.dtype in BIT_PRESERVE_DTYPES:
        return t.view(torch.uint16).numpy().tobytes()
    if t.dtype not in TORCH_TO_NUMPY_DTYPE:
        raise UnsupportedDtypeError(f"Cannot serialize tensor dtype: {t.dtype}")
    return t.numpy().tobytes()


def tensor_byte_view(tensor: torch.Tensor) -> tuple[torch.Tensor, memoryview]:
    """Return a retained contiguous CPU owner and a read-only raw byte view.

    The caller must own the completed value and prevent mutation through send
    completion. This helper performs no implicit asynchronous device transfer.
    Noncontiguous CPU values require one layout materialization; the common
    contiguous result path neither copies nor constructs payload bytes.
    """
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu':
        raise ValueError('completed CPU tensor required for segmented delivery')
    if tensor.dtype not in TORCH_TO_NUMPY_DTYPE and tensor.dtype not in BIT_PRESERVE_DTYPES:
        raise UnsupportedDtypeError(f'Cannot serialize tensor dtype: {tensor.dtype}')
    owner = tensor.detach().resolve_neg().contiguous()
    if owner.numel() == 0:
        return owner, memoryview(b'')
    raw = owner.reshape(-1).view(torch.uint8).numpy()
    return owner, memoryview(raw).cast('B').toreadonly()


def allocate_tensor_buffer(shape, dtype) -> tuple[torch.Tensor, memoryview]:
    """Allocate final independent CPU tensor storage for a validated geometry.

    Only the receiving operation may see the writable view. It publishes the
    tensor after every byte is received. No bytearray or second owning decode is
    needed, and an earlier response is never reused as scratch storage.
    """
    torch_dtype = resolve_torch_dtype(dtype)
    if torch_dtype is None:
        raise UnsupportedDtypeError(f'Unsupported tensor dtype: {dtype!r}')
    shape = tuple(shape)
    # The native factory: this buffer must be a concrete CPU tensor, never a
    # client-side LazyTensor, so Djinn's torch.* factory wrapper has nothing
    # to decide here (it costs ~2 us per call on the receive path).
    tensor = _native_empty(shape, dtype=torch_dtype, device='cpu')
    if torch_dtype in TORCH_TO_NUMPY_DTYPE and 0 not in shape:
        # A fresh tensor is C-contiguous, so its numpy view casts straight to a
        # flat writable byte view of the same storage; this skips the reshape
        # and uint8 re-view (~3 us). memoryview refuses that cast when a
        # dimension is zero, and bf16 has no numpy dtype: both keep the
        # general form below.
        return tensor, memoryview(tensor.numpy()).cast('B')
    return tensor, memoryview(tensor.reshape(-1).view(torch.uint8).numpy()).cast('B')


def tensor_from_bytes(data: bytes, shape, dtype) -> torch.Tensor:
    """Reconstruct a tensor from raw bytes + shape + dtype (str or torch.dtype).

    Fails closed on unknown dtypes rather than silently misreading the buffer.
    """
    torch_dtype = resolve_torch_dtype(dtype)
    if torch_dtype is None:
        raise UnsupportedDtypeError(f"Unsupported tensor dtype for deserialization: {dtype!r}")
    shape = tuple(shape)
    if torch_dtype in BIT_PRESERVE_DTYPES:
        arr = np.frombuffer(data, dtype=np.uint16).reshape(shape).copy()
        return torch.from_numpy(arr).view(torch_dtype)
    np_dtype = TORCH_TO_NUMPY_DTYPE[torch_dtype]
    arr = np.frombuffer(data, dtype=np_dtype).reshape(shape).copy()
    return torch.from_numpy(arr)
