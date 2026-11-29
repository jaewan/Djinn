"""CPU tensors over exclusively owned managed response buffers."""
import math

import torch


def owned_cpu_tensor(payload, dtype, shape):
    """Return writable output independent of remote state and future responses.

    Writable views from the owned decoder retain their bounded response frame.
    Immutable legacy/test payloads need a fresh bytearray. Dense offsets remain
    unchanged, including mixed-dtype offsets not aligned to element size.
    """
    if type(shape) not in (list, tuple) or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("invalid output shape")
    view = memoryview(payload)
    expected = math.prod(shape) * torch.empty((), dtype=dtype, device="cpu").element_size()
    if view.nbytes != expected or not view.c_contiguous:
        raise ValueError("output payload length or layout mismatch")
    if not expected:
        return torch.empty(shape, dtype=dtype, device="cpu")
    backing = bytearray(view) if view.readonly else view
    return torch.frombuffer(backing, dtype=dtype).reshape(shape)
