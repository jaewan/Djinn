"""Direct pitched copies between a dense host image and a KV prefix view.

A kv_append prefix view is [B, H, L, D] inside a [B, H, C, D] buffer: every
(batch, head) row of L*D elements is contiguous, and rows are C*D elements
apart. ``Tensor.copy_`` between such a view and a dense host tensor stages
through a dense temporary on the device plus a strided device copy (in both
directions). ``cuMemcpy2DAsync`` moves exactly the same bytes in one call with
the two pitches, on the current stream: the result is bitwise identical and
needs no temporary.

``copy_2d(dst, src)`` returns True if it enqueued the copy, and False if the
layout does not qualify or the driver is unavailable; callers then fall back to
``dst.copy_(src, non_blocking=True)``. Disable with DJINN_KV_COPY2D=0.

Contract (differs from copy_): the driver copy records NO event on a pinned
host block, so PyTorch's caching host allocator does not know the block is in
use. The caller must keep the host memory alive and unreused until the stream
work completes. In the host swap pool this holds by construction: slab windows
are reclaimed only after their own CUDA events, and non-slab images are held
by a host lease whose release synchronizes the pool streams. Device-side
lifetime (record_stream) and fences stay the caller's, as for copy_.
Driver failures are counted in STATS and fall back; the first is logged.
"""
import ctypes
import logging
import os
import threading
from typing import Optional, Tuple

import torch

_HOST, _DEVICE = 1, 2            # CUmemorytype


class _Memcpy2D(ctypes.Structure):
    _fields_ = [
        ("srcXInBytes", ctypes.c_size_t), ("srcY", ctypes.c_size_t),
        ("srcMemoryType", ctypes.c_int), ("srcHost", ctypes.c_void_p),
        ("srcDevice", ctypes.c_uint64), ("srcArray", ctypes.c_void_p),
        ("srcPitch", ctypes.c_size_t),
        ("dstXInBytes", ctypes.c_size_t), ("dstY", ctypes.c_size_t),
        ("dstMemoryType", ctypes.c_int), ("dstHost", ctypes.c_void_p),
        ("dstDevice", ctypes.c_uint64), ("dstArray", ctypes.c_void_p),
        ("dstPitch", ctypes.c_size_t),
        ("WidthInBytes", ctypes.c_size_t), ("Height", ctypes.c_size_t),
    ]


_driver = None
_driver_lock = threading.Lock()
logger = logging.getLogger(__name__)
# Observability for the silent fallback: copies done, and fallbacks by reason.
STATS = {"copies": 0, "fallback": {}}


def _fallback(reason) -> bool:
    with _driver_lock:
        first = reason not in STATS["fallback"]
        STATS["fallback"][reason] = STATS["fallback"].get(reason, 0) + 1
    if first:
        logger.warning("pitched KV copy fell back to copy_: %s", reason)
    return False


def _load_driver():
    global _driver
    with _driver_lock:
        if _driver is None:
            try:
                lib = ctypes.CDLL("libcuda.so.1")
                fn = lib.cuMemcpy2DAsync_v2
                fn.argtypes = [ctypes.POINTER(_Memcpy2D), ctypes.c_void_p]
                fn.restype = ctypes.c_int
                _driver = fn
            except (OSError, AttributeError):
                _driver = False
        return _driver or None


def enabled() -> bool:
    return os.environ.get("DJINN_KV_COPY2D", "1") == "1"


def rows(tensor: torch.Tensor) -> Optional[Tuple[int, int, int]]:
    """(row bytes, pitch bytes, row count) if ``tensor`` is [B,H,L,D] made of
    contiguous rows of L*D elements at a uniform pitch; else None."""
    if tensor.ndim != 4 or tensor.numel() == 0:
        return None
    b, h, length, d = tensor.shape
    s0, s1, s2, s3 = tensor.stride()
    if s3 != 1 or s2 != d or s1 < length * d:
        return None
    if b > 1 and s0 != h * s1:
        return None
    elem = tensor.element_size()
    return length * d * elem, s1 * elem, b * h


def descriptor(dst: torch.Tensor, src: torch.Tensor) -> Optional[_Memcpy2D]:
    """The 2D copy descriptor for dst <- src, or None if not applicable."""
    if (dst.shape != src.shape or dst.dtype != src.dtype
            or {dst.device.type, src.device.type} not in ({"cpu", "cuda"}, {"cuda"})):
        return None
    if dst.device.type == src.device.type == "cuda" and dst.device != src.device:
        return None                      # one stream cannot order two devices
    src_rows, dst_rows = rows(src), rows(dst)
    if src_rows is None or dst_rows is None or src_rows[0] != dst_rows[0] or src_rows[2] != dst_rows[2]:
        return None
    for t in (src, dst):
        if t.device.type == "cpu" and not t.is_pinned():
            return None                  # pageable memory: keep PyTorch's path
    desc = _Memcpy2D()
    for side, t, (width, pitch, height) in (("src", src, src_rows), ("dst", dst, dst_rows)):
        if t.device.type == "cuda":
            setattr(desc, side + "MemoryType", _DEVICE)
            setattr(desc, side + "Device", t.data_ptr())
        else:
            setattr(desc, side + "MemoryType", _HOST)
            setattr(desc, side + "Host", t.data_ptr())
        setattr(desc, side + "Pitch", pitch)
    desc.WidthInBytes = src_rows[0]
    desc.Height = src_rows[2]
    return desc


def stages(device_tensor: torch.Tensor, host_tensor: Optional[torch.Tensor] = None) -> bool:
    """Whether a copy between this device tensor and a host buffer would fall
    back to copy_ AND stage a dense device temporary (a strided device side
    without a usable pitched copy). Used to keep chunked transfers from
    allocating device memory after yielding the GPU guard. Without
    ``host_tensor`` a dense pinned host buffer of the same shape is assumed;
    with it the pairing is checked too (pinned, same shape, dtype and rows).
    A driver error at copy time is not predictable here."""
    if device_tensor.is_contiguous():
        return False
    if not (enabled() and torch.cuda.is_available() and rows(device_tensor) is not None
            and _load_driver() is not None):
        return True
    if host_tensor is None:
        return False
    host_rows, device_rows = rows(host_tensor), rows(device_tensor)
    return (host_tensor.shape != device_tensor.shape or host_tensor.dtype != device_tensor.dtype
            or host_rows is None or host_rows[0] != device_rows[0] or host_rows[2] != device_rows[2]
            or (host_tensor.device.type == "cpu" and not host_tensor.is_pinned()))


def copy_2d(dst: torch.Tensor, src: torch.Tensor) -> bool:
    """Enqueue dst <- src as one pitched copy on the current stream, if possible."""
    if not enabled() or not torch.cuda.is_available():
        return False
    if rows(src) is None or rows(dst) is None:
        return False
    # Only worth it when one side is strided (dense-to-dense copy_ is one memcpy).
    if src.is_contiguous() and dst.is_contiguous():
        return False
    desc = descriptor(dst, src)
    if desc is None:
        return False
    fn = _load_driver()
    if fn is None:
        return _fallback("driver_unavailable")
    device = dst.device if dst.device.type == "cuda" else src.device
    with torch.cuda.device(device):      # restores the caller's current device
        stream = torch.cuda.current_stream(device)
        # A runtime call on this stream binds the device's primary context to
        # this thread (worker threads may not have made one yet).
        stream.query()
        result = fn(ctypes.byref(desc), ctypes.c_void_p(stream.cuda_stream))
    if result != 0:
        return _fallback(f"cuda_error_{result}")   # nothing was enqueued
    with _driver_lock:
        STATS["copies"] += 1
    return True
