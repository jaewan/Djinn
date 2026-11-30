"""Streams that consume device memory allocated on another stream (architecture step 2).

The KV pool allocates restore destinations on its own restore stream, so the
CUDA caching allocator files those blocks under that stream. Compute later
reads, appends to and frees them on the executor's compute stream. Without a
record_stream for the compute stream, a block freed by compute returns to the
restore stream's pool immediately and the next restore can copy into it while
compute kernels may still read it. That was safe only because every step
host-synchronizes before releasing the GPU guard; overlap, fused restore or a
launch thread would expose it (ARCHITECTURE_20261130, invariant I5).

Executors register their compute streams here; the pool marks each restored
destination as used by every registered stream on its device (and by the
caller's current stream). The allocator then waits for those streams before
reusing the block. This covers memory from PyTorch's caching allocator, which
is where KV buffers come from (torch.empty in the pool / kv_append); it does
not protect VMU-managed memory (gpu_serialization's stated basis).
Importing this module does not initialize CUDA.
"""
import threading
import weakref

_lock = threading.Lock()
# Weak references: a registered stream lives as long as its executor, and a
# discarded executor (tests construct many) must not stay recorded forever.
_streams = []


def _live_locked() -> list:
    live = [ref() for ref in _streams]
    _streams[:] = [ref for ref, s in zip(list(_streams), live) if s is not None]
    return [s for s in live if s is not None]


def register(stream) -> None:
    """Register a stream that consumes restored KV (idempotent, weakly held)."""
    if stream is None:
        return
    with _lock:
        if all(s is not stream for s in _live_locked()):
            _streams.append(weakref.ref(stream))


def unregister(stream) -> None:
    with _lock:
        _streams[:] = [ref for ref in _streams if ref() is not None and ref() is not stream]


def registered() -> list:
    with _lock:
        return _live_locked()


def record_consumers(tensors, extra=()) -> int:
    """record_stream every CUDA tensor for each consumer stream on its device.

    Returns the number of (tensor, stream) pairs recorded. Non-CUDA tensors
    (CPU test doubles) are skipped.
    """
    streams = registered() + [s for s in extra if s is not None]
    count = 0
    for tensor in tensors:
        if not getattr(tensor, "is_cuda", False):
            continue
        for stream in streams:
            if stream.device == tensor.device:
                tensor.record_stream(stream)
                count += 1
    return count
