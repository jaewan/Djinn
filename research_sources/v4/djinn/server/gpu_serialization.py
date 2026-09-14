"""Process-wide GPU-work serialization for the single-GPU worker.

Djinn's worker serves many tenants over one GPU. HybridExecutor runs each forward
on a freshly-created CUDA stream, and KV evict/restore run their host<->device
copies on their own swap/restore streams -- all concurrently. On a single GPU
those operations cannot truly run in parallel (the SMs and copy engines serialize
them regardless), and Djinn concedes compute-batching to vLLM by design, so the
apparent concurrency buys nothing. What it DOES buy is data races:

  * concurrent forwards interleave kernels over the shared VMU activation scratch;
  * an evict frees a session's KV back to the VMU allocator while another
    session's forward is being handed that same memory for activations, with the
    D2H copy still in flight -- and host_swap_pool's ``record_stream`` guards only
    protect torch's caching allocator, NOT the VMU-managed KV/weight memory.

Both surface as a CUDA device-side assert that poisons the context for every
session (measured at N>=8 on Llama-2-7B; CUDA_LAUNCH_BLOCKING=1, which serializes
all launches, makes it vanish -- proving a race, not a logic error).

The correct model for a single-GPU worker is therefore to serialize ALL GPU work
-- forward, evict, and restore -- through one mutex, so exactly one of them touches
the GPU/VMU at a time. This module holds that single, process-wide lock, shared by
``server._execute_model_impl`` (forward) and
``kv_session_manager.evict_kv_to_host`` / ``restore_kv_from_host`` (copies).

Set ``DJINN_SERIALIZE_GPU_EXECUTION=0`` to disable (e.g. for a true multi-GPU
per-process deployment where the race cannot occur).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
import time

_lock: "asyncio.Lock | None" = None
_lock_guard = threading.Lock()


def gpu_serialization_enabled() -> bool:
    return os.environ.get("DJINN_SERIALIZE_GPU_EXECUTION", "1") not in ("0", "false", "False")


def get_gpu_execution_lock() -> asyncio.Lock:
    """Return the process-wide GPU-work lock (created lazily on first use).

    Must be called from the worker's asyncio loop; the lock binds to the running
    loop. All GPU-touching coroutines on that loop share this one instance.
    """
    global _lock
    if _lock is None:
        with _lock_guard:
            if _lock is None:
                _lock = asyncio.Lock()
    return _lock


@contextlib.asynccontextmanager
async def gpu_execution_guard(*, phase: str = "unknown", timeout_seconds=None):
    """Async context manager that serializes GPU work when enabled, else a no-op.

        async with gpu_execution_guard():
            ...  # forward / evict / restore -- exactly one at a time on the GPU
    """
    if not gpu_serialization_enabled():
        yield
        return

    if timeout_seconds is None:
        timeout_seconds = float(
            os.environ.get("DJINN_GPU_QUEUE_TIMEOUT_SECONDS", "30")
        )
    timeout_seconds = float(timeout_seconds)
    if not (timeout_seconds > 0):
        raise ValueError("GPU queue timeout must be positive")

    lock = get_gpu_execution_lock()
    started = time.monotonic()
    try:
        await asyncio.wait_for(lock.acquire(), timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        from .gpu_reservation import GpuQueueRejected

        raise GpuQueueRejected(
            phase=phase,
            deadline_seconds=timeout_seconds,
            waited_seconds=time.monotonic() - started,
        ) from exc
    try:
        yield
    finally:
        lock.release()
