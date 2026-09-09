"""Free-VRAM control and reporting for the A40 harnesses.

Every bandwidth number measured on 2026-09-05 turned out to depend on how much
VRAM happened to be free when the timed interval started. A K=32 restore burst
allocates 16 GiB of destinations: with 22.3 GiB free it ran at 19.92 GiB/s, with
14.4 GiB free at 15.1-15.3, because the allocator has to reclaim mid-burst and
that synchronises. None of the harnesses recorded free VRAM, so results taken
minutes apart were not comparable and a co-tenancy conclusion was drawn from the
difference.

Use `pin_free_vram()` to fix the starting point and `free_gib()` to record it
beside every timed interval.
"""
from __future__ import annotations

import torch

GiB = 1024.0 ** 3


def free_gib(dev: int = 0) -> float:
    """Free VRAM in GiB, from the driver rather than the caching allocator."""
    free, _ = torch.cuda.mem_get_info(dev)
    return free / GiB


def total_gib(dev: int = 0) -> float:
    return torch.cuda.mem_get_info(dev)[1] / GiB


def pin_free_vram(target_gib: float | None, dev: int = 0):
    """Allocate ballast so free VRAM is about `target_gib`.

    Returns the ballast tensor, which the caller must keep alive for the
    duration of the measurement (or None if no ballast was needed or possible).
    Ballast can only REDUCE free memory; if less than the target is already
    free, this raises rather than silently measuring under a different budget
    than requested.
    """
    if target_gib is None:
        return None
    # Return cached-but-unused blocks to the driver first. Without this the
    # starting point drifts between repeats inside one process -- repeat 1 saw
    # 22.3 GiB free and repeat 2 only 14.4 GiB, purely because the caching
    # allocator was still holding the previous repeat's blocks. That drift is
    # what made restore throughput look like a property of the restore path.
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    have = free_gib(dev)
    if have < target_gib:
        raise RuntimeError(
            f"cannot pin free VRAM to {target_gib:.1f} GiB: only {have:.1f} GiB "
            f"is free. Lower --target-free-gb or release memory."
        )
    excess = int((have - target_gib) * GiB)
    if excess <= 0:
        return None
    ballast = torch.empty(excess, dtype=torch.uint8, device=f"cuda:{dev}")
    torch.cuda.synchronize(dev)
    return ballast
