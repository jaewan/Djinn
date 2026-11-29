"""One cheap read of the CUDA caching-allocator counters.

`torch.cuda.memory_allocated` / `max_memory_allocated` / `max_memory_reserved`
each flatten the allocator's full statistics into a Python dict (~62 us each on
an A40 host); a request used to do five such reads across three observers. The
raw nested statistics are one ~9 us call. Every observer keeps its own semantics
and timing; only the redundant flattening is removed.
"""
from typing import NamedTuple

import torch


class AllocatorCounters(NamedTuple):
    allocated: int
    peak_allocated: int
    peak_reserved: int


def _public(device) -> AllocatorCounters:
    return AllocatorCounters(int(torch.cuda.memory_allocated(device)),
                             int(torch.cuda.max_memory_allocated(device)),
                             int(torch.cuda.max_memory_reserved(device)))


def _index(device) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    resolved = torch.device(device)
    return resolved.index if resolved.index is not None else torch.cuda.current_device()


def allocator_counters(device=None) -> AllocatorCounters:
    """Current allocated, peak allocated and peak reserved bytes for one device.

    Uses the raw nested counters when their layout is the documented one;
    otherwise falls back to the public (slower) API, so a torch layout change
    costs time, never correctness.
    """
    try:
        # Index resolution is inside the fallback: on a CPU-only host
        # current_device() raises, while the public API reports zeros.
        stats = torch._C._cuda_memoryStats(_index(device))
        allocated = stats["allocated_bytes"]["all"]
        reserved = stats["reserved_bytes"]["all"]
        return AllocatorCounters(int(allocated["current"]), int(allocated["peak"]),
                                 int(reserved["peak"]))
    except Exception:
        # Layout drift, an unavailable raw binding or a CPU-only host: the public
        # API is the reference behaviour (and what tests substitute doubles for).
        return _public(device)
