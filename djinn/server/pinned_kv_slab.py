"""A pre-pinned host slab for parked KV (opt-in: DJINN_KV_HOST_PREPIN=1).

A cold park otherwise pays a fresh cudaHostAlloc for every KV tensor (~18 ms of
a ~22 ms first park for 36 MiB on the A40 host; warm parks reuse PyTorch's
pinned cache). The slab pins the whole KV host pool once at startup and hands
each park one contiguous region.

Lifetime is the safety property, and it is tracked by storage, not by caller
discipline:

* Each tensor in a region gets its OWN storage (``torch.frombuffer`` over a
  ctypes window of its slice), so parked images pass the same independent-
  storage checks as per-tensor allocations. Every view keeps its window alive.
* The region returns to the free list only after the region object and every
  tensor window are collected (the last view of the region is gone), and then
  only once CUDA events recorded at that moment on the pool's streams (and the
  device's current stream) have completed. This is the same protection
  PyTorch's caching host allocator gives a freed pinned block.
* If those events cannot be recorded, the region is never reused (it leaks
  rather than risk a DMA overwrite).

The slab never moves or resizes. Allocation failure (fragmentation) returns
None and the caller falls back to ordinary pinned allocation.
"""
import collections
import ctypes
import logging
import threading
import weakref
from typing import List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

ALIGNMENT = 4096


def _align(value: int, boundary: int) -> int:
    return ((value + boundary - 1) // boundary) * boundary


def storage_span_bytes(tensor: torch.Tensor) -> int:
    """Bytes an empty_strided tensor with this shape/stride/dtype needs."""
    if tensor.numel() == 0:
        return 0
    extent = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return (extent + 1) * tensor.element_size()


def region_layout(tensors: Sequence[torch.Tensor], dense: Sequence[bool] = ()) -> Tuple[List[int], int]:
    """Offsets for tensors packed in order, each aligned for its dtype.

    ``dense[i]`` packs tensor i as a contiguous copy (its logical bytes only).
    """
    offsets, cursor = [], 0
    for index, tensor in enumerate(tensors):
        cursor = _align(cursor, max(64, tensor.element_size()))
        offsets.append(cursor)
        compact = index < len(dense) and dense[index]
        cursor += tensor.numel() * tensor.element_size() if compact else storage_span_bytes(tensor)
    return offsets, cursor


class _RegionRefs:
    """Live owners of one region: the region object plus each tensor window.

    Finalizers decrement it from any thread; the last one hands the region back
    to the slab (which only appends to a deque, never takes the slab lock).
    """

    def __init__(self, slab, offset: int, nbytes: int):
        self._lock = threading.Lock()
        self._live = 1  # the SlabRegion itself
        self._release = (slab._window_released, offset, nbytes)

    def acquire(self) -> None:
        with self._lock:
            if self._live <= 0:
                raise RuntimeError('slab region already released')
            self._live += 1

    def drop(self) -> None:
        with self._lock:
            self._live -= 1
            last = self._live == 0
        if last:
            release, offset, nbytes = self._release
            release(offset, nbytes)


class SlabRegion:
    """One park's window of the slab.

    Every tensor gets its OWN storage (a ctypes window over its slice), so a
    parked image looks exactly like independently allocated tensors to the
    pool's layout checks: storage offset 0, storage bytes == tensor bytes, no
    shared storage. The region returns to the slab only after this object and
    every tensor window (and therefore every view of them) are gone.
    """

    def __init__(self, slab, offset: int, nbytes: int):
        self.offset, self.nbytes = offset, nbytes
        self._base_ptr = slab.base_ptr + offset
        self._refs = _RegionRefs(slab, offset, nbytes)
        weakref.finalize(self, self._refs.drop)

    def tensor_like(self, source: torch.Tensor, offset: int, dense: bool = False) -> torch.Tensor:
        span = source.numel() * source.element_size() if dense else storage_span_bytes(source)
        if (span <= 0 or offset < 0 or offset + span > self.nbytes
                or offset % source.element_size()):
            raise ValueError('slab region layout does not fit the tensor')
        window = (ctypes.c_char * span).from_address(self._base_ptr + offset)
        self._refs.acquire()
        weakref.finalize(window, self._refs.drop)
        flat = torch.frombuffer(window, dtype=torch.uint8).view(source.dtype)
        if dense:
            return flat.view(tuple(source.shape))
        return flat.as_strided(tuple(source.shape), tuple(source.stride()))


def _register_host(tensor: torch.Tensor) -> None:
    nbytes = tensor.numel() * tensor.element_size()
    error = torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), nbytes, 0)
    if int(error) != 0:
        raise RuntimeError(f'cudaHostRegister of the KV slab ({nbytes} bytes) failed: error {int(error)}')


def _unregister_host(tensor: torch.Tensor) -> None:
    # Holds the buffer until it is unregistered; runs at slab collection or exit.
    try:
        torch.cuda.cudart().cudaHostUnregister(tensor.data_ptr())
    except Exception:  # pragma: no cover - interpreter/driver shutdown
        pass


class PinnedKVSlab:
    def __init__(self, capacity_bytes: int, *, streams=(), pin: bool = True):
        if capacity_bytes <= 0:
            raise ValueError('pinned KV slab needs a positive capacity')
        self.capacity = _align(int(capacity_bytes), ALIGNMENT)
        # pin=False exists only for CPU-only tests of layout and lifetime.
        if pin:
            # Page-lock exactly `capacity` bytes in place. pin_memory=True goes
            # through PyTorch's caching host allocator, which rounds a request
            # up to the next power of two: a 120 GiB slab pinned 128 GiB, and a
            # slab over 128 GiB asked for 256 GiB and crashed the worker.
            self._base = torch.empty(self.capacity, dtype=torch.uint8)
            _register_host(self._base)
            weakref.finalize(self, _unregister_host, self._base)
        else:
            self._base = torch.empty(self.capacity, dtype=torch.uint8)
        if pin and not self._base.is_pinned():
            raise RuntimeError('pinned KV slab did not obtain pinned host memory')
        self.base_ptr = self._base.data_ptr()
        self._streams = tuple(s for s in streams if s is not None)
        self._lock = threading.Lock()
        self._free: List[Tuple[int, int]] = [(0, self.capacity)]  # sorted, coalesced
        # Finalizers may run on any thread, including inside this module while
        # the lock is held, so they only append here (deque append is atomic).
        self._released = collections.deque()
        self._waiting: List[Tuple[int, int, list]] = []
        self.stats = {'allocations': 0, 'allocation_failures': 0, 'released': 0,
                      'leaked_regions': 0, 'leaked_bytes': 0, 'in_use_bytes': 0,
                      'peak_in_use_bytes': 0}

    # -- release path ------------------------------------------------------
    def _window_released(self, offset: int, nbytes: int) -> None:
        events = []
        try:
            if torch.cuda.is_available():
                streams = list(self._streams) + [torch.cuda.current_stream()]
                for stream in streams:
                    event = torch.cuda.Event()
                    event.record(stream)
                    events.append(event)
        except BaseException:  # never reuse memory whose DMA may be pending
            events = None
        self._released.append((offset, nbytes, events))

    def _reclaim_locked(self) -> None:
        while self._released:
            offset, nbytes, events = self._released.popleft()
            if events is None:
                self.stats['leaked_regions'] += 1
                self.stats['leaked_bytes'] += nbytes
                self.stats['in_use_bytes'] -= nbytes
                logger.error('Pinned KV slab region %d+%d leaked: completion unknown', offset, nbytes)
                continue
            self._waiting.append((offset, nbytes, events))
        still = []
        for offset, nbytes, events in self._waiting:
            try:
                done = all(event.query() for event in events)
            except BaseException:
                done = False
            if done:
                self._insert_free_locked(offset, nbytes)
                self.stats['released'] += 1
                self.stats['in_use_bytes'] -= nbytes
            else:
                still.append((offset, nbytes, events))
        self._waiting = still

    def _insert_free_locked(self, offset: int, nbytes: int) -> None:
        free = self._free
        free.append((offset, nbytes))
        free.sort()
        merged = []
        for start, size in free:
            if merged and merged[-1][0] + merged[-1][1] == start:
                merged[-1] = (merged[-1][0], merged[-1][1] + size)
            else:
                merged.append((start, size))
        self._free = merged

    # -- allocation ----------------------------------------------------------
    def allocate(self, nbytes: int) -> Optional[SlabRegion]:
        if nbytes <= 0:
            return None
        size = _align(int(nbytes), ALIGNMENT)
        with self._lock:
            self._reclaim_locked()
            for index, (start, length) in enumerate(self._free):
                if length >= size:
                    if length == size:
                        del self._free[index]
                    else:
                        self._free[index] = (start + size, length - size)
                    self.stats['allocations'] += 1
                    self.stats['in_use_bytes'] += size
                    self.stats['peak_in_use_bytes'] = max(self.stats['peak_in_use_bytes'],
                                                          self.stats['in_use_bytes'])
                    break
            else:
                self.stats['allocation_failures'] += 1
                return None
        return SlabRegion(self, start, size)

    def snapshot(self) -> dict:
        with self._lock:
            self._reclaim_locked()
            return dict(self.stats, capacity_bytes=self.capacity,
                        free_bytes=sum(size for _, size in self._free),
                        free_extents=len(self._free), waiting_regions=len(self._waiting))
