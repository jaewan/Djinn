"""
Async Weight Streamer: Dual-stream pipelining for weight streaming

Implements the evaluation plan's async pipelining architecture:
- Stream A (Prefetcher): High-priority copy stream (Host → Device)
- Stream B (Compute): Kernel execution stream

GPU copy/compute dependencies use stream events. Under bounded host backing,
the caller also assembles each block into a pinned staging buffer and may wait
on the CPU for that buffer's previous DMA to finish. This host work runs inline
in the block hooks; it is not asynchronous CPU staging.

Architecture:
┌─────────────────────────────────────────────────────────────────┐
│ Host Memory (pinned)        │ GPU VRAM (ring buffer)             │
│ [Layer N weights]           │ [Ring Buffer]                      │
└─────────────────────────────────────────────────────────────────┘
            ↓ (async copy via prefetch_stream)
    Layer N+1 arrives              Layer N executes (compute_stream)
            ↓                                ↓
    Event N+1 ready         ←→         Wait for Event N+1
            ↓                                ↓
    Record on prefetch_stream    compute_stream.wait_event()
                              
Timeline:
  T0: Prefetch Layer N into ring[offset0]  (Stream A)
  T0: Compute Layer N-3 using ring[offset0-3]  (Stream B)
  ...
  T1: Prefetch Layer N+1 into ring[offset1]  (Stream A)
  T1: Compute Layer N-2 using ring[offset1-2]  (Stream B, waits for Layer N+1 ready)
  
This is a schematic for pinned backing, not a measured timeline or guaranteed
prefetch distance. The block hooks bound lookahead by available streaming slots.
Actual overlap depends on staging, transfer and compute costs and their fences.
"""

import logging
import torch
import threading
from typing import Dict, Optional, List, Callable
from dataclasses import dataclass
from contextlib import contextmanager
from enum import Enum
from collections import deque
import time

logger = logging.getLogger(__name__)


class RingPrefetchError(RuntimeError):
    """A block cannot be supplied; executing with an old slot is forbidden."""

    code = "RING_PREFETCH_FAILED"

    def __init__(self, message: str):
        super().__init__(f"{self.code}: {message}")


class PrefetchState(Enum):
    """State of a prefetch operation."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    READY = "ready"
    FAILED = "failed"


@dataclass
class PrefetchJob:
    """A pending weight prefetch job."""
    model_id: str
    layer_idx: int
    layer_name: str
    weights: torch.Tensor
    state: PrefetchState = PrefetchState.PENDING
    created_at: float = 0.0
    completed_at: float = 0.0
    error_msg: Optional[str] = None


class _StagingLease:
    """One inline copy's ownership of a registration and staging generation."""

    def __init__(self, streamer, registration):
        self.streamer, self.registration = streamer, registration
        identity = getattr(registration, 'placement_identity', None)
        self.placement_identity = None if identity is None else dict(identity)
        self.generation = streamer._staging_generation
        self.thread_id = threading.get_ident()
        self.live = True

    def validate(self):
        streamer, registration = self.streamer, self.registration
        source = getattr(registration, 'immutable_host_source', None)
        if source is not None:
            source.assert_usable()
        if (not self.live or threading.get_ident() != self.thread_id
                or streamer._staging_generation != self.generation
                or streamer.ring_buffer.registrations.get(registration.model_id) is not registration
                or registration.model_id in streamer.ring_buffer._poisoned_model_ids
                or not getattr(registration, 'placement_active', True)
                or (self.placement_identity is not None and
                    getattr(registration, 'placement_identity', None) != self.placement_identity)):
            raise RingPrefetchError('RING_STAGING_LEASE_STALE: placement or pool ownership changed')


class WeightStreamer:
    """
    Async dual-stream weight pipelining engine.
    
    Manages prefetching weights for next layers while GPU computes current layers.
    GPU-GPU dependencies use stream events. Bounded host staging additionally
    performs caller-thread copies and CPU waits for safe staging-buffer reuse.
    """
    
    def __init__(
        self,
        ring_buffer,  # WeightRingBuffer instance
        device: torch.device = None,
        prefetch_queue_size: int = 16,
        chunk_size_bytes: int = None,
    ):
        """
        Initialize weight streamer.
        
        Args:
            ring_buffer: WeightRingBuffer instance for storing weights
            device: CUDA device
            prefetch_queue_size: Max pending prefetch jobs
            chunk_size_bytes: Chunk size for prefetch operations (default: full layer)
        """
        if device is None:
            device = torch.device('cuda:0')
        
        self.ring_buffer = ring_buffer
        self.device = device
        self.prefetch_queue_size = prefetch_queue_size
        self.chunk_size_bytes = chunk_size_bytes or 64 * 1024 * 1024  # Default 64MB
        
        # Create high-priority prefetch stream (only on GPU devices)
        # Handle both torch.device objects and string device names
        device_type = device.type if hasattr(device, 'type') else str(device).split(':')[0]
        
        if device_type == 'cuda':
            try:
                # Priority -1 is higher priority on NVIDIA GPUs
                self.prefetch_stream = torch.cuda.Stream(device=device, priority=-1)
                logger.info(f"✅ High-priority prefetch stream created on {device}")
            except Exception as e:
                logger.warning(f"Failed to create high-priority stream: {e}, using default")
                self.prefetch_stream = torch.cuda.Stream(device=device)
            
            # Compute stream is just the current stream (typically default)
            self.compute_stream = torch.cuda.current_stream(device=device)
        else:
            # For CPU device, streams are not applicable - set to None
            self.prefetch_stream = None
            self.compute_stream = None
            logger.warning("WeightStreamer on CPU device - async pipelining disabled")
        
        # Job queue and state (use deque for O(1) popleft instead of list pop(0) which is O(n))
        self.prefetch_queue: deque = deque(maxlen=prefetch_queue_size)
        self.queue_lock = threading.Lock()
        self.prefetch_thread: Optional[threading.Thread] = None
        self.should_stop = False
        self._region_slots = {}
        self._staging_lock = threading.RLock()
        self._staging_generation = 0
        self._staging_leases = set()
        self._staging_host_lease = None
        
        # Statistics
        self.stats = {
            'total_prefetch_jobs': 0,
            'prefetch_success': 0,
            'prefetch_failed': 0,
            'total_bytes_prefetched': 0,
            'total_prefetch_time_ms': 0.0,
            'avg_prefetch_latency_ms': 0.0,
        }
    
    def start(self) -> None:
        """Start the background prefetch thread."""
        if self.prefetch_thread is not None:
            logger.warning("Prefetch thread already running")
            return
        
        self.should_stop = False
        self.prefetch_thread = threading.Thread(
            target=self._prefetch_worker,
            daemon=True,
            name="WeightStreamer-Prefetcher"
        )
        self.prefetch_thread.start()
        logger.info("✅ Weight streamer started")
    
    def stop(self, timeout_secs: float = 10.0) -> None:
        """Stop the background prefetch thread."""
        self.should_stop = True
        
        if self.prefetch_thread:
            self.prefetch_thread.join(timeout=timeout_secs)
            if self.prefetch_thread.is_alive():
                logger.warning("Prefetch thread did not stop within timeout")
            self.prefetch_thread = None
        
        logger.info("✅ Weight streamer stopped")
    
    def prepare_staging(self, registration) -> int:
        """Reserve the bounded staging pool up front, before any execution.

        Allocating it lazily on the first prefetch puts a pinned-memory
        reservation in the middle of a decode, where failing to get it is both
        surprising and expensive, and leaves the reservation invisible to any
        observation taken between registration and the first request. A declared
        resource should be acquired when it is declared.

        Returns the bytes reserved; zero when this registration does not stream.
        """
        slots = getattr(registration, 'streaming_slots', None) or []
        if not slots or getattr(self.ring_buffer, 'host_backing', 'pinned') != 'bounded':
            return 0
        capacity = max(slot.capacity_bytes for slot in slots)
        pool = self._staging_buffer(capacity)
        if pool[0].numel() < capacity:
            self.reserve_staging(capacity, registration=registration)
            pool = self._staging_pool
        return sum(buffer.numel() for buffer in pool)

    def _allocate_staging_pool(self, capacity):
        from .host_memory import get_host_memory_budget
        lease = get_host_memory_budget().reserve(
            owner=f'staging:{id(self)}:{self._staging_generation + 1}',
            category='weight_staging', nbytes=capacity * self.STAGING_BUFFERS)
        try:
            cuda = self.device is not None and self.device.type == 'cuda'
            pool = [torch.empty(capacity, dtype=torch.uint8, pin_memory=cuda)
                    for _ in range(self.STAGING_BUFFERS)]
            events = [torch.cuda.Event() if cuda else None for _ in pool]
            lease.commit(pool)
            for event in events:
                if event is not None:
                    lease.record_event(event)
            if self.prefetch_stream is not None:
                # A terminal stream fence also covers a copy whose following
                # event record failed. Keep this obligation once per pool.
                lease.record_event(self.prefetch_stream)
            return pool, events, lease
        except BaseException:
            # No DMA can use a candidate pool before its publication.
            lease.release()
            raise

    def reserve_staging(self, capacity, *, registration=None):
        """Pre-size or replace a completed pool, charging old/new overlap.

        Caller retains GPU admission. Replacement is admitted only before any
        candidate binding, with no old owners, producers, borrows or DMA. It
        never drains live work or changes a buffer in place.
        """
        if type(capacity) is not int or capacity <= 0:
            raise ValueError('staging capacity must be a positive integer')
        with self.ring_buffer.lock, self.queue_lock, self._staging_lock:
            old_pool = getattr(self, '_staging_pool', None)
            if old_pool is not None and old_pool[0].numel() >= capacity:
                return sum(buffer.numel() for buffer in old_pool)
            registrations = list(self.ring_buffer.registrations.values())
            owners = getattr(self.ring_buffer, '_bound_ring_models', {})
            busy = (self._staging_leases or self._region_slots or self.prefetch_queue
                    or (self.prefetch_thread is not None and self.prefetch_thread.is_alive())
                    or any(reg is not registration for reg in registrations)
                    or any(list(bound) for bound in owners.values())
                    or (self.prefetch_stream is not None and not self.prefetch_stream.query())
                    or any(event is not None and not event.query()
                           for event in getattr(self, '_staging_events', ())))
            if busy:
                raise RingPrefetchError(
                    'RING_STAGING_TOO_SMALL: pool replacement requires completed DMA and no live owners')
            if registration is not None and self.ring_buffer.registrations.get(registration.model_id) is not registration:
                raise RingPrefetchError('RING_STAGING_LEASE_STALE: candidate registration changed')
            pool, events, lease = self._allocate_staging_pool(capacity)
            old_lease = self._staging_host_lease
            self._staging_pool, self._staging_events = pool, events
            self._staging_host_lease = lease
            self._staging_generation += 1
            self._staging_next = 0
            if old_lease is not None:
                old_lease.release()
            return sum(buffer.numel() for buffer in pool)

    @contextmanager
    def staging_lease(self, model_id):
        """Keep placement/pool stable through inline stage and DMA publication."""
        with self.ring_buffer.lock, self._staging_lock:
            registration = self.ring_buffer.registrations.get(model_id)
            if registration is None:
                raise RingPrefetchError(f'model {model_id!r} is not registered')
            if (getattr(self.ring_buffer, 'host_backing', 'pinned') == 'bounded'
                    and registration.streaming_slots and getattr(self, '_staging_pool', None) is None):
                self._staging_buffer(max(slot.capacity_bytes for slot in registration.streaming_slots))
            lease = _StagingLease(self, registration)
            lease.validate()
            self._staging_leases.add(lease)
        try:
            yield lease
        finally:
            with self._staging_lock:
                lease.live = False
                self._staging_leases.remove(lease)
                lease.registration = None

    def _validate_bounded_sources(self, block, block_idx) -> None:
        """Refuse a bounded block whose slices cannot reconstruct it exactly."""
        covered = 0
        for name, span in block.param_offsets.items():
            source = block.host_sources.get(name)
            if source is None:
                raise RingPrefetchError(
                    f"block {block_idx} has no host source for {name!r}")
            nbytes = source.numel() * source.element_size()
            if (source.device.type != 'cpu' or not source.is_contiguous()
                    or span[0] < 0 or span[1] > block.total_bytes
                    or span[1] - span[0] != nbytes):
                raise RingPrefetchError(
                    f"block {block_idx} source {name!r} does not match its span")
            covered += nbytes
        if covered != block.total_bytes:
            raise RingPrefetchError(
                f"block {block_idx} sources cover {covered} of {block.total_bytes} bytes")

    #: Double buffering: one staging buffer being filled while the other is
    #: still being read by an in-flight transfer.
    STAGING_BUFFERS = 2

    def _staging_buffer(self, slot_capacity):
        """One fixed pinned pool, sized by slot capacity, not by model size.

        This is the whole point of bounded backing: staging cost is a constant
        of the ring's geometry, so an oversized model does not turn into an
        equally oversized pinned host allocation.

        Ordinary prefetch never grows the pool. Explicit quiescent reservation
        may replace it after all old DMA and ownership have completed.
        """
        with self._staging_lock:
            pool = getattr(self, '_staging_pool', None)
            if pool is None:
                pool, events, lease = self._allocate_staging_pool(slot_capacity)
                self._staging_pool, self._staging_events = pool, events
                self._staging_host_lease = lease
                self._staging_generation += 1
                self._staging_next = 0
            return pool

    def _stage_block(self, block, slot_capacity):
        """Fill a staging buffer from the block's checkpoint slices."""
        pool = self._staging_buffer(slot_capacity)
        if block.total_bytes > pool[0].numel():
            raise RingPrefetchError(
                f"block needs {block.total_bytes} staging bytes but the pool "
                f"holds {pool[0].numel()}")
        index = self._staging_next
        self._staging_next = (index + 1) % len(pool)
        event = self._staging_events[index]
        if event is not None:
            # Wait for the previous transfer out of this buffer to finish before
            # overwriting it. With one buffer per slot this is normally already
            # satisfied; it is never optional.
            event.synchronize()
        staged = pool[index][:block.total_bytes]
        for name, (start, end) in block.param_offsets.items():
            source = block.host_sources[name]
            staged[start:end].copy_(source.flatten().view(torch.uint8))
        self.stats['staged_host_bytes'] = (
            self.stats.get('staged_host_bytes', 0) + block.total_bytes)
        return index, staged

    def prefetch_block(self, model_id: str, block_idx: int) -> None:
        with self.staging_lease(model_id) as lease:
            self._prefetch_block(model_id, block_idx, lease)

    def _prefetch_block(self, model_id: str, block_idx: int, lease) -> None:
        """
        Trigger prefetch of an entire transformer block into a streaming slot.
        
        This is the NEW block-granularity interface. Entire transformer blocks
        are the atomic unit of streaming.
        
        For resident blocks: no-op (already in buffer)
        For streamed blocks: async H2D copy of concatenated block buffer into slot
        
        Args:
            model_id: Model ID
            block_idx: Block index (0-based)
        """
        lease.validate()
        registration = self.ring_buffer.registrations.get(model_id)
        if not registration:
            raise RingPrefetchError(f"model {model_id!r} is not registered")
        
        # Check if block exists
        if not 0 <= block_idx < len(registration.blocks):
            raise RingPrefetchError(f"block {block_idx} is out of range")
        
        block = registration.blocks[block_idx]
        
        # If block is resident, no prefetch needed
        if block.is_resident:
            return
        
        # Check if already prefetched
        if block_idx in registration.block_to_slot:
            slot_id = registration.block_to_slot[block_idx]
            if (not 0 <= slot_id < len(registration.streaming_slots)
                    or registration.streaming_slots[slot_id].current_block_idx != block_idx):
                raise RingPrefetchError(f"block {block_idx} has a stale slot mapping")
            return
        
        # Get slot for this block, round-robin over STREAMED order (see
        # ModelRegistration.slot_for_block: raw block_idx collides and wastes slots)
        if not registration.streaming_slots:
            raise RingPrefetchError(f"no streaming slots for block {block_idx}")
        
        region_slots = self._region_slots.get(model_id)
        if region_slots is not None:
            if block_idx not in region_slots:
                raise RingPrefetchError(f'block {block_idx} is outside the active execution region')
            slot_id = region_slots[block_idx]
        else:
            slot_id = registration.slot_for_block(block_idx, len(registration.streaming_slots))
        slot = registration.streaming_slots[slot_id]

        # Validate before invalidating the previous occupant or touching bytes.
        # A logged error followed by a return let the hook run with stale .data.
        bounded = bool(getattr(block, 'host_sources', None))
        if bounded:
            self._validate_bounded_sources(block, block_idx)
            host = None
        else:
            host = block.host_buffer
            if (host is None or host.dtype != torch.uint8 or host.device.type != 'cpu'
                    or not host.is_contiguous() or host.numel() != block.total_bytes):
                raise RingPrefetchError(f"block {block_idx} has missing/invalid host backing")
        if (block.total_bytes > slot.capacity_bytes or slot.offset < 0
                or slot.offset + block.total_bytes > self.ring_buffer.buffer.numel()):
            raise RingPrefetchError(f"block {block_idx} does not fit its slot")
        
        # WAR guard: this prefetch H2D copy is about to OVERWRITE the slot, so it
        # must not begin until the compute stream has finished READING whatever
        # block previously occupied it. slot.done_event is recorded on the
        # compute stream by the post-forward hook (record_block_done); make the
        # prefetch stream wait on it GPU-side (zero CPU blocking in the hot path).
        # On a slot's first-ever use the event was never recorded, so the wait is
        # a harmless no-op. Also drop the previous occupant's stale block->slot
        # mapping so a later decode pass re-streams that block instead of reading
        # the bytes we are about to overwrite.
        prev_block_idx = slot.current_block_idx
        if prev_block_idx is not None and prev_block_idx != block_idx:
            if registration.block_to_slot.get(prev_block_idx) == slot_id:
                del registration.block_to_slot[prev_block_idx]
        slot.current_block_idx = None  # A failed copy must not publish readiness.
        if slot.done_event is not None:
            if self.prefetch_stream is not None:
                self.prefetch_stream.wait_event(slot.done_event)
            else:
                slot.done_event.synchronize()
        
        # Create byte view into slot
        slot_view = self.ring_buffer.buffer[
            slot.offset : slot.offset + block.total_bytes
        ]
        
        # Under the bounded policy the block has no pinned copy of its own, so
        # assemble it into a staging buffer from the checkpoint's slices first.
        # This is the host copy that bounded backing trades for not pinning the
        # whole streamed model; it is on the caller's thread, so it is charged
        # to this prefetch rather than hidden.
        release_index = None
        if bounded:
            release_index, host = self._stage_block(block, slot.capacity_bytes)

        # Async copy on prefetch stream
        if self.prefetch_stream is not None:
            with torch.cuda.stream(self.prefetch_stream):
                slot_view.copy_(host, non_blocking=True)
                slot.ready_event.record(self.prefetch_stream)
                if release_index is not None:
                    # The staging buffer may not be refilled until this copy has
                    # actually read it. Recording here, inside the stream, is
                    # what makes reuse safe without blocking the host now.
                    self._staging_events[release_index].record(self.prefetch_stream)
        else:
            # CPU fallback
            slot_view.copy_(host)
        
        # Update slot tracking
        lease.validate()
        slot.current_block_idx = block_idx
        registration.block_to_slot[block_idx] = slot_id
        
        self.stats['total_prefetch_jobs'] += 1
        self.stats['prefetch_success'] += 1
        self.stats['total_bytes_prefetched'] += block.total_bytes
        
        logger.debug(
            f"Prefetched block {block_idx} ({block.block_name}, {block.total_bytes / 1024**2:.1f}MB) "
            f"into slot {slot_id}"
        )
    
    def record_block_done(self, model_id: str, block_idx: int) -> None:
        """
        Record, on the compute stream, that compute has finished READING a
        streamed block's weights from its slot.
        
        Called from the post-forward hook. The recorded slot.done_event is what a
        later prefetch_block() waits on before overwriting the slot (WAR guard).
        No-op on CPU devices or if the block is not currently mapped to a slot.
        """
        if self.compute_stream is None:
            return
        
        registration = self.ring_buffer.registrations.get(model_id)
        if not registration:
            return
        
        slot_id = registration.block_to_slot.get(block_idx)
        if slot_id is None:
            return
        
        slot = registration.streaming_slots[slot_id]
        if slot.done_event is not None:
            # Record on the stream that actually ran the forward kernels (the
            # current stream), matching where the block's compute was enqueued.
            slot.done_event.record(torch.cuda.current_stream())
    
    def begin_pass(self, model_id: str, block_order=None) -> None:
        """
        Reset per-pass streaming bookkeeping at the start of a decode pass.
        
        block_to_slot maps a block to the slot it was streamed into DURING THE
        CURRENT PASS only. If it is carried across passes, decode token #2 sees a
        block as "already resident" in a slot whose bytes were long ago
        overwritten by another block sharing that slot (block_idx % num_slots),
        and binds params to stale weights. Clearing it forces every pass to
        re-stream. slot.done_event objects are preserved so the WAR guard in
        prefetch_block still waits for the previous pass's compute to drain
        before the slot is reused.
        """
        registration = self.ring_buffer.registrations.get(model_id)
        if not registration:
            return
        if block_order is None:
            self._region_slots.pop(model_id, None)
        else:
            order = tuple(block_order)
            if len(set(order)) != len(order) or any(type(i) is not int or not 0 <= i < len(registration.blocks) for i in order):
                raise RingPrefetchError('invalid execution-region block order')
            streamed = [i for i in order if not registration.blocks[i].is_resident]
            if streamed and not registration.streaming_slots:
                raise RingPrefetchError('streamed region has no slots')
            # A suffix/tail need not follow registration order (OPT final norm).
            # Assign slots by THIS region's streamed ordinal, not raw indices or
            # a global ordinal whose gaps can collide in a short region.
            self._region_slots[model_id] = {i: n % len(registration.streaming_slots) for n, i in enumerate(streamed)}
        
        registration.block_to_slot.clear()
        for slot in registration.streaming_slots:
            slot.current_block_idx = None
        
        # Generation counter keyed per (block_idx, pass_id): bumped each pass so
        # bookkeeping from a previous generation is never treated as current.
        self._pass_id = getattr(self, '_pass_id', 0) + 1

    def assert_retirement_idle(self, model_id: str) -> None:
        """Reject hidden producers before the service's synchronous retirement.

        The current block path issues copies inline and uses no background
        worker. Supporting queued/background legacy prefetch during turnover
        would require a drain/stop protocol; this bounded path refuses it.
        CUDA completion is separately fenced by retire_ring_streaming.
        """
        with self.queue_lock:
            if self.prefetch_thread is not None and self.prefetch_thread.is_alive():
                raise RuntimeError('RING_RETIREMENT_BUSY: background prefetch is active')
            if any(job.model_id == model_id for job in self.prefetch_queue):
                raise RuntimeError('RING_RETIREMENT_BUSY: model has queued prefetch jobs')
            if model_id in self._region_slots:
                raise RuntimeError('RING_RETIREMENT_BUSY: execution region is active')
            with self._staging_lock:
                if any(lease.registration.model_id == model_id for lease in self._staging_leases):
                    raise RuntimeError('RING_RETIREMENT_BUSY: staging lease remains active')

    def forget_retired_model(self, model_id: str) -> None:
        """Discard only metadata after admission exclusion and a CUDA fence."""
        self.assert_retirement_idle(model_id)
        self._region_slots.pop(model_id, None)
    
    def prefetch_layer(self, model_id: str, layer_idx: int, layer_name: str) -> None:
        """
        LEGACY: Trigger prefetch of a specific layer into streaming slots.
        
        This is kept for backward compatibility. New code should use prefetch_block().
        
        For resident layers: no-op (already in buffer)
        For streamed layers: async H2D copy into next available slot
        
        Args:
            model_id: Model ID
            layer_idx: Layer index
            layer_name: Layer name (can be parameter name or module name)
        """
        registration = self.ring_buffer.registrations.get(model_id)
        if not registration:
            logger.warning(f"Model {model_id} not registered in ring buffer")
            return
        
        # Check if layer_name is a parameter name
        allocation = registration.layer_allocations.get(layer_name)
        if allocation:
            # Direct parameter name - prefetch this single parameter
            self._prefetch_single_param(registration, layer_name, allocation)
            return
        
        # Not a parameter name - try as module name
        # Use module_to_params mapping to find all parameters for this module
        param_names = registration.module_to_params.get(layer_name, [])
        if not param_names:
            # Also try with common suffixes
            for suffix in ['.weight', '.bias']:
                param_name = layer_name + suffix
                if param_name in registration.layer_allocations:
                    allocation = registration.layer_allocations[param_name]
                    self._prefetch_single_param(registration, param_name, allocation)
            return
        
        # Prefetch all parameters of this module
        for param_name in param_names:
            allocation = registration.layer_allocations.get(param_name)
            if allocation:
                self._prefetch_single_param(registration, param_name, allocation)
    
    def _prefetch_single_param(self, registration, param_name: str, allocation) -> None:
        """Prefetch a single parameter into a streaming slot."""
        if allocation.is_resident:
            # Layer is permanently resident, no prefetch needed
            return
        
        # Layer needs streaming - check if already in a slot
        if param_name in registration.layer_to_slot:
            # Already prefetched
            return
        
        # Layer not yet streamed - find or allocate a slot
        slot = self._get_available_slot(registration, param_name)
        if slot is None:
            logger.warning(f"No available slot for {param_name}, inference may block")
            return
        
        # Async copy from pinned host memory to slot
        host_tensor = registration.host_weights.get(param_name)
        if host_tensor is None:
            logger.error(f"No host weight found for streamed layer {param_name}")
            return
        
        # Create view into the slot
        slot_view = self.ring_buffer.buffer[
            slot.offset : slot.offset + allocation.size_bytes
        ].view(allocation.dtype).view(allocation.shape)
        
        # Async copy on prefetch stream
        if self.prefetch_stream is not None:
            with torch.cuda.stream(self.prefetch_stream):
                slot_view.copy_(host_tensor, non_blocking=True)
                slot.ready_event.record(self.prefetch_stream)
        else:
            # CPU fallback (should not happen in practice)
            slot_view.copy_(host_tensor)
        
        # Update slot tracking
        slot.current_layer = param_name
        registration.layer_to_slot[param_name] = slot.slot_id
        
        self.stats['total_prefetch_jobs'] += 1
        self.stats['prefetch_success'] += 1
        self.stats['total_bytes_prefetched'] += allocation.size_bytes
        
        logger.debug(
            f"Prefetched {param_name} ({allocation.size_bytes / 1024**2:.1f}MB) "
            f"into slot {slot.slot_id}"
        )
    
    def _get_available_slot(self, registration, layer_name):
        """
        Find a free slot or evict LRU slot.
        
        Returns:
            StreamingSlot or None if no slots available
        """
        if not registration.streaming_slots:
            return None
        
        # Check if layer already in a slot
        if layer_name in registration.layer_to_slot:
            slot_id = registration.layer_to_slot[layer_name]
            return registration.streaming_slots[slot_id]
        
        # Find a free slot
        for slot in registration.streaming_slots:
            if slot.current_layer is None:
                return slot
        
        # All slots occupied - evict LRU (first slot for simplicity)
        # Wait for its done_event to ensure compute is finished
        slot = registration.streaming_slots[0]
        
        if slot.done_event is not None:
            # This is a CPU-side sync, but should be rare and brief
            # since we're evicting the oldest slot
            slot.done_event.synchronize()
        
        # Evict
        if slot.current_layer:
            old_layer = slot.current_layer
            if old_layer in registration.layer_to_slot:
                del registration.layer_to_slot[old_layer]
            slot.current_layer = None
            logger.debug(f"Evicted {old_layer} from slot {slot.slot_id}")
        
        return slot
    
    def queue_prefetch(
        self,
        model_id: str,
        layer_idx: int,
        layer_name: str,
        weights: torch.Tensor
    ) -> PrefetchJob:
        """
        Queue a weight for prefetching.
        
        Non-blocking - returns immediately. Actual prefetch happens
        asynchronously on background thread.
        
        Args:
            model_id: Model ID
            layer_idx: Layer index in model
            layer_name: Layer name
            weights: Tensor with weights (CPU or GPU)
        
        Returns:
            PrefetchJob for tracking
        
        Raises:
            RuntimeError: If queue is full
        """
        with self.queue_lock:
            if len(self.prefetch_queue) >= self.prefetch_queue_size:
                raise RuntimeError(
                    f"Prefetch queue full ({self.prefetch_queue_size} jobs)"
                )
            
            job = PrefetchJob(
                model_id=model_id,
                layer_idx=layer_idx,
                layer_name=layer_name,
                weights=weights,
                created_at=time.time()
            )
            self.prefetch_queue.append(job)
            self.stats['total_prefetch_jobs'] += 1
            
            logger.debug(
                f"Queued prefetch: {layer_name} (job {self.stats['total_prefetch_jobs']}, "
                f"queue depth: {len(self.prefetch_queue)})"
            )
            
            return job
    
    def wait_for_layer(
        self,
        model_id: str,
        layer_idx: int
    ) -> bool:
        """
        Wait for a layer's weights to be ready in the ring buffer.
        
        This makes the compute stream wait on the layer_ready_event,
        ensuring weights have been copied to GPU before compute uses them.
        All synchronization happens on GPU (zero CPU blocking).
        
        Args:
            model_id: Model ID
            layer_idx: Layer index
        
        Returns:
            True if successful, False on error
        """
        try:
            # On CPU devices, there's no async pipelining - just return
            if self.compute_stream is None:
                return True
            
            # Get the ready event from ring buffer
            ready_event = self.ring_buffer.get_ready_event(model_id, layer_idx)
            if ready_event is None:
                return True  # No event on CPU device
            
            # Make compute stream wait on this event
            # This is GPU-side synchronization - zero CPU blocking
            self.compute_stream.wait_event(ready_event)
            
            logger.debug(f"Compute stream now waiting for layer {layer_idx} ready event")
            return True
            
        except Exception as e:
            logger.error(f"Failed to wait for layer {layer_idx}: {e}")
            return False
    
    def signal_layer_done(
        self,
        model_id: str,
        layer_idx: int
    ) -> None:
        """
        Signal that compute is done with a layer.
        
        This records an event on the compute stream, which the prefetcher
        can then wait on before reusing the ring buffer slot for the next layer.
        No-op on CPU devices.
        
        Args:
            model_id: Model ID
            layer_idx: Layer index
        """
        # On CPU devices, there's no async pipelining
        if self.compute_stream is None:
            return
        
        try:
            self.ring_buffer.record_done(model_id, layer_idx, self.compute_stream)
            logger.debug(f"Signaled layer {layer_idx} done")
        except Exception as e:
            logger.error(f"Failed to signal layer {layer_idx} done: {e}")
    
    def _prefetch_worker(self) -> None:
        """Background thread that processes prefetch jobs."""
        logger.info("Prefetch worker thread started")
        
        while not self.should_stop:
            # Get next job (O(1) with deque)
            job: Optional[PrefetchJob] = None
            with self.queue_lock:
                if self.prefetch_queue:
                    job = self.prefetch_queue.popleft()  # O(1) vs O(n) with list.pop(0)
            
            if job is None:
                # No work, sleep briefly
                time.sleep(0.001)
                continue
            
            # Process the job
            self._execute_prefetch_job(job)
    
    def _execute_prefetch_job(self, job: PrefetchJob) -> None:
        """Execute a single prefetch job with optional chunking."""
        job.state = PrefetchState.IN_PROGRESS
        start_time = time.time()
        
        try:
            # Determine if we should chunk this transfer
            total_bytes = job.weights.numel() * job.weights.element_size()
            should_chunk = total_bytes > self.chunk_size_bytes and self.chunk_size_bytes > 0
            
            if should_chunk:
                # The legacy ring API accepts a complete layer. The threshold
                # does not turn that API into a partial-copy implementation.
                logger.debug(
                    f"Prefetching {job.layer_name} as a complete layer: "
                    f"{total_bytes / 1024**2:.1f}MB exceeds configured chunk threshold"
                )
                self._execute_prefetch_chunked(job)
            else:
                # Transfer entire layer at once
                self._execute_prefetch_monolithic(job)
            
            job.state = PrefetchState.READY
            job.completed_at = time.time()
            
            elapsed_ms = (job.completed_at - job.created_at) * 1000.0
            transfer_bytes = job.weights.numel() * job.weights.element_size()
            
            self.stats['prefetch_success'] += 1
            self.stats['total_bytes_prefetched'] += transfer_bytes
            self.stats['total_prefetch_time_ms'] += elapsed_ms
            self.stats['avg_prefetch_latency_ms'] = (
                self.stats['total_prefetch_time_ms'] / self.stats['prefetch_success']
            )
            
            # Calculate throughput: bytes/ms * 1000 = bytes/s, then /1e9 for GB/s
            throughput_gbs = (transfer_bytes / max(elapsed_ms, 0.001)) * 1000 / (1024**3)
            
            logger.debug(
                f"✅ Prefetch {job.layer_name} ({transfer_bytes / 1024**2:.1f}MB): "
                f"{elapsed_ms:.1f}ms, throughput {throughput_gbs:.1f}GB/s"
            )
            
        except Exception as e:
            job.state = PrefetchState.FAILED
            job.error_msg = str(e)
            job.completed_at = time.time()
            
            self.stats['prefetch_failed'] += 1
            logger.error(
                f"❌ Prefetch {job.layer_name} failed: {e}"
            )
    
    def _execute_prefetch_monolithic(self, job: PrefetchJob) -> None:
        """Transfer entire layer at once."""
        if self.prefetch_stream is not None:
            with torch.cuda.stream(self.prefetch_stream):
                self.ring_buffer.load_layer_weights(
                    job.model_id,
                    job.layer_name,
                    job.weights,
                    stream=self.prefetch_stream
                )
                
                self.ring_buffer.record_ready(
                    job.model_id,
                    job.layer_idx,
                    self.prefetch_stream
                )
        else:
            self.ring_buffer.load_layer_weights(
                job.model_id,
                job.layer_name,
                job.weights,
                stream=None
            )
    
    def _execute_prefetch_chunked(self, job: PrefetchJob) -> None:
        """Compatibility route for a threshold exceeded by a complete layer.

        There is no partial-layer ring API. Reuse the complete transfer without
        flattening/copying the source first or dividing by a sub-element chunk
        size. This makes no chunk-pipelining performance claim.
        """
        self._execute_prefetch_monolithic(job)
    
    def get_stats(self) -> Dict:
        """Get streamer statistics."""
        with self.queue_lock:
            queue_depth = len(self.prefetch_queue)
        
        return {
            **self.stats,
            'queue_depth': queue_depth,
            'success_rate': (
                self.stats['prefetch_success'] / max(self.stats['total_prefetch_jobs'], 1)
            ),
        }
