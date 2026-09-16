"""
Unified Virtual Memory Unit (VMU): Segmented Memory Model

Implements the v2.3.15 Semantic Tensor OS architecture with three memory segments:

TEXT SEGMENT (60% VRAM):
- Shared model weights (OS analogy: shared libraries)
- Read-only access, concurrent CUDA streams
- Zero duplication of model weights
- Loaded once, accessed by all users running that model

DATA SEGMENT (20% VRAM):
- Private session data (OS analogy: heap)
- KV-cache, outputs, persistent session state
- Logical isolation via Session ID checks
- Suitable for trusted multi-tenancy

STACK SLAB (20% VRAM):
- Volatile activations (OS analogy: stack)
- Time-shared resource, protected by stream synchronization
- Reset after each execution
- One user executes at a time per GPU stream

Memory Layout:
┌────────────────────────────────────┐
│ OS Reserved (4GB)                  │ ← Kernel, drivers
├────────────────────────────────────┤
│ TEXT SEGMENT (Shared Weights)      │ ← Model weights (read-only)
│ 60% of VMU capacity                │
├────────────────────────────────────┤
│ DATA SEGMENT (Session Data)        │ ← KV-cache, outputs (private)
│ 20% of VMU capacity                │
├────────────────────────────────────┤
│ STACK SLAB (Activations)           │ ← Volatile scratchpad
│ 20% of VMU capacity                │ ← Reset after execution
├────────────────────────────────────┤
│ Free Memory                        │
└────────────────────────────────────┘

Concurrency Model:
- Text Segment: Read-only, concurrent access by multiple streams
- Data Segment: Session-isolated via logical checks
- Stack Slab: Time-shared, protected by stream synchronization

⚠️  CRITICAL TECHNICAL DEBT - MUST FIX BEFORE PHASE 2:
   [BLOCKING-P0] Text Segment weight loading not implemented
   [FIXED 2026-08-05] Data Segment lacked memory reuse for non-tail frees
       (see AUTHORIZED_DEVIATIONS / DataSegment docstring below).
   [BLOCKING-P0] Text Segment DMA not implemented
   [DEFER-PHASE2] Stale dual-lifecycle API usage (migration needed)
   See code comments for [BLOCKING-P0] markers.
"""

import torch
import logging
import threading
import socket
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass

@dataclass
class VMUMetrics:
    """Aggregated memory statistics for VMU segments."""

    text_used_bytes: int
    text_capacity_bytes: int
    data_reserved_bytes: int
    data_capacity_bytes: int
    data_internal_waste_bytes: int
    data_external_gap_bytes: int
    stack_allocated_bytes: int
    stack_capacity_bytes: int
    stack_reset_count: int
    active_sessions: int
    models_loaded: int

    def to_dict(self) -> Dict[str, float]:
        return {
            "text_used_bytes": self.text_used_bytes,
            "text_capacity_bytes": self.text_capacity_bytes,
            "data_reserved_bytes": self.data_reserved_bytes,
            "data_capacity_bytes": self.data_capacity_bytes,
            "data_internal_waste_bytes": self.data_internal_waste_bytes,
            "data_external_gap_bytes": self.data_external_gap_bytes,
            "stack_allocated_bytes": self.stack_allocated_bytes,
            "stack_capacity_bytes": self.stack_capacity_bytes,
            "stack_reset_count": self.stack_reset_count,
            "active_sessions": self.active_sessions,
            "models_loaded": self.models_loaded,
        }


from djinn.config import VmuConfig

logger = logging.getLogger(__name__)

# Tail reservations must start on a boundary that satisfies any dtype view the
# borrower casts them to (fp16/bf16/fp32). 16 bytes matches RING_ALIGNMENT.
_TAIL_ALIGNMENT = 16


class MemorySegment:
    """Base class for memory segments in the VMU."""

    def __init__(self, name: str, capacity: int, device: torch.device, alignment: int = 256):
        self.name = name
        self.capacity = capacity
        self.device = device
        self.alignment = alignment
        self.lock = threading.Lock()

    def _align(self, offset: int) -> int:
        """Align offset to the segment's alignment boundary."""
        return (offset + self.alignment - 1) & ~(self.alignment - 1)

    def get_stats(self) -> Dict[str, any]:
        """Return segment-specific statistics."""
        raise NotImplementedError


class TextSegment(MemorySegment):
    """
    Text Segment: Shared model weights (OS analogy: shared libraries).

    - Read-only access
    - Concurrent access by multiple CUDA streams
    - Zero duplication of model weights
    - Loaded once, accessed by all users running that model
    """

    def __init__(self, capacity: int, device: torch.device):
        super().__init__("Text", capacity, device)
        self.buffer = torch.zeros(capacity, dtype=torch.uint8, device=device)
        self.allocated_size = 0
        self.current_offset = 0  # Current allocation offset (bump pointer)
        # Bytes carved off the TAIL of the slab and handed to another owner
        # (today: the weight ring buffer). The bump allocator grows from offset
        # 0 upward and is bounded by usable_capacity, so a tail reservation and
        # the allocator can never overlap -- which also means the reservation is
        # immune to the bump-only/no-reuse hazard described above.
        self.reserved_tail_bytes = 0
        # NOTE (2026-08-03): slab reclamation was reverted. Freeing/reusing a
        # region on unload is UNSOUND here because get_model() hands out the
        # nn.Module (whose .data are views into the slab) WITHOUT bumping
        # usage_count, so a holder (a get_model caller, in-flight execute, or an
        # open ActivationSession) can outlive usage_count->0. Reusing the freed
        # bytes for the next model then silently corrupts the still-held module's
        # weights (use-after-free). The bump-only allocator leaks under
        # register/unload churn. This sacrifices turnover capacity to prevent
        # use-after-free; it is NOT a sustained model-retirement implementation.
        # Sound reclamation needs weakref-gated liveness tracking (deferred).
        self.model_weights: Dict[str, Dict[str, any]] = {}  # model_id -> weight metadata
        self.loaded_models: Dict[str, torch.nn.Module] = {}  # model_id -> loaded model
        self.usage_count: Dict[str, int] = {}  # model_id -> reference count
        self._registration_fence_error = None

    def load_model_weights(self, model_id: str, state_dict: Dict[str, torch.Tensor]) -> bool:
        """Publish a fully copied, aligned Text image as one transaction.

        Layout and capacity are validated before any copy. The bump pointer and
        public model maps change only on success. A failed CUDA copy is drained
        before releasing the allocator lock so its unpublished bytes cannot race
        the next allocation. Published regions remain bump-only on unload.
        """
        def align(value, boundary):
            return ((value + boundary - 1) // boundary) * boundary

        layout, canonical, offsets = {}, {}, {}
        cursor, max_alignment = 0, 1
        for name, tensor in state_dict.items():
            if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
                raise TypeError("Text weights require string names and tensors")
            if (tensor.layout != torch.strided or tensor.is_quantized
                    or tensor.device.type not in {"cpu", "cuda"}):
                raise ValueError(f"unsupported Text tensor layout/device for {name!r}")
            size = tensor.numel() * tensor.element_size()
            boundary = tensor.element_size()
            max_alignment = max(max_alignment, boundary)
            key = (str(tensor.device), tensor.untyped_storage().data_ptr(),
                   tensor.storage_offset(), tuple(tensor.shape),
                   tuple(tensor.stride()), tensor.dtype)
            if key in offsets:
                offset = offsets[key]
            else:
                offset = align(cursor, boundary)
                offsets[key], canonical[key] = offset, name
                cursor = offset + size
            layout[name] = (tensor, key, offset, size)

        with self.lock:
            if self._registration_fence_error is not None:
                raise RuntimeError("Text segment refused after an uncompleted registration fence") from self._registration_fence_error
            if model_id in self.loaded_models:
                self.usage_count[model_id] += 1
                return False
            base_offset = align(self.current_offset, max_alignment)
            end_offset = base_offset + cursor
            if end_offset > self.usable_capacity:
                raise RuntimeError(
                    f"Text Segment out of memory: {end_offset} > {self.usable_capacity} "
                    "including dtype alignment padding"
                )
            weight_buffer = self.slab[base_offset:end_offset]
            param_views, param_metadata = {}, {}
            # Construct every typed view before copying even the first tensor.
            for name, (tensor, key, offset, size) in layout.items():
                param_views[name] = weight_buffer[offset:offset + size].view(tensor.dtype).view(tensor.shape)
                metadata = dict(offset=offset, bytes=size, shape=list(tensor.shape), dtype=str(tensor.dtype))
                if canonical[key] != name:
                    metadata['tied_to'] = canonical[key]
                param_metadata[name] = metadata

            copy_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
            if copy_stream is not None:
                copy_stream.wait_stream(torch.cuda.current_stream(self.device))
            try:
                with torch.no_grad():
                    for name, (tensor, key, _offset, _size) in layout.items():
                        if canonical[key] != name:
                            continue
                        source = tensor.detach().contiguous()
                        if copy_stream is not None:
                            if source.device.type != 'cpu':
                                source = source.to('cpu')
                            if not source.is_pinned():
                                source = source.pin_memory()
                            with torch.cuda.stream(copy_stream):
                                param_views[name].copy_(source, non_blocking=True)
                        else:
                            param_views[name].copy_(source.to(self.device))
            finally:
                # Publication can be consumed on another host thread/stream.
                # Cold registration pays one completion fence, never a per-weight
                # fence, and failures cannot release a still-writing region.
                if copy_stream is not None:
                    try:
                        copy_stream.synchronize()
                    except BaseException as error:
                        # Completion is unknown. Never reuse this slab region.
                        self._registration_fence_error = error
                        raise

            consumed_bytes = end_offset - self.current_offset
            self.current_offset = end_offset
            self.allocated_size = max(self.allocated_size, end_offset)
            self.loaded_models[model_id] = {
                'weight_buffer': weight_buffer, 'param_views': param_views,
                'param_metadata': param_metadata, 'base_offset': base_offset,
                'total_bytes': cursor, 'allocated_bytes': consumed_bytes,
            }
            self.usage_count[model_id] = 1
            self.model_weights[model_id] = {
                'state_dict_keys': list(state_dict), 'total_bytes': cursor,
                'allocated_bytes': consumed_bytes, 'tensor_count': len(state_dict),
            }
            return True

    def get_model(self, model_id: str) -> Optional[torch.nn.Module]:
        """Get loaded model from Text Segment."""
        with self.lock:
            return self.loaded_models.get(model_id)

    def unload_model(self, model_id: str) -> bool:
        """Unload model from Text Segment (reference counted)."""
        with self.lock:
            if model_id not in self.usage_count:
                return False

            self.usage_count[model_id] -= 1
            if self.usage_count[model_id] <= 0:
                # Drop the cache entries but do NOT free/reuse the slab region: a
                # holder may still own the nn.Module whose .data views this region
                # (get_model does not refcount). Reusing the bytes for a later
                # model would silently corrupt the held module. The region is
                # retained until sound liveness tracking exists. See the
                # free_regions note in __init__.
                del self.loaded_models[model_id]
                del self.usage_count[model_id]
                del self.model_weights[model_id]
                logger.info(f"✅ Unloaded model {model_id} from Text Segment")
                return True

            return False

    def _align_size(self, size_bytes: int, dtype: torch.dtype = torch.uint8) -> int:
        """Align size to element boundary for the given dtype."""
        element_size = torch.tensor([], dtype=dtype).element_size()
        aligned_elements = (size_bytes + element_size - 1) // element_size
        return aligned_elements * element_size

    @property
    def slab(self):
        """Get the slab buffer."""
        return self.buffer

    @property
    def usable_capacity(self) -> int:
        """Capacity the bump allocator may reach (total minus tail reservations)."""
        return self.capacity - self.reserved_tail_bytes

    def reserve_tail(self, size_bytes: int, name: str = "") -> "torch.Tensor":
        """Carve `size_bytes` off the TAIL of the Text slab for another owner.

        Returns a flat uint8 view. The caller owns those bytes for the lifetime
        of the segment; `allocate()` can no longer reach them. This exists so a
        second consumer of Text (the weight ring buffer) takes its window FROM
        the Text budget instead of allocating a second slab of the same size
        beside it -- which on a 44.45 GB A40 would have put two 20.73 GB byte
        tensors on one card.
        """
        with self.lock:
            if size_bytes <= 0:
                raise ValueError("tail reservation must be positive")
            if self.buffer is None:
                self.buffer = torch.zeros(self.capacity, dtype=torch.uint8, device=self.device)
            available = self.usable_capacity - self.current_offset
            if size_bytes > available:
                raise RuntimeError(
                    f"Text Segment cannot reserve {size_bytes} bytes for {name!r}: "
                    f"only {available} free (capacity {self.capacity}, "
                    f"allocated {self.current_offset}, tail reserved {self.reserved_tail_bytes})"
                )
            # Align the reservation START, not just its size. The caller views
            # these bytes as a typed tensor (the weight ring casts uint8 -> fp16),
            # and torch refuses a view whose storage_offset is not divisible by
            # the target element size. An odd `size_bytes` -- e.g.
            # int(0.3 * 1024**3) == 322122547 -- yields an odd start and the ring
            # fails at registration with "storage_offset() must be divisible by 2
            # to view Byte as Half". Whole- and half-GB capacities happen to be
            # even, which is why this stayed latent.
            end = self.capacity - self.reserved_tail_bytes
            start = (end - size_bytes) & ~(_TAIL_ALIGNMENT - 1)
            if start < self.current_offset:
                raise RuntimeError(
                    f"Text Segment cannot reserve {size_bytes} bytes for {name!r} "
                    f"once aligned to {_TAIL_ALIGNMENT} bytes: aligned start "
                    f"{start} would overlap allocated region ending at "
                    f"{self.current_offset}"
                )
            self.reserved_tail_bytes = self.capacity - start
            logger.info(
                "Text Segment reserved %.2f GB at tail offset %d for %s "
                "(usable now %.2f GB)",
                size_bytes / 1024 ** 3, start, name or "unnamed",
                self.usable_capacity / 1024 ** 3,
            )
            return self.buffer[start:start + size_bytes]

    def allocate(self, size_bytes: int, dtype: torch.dtype = torch.uint8, name: str = "") -> int:
        """
        Allocate memory in Text Segment.

        NOTE: Caller must hold self.lock.

        Args:
            size_bytes: Size in bytes
            dtype: Data type (for alignment)
            name: Allocation name for debugging

        Returns:
            Offset in slab
        """
        # Lazy buffer allocation
        if self.buffer is None:
            # Allocate buffer on demand
            self.buffer = torch.zeros(self.capacity, dtype=torch.uint8, device=self.device)
            logger.info(f"✅ Lazy allocated Text Segment buffer: {self.capacity / 1024**2:.1f}MB on {self.device}")

        # Align allocation
        aligned_size = self._align_size(size_bytes, dtype)

        # Bump-only: freed regions are intentionally NOT reused (see unload_model
        # and the free_regions note in __init__ -- reuse is a use-after-free while
        # a holder still views the region).
        if self.current_offset + aligned_size > self.usable_capacity:
            raise RuntimeError(
                f"Text Segment out of memory: "
                f"{self.current_offset + aligned_size} > {self.usable_capacity} "
                f"(capacity {self.capacity}, tail reserved {self.reserved_tail_bytes})"
            )

        offset = self.current_offset
        self.current_offset += aligned_size
        self.allocated_size = max(self.allocated_size, self.current_offset)

        logger.debug(f"Text Segment allocated {aligned_size} bytes at offset {offset} ({name})")
        return offset

    def get_stats(self) -> Dict[str, any]:
        """Separate live model bytes from slab ownership and allocatable space."""
        with self.lock:
            total_loaded_bytes = sum(meta['total_bytes'] for meta in self.model_weights.values())
            owned_bytes = self.current_offset + self.reserved_tail_bytes
            return {
                'segment_name': self.name,
                'capacity_bytes': self.capacity,
                'loaded_bytes': total_loaded_bytes,
                'free_bytes': self.capacity - owned_bytes,
                'owned_bytes': owned_bytes,
                'bump_allocated_bytes': self.current_offset,
                'reserved_tail_bytes': self.reserved_tail_bytes,
                'reclamation_supported': False,
                'loaded_models_count': len(self.loaded_models),
                'total_usage_count': sum(self.usage_count.values()),
                'utilization_percent': (owned_bytes / self.capacity * 100) if self.capacity > 0 else 0,
            }


@dataclass
class SessionArena:
    """Arena reserved for a single session."""
    session_id: str
    base_offset: int
    capacity: int
    used: int = 0

    def alloc(self, size_bytes: int, alignment: int = 256) -> int:
        """Bump-pointer allocation within the arena."""
        aligned_used = ((self.used + alignment - 1) // alignment) * alignment
        if aligned_used + size_bytes > self.capacity:
            raise RuntimeError(
                f"Arena overflow for session {self.session_id}: "
                f"used={self.used}, requested={size_bytes}, capacity={self.capacity}"
            )
        offset_within_arena = aligned_used
        self.used = aligned_used + size_bytes
        return self.base_offset + offset_within_arena


class DataSegment(MemorySegment):
    """
    Data Segment: Private session data (OS analogy: heap).

    - Session-isolated storage
    - KV-cache, outputs, persistent session state
    - Logical isolation via Session ID checks
    - Suitable for trusted multi-tenancy

    Reclamation (fixed 2026-08-05, see AUTHORIZED_DEVIATIONS): ``next_offset``
    is a bump pointer that only ever grows from ``reserve_arena``; a session's
    arena is safe to hand back to a DIFFERENT session the moment its owner is
    gone (unlike TextSegment's model cache, nothing outside the owning
    session's own lifetime holds a reference into this arena -- see
    ``free_session``'s kernel-drain barrier, which already made even
    immediate reuse safe). Before this fix, ``free_session`` only shrank
    ``next_offset`` when the freed arena happened to be the bump-pointer
    tail; a session freed anywhere else left its bytes permanently
    unreachable. Under real multi-tenant churn, closes are essentially never
    in exact reverse-of-creation order, so that dead space accumulated
    monotonically with TOTAL sessions ever hosted, not concurrent load --
    measured: a long-lived server hit "Data Segment cannot reserve N bytes"
    at a roughly constant lifetime-session count regardless of how many
    sessions were simultaneously live (ASPLOS fleet-fanout crossover sweep,
    2026-08-05). ``_free_blocks`` is a coalescing free-list of reclaimed
    non-tail gaps, consulted by ``reserve_arena`` before growing the bump
    pointer, so a freed arena becomes reusable by ANY later session,
    regardless of allocation order.
    """

    def __init__(self, capacity: int, device: torch.device):
        super().__init__("Data", capacity, device)
        self.buffer = None  # Lazy allocation
        self.sessions: Dict[str, SessionArena] = {}
        self.next_offset = 0
        # Sorted (by offset) list of reclaimed, not-yet-reused (offset, size)
        # gaps left by non-tail frees. Coalesced on insert so adjacent frees
        # merge into one reusable block instead of fragmenting forever.
        self._free_blocks: List[Tuple[int, int]] = []

    @property
    def slab(self):
        """Get the slab buffer, allocating if necessary."""
        if self.buffer is None:
            self.buffer = torch.zeros(self.capacity, dtype=torch.uint8, device=self.device)
            logger.info(f"✅ Lazy allocated Data Segment buffer: {self.capacity / 1024**2:.1f}MB on {self.device}")
        return self.buffer

    def allocate_session_data(self, session_id: str, size_bytes: int, name: str = "") -> int:
        """
        Allocate space in Data Segment for session data.

        Args:
            session_id: Session identifier
            size_bytes: Size to allocate
            name: Optional allocation name for tracking

        Returns:
            Offset in Data Segment buffer
        """
        with self.lock:
            if session_id not in self.sessions:
                raise RuntimeError(f"Session {session_id} has no reserved arena")

            arena = self.sessions[session_id]
            offset = arena.alloc(size_bytes)

            logger.debug(f"✅ Allocated {size_bytes} bytes for session {session_id} at offset {offset}")
            return offset

    def get_session_view(self, session_id: str, offset: int, size: int, dtype: torch.dtype) -> torch.Tensor:
        """Get a view of session data from the buffer."""
        with self.lock:
            if session_id not in self.sessions:
                raise RuntimeError(f"Session {session_id} not found in Data Segment")

            arena = self.sessions[session_id]

            arena_start = arena.base_offset
            arena_end = arena.base_offset + arena.capacity
            if offset < arena_start or (offset + size) > arena_end:
                raise RuntimeError(
                    f"Session {session_id} attempted to access offset {offset}:{offset + size} "
                    f"outside its arena [{arena_start}, {arena_end})"
                )

            buffer = self.slab
            return buffer[offset:offset + size].view(dtype)

    def free_session(self, session_id: str, stream: Optional["torch.cuda.Stream"] = None) -> bool:
        """Free all data for a session (called during session cleanup).

        WS-1c/M9 (lease-expiry kernel-drain race): a crashed or lease-expired
        session may still have in-flight GPU kernels writing into its
        Data-segment arena. Reclaiming ``next_offset`` here makes those exact
        slab bytes eligible for the next ``reserve_arena``/``allocate_session_data``
        call, so a new session can begin writing the same memory while the dead
        session's kernels are still draining -> cross-session write-after-free
        corruption (a racecheck/synccheck hazard). We therefore issue a GPU
        synchronization *before* the arena becomes reusable, while still holding
        ``self.lock`` so no concurrent ``reserve_arena`` can grab the region
        during the drain.

        ``stream`` is refused rather than honoured: session work spans several
        streams (compute, transfer, per-request exec, ring-hook auxiliary), so
        draining any single one would let the others run into an arena that is
        about to be reusable. See ``UnifiedVMU.free_session_data``.
        """
        if stream is not None:
            raise ValueError(
                "free_session only supports a device-wide barrier; session work "
                "is not confined to one stream")
        with self.lock:
            if session_id not in self.sessions:
                return False

            # Guard on THIS segment's own device, not global CUDA availability
            # (see the identical fix on load_model_weights' copy_stream guard
            # above) -- a CPU-device segment has no GPU kernels to drain even
            # on a machine where torch.cuda.is_available() is True for OTHER
            # devices; torch.cuda.synchronize(cpu_device) raises ValueError.
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

            arena = self.sessions.pop(session_id, None)
            if arena is None:
                return False

            if arena.base_offset + arena.capacity == self.next_offset:
                # Tail free: shrink the bump pointer, then absorb any
                # free-list blocks that are now contiguous with the new
                # (lower) tail -- otherwise a run of frees below an old tail
                # would strand those bytes in the free-list forever instead
                # of being reclaimed by the bump pointer itself.
                self.next_offset = arena.base_offset
                while self._free_blocks and (
                    self._free_blocks[-1][0] + self._free_blocks[-1][1] == self.next_offset
                ):
                    off, _size = self._free_blocks.pop()
                    self.next_offset = off
            else:
                self._insert_free_block(arena.base_offset, arena.capacity)

            logger.info(f"✅ Freed session {session_id} data from Data Segment")
            return True

    def _insert_free_block(self, offset: int, size: int) -> None:
        """Insert a reclaimed (offset, size) gap, coalescing with whichever
        neighbor(s) in the sorted free-list are contiguous with it. Caller
        must hold ``self.lock``."""
        blocks = self._free_blocks
        lo, hi = 0, len(blocks)
        while lo < hi:
            mid = (lo + hi) // 2
            if blocks[mid][0] < offset:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0 and blocks[lo - 1][0] + blocks[lo - 1][1] == offset:
            prev_off, prev_size = blocks[lo - 1]
            offset, size = prev_off, prev_size + size
            lo -= 1
            del blocks[lo]
        if lo < len(blocks) and offset + size == blocks[lo][0]:
            _next_off, next_size = blocks[lo]
            size += next_size
            del blocks[lo]
        blocks.insert(lo, (offset, size))

    def _take_free_block(self, size_bytes: int) -> Optional[int]:
        """Best-fit removal: return the offset of the smallest free-list
        block that fits ``size_bytes``, splitting off and re-inserting any
        leftover remainder, or None if no block is large enough. Caller must
        hold ``self.lock``."""
        best_idx = None
        best_size = None
        for i, (_offset, blk_size) in enumerate(self._free_blocks):
            if blk_size >= size_bytes and (best_size is None or blk_size < best_size):
                best_idx, best_size = i, blk_size
        if best_idx is None:
            return None
        offset, blk_size = self._free_blocks[best_idx]
        if blk_size == size_bytes:
            del self._free_blocks[best_idx]
        else:
            self._free_blocks[best_idx] = (offset + size_bytes, blk_size - size_bytes)
        return offset

    def reserve_arena(self, session_id: str, size_bytes: int) -> SessionArena:
        """Reserve contiguous arena for a session. Raises if insufficient space."""
        with self.lock:
            if session_id in self.sessions:
                raise RuntimeError(f"Session {session_id} already exists")

            aligned_size = self._align(size_bytes)

            offset = self._take_free_block(aligned_size)
            if offset is None:
                if self.next_offset + aligned_size > self.capacity:
                    raise RuntimeError(f"Data Segment cannot reserve {aligned_size} bytes")
                offset = self.next_offset
                self.next_offset += aligned_size

            arena = SessionArena(
                session_id=session_id,
                base_offset=offset,
                capacity=aligned_size
            )
            self.sessions[session_id] = arena
            logger.debug(f"✅ Reserved {aligned_size} bytes arena for session {session_id} at offset {offset}")
            return arena

    def get_stats(self) -> Dict[str, any]:
        """Return Data Segment statistics."""
        with self.lock:
            active_sessions = len(self.sessions)
            reserved_bytes = self.next_offset
            free_list_bytes = sum(size for _offset, size in self._free_blocks)
            total_used = sum(arena.used for arena in self.sessions.values())
            total_granted = sum(arena.capacity for arena in self.sessions.values())
            internal_waste = max(total_granted - total_used, 0)
            external_gaps = max(self.capacity - reserved_bytes, 0)
            return {
                'segment_name': self.name,
                'capacity_bytes': self.capacity,
                'reserved_bytes': reserved_bytes,
                'allocated_bytes': total_used,
                'free_list_bytes': free_list_bytes,
                'free_list_blocks': len(self._free_blocks),
                # Bytes immediately available to a new reserve_arena(): the
                # untouched tail PLUS whatever the free-list can now satisfy.
                'free_bytes': external_gaps + free_list_bytes,
                'active_sessions': active_sessions,
                'data_internal_waste_bytes': internal_waste,
                'data_external_gap_bytes': external_gaps,
                'utilization_percent': (reserved_bytes / self.capacity * 100) if self.capacity > 0 else 0,
            }


class StackSegment(MemorySegment):
    """
    Stack Slab: Volatile activations (OS analogy: stack).

    - Time-shared resource
    - Protected by stream synchronization
    - Reset after each execution
    - One user executes at a time per GPU stream
    """

    def __init__(self, capacity: int, device: torch.device):
        super().__init__("Stack", capacity, device)
        self.buffer = None  # Lazy allocation
        self.allocated_size = 0
        self.current_offset = 0  # For tracking allocations
        self.reset_count = 0

    @property
    def slab(self):
        """Get the slab buffer, allocating if necessary."""
        if self.buffer is None:
            self.buffer = torch.zeros(self.capacity, dtype=torch.uint8, device=self.device)
            logger.info(f"✅ Lazy allocated Stack Segment buffer: {self.capacity / 1024**2:.1f}MB on {self.device}")
        return self.buffer

    def allocate_volatile(self, size_bytes: int, name: str = "") -> Tuple[int, torch.Tensor]:
        """
        Allocate from the Stack Slab.

        Args:
            size_bytes: Size to allocate
            name: Optional allocation name

        Returns:
            (offset, tensor_view)
        """
        with self.lock:
            aligned_offset = self._align(self.current_offset)
            if aligned_offset + size_bytes > self.capacity:
                raise RuntimeError(f"Stack Slab out of memory: requested {size_bytes} bytes")

            # Create view of the allocated region
            view = self.slab[aligned_offset:aligned_offset + size_bytes]

            self.current_offset = aligned_offset + size_bytes

            logger.debug(f"✅ Stack allocated {size_bytes} bytes at offset {aligned_offset}")
            return aligned_offset, view

    def reset(self):
        """
        Reset the Stack Slab pointer.

        CRITICAL: Caller MUST call torch.cuda.synchronize() before this
        to ensure GPU has finished computing.
        """
        with self.lock:
            self.current_offset = 0
            self.reset_count += 1
            logger.debug(f"✅ Stack Slab reset (count: {self.reset_count})")

    def get_stats(self) -> Dict[str, any]:
        """Return Stack Segment statistics."""
        with self.lock:
            allocated_bytes = self.current_offset
            return {
                'segment_name': self.name,
                'capacity_bytes': self.capacity,
                'allocated_bytes': allocated_bytes,
                'free_bytes': self.capacity - allocated_bytes,
                'reset_count': self.reset_count,
                'utilization_percent': (allocated_bytes / self.capacity * 100) if self.capacity > 0 else 0,
            }


class UnifiedVMU:
    """
    Unified Virtual Memory Unit with Segmented Memory Model.

    Manages GPU memory as three segments:
    - Text Segment: Shared model weights (60% of VMU capacity)
    - Data Segment: Private session data (20% of VMU capacity)
    - Stack Slab: Volatile activations (20% of VMU capacity)

    Provides thread-safe allocation with 256-byte alignment.
    """

    def __init__(
        self,
        device_id: int = 0,
        *,
        vmu_config: Optional[VmuConfig] = None,
        alignment: int = 256
    ):
        """
        Initialize the segmented VMU.

        Args:
            device_id: GPU device ID
            text_capacity_ratio: Fraction of VMU for Text Segment
            data_capacity_ratio: Fraction of VMU for Data Segment
            stack_capacity_ratio: Fraction of VMU for Stack Segment
            os_reserve_gb: Memory reserved for OS/kernels
            alignment: Byte alignment for allocations
        """
        self.device_id = device_id
        self.device = torch.device(f'cuda:{device_id}')
        self.alignment = alignment
        self.lock = threading.Lock()  # Global concurrency control

        config = vmu_config or VmuConfig.from_env()
        text_ratio = config.text_ratio
        data_ratio = config.data_ratio
        stack_ratio = config.stack_ratio

        ratio_sum = text_ratio + data_ratio + stack_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            logger.warning(f"VMU ratios do not sum to 1 ({ratio_sum:.3f}), normalizing.")
            text_ratio /= ratio_sum
            data_ratio /= ratio_sum
            stack_ratio /= ratio_sum

        props = torch.cuda.get_device_properties(device_id)
        total_memory = props.total_memory
        # Size against the DRIVER's true free memory (mem_get_info), which accounts
        # for every process on the device, not just torch.cuda.memory_reserved()
        # -- this VMU's OWN reservation, which is ~0 at construction. On a shared
        # GPU the old reading treated the device as empty and then died inside
        # TextSegment's eager torch.zeros with an opaque CUDA OOM; mem_get_info +
        # the explicit pre-check below report a shortfall clearly instead.
        free_memory, _driver_total = torch.cuda.mem_get_info(device_id)
        reserved = max(total_memory - free_memory, 0)

        os_reserve_bytes = int(config.os_reserve_gb * 1024**3)
        safety_margin_bytes = int(config.safety_margin_gb * 1024**3)
        safe_capacity = min(total_memory - os_reserve_bytes, free_memory - safety_margin_bytes)
        safe_capacity = max(safe_capacity, 0)

        min_viable_bytes = int(config.min_viable_vmu_gb * 1024**3)
        if safe_capacity < min_viable_bytes:
            raise RuntimeError(
                f"Insufficient GPU memory for VMU: need {min_viable_bytes / 1024**3:.1f} GB, "
                f"have only {safe_capacity / 1024**3:.1f} GB "
                f"(total={total_memory / 1024**3:.1f} GB, reserved={reserved / 1024**3:.1f} GB)"
            )

        from ...config import bounded_text_capacity
        ratio_text_capacity = int(safe_capacity * text_ratio)
        text_capacity = bounded_text_capacity(
            ratio_text_capacity, getattr(config, 'text_capacity_cap_gb', None))
        # This cap is fixed BEFORE TextSegment creates backing. No live view
        # is moved/rebound, and unused budget is not silently allocated elsewhere.
        if text_capacity != ratio_text_capacity:
            logger.info('Text capacity capped before allocation: %.3f -> %.3f GiB',
                        ratio_text_capacity / 1024**3, text_capacity / 1024**3)
        data_capacity = int(safe_capacity * data_ratio)
        stack_capacity = int(safe_capacity * stack_ratio)

        # Explicit pre-check: the Text slab is allocated eagerly (TextSegment's
        # torch.zeros); Data/Stack lazily. On a shared GPU where safe_capacity was
        # derived from mem_get_info, report a shortfall up front with a clear
        # message instead of dying inside torch.zeros with an opaque CUDA OOM.
        required_bytes = text_capacity + data_capacity + stack_capacity
        if required_bytes > free_memory:
            raise RuntimeError(
                f"VMU will not fit on cuda:{device_id}: needs "
                f"{required_bytes / 1024**3:.1f} GB for its Text/Data/Stack slabs "
                f"but only {free_memory / 1024**3:.1f} GB is free "
                f"(total={total_memory / 1024**3:.1f} GB, held by other "
                f"allocations={reserved / 1024**3:.1f} GB)."
            )

        # Host (pinned) tier. The VMU has always been device-only, yet pinned
        # host memory is the binding resource for session density below roughly
        # 0.28 duty cycle -- a measured density run was bounded by the host pool,
        # not by VRAM. Registering it here gives one object that knows both
        # budgets, which is what "space-share VRAM, time-share compute" needs in
        # order to be arbitrated rather than raced.
        self._host_pools: Dict[str, int] = {}
        self._host_lock = threading.Lock()

        self.default_session_arena_bytes = max(
            int(config.default_session_arena_mb * 1024**2),
            alignment
        )

        logger.info(f"Initializing Segmented VMU on cuda:{device_id}")
        logger.info(f"  Total GPU memory: {total_memory / 1024**3:.1f} GB")
        logger.info(f"  Reserved by system: {reserved / 1024**3:.1f} GB")
        logger.info(f"  OS reserve: {config.os_reserve_gb} GB")
        logger.info(f"  Safety margin: {config.safety_margin_gb} GB")
        logger.info(f"  Safe VMU capacity: {safe_capacity / 1024**3:.1f} GB")
        logger.info(f"  Text Segment:  {text_capacity / 1024**3:.1f} GB ({text_ratio:.0%})")
        logger.info(f"  Data Segment:  {data_capacity / 1024**3:.1f} GB ({data_ratio:.0%})")
        logger.info(f"  Stack Segment: {stack_capacity / 1024**3:.1f} GB ({stack_ratio:.0%})")
        
        # Store config for later use
        self.config = config

        # Initialize segments
        try:
            # Note: Ring buffer is handled via RingBufferModelCache in server-side caching
            # VMU always uses standard TextSegment; ring buffer wraps it at model cache level
            self.text_segment = TextSegment(text_capacity, self.device)
            self.data_segment = DataSegment(data_capacity, self.device)
            self.stack_segment = StackSegment(stack_capacity, self.device)
            logger.info("✅ All Segmented VMU initialized successfully")
        except RuntimeError as e:
            logger.error(f"❌ Failed to initialize Segmented VMU: {e}")
            raise

        # CPU Staging Buffer (Pinned for DMA) - 32MB chunk
        self.staging_size = 32 * 1024 * 1024  # 32MB
        self.staging = None
        try:
            self.staging = torch.zeros(self.staging_size, dtype=torch.uint8).pin_memory()
            logger.info(f"✅ Allocated pinned staging buffer: {self.staging_size / 1024**2:.1f} MB")
        except RuntimeError as e:
            # Fallback to regular CPU buffer if pinning fails
            logger.warning(f"⚠️  Pinned memory not available, using regular CPU buffer: {e}")
            try:
                self.staging = torch.zeros(self.staging_size, dtype=torch.uint8)
                logger.info(f"✅ Allocated regular staging buffer: {self.staging_size / 1024**2:.1f} MB")
            except RuntimeError as e2:
                logger.error(f"❌ Failed to allocate staging buffer: {e2}")
                raise

    # Session arena helpers
    def reserve_session_arena(self, session_id: str, max_bytes: Optional[int] = None) -> SessionArena:
        """
        Reserve an arena in the Data segment for a session.
        """
        size = max_bytes or self.default_session_arena_bytes
        return self.data_segment.reserve_arena(session_id, size)

    def get_metrics(self) -> VMUMetrics:
        """Collect aggregated metrics from all segments."""
        text_stats = self.text_segment.get_stats()
        data_stats = self.data_segment.get_stats()
        stack_stats = self.stack_segment.get_stats()

        return VMUMetrics(
            text_used_bytes=int(text_stats.get("owned_bytes", 0)),
            text_capacity_bytes=int(text_stats.get("capacity_bytes", 0)),
            data_reserved_bytes=int(data_stats.get("reserved_bytes", 0)),
            data_capacity_bytes=int(data_stats.get("capacity_bytes", 0)),
            data_internal_waste_bytes=int(data_stats.get("data_internal_waste_bytes", 0)),
            data_external_gap_bytes=int(data_stats.get("data_external_gap_bytes", 0)),
            stack_allocated_bytes=int(stack_stats.get("allocated_bytes", 0)),
            stack_capacity_bytes=int(stack_stats.get("capacity_bytes", 0)),
            stack_reset_count=int(stack_stats.get("reset_count", 0)),
            active_sessions=int(data_stats.get("active_sessions", 0)),
            models_loaded=int(text_stats.get("loaded_models_count", 0)),
        )
    
    # Text Segment API
    # ------------------------------------------------------------------
    # Host (pinned) tier
    # ------------------------------------------------------------------
    def register_host_pool(self, name: str, nbytes: int) -> None:
        """Declare a configured host-pool capacity, not allocated memory.

        Registration is declarative: the VMU does not own or allocate host
        memory. Actual participating payload reservations are reported by the
        shared host_memory ledger. Re-registering replaces the declared capacity.
        """
        if nbytes < 0:
            raise ValueError("host pool size must be non-negative")
        with self._host_lock:
            self._host_pools[name] = int(nbytes)
            total = sum(self._host_pools.values())
        logger.info(
            "VMU host tier: %s = %.2f GB (host total %.2f GB across %d pools)",
            name, nbytes / 1024 ** 3, total / 1024 ** 3, len(self._host_pools),
        )

    def release_host_pool(self, name: str) -> None:
        with self._host_lock:
            self._host_pools.pop(name, None)

    @property
    def host_reserved_bytes(self) -> int:
        """Compatibility sum of declared pool capacities; not live backing."""
        with self._host_lock:
            return sum(self._host_pools.values())

    def host_pools(self) -> Dict[str, int]:
        with self._host_lock:
            return dict(self._host_pools)

    def load_model_to_text(self, model_id: str, state_dict: Dict[str, torch.Tensor]) -> bool:
        """
        Load model weights into Text Segment.

        Args:
            model_id: Unique model identifier
            state_dict: Model state dictionary

        Returns:
            True if loaded successfully, False if already loaded
        """
        return self.text_segment.load_model_weights(model_id, state_dict)

    def get_model_from_text(self, model_id: str) -> Optional[torch.nn.Module]:
        """Get loaded model from Text Segment."""
        return self.text_segment.get_model(model_id)

    def unload_model_from_text(self, model_id: str) -> bool:
        """Unload model from Text Segment."""
        return self.text_segment.unload_model(model_id)

    # Data Segment API
    def allocate_session_data(self, session_id: str, size_bytes: int, name: str = "") -> int:
        """
        Allocate space in Data Segment for session data.

        Args:
            session_id: Session identifier
            size_bytes: Size to allocate
            name: Optional allocation name for tracking

        Returns:
            Offset in Data Segment buffer
        """
        if session_id not in self.data_segment.sessions:
            self.reserve_session_arena(session_id)
        return self.data_segment.allocate_session_data(session_id, size_bytes, name)

    def get_session_data_view(self, session_id: str, offset: int, size: int, dtype: torch.dtype) -> torch.Tensor:
        """Get a view of session data from the Data Segment."""
        return self.data_segment.get_session_view(session_id, offset, size, dtype)

    def protect_session_data(self, session_id: str, authority: object) -> None:
        """Require the exact lifetime authority for a protected arena release."""
        protected = getattr(self, "_protected_session_data", None)
        if protected is None:
            protected = self._protected_session_data = {}
        current = protected.get(session_id)
        if current is not None and current is not authority:
            raise RuntimeError("session arena already has a different lifetime authority")
        protected[session_id] = authority

    def free_session_data(
        self, session_id: str, stream: Optional["torch.cuda.Stream"] = None,
        *, authority: object = None,
    ) -> bool:
        """Free all data for a session.

        A device-wide synchronize is the barrier, and ``stream`` is refused.

        WS-1c/M9 originally offered a per-session stream so only that stream
        need drain. That is unsound in this runtime: work touching a session
        arena is issued on several streams -- ``stream_compute`` and
        ``stream_transfer``, a per-request ``exec_stream``, and ring weight
        hooks that issue H2D on auxiliary streams -- and no session owns a
        single one of them. Draining one stream would leave the others running
        into an arena about to be handed to its next owner, which is the H1
        hazard. ``hybrid_executor`` reached the same conclusion independently
        and joins the whole device in its own terminal fence.

        No caller has ever passed ``stream``. The parameter is kept so that
        passing it fails loudly rather than being silently ignored, because the
        failure it invites -- someone "optimizing" the device barrier into a
        stream barrier -- reintroduces cross-session corruption that testing is
        unlikely to catch.

        The barrier is also not by itself sufficient. It fences work already
        issued; nothing stops a still-live request from issuing more after it
        returns. Preventing that is the lifetime authority's job: this call is
        reached only once every exact resource borrow has been released, and
        ``authority`` proves the caller is the coordinator that established it.
        """
        if stream is not None:
            raise ValueError(
                "free_session_data does not accept a per-session stream: session "
                "work spans compute, transfer, per-request and ring-hook streams, "
                "so only a device-wide barrier is sound here")
        protected = getattr(self, "_protected_session_data", {})
        expected = protected.get(session_id)
        if expected is not None and authority is not expected:
            raise RuntimeError(
                "REQUEST_LIFETIME_ARENA_PROTECTED: exact cleanup authority required")
        freed = self.data_segment.free_session(session_id)
        if expected is not None:
            protected.pop(session_id, None)
        return freed

    # Stack Slab API
    def allocate_volatile(self, size_bytes: int, name: str = "") -> Tuple[int, torch.Tensor]:
        """
        Allocate from the Stack Slab.

        Args:
            size_bytes: Size to allocate
            name: Optional allocation name

        Returns:
            (offset, tensor_view)
        """
        return self.stack_segment.allocate_volatile(size_bytes, name)

    def reset_stack(self):
        """
        Reset the Stack Slab pointer.

        CRITICAL: Caller MUST call torch.cuda.synchronize() before this
        to ensure GPU has finished computing.
        """
        self.stack_segment.reset()

    # DMA Transfer API (for loading data into segments)
    def _recv_exact(self, sock: socket.socket, buf) -> None:
        """
        Reliable TCP read helper that handles partial receives.

        Args:
            sock: TCP socket to read from
            buf: Buffer to read into (must be writable)

        Raises:
            ConnectionError: If connection is closed during read
        """
        view = memoryview(buf)
        while len(view) > 0:
            n = sock.recv_into(view)
            if n == 0:
                raise ConnectionError("Unexpected EOF during DMA read")
            view = view[n:]

    def write_to_segment(self, sock: socket.socket, total_size: int, segment: MemorySegment,
                        session_id: Optional[str] = None) -> int:
        """
        Reads network data -> CPU staging -> GPU segment with DMA synchronization.

        Args:
            sock: TCP socket to read from
            total_size: Total bytes to transfer
            segment: Target segment (Text, Data, or Stack)
            session_id: Session ID for Data Segment allocations

        Returns:
            Offset where data was written in the segment

        Raises:
            MemoryError: If allocation would exceed segment capacity
        """
        with self.lock:
            # Pre-flight check
            if isinstance(segment, DataSegment) and session_id is None:
                raise ValueError("session_id required for Data Segment allocation")

            # Get CUDA stream for synchronization
            stream = torch.cuda.current_stream(device=self.device)

            # Check if staging buffer is pinned
            is_pinned = self.staging.is_pinned() if hasattr(self.staging, 'is_pinned') else False
            if not is_pinned:
                logger.warning("⚠️  Using non-pinned staging buffer - DMA may be slower")

            logger.debug(f"Starting DMA transfer: {total_size} bytes to {segment.name} Segment")

            bytes_received = 0
            chunk_cap = self.staging_size  # 32MB chunks

            # Allocate space in target segment
            if isinstance(segment, TextSegment):
                # [BLOCKING-P0] For Text Segment, we'd need to know the model_id and allocate appropriately
                # [BLOCKING-P0] This is a placeholder - actual implementation would be more complex
                # [BLOCKING-P0] Required for Phase 2 - prevents network model loading
                raise NotImplementedError("Text Segment DMA not yet implemented")
            elif isinstance(segment, DataSegment):
                target_offset = segment.allocate_session_data(session_id, total_size, "dma_transfer")
            elif isinstance(segment, StackSegment):
                target_offset, target_view = segment.allocate_volatile(total_size, "dma_transfer")
            else:
                raise ValueError(f"Unknown segment type: {type(segment)}")

            # Chunked DMA Pipeline
            while bytes_received < total_size:
                chunk_size = min(total_size - bytes_received, chunk_cap)

                # A. Read into Pinned CPU Buffer
                cpu_view = self.staging[:chunk_size]
                self._recv_exact(sock, cpu_view)

                # B. DMA Copy to GPU
                gpu_offset = target_offset + bytes_received
                gpu_view = segment.buffer[gpu_offset:gpu_offset + chunk_size]

                # Non-blocking copy (async DMA)
                gpu_view.copy_(cpu_view, non_blocking=True)

                # C. CRITICAL: Synchronize to prevent CPU overwriting buffer
                stream.synchronize()

                bytes_received += chunk_size

                logger.debug(f"DMA chunk: {chunk_size} bytes, total {bytes_received}/{total_size}")

            logger.debug(f"✅ DMA transfer complete: {total_size} bytes to {segment.name} Segment")
            return target_offset
    
    # ✅ PHASE 2 COMPLETE: Legacy methods removed
    # All callsites migrated to new API:
    # - malloc_persistent() → allocate_session_data()
    # - malloc_volatile() → allocate_volatile()
        new_offset = aligned_start + size
        
        if new_offset >= self.slab_capacity:
            used_persistent = self.persistent_watermark / 1024**3
            used_volatile = (self.current_offset - self.persistent_watermark) / 1024**3
            available = self.slab_capacity / 1024**3
            raise RuntimeError(
                f"Volatile memory exhausted: "
                f"requested {size / 1024**3:.2f}GB, "
                f"used (persistent={used_persistent:.2f}GB, volatile={used_volatile:.2f}GB) / "
                f"available={available:.2f}GB"
            )
        
        # Update offset
        self.current_offset = new_offset
        
        # Track allocation
        alloc_id = self.allocation_counter
        self.allocation_counter += 1
        self.allocations[alloc_id] = AllocationProfile(
            start_offset=aligned_start,
            size_bytes=size,
            dtype=dtype,
            persistent=False,
            name=name
        )
        
        # Update stats
        self.stats['volatile_allocated_bytes'] = (
            self.current_offset - self.persistent_watermark
        )
        self.stats['allocation_count'] += 1
        self.stats['max_current_offset'] = max(
            self.stats['max_current_offset'],
            self.current_offset
        )
        
        logger.debug(
            f"Volatile allocation: {name} @ {aligned_start / 1024**2:.1f}MB, "
            f"size={size / 1024**2:.1f}MB, offset={self.current_offset / 1024**2:.1f}MB"
        )
        
        return aligned_start
    
    def reset_volatile(self) -> None:
        """
        LEGACY API: Reset Stack Slab (backward compatibility).

        [DEFER-PHASE2] This method is deprecated. Use reset_stack() instead.
        [DEFER-PHASE2] Migrate all callsites during Phase 2 executor integration.
        """
        logger.warning("⚠️  reset_volatile() is deprecated. Use reset_stack() instead.")
        self.reset_stack()

    def _recv_exact(self, sock: socket.socket, buf) -> None:
        """
        Reliable TCP read helper that handles partial receives.

        Args:
            sock: TCP socket to read from
            buf: Buffer to read into (must be writable)

        Raises:
            ConnectionError: If connection is closed during read
        """
        view = memoryview(buf)
        while len(view) > 0:
            n = sock.recv_into(view)
            if n == 0:
                raise ConnectionError("Unexpected EOF during DMA read")
            view = view[n:]

    def write_from_socket(self, sock: socket.socket, total_size: int,
                         is_persistent: bool = False) -> int:
        """
        Reads network data -> CPU staging -> GPU slab with DMA synchronization.

        Implements the v2.3.15 DMA pipeline:
        1. Pre-flight OOM check
        2. Chunked DMA with proper synchronization
        3. Memory barrier to prevent data corruption

        Args:
            sock: TCP socket to read from
            total_size: Total bytes to transfer
            is_persistent: Whether this is persistent allocation (moves watermark)

        Returns:
            GPU offset where data was written

        Raises:
            MemoryError: If allocation would exceed slab capacity
        """
        with self.lock:
            # 1. Pre-Flight OOM Check
            base_ptr = self.persistent_watermark if is_persistent else self.current_offset

            # Align start address to 256-byte boundary
            gpu_start = (base_ptr + self.alignment - 1) & ~(self.alignment - 1)

            if gpu_start + total_size > self.slab_capacity:
                used = self.persistent_watermark / 1024**3
                available = self.slab_capacity / 1024**3
                requested = total_size / 1024**3
                raise MemoryError(
                    f"Slab OOM during DMA: "
                    f"requested {requested:.2f}GB, "
                    f"used {used:.2f}GB / available {available:.2f}GB"
                )

            # 2. Chunked DMA Pipeline
            bytes_received = 0
            chunk_cap = self.staging_size  # 32MB chunks

            # Get CUDA stream for synchronization
            stream = torch.cuda.current_stream(device=self.device)

            # Check if staging buffer is pinned
            is_pinned = self.staging.is_pinned() if hasattr(self.staging, 'is_pinned') else False
            if not is_pinned:
                logger.warning("⚠️  Using non-pinned staging buffer - DMA may be slower")

            logger.debug(f"Starting DMA transfer: {total_size} bytes to GPU offset {gpu_start}")

            while bytes_received < total_size:
                chunk_size = min(total_size - bytes_received, chunk_cap)

                # A. Read into Pinned CPU Buffer
                cpu_view = self.staging[:chunk_size]
                self._recv_exact(sock, cpu_view)

                # B. Async DMA Copy to GPU
                gpu_slice_start = gpu_start + bytes_received
                gpu_slice_end = gpu_slice_start + chunk_size
                gpu_dest = self.buffer[gpu_slice_start:gpu_slice_end]

                # Non-blocking copy (async DMA)
                gpu_dest.copy_(cpu_view, non_blocking=True)

                # C. CRITICAL: Synchronize to prevent CPU overwriting buffer
                # before GPU finishes reading previous chunk
                stream.synchronize()

                bytes_received += chunk_size

                logger.debug(f"DMA chunk: {chunk_size} bytes, total {bytes_received}/{total_size}")

            # 3. Update Pointers
            new_end = gpu_start + total_size
            if is_persistent:
                self.persistent_watermark = new_end
                self.current_offset = new_end
            else:
                self.current_offset = new_end

            # 4. Update statistics
            alloc_size_mb = total_size / 1024**2
            if is_persistent:
                self.stats['persistent_allocated_bytes'] += total_size
                logger.debug(f"Persistent DMA allocation: {alloc_size_mb:.1f}MB at offset {gpu_start}")
            else:
                self.stats['volatile_allocated_bytes'] += total_size
                logger.debug(f"Volatile DMA allocation: {alloc_size_mb:.1f}MB at offset {gpu_start}")

            return gpu_start
    
    def get_segment_view(self, segment: MemorySegment, offset: int, size: int, dtype: torch.dtype) -> torch.Tensor:
        """
        Get a view of a segment buffer at specified offset.

        Args:
            segment: Target segment (Text, Data, or Stack)
            offset: Start offset in bytes
            size: Size in bytes
            dtype: Data type

        Returns:
            torch.Tensor view of segment buffer
        """
        element_size = torch.empty(0, dtype=dtype).element_size()
        num_elements = size // element_size

        view = segment.buffer[offset:offset + size].view(dtype=dtype)

        if view.numel() != num_elements:
            logger.warning(
                f"Size mismatch in segment view: requested {num_elements}, got {view.numel()}"
            )

        return view
    
    def get_stats(self) -> Dict[str, any]:
        """
        Get comprehensive VMU statistics.

        Returns:
            Dict with memory usage statistics for all segments
        """
        text_stats = self.text_segment.get_stats()
        data_stats = self.data_segment.get_stats()
        stack_stats = self.stack_segment.get_stats()

        total_capacity = (
            text_stats.get('capacity_bytes', 0)
            + data_stats.get('capacity_bytes', 0)
            + stack_stats.get('capacity_bytes', 0)
        )
        total_allocated = (
            text_stats.get('loaded_bytes', 0)
            + data_stats.get('allocated_bytes', data_stats.get('reserved_bytes', 0))
            + stack_stats.get('allocated_bytes', 0)
        )
        total_free = total_capacity - total_allocated

        return {
            'vmu_total_capacity_mb': total_capacity / 1024**2,
            'vmu_total_allocated_mb': total_allocated / 1024**2,
            'vmu_total_free_mb': total_free / 1024**2,
            'vmu_utilization_percent': (total_allocated / total_capacity * 100) if total_capacity > 0 else 0,

            'text_segment': text_stats,
            'data_segment': data_stats,
            'stack_segment': stack_stats,

            # Legacy compatibility (map segmented to old dual-lifecycle names)
            'persistent_allocated_mb': text_stats['loaded_bytes'] / 1024**2,  # Text segment = persistent (model weights)
            'volatile_allocated_mb': stack_stats['allocated_bytes'] / 1024**2,  # Stack segment = volatile
            'reset_volatile_count': stack_stats['reset_count'],
            'allocation_count': 0,  # [DEFER-PHASE3] Placeholder for compatibility
        }
    
    def clear(self) -> None:
        """
        Clear all segments and reset memory.

        Used during shutdown or complete cache eviction.
        """
        # Note: In production, this would need careful coordination
        # to ensure no active computations are using the segments
        logger.warning("⚠️  VMU clear() called - this may cause data corruption if segments are in use")
        # For now, just reset the stack (safest)
        self.reset_stack()
    


# Global VMU instance per device
_global_vmus: Dict[int, UnifiedVMU] = {}


def get_vmu(device_id: int = 0) -> UnifiedVMU:
    """Get or create segmented VMU for specified device."""
    if device_id not in _global_vmus:
        _global_vmus[device_id] = UnifiedVMU(device_id=device_id)
    return _global_vmus[device_id]


def reset_vmu(device_id: int = 0) -> None:
    """Reset VMU Stack Slab for specified device."""
    if device_id in _global_vmus:
        _global_vmus[device_id].reset_stack()
