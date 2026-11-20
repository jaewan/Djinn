"""
Skip-End Ring Buffer for Weight Streaming

Implements circular buffer for streaming model weights through VRAM that's
smaller than model size. Supported model/layout paths require independent
correctness and host-resource qualification; capacity arithmetic alone does
not establish successful execution of a particular large checkpoint.

Key Features:
- Skip-End Allocator: Pre-computed layer offsets, never splits tensors across buffer wrap
- Pre-Computed Views: Tensor views into ring buffer computed at startup
- Slot Management: Track in-use slots with CUDA events
- Async Pipelining: Dual-stream architecture (prefetch + compute)

Architecture:
┌─────────────────────────────────────────────────────────┐
│ Ring Buffer (48GB total)                                │
├─────────────────────────────────────────────────────────┤
│ [Layer 0] [Layer 1] ... [Layer N-1] [Layer 0] [Layer 1]│
│   (on wraparound, skip to start)                        │
│   ↑                                ↑                    │
│   │ Next write →                   │ Write tail        │
│   └─ Skip to start if new layer doesn't fit here       │
└─────────────────────────────────────────────────────────┘

Event Tracking (bounded host staging additionally uses CPU completion waits):
- layer_ready_events[i]: Signals weight for layer i is available in ring
- layer_done_events[i]: Signals layer i computation is complete, slot can be reused

Usage:
    ring_buffer = WeightRingBuffer(capacity_bytes=48GB, device='cuda:0')
    # At model registration time (once per model)
    ring_buffer.register_model('llama-70b', model_state_dict)
    # Gets pre-computed layer_views and events
    
    # During inference (for each forward pass)
    output = model.forward(input)  # Hooks automatically manage prefetching
"""

import logging
import os
import json
import re
import torch
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


# WS-1h: every ring-buffer offset is aligned up to this many bytes before a typed
# view is taken. torch requires buffer[a:b].view(dtype) to have a storage offset
# that is a multiple of dtype.element_size(); 16 covers every dtype we stream
# (element_size <= 8) and keeps D2D copies DMA-coalesced.
RING_ALIGNMENT = 16


class ModelState(Enum):
    """Lifecycle state of a model in the ring buffer."""
    RESIDENT = "resident"        # Weights in GPU ring buffer
    SWAPPING_OUT = "swapping"    # Being evicted to host
    SWAPPED = "swapped"          # Weights in host RAM (not in buffer)
    RESTORING = "restoring"      # Being restored to GPU


class RingBufferConfig(Enum):
    """Configuration for ablation study of ring buffer mechanisms."""
    
    # Full optimization (default)
    FULL = {
        'enable_pipelining': True,      # Async dual-stream transfers
        'enable_skip_end': True,        # Skip-end allocation strategy
        'enable_fractional': True,      # Fractional residency optimization
    }
    
    # Ablation: No pipelining (serial transfers)
    NO_PIPELINING = {
        'enable_pipelining': False,     # Force synchronous transfers
        'enable_skip_end': True,
        'enable_fractional': True,
    }
    
    # Ablation: No skip-end (allow straddling)
    NO_SKIP_END = {
        'enable_pipelining': True,
        'enable_skip_end': False,       # Allow tensors to straddle wrap
        'enable_fractional': True,
    }
    
    # Ablation: No fractional residency (stream entire model)
    NO_FRACTIONAL = {
        'enable_pipelining': True,
        'enable_skip_end': True,
        'enable_fractional': False,     # Stream 100% of weights
    }
    
    # Ablation: No optimizations (baseline)
    BASELINE = {
        'enable_pipelining': False,
        'enable_skip_end': False,
        'enable_fractional': False,
    }
    
    def get_config(self) -> Dict[str, bool]:
        """Get configuration dictionary."""
        return self.value


@dataclass
class LayerAllocation:
    """Metadata for a single layer's allocation in ring buffer."""
    layer_name: str
    layer_idx: int
    offset: int  # Byte offset in ring buffer (or -1 for streamed layers)
    size_bytes: int
    dtype: torch.dtype
    shape: Tuple[int, ...]
    is_resident: bool = True  # True if permanently resident, False if streamed
    slot_id: Optional[int] = None  # For streamed layers: which slot to use at runtime
    
    def end_offset(self) -> int:
        """End offset (exclusive) in ring buffer."""
        if self.offset == -1:
            raise ValueError(f"Streamed layer {self.layer_name} has no fixed offset")
        return self.offset + self.size_bytes


@dataclass
class TransformerBlock:
    """
    A transformer layer as the atomic unit of streaming.
    
    Represents one transformer block (e.g., model.layers.0) containing
    all its parameters (attention, MLP, norms). This is the granularity
    at which we stream weights.
    """
    block_idx: int                    # e.g., 0 for model.layers.0
    block_name: str                   # e.g., "model.layers.0"
    param_names: List[str]            # All params in this block
    total_bytes: int                  # Combined size of all params
    is_resident: bool = True          # True if permanently in buffer
    
    # For streamed blocks:
    host_buffer: Optional[torch.Tensor] = None  # Concatenated pinned weights
    param_offsets: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # param → (start, end) in host_buffer
    # Bounded host backing: the checkpoint's own per-parameter slices, in
    # param_offsets order, instead of one concatenated pinned copy of the block.
    # Their storage can be anonymous, file mapped or shared. This view layout
    # alone establishes neither file backing nor reclaimability.
    host_sources: Dict[str, torch.Tensor] = field(default_factory=dict)
    host_lease: Any = None


@dataclass
class StreamingSlot:
    """Metadata for a reusable streaming slot in the ring buffer."""
    slot_id: int
    offset: int  # Fixed offset in ring buffer
    capacity_bytes: int
    current_block_idx: Optional[int] = None  # Which block currently occupies this slot
    ready_event: Optional[torch.cuda.Event] = None
    done_event: Optional[torch.cuda.Event] = None


@dataclass
class ModelRegistration:
    """Metadata for a registered model in the ring buffer."""
    model_id: str
    layer_allocations: Dict[str, LayerAllocation] = field(default_factory=dict)
    layer_names: List[str] = field(default_factory=list)  # Ordered layer names (parameter names)
    total_bytes: int = 0
    
    # Model lifecycle state
    state: ModelState = ModelState.RESIDENT
    swap_timestamp: Optional[float] = None
    
    # Buffer allocation tracking (for defragmentation)
    buffer_start_offset: int = 0  # Start of this model's allocation in buffer
    buffer_end_offset: int = 0    # End of this model's allocation in buffer
    
    # Block-level tracking (NEW: for layer-granularity streaming)
    blocks: List[TransformerBlock] = field(default_factory=list)  # Ordered list of transformer blocks
    block_to_slot: Dict[int, int] = field(default_factory=dict)  # block_idx -> slot_id for streamed blocks
    # block_idx -> position among STREAMED blocks. Slots must be assigned by
    # this, not by raw block_idx: streamed blocks are sparse in block-index
    # space (stride 3 on GPT-2), so `block_idx % num_slots` both collides
    # adjacent streamed blocks onto one slot and leaves slots permanently
    # unused. Measured on gpt2-xl / 3 slots: block_idx%3 used only slots 0 and 1
    # (67/65 blocks, slot 2 never used) and mapped adjacent streamed blocks 99
    # and 102 both to slot 0. Streamed-ordinal gives 44/44/44.
    _streamed_ordinal: Dict[int, int] = field(default_factory=dict)
    
    # Legacy param-level tracking (kept for backward compatibility during transition)
    resident_layers: set = field(default_factory=set)  # Layer names that are permanently resident
    streamed_layers: List[str] = field(default_factory=list)  # Layers that must be streamed (in exec order)
    resident_bytes: int = 0  # Total bytes of resident layers
    streamed_bytes: int = 0  # Total bytes of streamed layers
    
    # Module to parameters mapping (for hooks that operate on modules)
    # e.g., "model.layers.32.mlp" -> ["model.layers.32.mlp.gate_proj.weight", ...]
    module_to_params: Dict[str, List[str]] = field(default_factory=dict)
    
    # Streaming infrastructure
    streaming_slots: List[StreamingSlot] = field(default_factory=list)  # Pool of reusable slots
    layer_to_slot: Dict[str, int] = field(default_factory=dict)  # For streamed layers: layer_name -> slot_id
    host_weights: Dict[str, torch.Tensor] = field(default_factory=dict)  # Pinned CPU tensors for streamed layers
    
    # Event tracking
    layer_ready_events: Dict[int, torch.cuda.Event] = field(default_factory=dict)
    layer_done_events: Dict[int, torch.cuda.Event] = field(default_factory=dict)
    tied_weights: Dict[str, str] = field(default_factory=dict)  # alias -> canonical name
    streaming_layout: Dict[str, object] = field(default_factory=dict)
    # Authoritative content identity this registration was admitted under, as
    # computed by the registering authority (ModelCacheV23's full digest). A
    # model_id is a NAME; it does not constrain the bytes a later caller offers
    # under it. Same-id reuse compares this, never the id alone. None means no
    # authority supplied one, which is a reason to refuse reuse, not to assume
    # agreement -- see register_model.
    content_digest: Optional[str] = None
    # Physical sharing is separate from registry name resolution. Only exact
    # input storage views selected as resident appear here (alias -> resident
    # canonical); streamed names retain independent host buffers/slot lifetimes.
    resident_alias_map: Dict[str, str] = field(default_factory=dict)


    def slot_for_block(self, block_idx: int, num_slots: int) -> int:
        """Slot id for a streamed block, keyed by its position among streamed
        blocks so that consecutive streamed blocks never share a slot."""
        if not self._streamed_ordinal:
            self._streamed_ordinal = {
                idx: ordinal
                for ordinal, idx in enumerate(
                    i for i, b in enumerate(self.blocks) if not b.is_resident
                )
            }
        ordinal = self._streamed_ordinal.get(block_idx)
        if ordinal is None:
            # Not a streamed block; fall back to the historical mapping rather
            # than raising, so a caller asking about a resident block is unchanged.
            return block_idx % num_slots
        return ordinal % num_slots


class WeightRingBuffer:
    """
    Circular buffer for weight streaming with skip-end allocation strategy.
    
    Prevents tensor fragmentation by wrapping to buffer start when a layer
    wouldn't fit at the end, ensuring tensors are never split across the wrap.
    """
    
    def __init__(
        self,
        capacity_bytes: int,
        device: torch.device = None,
        external_buffer: "torch.Tensor" = None,
        config: RingBufferConfig = None,
        *,
        streaming_slots: Optional[int] = None,
        slot_sizing: Optional[str] = None,
        residency_policy: Optional[str] = None,
        resident_aliases: Optional[str] = None,
        host_backing: Optional[str] = None,
    ):
        """
        Initialize ring buffer.
        
        Args:
            capacity_bytes: Total ring buffer size
            device: CUDA device (can be string like 'cuda:0' or torch.device)
            config: RingBufferConfig for ablation studies (default: FULL)
            streaming_slots: Requested staging slots (1..3). Defaults to
                DJINN_RING_STREAMING_SLOTS, or 3. Pools too small for the
                requested count use the number that physically fits.
            slot_sizing: "legacy" (10% headroom) or "exact" (aligned maximum
                block payload). Defaults to DJINN_RING_SLOT_SIZING, or legacy.
            residency_policy: "registration" (unchanged first-fit policy) or
                "tail_layers" (static equal-footprint numbered-layer exchange).
                Defaults to DJINN_RING_RESIDENCY_POLICY, or registration.
            resident_aliases: "separate" (historical per-name allocations) or
                "exact" (share exact resident storage views). Defaults to
                DJINN_RING_RESIDENT_ALIASES, or separate. Exact mode does not
                merge partial views, equal values, or streamed allocations.
                This bounded policy requires fractional residency; fully
                resident registration refuses exact mode before writing.
                It is an inference-only single-registration layout: whole-model
                eviction/restore/defrag refuse. Session/KV parking is unrelated.
        """
        # Resolve once, before allocating any device memory. Keep the existing
        # policy as the default until public-path qualification selects a layout.
        raw_slots = (os.environ.get("DJINN_RING_STREAMING_SLOTS", "3")
                     if streaming_slots is None else streaming_slots)
        if isinstance(raw_slots, bool) or not isinstance(raw_slots, (str, int)):
            raise ValueError("streaming_slots must be an integer from 1 to 3")
        try:
            self.requested_streaming_slots = int(raw_slots)
        except ValueError as exc:
            raise ValueError("streaming_slots must be an integer from 1 to 3") from exc
        if not 1 <= self.requested_streaming_slots <= 3:
            raise ValueError("streaming_slots must be an integer from 1 to 3")
        self.slot_sizing = (os.environ.get("DJINN_RING_SLOT_SIZING", "legacy")
                            if slot_sizing is None else slot_sizing)
        if self.slot_sizing not in ("legacy", "exact"):
            raise ValueError("slot_sizing must be 'legacy' or 'exact'")
        # "pinned": every streamed block gets its own concatenated pinned host
        # copy, so pinned host memory scales with the streamed model -- about
        # 98 GiB for Llama-2-70B against a 34 GiB ring. That is unswappable and
        # irreclaimable, and it is what an oversized-execution claim actually
        # costs the host.
        # "bounded": blocks keep the checkpoint's own slices and transfers stage
        # through a small fixed pinned pool, so host residency stays reclaimable
        # page cache. It adds one host copy per block per pass.
        # Default remains "pinned": every qualified capture to date used it.
        self.host_backing = (os.environ.get("DJINN_RING_HOST_BACKING", "pinned")
                             if host_backing is None else host_backing)
        if self.host_backing not in ("pinned", "bounded"):
            raise ValueError("host_backing must be 'pinned' or 'bounded'")
        self.residency_policy = (os.environ.get("DJINN_RING_RESIDENCY_POLICY", "registration")
                                 if residency_policy is None else residency_policy)
        if self.residency_policy not in ("registration", "tail_layers"):
            raise ValueError("residency_policy must be 'registration' or 'tail_layers'")
        self.resident_aliases = (os.environ.get("DJINN_RING_RESIDENT_ALIASES", "separate")
                                 if resident_aliases is None else resident_aliases)
        if self.resident_aliases not in ("separate", "exact"):
            raise ValueError("resident_aliases must be 'separate' or 'exact'")

        if device is None:
            device = torch.device('cuda:0')
        elif isinstance(device, str):
            device = torch.device(device)
        
        if config is None:
            config = RingBufferConfig.FULL
        
        self.device = device
        self.capacity_bytes = capacity_bytes
        # Use RLock (reentrant) to allow nested lock acquisition
        # Required for restore_model -> can_fit_model -> get_resident_bytes chain
        self.lock = threading.RLock()
        
        # Configuration for this instance (for ablation studies)
        if isinstance(config, RingBufferConfig):
            self.config = config.get_config()
            self.config_name = config.name
        else:
            self.config = config
            self.config_name = "CUSTOM"
        
        logger.info(f"🔧 Ring buffer config: {self.config_name}")
        for key, value in self.config.items():
            logger.info(f"   {key}: {value}")
        
        # Allocate circular buffer as contiguous GPU tensor
        if external_buffer is not None:
            if external_buffer.dtype != torch.uint8 or external_buffer.numel() < capacity_bytes:
                raise ValueError(
                    "external ring buffer must be a uint8 tensor of at least "
                    f"capacity_bytes ({capacity_bytes}); got dtype "
                    f"{external_buffer.dtype} numel {external_buffer.numel()}"
                )
            self.buffer = external_buffer[:capacity_bytes]
            self._owns_buffer = False
            self._backing = "vmu_text_tail"
            logger.info(
                f"✅ WeightRingBuffer using an EXTERNAL {capacity_bytes / 1024**3:.1f}GB "
                f"region on {device} (no second slab allocated)"
            )
        else:
            self.buffer = torch.zeros(
                capacity_bytes,
                dtype=torch.uint8,
                device=device
            )
            self._owns_buffer = True
            self._backing = "private"
            logger.info(f"✅ WeightRingBuffer allocated: {capacity_bytes / 1024**3:.1f}GB on {device}")
        
        # Allocation tracking
        self.registrations: Dict[str, ModelRegistration] = {}  # model_id -> registration

        # model_id -> reason, for registrations whose attachment failed after
        # the ring was mutated and whose detachment could NOT be proved. Their
        # backing stays owned and the id stays refused: a half-bound model must
        # not be silently re-offered as a usable one. Recovery is explicit
        # (worker restart), never an automatic warm retry.
        self._poisoned_model_ids: Dict[str, str] = {}
        
        # Per-model state for runtime
        self.active_model_id: Optional[str] = None
        
        # Global allocation offset for multi-model support
        self._global_allocation_offset: int = 0
        
        self.stats = {
            'models_registered': 0,
            'total_writes': 0,
            'buffer_wraps': 0,
            'bytes_transferred': 0,
        }

    @property
    def backing(self) -> str:
        """Where this ring's window physically lives: "vmu_text_tail" or "private".

        A run that claims VMU-backed unified storage must report this rather than
        assume it: a private slab on a card that also holds a Text segment
        double-books the Text budget, which is invisible in any per-component
        ledger. See attach_ring_streaming, which refuses that combination.
        """
        return self._backing

    def _align_up(self, offset: int) -> int:
        """Round a byte offset up to RING_ALIGNMENT (WS-1h hazard #4)."""
        return (offset + RING_ALIGNMENT - 1) & ~(RING_ALIGNMENT - 1)

    def _find_free_offset(self, size_bytes: int) -> int:
        """Find an aligned, contiguous free region that does not overlap any
        RESIDENT model and return its start offset.

        WS-1h hazard #1: the previous per-layer "skip-end" wrap reset the write
        cursor to offset 0 without checking occupancy, so registering a second
        model (or wrapping mid-model) could overwrite a model that was still
        resident. Routing every placement through this free-space map makes that
        impossible: we only ever hand back a region that is genuinely free.

        MUST be called with self.lock held.
        """
        resident = sorted(
            (reg.buffer_start_offset, reg.buffer_end_offset)
            for reg in self.registrations.values()
            if reg.state == ModelState.RESIDENT
        )
        last_end = 0
        for start, end in resident:
            cand = self._align_up(last_end)
            if start - cand >= size_bytes:
                return cand
            last_end = max(last_end, end)
        cand = self._align_up(last_end)
        if self.capacity_bytes - cand >= size_bytes:
            return cand
        raise RuntimeError(
            f"Ring buffer: no contiguous {size_bytes / 1024**2:.1f}MB free region "
            f"(capacity {self.capacity_bytes / 1024**2:.1f}MB)"
        )

    def register_model(
        self,
        model_id: str,
        state_dict: Dict[str, torch.Tensor],
        layer_order: Optional[List[str]] = None,
        content_digest: Optional[str] = None,
    ) -> ModelRegistration:
        """
        Register a model's weights for ring buffer streaming.
        
        Computes allocation for layers and handles fractional residency when
        model size exceeds buffer capacity.
        
        Args:
            model_id: Unique model identifier
            state_dict: PyTorch model state dict
            layer_order: Optional explicit layer ordering. If None, uses state_dict order.
            content_digest: Authoritative full-content identity of ``state_dict``,
                supplied by the registering authority (ModelCacheV23). Required to
                REUSE an existing registration under the same id; a model_id alone
                never authorizes reuse of somebody else's resident bytes.
        
        Returns:
            ModelRegistration with layer metadata and GPU events
        
        Raises:
            ValueError: If model too large and fractional residency disabled
            RuntimeError: If the id is poisoned, or same-id reuse cannot be
                proved to refer to the same content.
        """
        with self.lock:
            poison = self._poisoned_model_ids.get(model_id)
            if poison is not None:
                raise RuntimeError(
                    f"RING_REGISTRATION_POISONED: {model_id!r} has a failed "
                    f"registration whose detachment could not be proved "
                    f"({poison}); its backing is still owned. Explicit recovery "
                    f"(worker restart) is required -- a retry must not be served "
                    f"from a half-bound registration."
                )
            if model_id in self.registrations:
                existing = self.registrations[model_id]
                self._assert_reusable_registration(
                    model_id, existing, state_dict, layer_order, content_digest,
                )
                logger.debug(f"Model {model_id} already registered, returning cached")
                return existing
            
            # Determine layer order
            if layer_order is None:
                layer_order = list(state_dict.keys())
            
            # Compute total model size
            total_bytes = sum(
                state_dict[name].numel() * state_dict[name].element_size()
                for name in layer_order if name in state_dict
            )
            
            # Check if model fits entirely in buffer
            is_oversubscribed = total_bytes > self.capacity_bytes

            # Fractional placement starts at zero and owns both resident views
            # and staging slots. It is not a multi-model allocator. In particular
            # _find_free_offset tracks resident ranges, not those staging slots.
            # Refuse BEFORE either registrar writes into the shared buffer. An
            # eviction flag does not retire hooks/views or make this safe: retain
            # exclusivity for the lifetime of the registration. Same-id reuse
            # above remains valid, as does disjoint fully-resident placement.
            if self.registrations and (
                is_oversubscribed
                or any(reg.streamed_bytes > 0 for reg in self.registrations.values())
            ):
                raise RuntimeError(
                    "RING_EXCLUSIVE_STREAMING: fractional residency requires an "
                    "exclusive ring registration; cannot register a different "
                    "model until that ring and its outstanding views are retired"
                )
            
            if not is_oversubscribed:
                if self.resident_aliases == "exact":
                    raise ValueError("exact resident aliases require fractional residency")
                # Simple case: everything fits
                registration = self._register_fully_resident(model_id, state_dict, layer_order, total_bytes)
                registration.content_digest = content_digest
                return registration
            else:
                # Oversubscribed case: fractional residency
                config_dict = self.config.get_config() if isinstance(self.config, RingBufferConfig) else self.config
                enable_fractional = config_dict.get('enable_fractional', True)
                
                if not enable_fractional:
                    raise ValueError(
                        f"Model {model_id} requires {total_bytes / 1024**3:.1f}GB "
                        f"but ring buffer capacity is only {self.capacity_bytes / 1024**3:.1f}GB. "
                        f"Enable fractional residency to allow partial model loading."
                    )
                
                registration = self._register_with_fractional_residency(
                    model_id, state_dict, layer_order, total_bytes
                )
                registration.content_digest = content_digest
                return registration

    def _assert_reusable_registration(
        self, model_id, existing, state_dict, layer_order, content_digest,
    ) -> None:
        """Refuse same-id reuse that cannot be shown to mean the same weights.

        Caller holds the ring lock. Reuse hands a NEW caller the resident bytes
        an EARLIER one wrote. The id is a name chosen by the requester, so it
        proves nothing about content; before this check a second model offered
        under a recycled id silently executed on the first model's weights.

        Authoritative check: the full content digest supplied by the registering
        authority. When the incumbent carries one, a reuser must match it and
        must not omit it.

        Digest-less lower-level callers may reserve new backing, but same-id
        reuse is refused: matching structure never proves matching weights.
        """
        if existing.content_digest is not None or content_digest is not None:
            if content_digest is None:
                raise RuntimeError(
                    f"RING_REGISTRATION_UNVERIFIED: {model_id!r} is registered "
                    f"under a verified content identity; reusing it requires the "
                    f"offered content digest, not the model id alone"
                )
            if existing.content_digest is None:
                raise RuntimeError(
                    f"RING_REGISTRATION_UNVERIFIED: {model_id!r} was registered "
                    f"without a verified content identity and cannot be reused "
                    f"under digest {content_digest[:16]}..."
                )
            if existing.content_digest != content_digest:
                raise RuntimeError(
                    f"RING_REGISTRATION_IDENTITY_CONFLICT: {model_id!r} holds "
                    f"content {existing.content_digest[:16]}... but registration "
                    f"offers {content_digest[:16]}...; refusing to bind the "
                    f"offered model to different resident weights"
                )
            return

        # No digest on either side means identity cannot be established, and a
        # structural match does NOT establish it: two models with the same
        # architecture and different weights are structurally identical, so the
        # earlier "structural match plus a warning" fallback handed the second
        # one the first one's resident bytes and logged that it had done so.
        # Reachable in production, not only in theory: RingBufferModelCache
        # registers through this entry point without a digest and is selectable
        # through ResilientModelHandler.
        raise RuntimeError(
            f"RING_REGISTRATION_UNVERIFIED: {model_id!r} is already registered "
            f"and neither side offers a content digest, so reuse cannot be "
            f"shown to mean the same weights. Supply content_digest from the "
            f"registering authority."
        )

    def poison_registration(self, model_id: str, reason: str) -> None:
        """Refuse this id permanently; keep its backing owned.

        For a registration whose attachment failed after the ring was mutated
        and whose detachment could not be proved. Storage that a module may
        still alias is NOT freed or reused -- that would hand live views to the
        next registrant. The registration object is retained (and marked) so
        that ownership, not just the refusal, survives.
        """
        with self.lock:
            self._poisoned_model_ids[model_id] = reason
            for manager in list(getattr(self, '_bound_hook_managers', {}).get(model_id, ())):
                try:
                    manager.refuse_failed_attachment()
                except BaseException:
                    # One failed containment must not skip the other owners or
                    # replace the attachment error being reconciled. The poison
                    # record remains authoritative for admission and execution.
                    logger.exception("Failed to install refusal guards for %r", model_id)
            logger.error(
                "RING_REGISTRATION_POISONED %r: %s. Backing remains owned; "
                "explicit recovery is required.", model_id, reason,
            )

    def discard_failed_registration(self, model_id: str, *, model=None) -> bool:
        """Roll back a registration that was never bound to anything.

        Complete rollback is only safe where detachment is PROVED, so this
        refuses unless no hook manager or model was ever published as an owner
        and no live tensor of ``model`` aliases this ring's storage. When that
        cannot be shown the id is poisoned instead and False is returned; the
        caller must not report the ring clean.
        """
        with self.lock:
            registration = self.registrations.get(model_id)
            if registration is None:
                return model_id not in self._poisoned_model_ids
            owners = getattr(self, '_bound_hook_managers', {}).get(model_id, ())
            models = getattr(self, '_bound_ring_models', {}).get(model_id, ())
            bound = any(True for _ in owners) or any(True for _ in models)
            aliased = False
            if model is not None:
                storage = self.buffer.untyped_storage()._cdata
                aliased = any(
                    t.untyped_storage()._cdata == storage
                    for t in list(model.parameters()) + list(model.buffers())
                )
            if bound or aliased:
                self._poisoned_model_ids[model_id] = (
                    "failed attachment left live ring bindings"
                    if bound else "failed attachment left aliased module tensors"
                )
                logger.error(
                    "RING_REGISTRATION_POISONED %r: cannot roll back a "
                    "registration with live bindings/aliases.", model_id,
                )
                return False
            if self.device.type == 'cuda':
                # Registration copies may have been issued before attachment
                # failed. Do not reuse their destinations until they finish.
                torch.cuda.synchronize(self.device)
            end = max([registration.buffer_end_offset] +
                      [slot.offset + slot.capacity_bytes
                       for slot in registration.streaming_slots])
            del self.registrations[model_id]
            if self.active_model_id == model_id:
                self.active_model_id = next(iter(self.registrations), None)
            if not self.registrations:
                self._global_allocation_offset = 0
            elif self._global_allocation_offset == end:
                self._global_allocation_offset = registration.buffer_start_offset
            logger.info(
                "Rolled back unbound ring registration %r (%d bytes reusable); "
                "no module held a view of it.",
                model_id, end - registration.buffer_start_offset,
            )
            return True
    
    def _partition_into_blocks(
        self,
        state_dict: Dict[str, torch.Tensor],
        layer_order: List[str]
    ) -> List[TransformerBlock]:
        """
        Partition model parameters into transformer blocks.
        
        A transformer block is the atomic unit of streaming. For LLaMA/Mistral:
        - model.layers.N.* → one block
        - model.embed_tokens.* → one block
        - model.norm.* → one block
        - lm_head.* → one block
        
        Args:
            state_dict: Model state dict
            layer_order: Ordered list of parameter names
            
        Returns:
            List of TransformerBlock objects in execution order
        """
        from collections import defaultdict
        
        # Group parameters by block prefix
        block_params = defaultdict(list)
        
        for param_name in layer_order:
            if param_name not in state_dict:
                continue
            
            # Detect block boundary
            # Pattern: model.layers.N.* → block "model.layers.N"
            parts = param_name.split('.')
            
            if 'layers' in parts:
                # Find the layer number
                try:
                    layer_idx = parts.index('layers')
                    if layer_idx + 1 < len(parts):
                        # Block name is up to and including the layer number
                        block_name = '.'.join(parts[:layer_idx + 2])
                    else:
                        # Fallback: treat as single-param block
                        block_name = param_name
                except (ValueError, IndexError):
                    # Fallback: treat as single-param block
                    block_name = param_name
            else:
                # Non-layer params (embeddings, norm, lm_head) are single-param blocks
                block_name = '.'.join(parts[:-1]) if len(parts) > 1 else param_name
            
            block_params[block_name].append(param_name)
        
        # Convert to TransformerBlock objects.
        # IMPORTANT: assign block_idx in EXECUTION order (first appearance in
        # layer_order == state_dict == module execution order), NOT lexicographic
        # order. sorted() would place "...layers.10" before "...layers.2", so the
        # streamed-block prefetch pipeline (which assumes blocks execute in
        # increasing block_idx within a forward pass) would mis-prefetch and fall
        # back to slow synchronous loads. block_params is a defaultdict populated
        # by iterating layer_order, so its insertion order already IS execution
        # order.
        blocks = []
        for block_idx, (block_name, param_names) in enumerate(block_params.items()):
            # Calculate total size
            total_bytes = sum(
                state_dict[name].numel() * state_dict[name].element_size()
                for name in param_names if name in state_dict
            )
            
            block = TransformerBlock(
                block_idx=block_idx,
                block_name=block_name,
                param_names=param_names,
                total_bytes=total_bytes,
                is_resident=True,  # Will be updated during registration
                host_buffer=None,
                param_offsets={}
            )
            blocks.append(block)
        
        logger.info(f"Partitioned model into {len(blocks)} transformer blocks")
        for i, block in enumerate(blocks[:5]):  # Show first 5
            logger.debug(
                f"  Block {i}: {block.block_name} "
                f"({len(block.param_names)} params, {block.total_bytes / 1024**2:.1f}MB)"
            )
        if len(blocks) > 5:
            logger.debug(f"  ... and {len(blocks) - 5} more blocks")
        
        return blocks
    
    def _register_fully_resident(
        self,
        model_id: str,
        state_dict: Dict[str, torch.Tensor],
        layer_order: List[str],
        total_bytes: int
    ) -> ModelRegistration:
        """
        Register a model that fits entirely in the ring buffer.
        
        All layers are allocated as resident with fixed offsets.
        """
        registration = ModelRegistration(model_id=model_id)

        # Pre-compute the ALIGNED footprint of this model so we can reserve one
        # contiguous, non-overlapping region up front. Per-layer "skip-end" wrapping
        # to offset 0 (the previous behaviour) could reset the write cursor into a
        # region still owned by another RESIDENT model and silently overwrite it
        # (WS-1h hazard #1). Routing the whole model through the free-space map makes
        # a wrap impossible-by-construction: layers are laid out contiguously inside
        # a single reserved region, or registration fails cleanly.
        footprint = 0
        for layer_name in layer_order:
            if layer_name not in state_dict:
                continue
            tensor = state_dict[layer_name]
            footprint = self._align_up(footprint) + tensor.numel() * tensor.element_size()

        start_offset = self._find_free_offset(footprint)
        current_offset = start_offset

        for layer_idx, layer_name in enumerate(layer_order):
            if layer_name not in state_dict:
                logger.warning(f"Layer {layer_name} not in state_dict, skipping")
                continue

            tensor = state_dict[layer_name]
            layer_bytes = tensor.numel() * tensor.element_size()

            # Align every layer offset so buffer[off:...].view(dtype) always has an
            # element_size-aligned storage offset for any dtype (WS-1h hazard #4).
            current_offset = self._align_up(current_offset)

            # Allocate this layer as resident
            allocation = LayerAllocation(
                layer_name=layer_name,
                layer_idx=layer_idx,
                offset=current_offset,
                size_bytes=layer_bytes,
                dtype=tensor.dtype,
                shape=tuple(tensor.shape),
                is_resident=True,
                slot_id=None
            )
            registration.layer_allocations[layer_name] = allocation
            registration.layer_names.append(layer_name)
            registration.resident_layers.add(layer_name)
            
            # Pre-create GPU events for this layer (only on CUDA devices)
            if self.device.type == 'cuda':
                registration.layer_ready_events[layer_idx] = torch.cuda.Event()
                registration.layer_done_events[layer_idx] = torch.cuda.Event()
            
            current_offset += layer_bytes

        # total_bytes reflects the ALIGNED footprint actually occupied in the buffer,
        # not just the raw sum of tensor sizes, so space accounting / can_fit_model /
        # defrag all agree with the real on-buffer layout (WS-1h hazard #4).
        registration.total_bytes = current_offset - start_offset
        registration.resident_bytes = registration.total_bytes
        registration.streamed_bytes = 0

        # Track buffer allocation range
        registration.buffer_start_offset = start_offset
        registration.buffer_end_offset = current_offset

        # Update global allocation offset
        self._global_allocation_offset = current_offset
        
        # Copy all weights to ring buffer
        logger.info(f"Copying weights to ring buffer...")
        weights_copied = 0
        for layer_name in registration.resident_layers:
            allocation = registration.layer_allocations[layer_name]
            tensor = state_dict[layer_name]
            
            ring_view = self.buffer[
                allocation.offset : allocation.end_offset()
            ].view(allocation.dtype).view(allocation.shape)
            ring_view.copy_(tensor)
            weights_copied += 1
        
        logger.info(f"✅ Copied {weights_copied} weight tensors to ring buffer")
        
        # Build module→params mapping for hooks
        self._build_module_to_params_mapping(registration)
        
        # Store registration
        self.registrations[model_id] = registration
        self.active_model_id = model_id
        self.stats['models_registered'] += 1
        
        logger.info(
            f"✅ Registered model {model_id} in ring buffer: "
            f"{len(registration.layer_allocations)} layers, "
            f"{total_bytes / 1024**3:.1f}GB total (fully resident)"
        )
        
        return registration

    def _exact_resident_aliases(self, state_dict, layer_order, blocks=None):
        """Return exact input-view aliases, never pointer/equality guesses.

        Numbered layers remain exchangeable units. Cross-block aliasing involving
        one of them would make the tail exchange change physical footprint, so
        this bounded policy refuses it before any ring writes. Aliases within a
        block and between non-layer blocks (e.g. embedding/output) are supported.
        """
        if self.resident_aliases == "separate":
            return {}
        seen, aliases = {}, {}
        for name in layer_order:
            if name not in state_dict:
                continue
            tensor = state_dict[name]
            if tensor.layout != torch.strided or tensor.device.type == "meta":
                raise ValueError("exact resident aliases require materialized strided tensors")
            if tensor.is_conj() or tensor.is_neg():
                raise ValueError("exact resident aliases do not support conjugate/negative view bits")
            key = (tensor.device, tensor.untyped_storage()._cdata,
                   tensor.storage_offset(), tensor.dtype, tuple(tensor.shape),
                   tuple(tensor.stride()))
            canonical = seen.setdefault(key, name)
            if canonical != name:
                aliases[name] = canonical
        if aliases:
            blocks = blocks or self._partition_into_blocks(state_dict, layer_order)
            by_name = {name: block.block_name for block in blocks for name in block.param_names}
            numbered = lambda name: re.fullmatch(r"(.*\.)?layers\.\d+", name) is not None
            for name, canonical in aliases.items():
                if (by_name[name] != by_name[canonical]
                        and (numbered(by_name[name]) or numbered(by_name[canonical]))):
                    raise ValueError("exact resident aliases do not support cross-numbered-layer aliases")
        return aliases

    def _alias_resident_block_indices(self, blocks, state_dict, budget, aliases):
        """Credit sharing during selection, not merely after resident packing."""
        def append(block, offset, present):
            present = set(present)
            for name in block.param_names:
                identity = aliases.get(name, name)
                if identity not in present:
                    tensor = state_dict[name]
                    offset = self._align_up(offset) + tensor.numel() * tensor.element_size()
                    present.add(identity)
            return self._align_up(offset), present

        selected, present, offset, footprints = set(), set(), 0, {}
        for block in blocks:
            footprints[block.block_idx] = append(block, 0, set())[0]
            end, candidate = append(block, offset, present)
            if end <= budget:
                selected.add(block.block_idx)
                offset, present = end, candidate
        if self.residency_policy == "registration":
            return selected
        layers = []
        for block in blocks:
            match = re.fullmatch(r"(.*\.)?layers\.(\d+)", block.block_name)
            if match:
                layers.append((match[1], int(match[2]), block))
        if (not layers or len({prefix for prefix, _, _ in layers}) != 1
                or len({i for _, i, _ in layers}) != len(layers)
                or len({(footprints[b.block_idx], b.total_bytes) for _, _, b in layers}) != 1):
            raise ValueError("tail_layers requires one equal-footprint numbered layer family")
        layer_ids = {b.block_idx for _, _, b in layers}
        count = len(selected & layer_ids)
        tail = sorted(layers, key=lambda item: item[1], reverse=True)[:count]
        result = (selected - layer_ids) | {b.block_idx for _, _, b in tail}
        end, present = 0, set()
        for block in blocks:
            if block.block_idx in result:
                end, present = append(block, end, present)
        if end != offset:
            raise RuntimeError("tail_layers changed resident footprint")
        return result
    
    def _resident_block_indices(self, blocks, state_dict, budget):
        """Preserve first-fit footprint; optionally exchange equal-size layers.

        Static PoC, not online demand inference. Non-layer decisions, execution
        indices and staging capacity are unchanged. Unknown or heterogeneous
        layer families refuse before any weights are copied or bound.
        """
        if self.resident_aliases == "exact":
            aliases = self._exact_resident_aliases(
                state_dict, [name for block in blocks for name in block.param_names], blocks)
            return self._alias_resident_block_indices(blocks, state_dict, budget, aliases)
        selected, footprints, offset = set(), {}, 0
        for block in blocks:
            end = 0
            for name in block.param_names:
                tensor = state_dict[name]
                end = self._align_up(end) + tensor.numel() * tensor.element_size()
            footprint = self._align_up(end)
            footprints[block.block_idx] = footprint
            if offset + footprint <= budget:
                selected.add(block.block_idx)
                offset += footprint
        if self.residency_policy == "registration":
            return selected
        layers = []
        for block in blocks:
            match = re.fullmatch(r"(.*\.)?layers\.(\d+)", block.block_name)
            if match:
                layers.append((match[1], int(match[2]), block))
        if (not layers or len({prefix for prefix, _, _ in layers}) != 1
                or len({i for _, i, _ in layers}) != len(layers)
                or len({(footprints[b.block_idx], b.total_bytes) for _, _, b in layers}) != 1):
            raise ValueError("tail_layers requires one equal-footprint numbered layer family")
        layer_ids = {b.block_idx for _, _, b in layers}
        count = len(selected & layer_ids)
        tail = sorted(layers, key=lambda item: item[1], reverse=True)[:count]
        result = (selected - layer_ids) | {b.block_idx for _, _, b in tail}
        if sum(footprints[i] for i in result) != offset:
            raise RuntimeError("tail_layers changed resident footprint")
        return result

    def _register_with_fractional_residency(
        self,
        model_id: str,
        state_dict: Dict[str, torch.Tensor],
        layer_order: List[str],
        total_bytes: int
    ) -> ModelRegistration:
        """
        Register a model with fractional residency (model > buffer capacity).
        
        Uses BLOCK-GRANULARITY streaming: entire transformer blocks are the
        atomic unit, not individual parameters.
        
        Partitions blocks into:
        - Resident blocks: permanently in buffer
        - Streamed blocks: kept on CPU, streamed to reusable slots on demand
        """
        registration = ModelRegistration(model_id=model_id)
        
        logger.info(
            f"⚠️  Model {model_id} ({total_bytes / 1024**3:.1f}GB) exceeds "
            f"ring buffer capacity ({self.capacity_bytes / 1024**3:.1f}GB). "
            f"Using block-granularity fractional residency..."
        )
        
        # Phase 1: Partition model into transformer blocks
        source_normalization = {}
        blocks = self._partition_into_blocks(state_dict, layer_order)
        registration.blocks = blocks
        aliases = self._exact_resident_aliases(state_dict, layer_order, blocks)
        
        # The copy path copies exactly block.total_bytes; the slot contains no
        # other metadata. Align BEFORE budgeting, not after selecting residents.
        max_block_size = max(block.total_bytes for block in blocks)
        slot_capacity = self._align_up(
            int(max_block_size * 1.1) if self.slot_sizing == "legacy"
            else max_block_size
        )
        num_slots = min(self.requested_streaming_slots,
                        self.capacity_bytes // slot_capacity)
        if not num_slots:
            raise RuntimeError(
                f"ring capacity {self.capacity_bytes} bytes cannot hold a single "
                f"{slot_capacity}-byte streaming slot for model {model_id!r}"
            )
        streaming_reserve = slot_capacity * num_slots
        
        resident_budget = self.capacity_bytes - streaming_reserve
        resident_indices = self._resident_block_indices(blocks, state_dict, resident_budget)
        if self.resident_aliases == "exact" and len(resident_indices) == len(blocks):
            raise ValueError("exact resident aliases require at least one streamed block")
        current_offset = 0
        resident_bytes = 0
        resident_unique_bytes = 0
        resident_canonicals = {}
        
        logger.info(
            f"  Ring buffer allocation:"
        )
        logger.info(
            f"    Resident budget: {resident_budget / 1024**3:.1f}GB"
        )
        logger.info(
            f"    Streaming reserve: {streaming_reserve / 1024**3:.1f}GB ({num_slots} slots × {slot_capacity / 1024**2:.1f}MB)"
        )
        
        # Phase 2: Partition blocks into resident vs streamed
        for block in blocks:
            # Budget the actual aligned footprint, not only parameter bytes.
            # Otherwise resident padding can steal the last staging slot.
            candidate_end = current_offset
            candidate_names = set(resident_canonicals)
            for param_name in block.param_names:
                identity = aliases.get(param_name, param_name)
                if identity in candidate_names:
                    continue
                tensor = state_dict[param_name]
                candidate_end = (self._align_up(candidate_end)
                                 + tensor.numel() * tensor.element_size())
                candidate_names.add(identity)
            if block.block_idx in resident_indices:
                if self._align_up(candidate_end) > resident_budget:
                    raise RuntimeError("selected resident layout exceeds its budget")
                # This block is resident
                block.is_resident = True
                
                # Allocate all params in this block
                for param_name in block.param_names:
                    if param_name not in state_dict:
                        continue
                    
                    tensor = state_dict[param_name]
                    param_bytes = tensor.numel() * tensor.element_size()

                    # Align so the ring_view .view(dtype) below is valid for any
                    # dtype mix in this block (WS-1h hazard #4).
                    identity = aliases.get(param_name, param_name)
                    canonical = resident_canonicals.get(identity)
                    if canonical is None:
                        current_offset = self._align_up(current_offset)
                        allocation_offset = current_offset
                        resident_canonicals[identity] = param_name
                    else:
                        allocation_offset = registration.layer_allocations[canonical].offset
                        registration.resident_alias_map[param_name] = canonical

                    allocation = LayerAllocation(
                        layer_name=param_name,
                        layer_idx=len(registration.layer_names),
                        offset=allocation_offset,
                        size_bytes=param_bytes,
                        dtype=tensor.dtype,
                        shape=tuple(tensor.shape),
                        is_resident=True,
                        slot_id=None
                    )
                    registration.layer_allocations[param_name] = allocation
                    registration.layer_names.append(param_name)
                    registration.resident_layers.add(param_name)
                    if canonical is None:
                        current_offset += param_bytes
                        resident_unique_bytes += param_bytes
                
                resident_bytes += block.total_bytes
            else:
                # This block must be streamed
                block.is_resident = False
                
                # Concatenate all params in this block into one pinned buffer
                block_tensors = []
                block_sources = {}
                normalization_leases = []
                param_offset = 0
                block.param_offsets = {}
                
                for param_name in block.param_names:
                    if param_name not in state_dict:
                        continue
                    
                    tensor = state_dict[param_name]
                    param_bytes = tensor.numel() * tensor.element_size()
                    
                    # Track param location within block buffer
                    block.param_offsets[param_name] = (param_offset, param_offset + param_bytes)
                    param_offset += param_bytes
                    
                    # Record device normalization BEFORE replacing the source.
                    # A view of an anonymous CPU copy is still anonymous backing.
                    origin_device = str(tensor.device)
                    device_copy_bytes = 0
                    normalization_lease = None
                    if tensor.device.type != 'cpu' or not tensor.is_contiguous():
                        from .host_memory import get_host_memory_budget
                        normalization_lease = get_host_memory_budget().reserve(
                            f'ring-normalization:{model_id}:{param_name}',
                            'source_normalization', param_bytes)
                        normalization_leases.append(normalization_lease)
                    if tensor.device.type != 'cpu':
                        # Produce one contiguous CPU destination; a subsequent
                        # flatten must not allocate a second temporary copy.
                        tensor = tensor.to('cpu', memory_format=torch.contiguous_format)
                        device_copy_bytes = param_bytes
                    flattened = tensor.contiguous().view(-1)
                    if normalization_lease is not None:
                        normalization_lease.commit([flattened])
                    is_view = (flattened.untyped_storage().data_ptr()
                               == tensor.untyped_storage().data_ptr())
                    source_normalization[param_name] = dict(
                        input_device=origin_device,
                        device_to_host_copy_bytes=device_copy_bytes,
                        flatten_view_bytes=param_bytes if is_view else 0,
                        flatten_copy_bytes=0 if is_view else param_bytes,
                    )
                    block_tensors.append(flattened)
                    # Keyed HERE, next to the span it belongs to. Pairing this
                    # by position after the fact would be silently wrong the
                    # moment the two collections diverge, and a swap between two
                    # equal-sized parameters -- q_proj and o_proj are both
                    # 8192x8192 on Llama -- passes every length check.
                    block_sources[param_name] = flattened
                    
                    # Create allocation (no fixed offset, will use slot)
                    allocation = LayerAllocation(
                        layer_name=param_name,
                        layer_idx=len(registration.layer_names),
                        offset=-1,  # No fixed offset
                        size_bytes=param_bytes,
                        dtype=tensor.dtype,
                        shape=tuple(tensor.shape),
                        is_resident=False,
                        slot_id=None
                    )
                    registration.layer_allocations[param_name] = allocation
                    registration.layer_names.append(param_name)
                    registration.streamed_layers.append(param_name)
                
                if block_tensors and self.host_backing == "bounded":
                    # Retain source storage owners through staging/DMA. No torch.cat (which materialises
                    # the block in anonymous memory) and no pin_memory (which
                    # copies it again). Source mapping/reclaimability is observed
                    # separately and never inferred from this policy. The streamer
                    # assembles each block into a bounded pinned staging buffer
                    # at transfer time instead.
                    block.host_sources = block_sources
                    from .host_memory import get_host_memory_budget
                    block.host_lease = get_host_memory_budget().retain(
                        f'ring:{model_id}:{block.block_name}', 'stream_sources', block_sources.values())
                elif block_tensors:
                    # Fill ONE destination directly from the verified source
                    # slices. `torch.cat` followed by `.pin_memory()` copies the
                    # whole block twice -- once into a pageable buffer, once
                    # into the pinned one -- and holds both at the same time.
                    # Measured on a 1.59 GiB Llama-2-70B layer: 0.915 s against
                    # 0.279 s, byte-identical, and one fewer transient copy of
                    # the block. Allocating with pin_memory=True matters for the
                    # same reason: `.pin_memory()` on an existing tensor is
                    # itself a copy.
                    pinned = self.device.type == 'cuda'
                    from .host_memory import get_host_memory_budget
                    lease = get_host_memory_budget().reserve(
                        f'ring:{model_id}:{block.block_name}', 'pinned_weights', block.total_bytes)
                    buffer = torch.empty(block.total_bytes, dtype=torch.uint8,
                                         pin_memory=pinned)
                    for name, (start, end) in block.param_offsets.items():
                        buffer[start:end].copy_(
                            block_sources[name].view(torch.uint8))
                    block.host_buffer = buffer
                    block.host_lease = lease.commit([buffer])
                # Ownership has transferred to bounded source leases or the
                # completed pinned destination. Drop temporary tensor refs
                # before releasing their normalization reservations.
                block_tensors = []
                block_sources = None
                flattened = tensor = None
                for normalization_lease in normalization_leases:
                    normalization_lease.release()
            
            # Pre-create GPU events for this block
            if self.device.type == 'cuda':
                registration.layer_ready_events[block.block_idx] = torch.cuda.Event()
                registration.layer_done_events[block.block_idx] = torch.cuda.Event()
        
        registration.total_bytes = total_bytes
        registration.resident_bytes = resident_bytes
        registration.streamed_bytes = total_bytes - resident_bytes
        
        # Track buffer allocation range (only resident portion)
        registration.buffer_start_offset = 0
        registration.buffer_end_offset = current_offset
        
        # Count resident and streamed blocks
        resident_blocks = [b for b in blocks if b.is_resident]
        streamed_blocks = [b for b in blocks if not b.is_resident]
        
        resident_footprint = self._align_up(current_offset)
        # Phase 3: Allocate the planned, aligned streaming slot pool.
        if streamed_blocks:
            # Slots are viewed as typed tensors at bind time (uint8 -> fp16/bf16),
            # and torch refuses a view whose storage_offset is not divisible by the
            # element size. current_offset here is wherever the resident packing
            # happened to end, so it is only accidentally aligned; slot_capacity
            # is likewise a raw division. Align both, or a resident split landing
            # on an odd byte makes every bind fail with "storage_offset() must be
            # divisible by 2". RING_ALIGNMENT existed for exactly this and was
            # simply not applied on this path.
            current_offset = self._align_up(current_offset)
            slot_capacity = self._align_up(slot_capacity)
            for slot_id in range(num_slots):
                if current_offset + slot_capacity > self.capacity_bytes:
                    raise RuntimeError(
                        "ring layout exceeded its planned capacity: "
                        f"slot {slot_id} of {num_slots} does not fit"
                    )
                
                slot = StreamingSlot(
                    slot_id=slot_id,
                    offset=current_offset,
                    capacity_bytes=slot_capacity,
                    current_block_idx=None,
                    ready_event=torch.cuda.Event() if self.device.type == 'cuda' else None,
                    done_event=torch.cuda.Event() if self.device.type == 'cuda' else None
                )
                registration.streaming_slots.append(slot)
                current_offset += slot_capacity
            
            logger.info(
                f"  Allocated {len(registration.streaming_slots)} streaming slots "
                f"({slot_capacity / 1024**2:.1f}MB each)"
            )
            if not registration.streaming_slots:
                # A registration that needs streaming but got zero slots cannot
                # stream anything. Every prefetch then fails ("No streaming slots
                # available"), the modules keep their original resident tensors,
                # and the forward returns bit-exact correct output -- so the ring
                # reports streaming, measures resident-speed decode, and nothing
                # anywhere says otherwise. That is the exact failure
                # attach_ring_streaming was written to stop ("streamed nothing,
                # and held the whole model resident"), reachable again through a
                # ring too small to hold one slot. Refuse instead.
                raise RuntimeError(
                    f"ring capacity {self.capacity_bytes / 1024**3:.3f} GB cannot "
                    f"hold a single {slot_capacity / 1024**2:.1f}MB streaming slot "
                    f"for model {model_id!r}: {len(streamed_blocks)} of "
                    f"{len(blocks)} blocks need streaming and 0 slots fit "
                    f"(resident weights already consumed {current_offset} bytes). "
                    "Raise the ring capacity or keep this model resident; a "
                    "zero-slot ring cannot stream and must not report that it did."
                )
        
        # Phase 4: Copy resident weights to ring buffer
        logger.info(f"Copying resident weights to ring buffer...")
        weights_copied = 0
        for layer_name in registration.resident_layers:
            if layer_name in registration.resident_alias_map:
                continue
            allocation = registration.layer_allocations[layer_name]
            tensor = state_dict[layer_name]
            
            ring_view = self.buffer[
                allocation.offset : allocation.end_offset()
            ].view(allocation.dtype).view(allocation.shape)
            ring_view.copy_(tensor)
            weights_copied += 1
        
        logger.info(f"✅ Copied {weights_copied} resident weight tensors to ring buffer")
        
        # Phase 5: Build module→params mapping for hooks (legacy compatibility)
        self._build_module_to_params_mapping(registration)
        
        # Store registration
        self.registrations[model_id] = registration
        self.active_model_id = model_id
        self.stats['models_registered'] += 1
        
        logger.info(
            f"✅ Registered model {model_id} with block-granularity fractional residency:"
        )
        logger.info(
            f"   Total blocks: {len(blocks)}"
        )
        logger.info(
            f"   Resident blocks: {len(resident_blocks)} "
            f"({resident_bytes / 1024**3:.1f}GB, {resident_bytes / total_bytes * 100:.1f}%)"
        )
        logger.info(
            f"   Streamed blocks: {len(streamed_blocks)} "
            f"({registration.streamed_bytes / 1024**3:.1f}GB, {registration.streamed_bytes / total_bytes * 100:.1f}%)"
        )
        logger.info(
            f"   Streaming slots: {len(registration.streaming_slots)} × {slot_capacity / 1024**2:.1f}MB"
        )
        # Machine-readable byte ledger: reserved storage is not live weight
        # payload, and neither is a measured CUDA copy rate.
        from .host_source_provenance import describe_host_sources
        from .host_memory import get_host_memory_budget
        retained_sources = {}
        for block in blocks:
            retained_sources.update(block.host_sources)
            if block.host_buffer is not None:
                retained_sources[block.block_name + '::__packed_backing__'] = block.host_buffer
        provenance = describe_host_sources(
            retained_sources, source_normalization,
            additional_copy_bytes=sum(b.host_buffer.numel() for b in blocks
                                      if b.host_buffer is not None),
        )
        registration.streaming_layout = {
            "residency_policy": self.residency_policy,
            "resident_aliases": self.resident_aliases,
            "resident_alias_map": dict(registration.resident_alias_map),
            "slot_sizing": self.slot_sizing,
            "requested_slots": self.requested_streaming_slots,
            "allocated_slots": len(registration.streaming_slots),
            "capacity_bytes": self.capacity_bytes,
            "resident_weight_bytes": resident_bytes,
            "resident_unique_weight_bytes": resident_unique_bytes,
            "resident_alias_saved_bytes": resident_bytes - resident_unique_bytes,
            "resident_footprint_bytes": resident_footprint,
            "streamed_weight_bytes_per_pass": registration.streamed_bytes,
            "slot_capacity_bytes": slot_capacity,
            "staging_bytes": len(registration.streaming_slots) * slot_capacity,
            "unused_bytes": self.capacity_bytes - current_offset,
            # Host cost of this placement, which the device-side ledger above
            # does not show. Under "pinned" this tracks the streamed payload;
            # under "bounded" it is the fixed staging pool instead.
            "host_backing_policy": self.host_backing,
            "pinned_host_bytes": sum(
                b.host_buffer.numel() for b in blocks
                if getattr(b, "host_buffer", None) is not None
                and b.host_buffer.is_pinned()),
            "host_source_bytes": sum(
                sum(t.numel() * t.element_size() for t in b.host_sources.values())
                for b in blocks if b.host_sources),
            # Compatibility counters measure flattening only, including
            # temporary sources in pinned mode. They never prove file backing.
            "host_source_view_bytes": provenance['flatten_view_bytes'],
            "host_source_copied_bytes": provenance['flatten_copy_bytes'],
            "host_source_provenance": provenance,
            "host_payload_budget": get_host_memory_budget().snapshot(),
        }
        logger.info("RING_LAYOUT=%s", json.dumps(registration.streaming_layout,
                                               sort_keys=True))
        
        return registration
    
    def _build_module_to_params_mapping(self, registration: ModelRegistration) -> None:
        """
        Build mapping from module names to parameter names.
        
        Hooks operate on modules (e.g., "model.layers.32.mlp"),
        but allocations are keyed by parameter names (e.g., "model.layers.32.mlp.gate_proj.weight").
        This mapping allows hooks to find all parameters belonging to a module and its children.
        
        We build mappings at ALL hierarchy levels, so:
        - "model.layers.32.mlp.gate_proj" → [gate_proj.weight, gate_proj.bias]
        - "model.layers.32.mlp" → [gate_proj.weight, up_proj.weight, down_proj.weight, ...]
        - "model.layers.32" → [all params in layer 32]
        """
        from collections import defaultdict
        module_to_params = defaultdict(list)
        
        for param_name in registration.layer_names:
            # Add mapping at all hierarchy levels
            # e.g., "model.layers.32.mlp.gate_proj.weight" maps to:
            # - "model.layers.32.mlp.gate_proj"
            # - "model.layers.32.mlp"
            # - "model.layers.32"
            # - "model.layers"
            # - "model"
            parts = param_name.split('.')
            
            # Build all prefixes (excluding the full param name and empty prefix)
            for i in range(len(parts) - 1, 0, -1):
                module_name = '.'.join(parts[:i])
                module_to_params[module_name].append(param_name)
        
        registration.module_to_params = dict(module_to_params)
    
    def allocate_view(
        self,
        param_name: str,
        shape: Tuple,
        dtype: torch.dtype,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Allocate a contiguous view in the ring buffer for a parameter.
        
        Used for GPU-resident model loading where parameters are ring buffer views
        from initialization, not redirected afterwards.
        
        Args:
            param_name: Parameter name (for tracking)
            shape: Parameter shape
            dtype: Parameter dtype
            device: Target device (defaults to ring buffer's device)
            
        Returns:
            Tensor view that can be used as a model parameter
        """
        if device is None:
            device = self.device
        
        # Calculate required bytes
        import math
        num_elements = math.prod(shape)
        element_size = torch.empty(0, dtype=dtype).element_size()
        bytes_needed = num_elements * element_size
        
        # Allocate in ring buffer (simple linear allocation for now)
        with self.lock:
            if not hasattr(self, '_allocation_offset'):
                self._allocation_offset = 0

            # Align so byte_view.view(dtype) below is valid for any dtype (WS-1h #4).
            offset = self._align_up(self._allocation_offset)

            # Check if fits
            if offset + bytes_needed > self.capacity_bytes:
                raise RuntimeError(
                    f"Ring buffer full: Cannot allocate {param_name} ({bytes_needed / 1024**3:.2f}GB). "
                    f"Capacity: {self.capacity_bytes / 1024**3:.1f}GB, "
                    f"Available: {(self.capacity_bytes - offset) / 1024**3:.2f}GB"
                )
            
            # Create view
            byte_view = self.buffer[offset:offset + bytes_needed]
            typed_view = byte_view.view(dtype)
            param_view = typed_view[:num_elements].view(shape)
            
            # Track allocation
            self._allocation_offset = offset + bytes_needed
            
            logger.debug(
                f"Allocated {param_name}: {shape} {dtype} at offset {offset / 1024**2:.1f}MB "
                f"(total: {self._allocation_offset / 1024**3:.2f}GB / {self.capacity_bytes / 1024**3:.1f}GB)"
            )
            
            return param_view
    
    def set_tied_weights(self, model_id: str, tied_weights: Dict[str, str]) -> None:
        """
        Register tied weight mappings for a model.
        
        Tied weights occur when multiple parameters share the same underlying tensor
        (e.g., lm_head.weight = transformer.wte.weight in GPT-2).
        
        Args:
            model_id: Model identifier
            tied_weights: Dict mapping alias parameter names to canonical names
        """
        with self.lock:
            if model_id not in self.registrations:
                raise ValueError(f"Model {model_id} not registered")
            
            registration = self.registrations[model_id]
            registration.tied_weights = tied_weights
            
            logger.debug(f"Registered {len(tied_weights)} tied weight(s) for model {model_id}")
    
    def get_layer_view(
        self,
        model_id: str,
        layer_name: str
    ) -> torch.Tensor:
        """
        Get a tensor view for a layer's weights in the ring buffer.
        
        This view points into the ring buffer at the pre-computed offset.
        Does NOT copy data - you must load weights using load_layer_weights().
        
        Handles tied weights by resolving aliases to canonical parameter names.
        
        Args:
            model_id: Model identifier
            layer_name: Layer name from state dict (may be an alias for tied weights)
        
        Returns:
            Tensor view into ring buffer with correct shape/dtype
        """
        # Minimize critical section: only lock for dict access, not view creation
        with self.lock:
            if model_id not in self.registrations:
                raise ValueError(f"Model {model_id} not registered")
            
            registration = self.registrations[model_id]
            
            # Resolve aliases for tied weights
            canonical_layer_name = registration.tied_weights.get(layer_name, layer_name)
            
            if canonical_layer_name not in registration.layer_allocations:
                raise ValueError(f"Layer {layer_name} (canonical: {canonical_layer_name}) not found in model {model_id}")
            
            alloc = registration.layer_allocations[canonical_layer_name]
            # Copy allocation data before releasing lock
            offset = alloc.offset
            size_bytes = alloc.size_bytes
            dtype = alloc.dtype
            shape = alloc.shape
            buffer_ref = self.buffer  # Get reference while holding lock
        
        # Create view OUTSIDE lock (view creation is fast but no need to hold lock)
        start_byte = offset
        end_byte = start_byte + size_bytes
        byte_view = buffer_ref[start_byte:end_byte]
        
        # Convert bytes to desired dtype
        element_size = torch.empty(0, dtype=dtype).element_size()
        num_elements = size_bytes // element_size
        typed_view = byte_view.view(dtype)
        
        # Reshape to layer shape
        return typed_view[:num_elements].view(shape)
    
    def load_layer_weights(
        self,
        model_id: str,
        layer_name: str,
        weights: torch.Tensor,
        stream: Optional[torch.cuda.Stream] = None
    ) -> int:
        """
        Load weights for a single layer into the ring buffer.
        
        This is typically called from the weight prefetcher during inference.
        
        Args:
            model_id: Model identifier
            layer_name: Layer name
            weights: Tensor with weights (MUST be on CPU for async transfer)
            stream: CUDA stream for async copy (if None, uses current stream)
        
        Returns:
            Offset where weights were written
        """
        view = self.get_layer_view(model_id, layer_name)
        
        # Weights must be on CPU. If on GPU, raise error (caller should handle CPU placement)
        if weights.device.type == 'cuda':
            raise RuntimeError(
                f"Weights for {layer_name} must be on CPU for async transfer. "
                f"Got device: {weights.device}. Move weights to CPU before calling load_layer_weights."
            )
        
        # Pin memory if not already pinned (this is fast if already pinned)
        if not weights.is_pinned():
            try:
                weights = weights.pin_memory()
            except RuntimeError:
                logger.warning(f"Could not pin memory for {layer_name}, transfer may be slower")
        
        # Async copy to GPU
        if stream is not None:
            with torch.cuda.stream(stream):
                view.copy_(weights, non_blocking=True)
        else:
            view.copy_(weights, non_blocking=True)
        
        # Get allocation info for event
        with self.lock:
            registration = self.registrations[model_id]
            alloc = registration.layer_allocations[layer_name]
            layer_idx = alloc.layer_idx
        
        self.stats['total_writes'] += 1
        self.stats['bytes_transferred'] += weights.numel() * weights.element_size()
        
        return alloc.offset
    
    def get_ready_event(self, model_id: str, layer_idx: int) -> Optional[torch.cuda.Event]:
        """Get the event signaling weights for a layer are ready. Returns None on CPU."""
        if self.device.type != 'cuda':
            return None
        with self.lock:
            if model_id not in self.registrations:
                raise ValueError(f"Model {model_id} not registered")
            return self.registrations[model_id].layer_ready_events.get(layer_idx)
    
    def get_done_event(self, model_id: str, layer_idx: int) -> Optional[torch.cuda.Event]:
        """Get the event signaling computation for a layer is complete. Returns None on CPU."""
        if self.device.type != 'cuda':
            return None
        with self.lock:
            if model_id not in self.registrations:
                raise ValueError(f"Model {model_id} not registered")
            return self.registrations[model_id].layer_done_events.get(layer_idx)
    
    def record_ready(self, model_id: str, layer_idx: int, stream: torch.cuda.Stream) -> None:
        """Record that weights for a layer are ready in the given stream. No-op on CPU."""
        event = self.get_ready_event(model_id, layer_idx)
        if event is not None and stream is not None:
            event.record(stream)
    
    def record_done(self, model_id: str, layer_idx: int, stream: torch.cuda.Stream) -> None:
        """Record that computation for a layer is done in the given stream. No-op on CPU."""
        event = self.get_done_event(model_id, layer_idx)
        if event is not None and stream is not None:
            event.record(stream)
    
    def get_stats(self) -> Dict:
        """Get ring buffer statistics."""
        with self.lock:
            return {
                **self.stats,
                'capacity_gb': self.capacity_bytes / 1024**3,
                'active_model': self.active_model_id,
            }
    
    def clear(self) -> None:
        """Clear all registrations and reset buffer."""
        with self.lock:
            self._assert_relocation_unbound()
            self.registrations.clear()
            self.active_model_id = None
            self._global_allocation_offset = 0
            # Reset stats
            self.stats['buffer_wraps'] = 0
            self.stats['total_writes'] = 0
            self.stats['bytes_transferred'] = 0
            logger.info("✅ Ring buffer cleared")
    
    # ============================================================================
    # MULTI-MODEL SUPPORT: Eviction, Restoration, and Defragmentation
    # ============================================================================
    
    def is_model_resident(self, model_id: str) -> bool:
        """Check if model is currently resident in GPU buffer."""
        with self.lock:
            if model_id not in self.registrations:
                return False
            return self.registrations[model_id].state == ModelState.RESIDENT
    
    def get_resident_models(self) -> List[str]:
        """Get list of resident model IDs."""
        with self.lock:
            return [
                model_id for model_id, reg in self.registrations.items()
                if reg.state == ModelState.RESIDENT
            ]
    
    def get_resident_bytes(self) -> int:
        """Get total bytes used by resident models."""
        with self.lock:
            return sum(
                reg.total_bytes for reg in self.registrations.values()
                if reg.state == ModelState.RESIDENT
            )
    
    def can_fit_model(self, model_size_bytes: int) -> bool:
        """
        Check if a model of given size can fit in buffer.
        
        Considers both total capacity and current resident models.
        Does NOT trigger defragmentation - just checks feasibility.
        
        Args:
            model_size_bytes: Size of model to fit
            
        Returns:
            True if model can fit (possibly after defragmentation)
        """
        with self.lock:
            resident_bytes = self.get_resident_bytes()
            free_bytes = self.capacity_bytes - resident_bytes
            return free_bytes >= model_size_bytes
    
    def evict_model(self, model_id: str) -> int:
        """
        Mark model as evicted and free its buffer space.
        
        This does NOT actually move weights to host - that's done by ModelWeightSwapPool.
        This just updates the ring buffer's internal state to mark the space as free.
        
        Args:
            model_id: Model to evict
            
        Returns:
            Bytes freed, or 0 if model not found/not resident
        """
        with self.lock:
            if model_id not in self.registrations:
                logger.warning(f"Cannot evict: model {model_id} not registered")
                return 0
            
            reg = self.registrations[model_id]
            if reg.streaming_layout.get("resident_aliases") == "exact":
                raise RuntimeError("exact resident aliases do not support whole-model eviction")
            
            if reg.state != ModelState.RESIDENT:
                logger.warning(
                    f"Cannot evict: model {model_id} not resident (state={reg.state})"
                )
                return 0

            self._assert_relocation_unbound(model_id)
            
            # Mark as swapped
            reg.state = ModelState.SWAPPED
            reg.swap_timestamp = time.time()
            
            bytes_freed = reg.total_bytes
            
            logger.info(
                f"Evicted model {model_id[:16]}... from ring buffer: "
                f"freed {bytes_freed / 1024**3:.1f}GB"
            )
            
            return bytes_freed

    def _assert_relocation_unbound(self, model_id=None) -> None:
        """Refuse legacy relocation beneath live module/view binding owners.

        Caller holds the ring lock. The guarded retirement protocol detaches
        owners before reclaiming; metadata-only legacy eviction cannot do that.
        Raw views obtained by standalone users still require caller exclusion.
        """
        ids = (model_id,) if model_id is not None else tuple(self.registrations)
        for key in ids:
            managers = getattr(self, '_bound_hook_managers', {}).get(key, ())
            models = getattr(self, '_bound_ring_models', {}).get(key, ())
            if any(True for _ in managers) or any(True for _ in models):
                raise RuntimeError(
                    'RING_RELOCATION_LIVE_BINDINGS: legacy relocation requires '
                    f'detached model owners ({key!r}); use guarded retirement'
                )

    def _forget_retired_registration(self, model_id, *, registration, manager):
        """Reclaim a detached registration; never equivalent to evict_model.

        Internal final commit of the service's guarded synchronous retirement.
        Disjoint resident registrations survive unchanged. Fractional models
        remain exclusive until this operation has actually detached their views.
        No compaction or relocation of another model is performed.
        """
        with self.lock:
            if self.registrations.get(model_id) is not registration:
                raise RuntimeError('RING_RETIREMENT_STALE: registration identity changed')
            owners = getattr(self, '_bound_hook_managers', {}).get(model_id)
            models = getattr(self, '_bound_ring_models', {}).get(model_id)
            if (owners is None or set(owners) != {manager}
                    or models is None or set(models) != {manager.model}
                    or not manager._retired or manager.hooks_installed):
                raise RuntimeError('RING_RETIREMENT_OWNERS: live binding owner remains')
            model = manager.model
            storage = self.buffer.untyped_storage()._cdata
            tensors = list(model.parameters()) + list(model.buffers())
            if (not getattr(model, '_djinn_ring_retired', False)
                    or any(t.device.type != 'cpu' or t.untyped_storage()._cdata == storage for t in tensors)):
                raise RuntimeError('RING_RETIREMENT_ALIAS: module still owns device/ring views')
            end = max([registration.buffer_end_offset] +
                      [slot.offset + slot.capacity_bytes for slot in registration.streaming_slots])
            reusable_bytes = end - registration.buffer_start_offset
            registration.block_to_slot.clear()
            registration.layer_to_slot.clear()
            for slot in registration.streaming_slots:
                slot.current_block_idx = None
            del self.registrations[model_id]
            del self._bound_hook_managers[model_id]
            del self._bound_ring_models[model_id]
            if self.active_model_id == model_id:
                self.active_model_id = next(iter(self.registrations), None)
            if not self.registrations:
                self._global_allocation_offset = 0
            self.stats['models_retired'] = self.stats.get('models_retired', 0) + 1
            return reusable_bytes
    
    def restore_model(
        self,
        model_id: str,
        weights: Dict[str, torch.Tensor],
        stream: Optional[torch.cuda.Stream] = None
    ) -> int:
        """
        Restore model weights to ring buffer.
        
        Allocates space in buffer and copies weights from host to GPU.
        May trigger defragmentation if needed.
        
        Includes state recovery: if restore fails mid-way, state is rolled back to SWAPPED.
        
        Args:
            model_id: Model to restore
            weights: Dict of param_name -> GPU tensor (already on GPU)
            
        Returns:
            Bytes restored, or 0 if failed
            
        Raises:
            RuntimeError: If cannot allocate space
        """
        with self.lock:
            if model_id not in self.registrations:
                logger.warning(f"Cannot restore: model {model_id} not registered")
                return 0
            
            reg = self.registrations[model_id]
            if reg.streaming_layout.get("resident_aliases") == "exact":
                raise RuntimeError("exact resident aliases do not support whole-model restore")
            
            if reg.state == ModelState.RESIDENT:
                logger.debug(f"Model {model_id} already resident")
                return 0

            self._assert_relocation_unbound(model_id)
            
            # Save original state for recovery
            original_state = reg.state
            
            # Mark as restoring
            reg.state = ModelState.RESTORING
            
            try:
                # Check if we have space
                if not self.can_fit_model(reg.total_bytes):
                    raise RuntimeError(
                        f"Cannot restore model {model_id}: insufficient space "
                        f"({reg.total_bytes / 1024**3:.1f}GB needed, "
                        f"{(self.capacity_bytes - self.get_resident_bytes()) / 1024**3:.1f}GB available)"
                    )
                
                # Allocate space (may trigger defragmentation)
                start_offset = self._align_up(self._allocate_contiguous_space(reg.total_bytes))

                # WS-1h hazard #3: the region we are about to overwrite (a reused
                # offset returned by _allocate_contiguous_space, possibly after
                # defrag) may still be read by in-flight compute kernels holding
                # earlier layer views. Overwriting it before those kernels finish is
                # a write-after-read across streams (racecheck/synccheck hazard) that
                # silently corrupts live weights. Drain before reuse: the caller's
                # stream if supplied, otherwise the whole device. We hold self.lock
                # throughout so no concurrent restore/defrag can grab the region mid-drain.
                if self.device.type == 'cuda':
                    if stream is not None:
                        stream.synchronize()
                    else:
                        torch.cuda.synchronize(self.device)

                # Copy weights to buffer
                current_offset = start_offset
                for layer_name in reg.layer_names:
                    if layer_name not in weights:
                        continue

                    alloc = reg.layer_allocations[layer_name]
                    tensor = weights[layer_name]

                    # Align reused offsets identically to registration (WS-1h #4).
                    current_offset = self._align_up(current_offset)
                    # Update allocation offset
                    alloc.offset = current_offset

                    # Copy to buffer
                    ring_view = self.buffer[
                        alloc.offset : alloc.offset + alloc.size_bytes
                    ].view(alloc.dtype).view(alloc.shape)
                    ring_view.copy_(tensor)
                    
                    current_offset += alloc.size_bytes
                
                # Update registration (success)
                reg.state = ModelState.RESIDENT
                reg.buffer_start_offset = start_offset
                reg.buffer_end_offset = current_offset
                reg.swap_timestamp = None
                
                logger.info(
                    f"✅ Restored model {model_id[:16]}... to ring buffer: "
                    f"{reg.total_bytes / 1024**3:.1f}GB at offset {start_offset / 1024**2:.1f}MB"
                )
                
                return reg.total_bytes
                
            except Exception as e:
                # Restore failed - roll back state
                reg.state = original_state
                logger.error(
                    f"❌ Failed to restore model {model_id[:16]}..., "
                    f"rolled back to state {original_state}: {e}"
                )
                raise
    
    def _allocate_contiguous_space(self, size_bytes: int, _defrag_attempted: bool = False) -> int:
        """
        Allocate contiguous space in buffer, potentially triggering defragmentation.
        
        MUST be called with lock held.
        
        Args:
            size_bytes: Size to allocate
            _defrag_attempted: Internal flag to prevent infinite recursion
            
        Returns:
            Start offset of allocated space
            
        Raises:
            RuntimeError: If cannot allocate even after defragmentation
        """
        # Find contiguous free space
        resident_models = [
            (reg.buffer_start_offset, reg.buffer_end_offset, model_id)
            for model_id, reg in self.registrations.items()
            if reg.state == ModelState.RESIDENT
        ]
        
        # Sort by start offset
        resident_models.sort(key=lambda x: x[0])
        
        # Check gaps between models (aligned candidates only, WS-1h #4)
        last_end = 0
        for start, end, _ in resident_models:
            cand = self._align_up(last_end)
            gap_size = start - cand
            if gap_size >= size_bytes:
                # Found a gap
                logger.debug(f"Found gap at offset {cand}: {gap_size / 1024**2:.1f}MB")
                return cand
            last_end = max(last_end, end)

        # Check space at end
        cand = self._align_up(last_end)
        if self.capacity_bytes - cand >= size_bytes:
            logger.debug(f"Found space at end: offset {cand}, {(self.capacity_bytes - cand) / 1024**2:.1f}MB available")
            return cand
        
        # No contiguous space - need defragmentation
        if _defrag_attempted:
            # Already tried defragmentation, still no space
            raise RuntimeError(
                f"Cannot allocate {size_bytes / 1024**3:.1f}GB even after defragmentation. "
                f"Resident: {sum(reg.total_bytes for reg in self.registrations.values() if reg.state == ModelState.RESIDENT) / 1024**3:.1f}GB, "
                f"Capacity: {self.capacity_bytes / 1024**3:.1f}GB"
            )
        
        logger.info(
            f"No contiguous space for {size_bytes / 1024**2:.1f}MB, "
            f"triggering defragmentation..."
        )
        self._defragment()
        
        # After defragmentation, space should be at end
        resident_bytes = sum(
            reg.total_bytes for reg in self.registrations.values()
            if reg.state == ModelState.RESIDENT
        )
        
        if self.capacity_bytes - resident_bytes < size_bytes:
            raise RuntimeError(
                f"Cannot allocate {size_bytes / 1024**3:.1f}GB even after defragmentation. "
                f"Need {size_bytes / 1024**3:.1f}GB, have {(self.capacity_bytes - resident_bytes) / 1024**3:.1f}GB"
            )
        
        # Return the aligned space at the end (after compacted models). Use the
        # cursor _defragment actually left, not the raw byte sum, so it accounts for
        # per-model alignment padding introduced during compaction (WS-1h #4).
        return self._align_up(self._global_allocation_offset)
    
    def _defragment(self) -> None:
        """
        Compact resident models to start of buffer to create contiguous free space.
        
        Uses Device-to-Device copy (2TB/s on H100) which is cheap compared to PCIe.
        
        HANDLES WRAPPED MODELS: If a model wraps around buffer end (old_end < old_start),
        we copy it in two parts: [old_start:capacity] and [0:old_end].
        
        MUST be called with lock held.
        """
        self._assert_relocation_unbound()
        if any(reg.streaming_layout.get("resident_aliases") == "exact"
               for reg in self.registrations.values()):
            raise RuntimeError("exact resident aliases do not support whole-model defragmentation")
        logger.info("Starting ring buffer defragmentation...")

        # WS-1h hazard #3: defrag physically relocates live weights. Any in-flight
        # compute kernel still reading the old locations would race the D2D copies
        # below (write-after-read across streams). Drain the whole device before
        # touching any bytes, while holding self.lock so no new work can start and
        # no offset can be reused mid-compaction.
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

        # Get all resident models sorted by current start offset
        resident_models = [
            (reg.buffer_start_offset, model_id, reg)
            for model_id, reg in self.registrations.items()
            if reg.state == ModelState.RESIDENT
        ]
        resident_models.sort(key=lambda x: x[0])
        
        if not resident_models:
            logger.info("No resident models to defragment")
            return
        
        # Compact models to start of buffer
        new_offset = 0
        models_moved = 0
        
        for old_start, model_id, reg in resident_models:
            # Keep every model start aligned so the per-layer align_up() recurrence
            # below reproduces the exact internal padding the model had at
            # registration (both bases are congruent to 0 mod RING_ALIGNMENT), and
            # the verbatim byte move stays valid (WS-1h #4).
            new_offset = self._align_up(new_offset)
            old_end = reg.buffer_end_offset

            # Check if model wraps around buffer (skip-end case)
            is_wrapped = old_end < old_start

            if is_wrapped:
                # Model wraps: [old_start:capacity] + [0:old_end]
                model_size = (self.capacity_bytes - old_start) + old_end
                part1_size = self.capacity_bytes - old_start

                logger.debug(
                    f"Model {model_id} is wrapped: [{old_start}:{self.capacity_bytes}] + [0:{old_end}], "
                    f"total size: {model_size / 1024**2:.1f}MB"
                )

                # WS-1h hazard #2: the old two-part copy wrote part 1 into
                # [new_offset:...] which, for new_offset==0, clobbers [0:old_end] -
                # exactly the bytes part 2 still had to read - so part 2 snapshotted
                # already-overwritten data. Snapshot the WHOLE wrapped model into a
                # separate staging tensor FIRST, then write it out contiguously. The
                # staging buffer never overlaps the destination, so the write is safe.
                staging = torch.empty(model_size, dtype=self.buffer.dtype, device=self.device)
                staging[:part1_size].copy_(self.buffer[old_start:self.capacity_bytes])
                staging[part1_size:model_size].copy_(self.buffer[0:old_end])
                self.buffer[new_offset:new_offset + model_size].copy_(staging)

            else:
                # Normal contiguous model
                if old_start == new_offset:
                    # Already at correct position
                    new_offset += reg.total_bytes
                    continue

                model_size = old_end - old_start

                # WS-1h hazard #2: destination [new_offset:...] overlaps source
                # [old_start:...] whenever they are closer than model_size apart, and
                # tensor.copy_ on overlapping storage is an undefined memmove. Stage
                # through a non-overlapping temporary so copy direction can never
                # corrupt the source.
                staging = self.buffer[old_start:old_end].clone()
                self.buffer[new_offset:new_offset + model_size].copy_(staging)

            # Update all layer allocations for this model
            # All layers now start from new_offset (no wrapping after defrag)
            layer_offset = new_offset
            for layer_name in reg.layer_names:
                alloc = reg.layer_allocations[layer_name]
                if alloc.is_resident and alloc.offset != -1:
                    layer_offset = self._align_up(layer_offset)
                    alloc.offset = layer_offset
                    layer_offset += alloc.size_bytes
            
            # Update model's buffer tracking
            reg.buffer_start_offset = new_offset
            reg.buffer_end_offset = new_offset + model_size
            
            new_offset += model_size
            models_moved += 1
        
        # Update global allocation offset to end of compacted models
        self._global_allocation_offset = new_offset
        
        logger.info(
            f"✅ Defragmentation complete: moved {models_moved} models, "
            f"freed {(self.capacity_bytes - new_offset) / 1024**3:.1f}GB contiguous space, "
            f"new allocation offset: {new_offset / 1024**2:.1f}MB"
        )
    
    def get_model_state(self, model_id: str) -> Optional[ModelState]:
        """Get current state of a model."""
        with self.lock:
            if model_id not in self.registrations:
                return None
            return self.registrations[model_id].state
    
    def get_model_weights_from_buffer(self, model_id: str) -> Dict[str, torch.Tensor]:
        """
        Extract model weights from ring buffer as GPU tensors.
        
        Used when evicting a model - need to get current GPU weights.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Dict of param_name -> GPU tensor (views into buffer)
        """
        with self.lock:
            if model_id not in self.registrations:
                raise ValueError(f"Model {model_id} not registered")
            
            reg = self.registrations[model_id]
            
            if reg.state != ModelState.RESIDENT:
                raise RuntimeError(
                    f"Cannot extract weights: model {model_id} not resident "
                    f"(state={reg.state})"
                )
            
            weights = {}
            for layer_name in reg.layer_names:
                alloc = reg.layer_allocations[layer_name]
                
                # Only extract resident layers (skip streamed layers)
                if alloc.is_resident and alloc.offset != -1:
                    ring_view = self.buffer[
                        alloc.offset : alloc.offset + alloc.size_bytes
                    ].view(alloc.dtype).view(alloc.shape)
                    
                    # Clone to create independent tensor (not a view)
                    weights[layer_name] = ring_view.clone()
            
            return weights
