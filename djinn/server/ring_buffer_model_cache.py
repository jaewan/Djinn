"""
Ring Buffer Model Cache: Intelligent wrapper for model caching.

Routes models to either standard cache (small models) or ring buffer (oversized models).
Enables running 140GB+ models on 60GB VRAM by streaming weights during inference.

Key Features:
- Automatic detection of oversized models (>80% VRAM)
- Transparent routing to ring buffer for large models
- Fallback to standard memory-aware cache for small models
- Manages WeightStreamer lifecycle for async prefetching
- Bus contention control: DISABLE_KV_SWAP flag ensures weights own 100% of PCIe
"""

import logging
import os
import threading
import torch
import torch.nn as nn
from typing import Dict, Optional, Any
from dataclasses import dataclass

from .memory_aware_model_cache import MemoryAwareModelCache
from ..backend.runtime.ring_buffer import WeightRingBuffer
from ..backend.runtime.weight_streamer import WeightStreamer
from ..backend.runtime.weight_hooks import RingBufferHookManager

logger = logging.getLogger(__name__)

# Bus contention control flag
# When True, weights own 100% of PCIe bus (no concurrent KV swapping)
# Useful for isolating ring buffer performance during experiments
DISABLE_KV_SWAP = os.environ.get('DJINN_DISABLE_KV_SWAP', '0') == '1'

# A run that claims VMU-backed unified storage can set this to refuse the private
# fallback outright, so the claim cannot quietly become false on a card without a
# VMU. Refusing beats clamping or warning: the same rule _prefetch_lookahead uses
# for over-cap overrides.
REQUIRE_VMU_RING = os.environ.get('DJINN_RING_REQUIRE_VMU', '0') == '1'

if DISABLE_KV_SWAP:
    logger.info("🚀 DJINN_DISABLE_KV_SWAP=1: KV swapping disabled, weights own 100% of PCIe bus")


@dataclass
class RingBufferConfig:
    """Configuration for ring buffer mode."""
    enabled: bool = False
    capacity_gb: float = 48.0
    prefetch_workers: int = 1
    vram_threshold: float = 0.8  # Use ring buffer if model > 80% VRAM


_SHARED_RING: Dict[int, Any] = {}
_SHARED_RING_LOCK = threading.Lock()


RING_LOCK_WAITS = []


def _other_thread_stacks():
    import sys, threading, traceback
    names = {t.ident: t.name for t in threading.enumerate()}
    out = {}
    for ident, frame in sys._current_frames().items():
        if ident == threading.get_ident():
            continue
        out[names.get(ident, str(ident))] = [
            f"{f.filename.split('/')[-1]}:{f.lineno} {f.name}"
            for f in traceback.extract_stack(frame)[-10:]]
    return out


def assert_ring_registration_not_poisoned(fingerprint, device):
    """A failed ring ID cannot become usable by choosing a different cache."""
    import time as _tm
    with _SHARED_RING_LOCK:
        entry = _SHARED_RING.get(torch.device(device).index or 0)
    if entry is not None:
        ring = entry[0]
        # This is the only blocking call on the turnover scope's entry path, and
        # retire_ring_streaming holds this same lock across its whole D2H loop.
        # Record any real wait and what the other threads were doing.
        _began = _tm.perf_counter()
        _samples = []
        if not ring.lock.acquire(timeout=0.25):
            _samples.append({'at_s': 0.25, 'stacks': _other_thread_stacks()})
            if not ring.lock.acquire(timeout=5.0):
                _samples.append({'at_s': 5.25, 'stacks': _other_thread_stacks()})
                ring.lock.acquire()
        _waited = _tm.perf_counter() - _began
        try:
            if _waited > 0.25:
                RING_LOCK_WAITS.append({'fingerprint': fingerprint, 'waited_s': _waited,
                                        'samples': _samples})
            if fingerprint in ring._poisoned_model_ids:
                raise RuntimeError("RING_REGISTRATION_POISONED: worker restart required")
        finally:
            ring.lock.release()


def attach_ring_streaming(*, model, fingerprint: str, device, capacity_bytes: int,
                          content_digest: str = None, publish=None, host_source=None):
    """Register `model` for weight streaming and INSTALL its hooks.

    This exists because ModelCacheV23's ring branch used to store the model and
    defer hook installation to RingBufferModelCache -- a component the primary
    registration path (`server.py`, "Register directly with ModelCacheV23 (skip
    ResilientModelHandler)") explicitly bypasses. The result was a server that
    logged "Using ring buffer for streaming", installed no hooks, streamed
    nothing, and held the whole model resident.

    One ring buffer and streamer are shared per device. Multiple fully resident
    models may occupy disjoint regions, but fractional residency requires an
    exclusive model registration (many clients may still share that model).
    Conflicting registrations are refused before touching the existing weights.
    Returns the RingBufferHookManager, or raises -- callers must not report
    streaming they did not get.

    `content_digest` is the registering authority's full-content identity for
    this model. It is what makes a same-fingerprint ring registration reusable:
    a fingerprint is a name, and reusing a registration by name alone bound a
    retrying model to the previous one's resident weights.

    On failure this leaves NO usable registration behind. Where nothing was
    bound the ring registration is rolled back completely; where binding had
    begun and detachment cannot be proved, the fingerprint is poisoned and its
    backing stays owned, so the next attempt refuses instead of inheriting a
    half-bound model.
    """
    from djinn.backend.runtime.ring_buffer import WeightRingBuffer
    from djinn.backend.runtime.weight_streamer import WeightStreamer

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    idx = dev.index or 0
    with _SHARED_RING_LOCK:
        entry = _SHARED_RING.get(idx)
        if entry is None:
            external = None
            try:
                from ..backend.runtime.unified_vmu import get_vmu
                text_segment = get_vmu(idx).text_segment
            except (ImportError, AttributeError, RuntimeError) as exc:
                # No VMU on this device at all. A private slab is correct here:
                # there is no Text budget for it to double-book. Warn rather than
                # inform, because a run that believes it is measuring VMU-backed
                # unified storage has just silently stopped doing so.
                if REQUIRE_VMU_RING:
                    raise RuntimeError(
                        "DJINN_RING_REQUIRE_VMU=1 but no VMU Text segment is "
                        f"available on cuda:{idx} ({type(exc).__name__}: {exc})"
                    ) from exc
                logger.warning(
                    "No VMU Text segment on cuda:%d (%s: %s); the wire ring will "
                    "own a PRIVATE allocation. Any run reporting VMU-backed "
                    "storage must record backing='private' for this ring.",
                    idx, type(exc).__name__, exc,
                )
            else:
                # A VMU exists, so a private ring allocation WOULD double-book the
                # Text budget -- two windows of the same size on one card, which
                # no per-component ledger shows. Reservation failure is fatal, the
                # same rule RingBufferModelCache._ensure_ring_buffer already
                # applies. Catching RuntimeError here is what made that bug
                # reachable through the wire path after it was fixed elsewhere.
                external = text_segment.reserve_tail(
                    capacity_bytes, name="wire_weight_ring"
                )
            ring = WeightRingBuffer(
                capacity_bytes=capacity_bytes, device=str(dev),
                external_buffer=external,
            )
            streamer = WeightStreamer(ring_buffer=ring, device=dev)
            entry = (ring, streamer)
            _SHARED_RING[idx] = entry
        ring, streamer = entry

    if host_source is not None:
        host_source.validate()
        if host_source.content_digest != content_digest:
            raise RuntimeError('IMMUTABLE_HOST_WEIGHTS_CHANGED: registration source identity differs')
        state_dict = dict(host_source.tensors)
    else:
        state_dict = dict(model.state_dict())
    hook_manager = _register_and_attach_ring_model(
        ring=ring, streamer=streamer, model=model, fingerprint=fingerprint,
        state_dict=state_dict, content_digest=content_digest, publish=publish,
        host_source=host_source,
    )
    registration = ring.registrations[fingerprint]
    streamed = sum(1 for b in registration.blocks if not b.is_resident)
    if streamed:
        logger.info(
            "✅ Ring streaming active for %s: %d blocks, %d streamed, hooks "
            "installed, backing=%s",
            fingerprint[:16], len(registration.blocks), streamed, ring.backing,
        )
    else:
        logger.info(
            "Model %s registered in the ring and fits resident: 0 blocks stream, "
            "no hooks installed. This is NOT streaming.", fingerprint[:16],
        )
    return hook_manager


def _register_and_attach_ring_model(*, ring, streamer, model, fingerprint,
                                    state_dict, content_digest, publish=None, host_source=None):
    """Common maintained registration boundary; caller serializes GPU use.

    Reserve/register, validate coverage and staging, bind, then publish. A
    clean failed candidate is discarded; a candidate that changed bindings is
    poisoned with backing retained. Failure never selects another cache.
    An unchanged failed reuse does not discard or poison the incumbent.
    """
    if model is None:
        raise RuntimeError("RING_MODEL_REQUIRED: attachment requires a concrete model")
    if content_digest is None:
        from .model_cache_v23 import digest_state_dict, full_content_mode, DIGEST_MODE_FULL
        content_digest = digest_state_dict(state_dict, full_content_mode())
    with ring.lock:
        incumbent = ring.registrations.get(fingerprint)
        manager = None
        try:
            if host_source is not None:
                host_source.validate()
                existing_source = getattr(model, '_djinn_immutable_host_source', None)
                if existing_source is not None and existing_source is not host_source:
                    raise RuntimeError('IMMUTABLE_HOST_WEIGHTS_CHANGED: model source authority differs')
                # Direct callers need canonical binding and shared poison checks
                # too. Retain source authority if attachment later fails.
                model._djinn_immutable_host_source = host_source
            registration = ring.register_model(
                model_id=fingerprint, state_dict=state_dict,
                content_digest=content_digest,
            )
            source = getattr(model, '_djinn_immutable_host_source', None)
            if source is not None:
                source.validate()
                if source.content_digest != registration.content_digest:
                    raise RuntimeError('IMMUTABLE_HOST_WEIGHTS_CHANGED: binding source identity differs')
                registration.immutable_host_source = source
            manager = RingBufferHookManager(
                model=model, ring_buffer=ring, model_id=fingerprint,
                streamer=streamer, layer_names=registration.layer_names,
            )
            manager.install_hooks()
            # The executor must skip whole-model device placement on both routes.
            model._djinn_ring_streaming = manager
            if publish is not None:
                publish(manager)
            return manager
        except BaseException as exc:
            mutated = bool(getattr(manager, "mutation_started", False))
            if incumbent is not None and not mutated:
                raise
            rolled_back = False
            if not mutated:
                try:
                    rolled_back = ring.discard_failed_registration(fingerprint, model=model)
                except Exception:
                    logger.exception("Ring attachment rollback failed for %s", fingerprint[:16])
            if not rolled_back:
                ring.poison_registration(fingerprint, f"attachment failed: {type(exc).__name__}: {exc}")
                if manager is not None:
                    try:
                        manager.refuse_failed_attachment()
                    except BaseException:
                        logger.exception("Failed to contain attachment for %s", fingerprint[:16])
            logger.error(
                "Ring attachment failed for %s (%s); %s", fingerprint[:16], exc,
                "rolled back" if rolled_back else "POISONED, backing retained",
            )
            raise


def retire_ring_streaming(*, model, fingerprint, permit, resident_sources=None):
    """Internal synchronous known-model turnover; a live cache permit is required.

    This is intentionally not called by ordinary cache eviction. The service
    owns the admission guard and the no-live-state validator. A device fence is
    charged to the transition, including copies issued on the prefetch stream.
    No ring bytes are reusable until hooks and all module bindings are detached.
    """
    from .model_cache_v23 import _RingTurnoverPermit
    if not isinstance(permit, _RingTurnoverPermit):
        raise RuntimeError('RING_RETIREMENT_PERMIT: a live cache scope is required')
    permit.validate(fingerprint, model)
    manager = getattr(model, '_djinn_ring_streaming', None)
    if manager is None or manager.model_id != fingerprint or manager.model is not model:
        raise RuntimeError('RING_RETIREMENT_BINDINGS: model does not own this ring registration')
    ring, streamer = manager.ring_buffer, manager.streamer
    with ring.lock:
        registration = ring.registrations.get(fingerprint)
        if registration is None:
            raise RuntimeError('RING_RETIREMENT_STALE: registration is absent')
        if manager._region is not None:
            raise RuntimeError('RING_RETIREMENT_BUSY: execution region is active')
        if streamer is not None:
            streamer.assert_retirement_idle(fingerprint)
        from .registration_phase_trace import current as _phase
        before = sorted(ring.registrations)
        if ring.device.type == 'cuda':
            # The PoC serializes the whole transition. An event on the default
            # stream alone does not cover an interrupted forward or prefetch.
            with _phase().phase('retire_entry_fence'):
                torch.cuda.synchronize(ring.device)
        permit.validate(fingerprint, model)
        if streamer is not None:
            streamer.assert_retirement_idle(fingerprint)
        try:
            with _phase().phase('retire_to_host') as _span:
                if resident_sources is None:
                    receipt = manager._retire_quiescent_to_host()
                else:
                    receipt = manager._retire_quiescent_to_host(resident_sources=resident_sources)
                _span['host_destination_alloc_ns'] = receipt.get('host_destination_alloc_ns')
                _span['device_copy_ns'] = receipt.get('device_copy_ns')
                _span['resident_d2h_bytes'] = receipt.get('resident_d2h_bytes')
            with _phase().phase('retire_forget'):
                if streamer is not None:
                    streamer.forget_retired_model(fingerprint)
                reclaimed = ring._forget_retired_registration(
                    fingerprint, registration=registration, manager=manager)
        except BaseException as exc:
            if resident_sources is not None and (
                    resident_sources.write_started or resident_sources.mutation_started
                    or getattr(model, '_djinn_ring_retired', False)):
                # A copy may have modified retained authority, or an incomplete
                # guard installation changed execution, before the old retired
                # marker exists. Keep storage/registration; do not retry.
                resident_sources.poison(str(exc))
                manager._poison_retained_retirement()
            raise
        return dict(receipt, model_id=fingerprint, retired=True,
                    registrations_before=before, registrations_after=sorted(ring.registrations),
                    reusable_ring_bytes=reclaimed, device_synchronized=ring.device.type == 'cuda',
                    ring_backing=ring.backing, ring_capacity_bytes=ring.capacity_bytes)


def preflight_ring_reactivation(*, model, fingerprint, expected_ring):
    """Refuse expected cache conflicts before any host binding can be mutated.

    The actual registrar repeats its ordinary exclusivity/range checks. This
    small read-only preflight distinguishes a retryable capacity conflict from
    an unexpected failure during attach, which the cache leaves fail-closed.
    """
    with _SHARED_RING_LOCK:
        entry = _SHARED_RING.get(expected_ring.device.index or 0)
        if entry is None or entry[0] is not expected_ring:
            raise RuntimeError('RING_REACTIVATION_STATE: original shared ring is unavailable')
    ring = expected_ring
    with ring.lock:
        if fingerprint in ring.registrations:
            raise RuntimeError('RING_REACTIVATION_STATE: fingerprint already has a registration')
        state = model.state_dict()
        total = sum(t.numel() * t.element_size() for t in state.values())
        oversized = total > ring.capacity_bytes
        if ring.registrations and (oversized or any(reg.streamed_bytes > 0 for reg in ring.registrations.values())):
            raise RuntimeError('RING_EXCLUSIVE_STREAMING: retire conflicting registration before reactivation')
        if not oversized:
            footprint = 0
            for tensor in state.values():
                footprint = ring._align_up(footprint) + tensor.numel() * tensor.element_size()
            ring._find_free_offset(footprint)


class RingBufferModelCache:
    """
    Intelligent model cache that switches to ring buffer for oversized models.
    
    Strategy:
    1. Estimate model size
    2. If model > 80% available VRAM: Use ring buffer (streaming mode)
    3. Else: Use standard memory-aware cache (all-at-once)
    
    This provides transparent weight streaming without changing client code.
    """
    
    def __init__(
        self,
        device: str = 'cuda:0',
        max_vram_gb: float = 80.0,
        ring_buffer_config: Optional[RingBufferConfig] = None
    ):
        """
        Initialize ring buffer-aware model cache.
        
        Args:
            device: GPU device string ('cuda:0', etc.)
            max_vram_gb: Maximum VRAM available on this device
            ring_buffer_config: Ring buffer configuration (if None, disabled)
        """
        self.device = torch.device(device)
        self.max_vram_gb = max_vram_gb
        self.ring_buffer_config = ring_buffer_config or RingBufferConfig(enabled=False)
        
        # Standard cache for small models
        self.standard_cache = MemoryAwareModelCache(
            device=device,
            max_memory_gb=max_vram_gb
        )
        
        # Ring buffer for large models (lazy init)
        self.ring_buffer: Optional[WeightRingBuffer] = None
        self.weight_streamer: Optional[WeightStreamer] = None
        self.hook_managers: Dict[str, RingBufferHookManager] = {}
        self.models_using_ring_buffer: set = set()
        
        # Model switch coordinator for multi-model support (lazy init)
        self.switch_coordinator: Optional['ModelSwitchCoordinator'] = None
        
        logger.info(
            f"RingBufferModelCache initialized "
            f"(device={device}, max_vram_gb={max_vram_gb}, "
            f"ring_buffer_enabled={self.ring_buffer_config.enabled}, "
            f"kv_swap_enabled={not DISABLE_KV_SWAP})"
        )
    
    def register_model(
        self,
        fingerprint: str,
        descriptor: Dict,
        weight_ids: Dict[str, str],
        uncached_weights: Dict[str, torch.Tensor],
        architecture_data: Optional[bytes] = None,
        model: Optional[nn.Module] = None
    ) -> Dict[str, Any]:
        """
        Register a model, choosing between standard and ring buffer storage.
        
        Args:
            fingerprint: Model fingerprint (unique ID)
            descriptor: Model descriptor
            weight_ids: Weight ID mapping
            uncached_weights: Deserialized weight tensors
            architecture_data: Serialized model architecture
            model: Optional pre-loaded PyTorch model
        
        Returns:
            Registration status dict
        """
        
        # Estimate model size
        if self.ring_buffer is not None and fingerprint in self.ring_buffer._poisoned_model_ids:
            raise RuntimeError("RING_REGISTRATION_POISONED: worker restart required")
        total_weight_bytes = sum(
            w.numel() * w.element_size() 
            for w in uncached_weights.values()
            if isinstance(w, torch.Tensor)
        )
        total_weight_gb = total_weight_bytes / (1024 ** 3)
        
        # Decide: ring buffer or standard cache?
        should_use_ring_buffer = (
            self.ring_buffer_config.enabled and
            total_weight_gb > (self.max_vram_gb * self.ring_buffer_config.vram_threshold)
        )
        if self.ring_buffer is not None and fingerprint in self.ring_buffer.registrations:
            should_use_ring_buffer = True
        
        logger.info(
            f"Model {fingerprint[:16]}... size: {total_weight_gb:.1f}GB / "
            f"{self.max_vram_gb:.1f}GB VRAM "
            f"→ {'RING BUFFER' if should_use_ring_buffer else 'STANDARD CACHE'}"
        )
        
        if should_use_ring_buffer:
            return self._register_with_ring_buffer(
                fingerprint, descriptor, weight_ids, uncached_weights,
                architecture_data, model, total_weight_gb
            )
        else:
            return self._register_with_standard_cache(
                fingerprint, descriptor, weight_ids, uncached_weights,
                architecture_data, model
            )
    
    def _register_with_ring_buffer(
        self,
        fingerprint: str,
        descriptor: Dict,
        weight_ids: Dict,
        uncached_weights: Dict[str, torch.Tensor],
        architecture_data: Optional[bytes],
        model: Optional[nn.Module],
        model_size_gb: float
    ) -> Dict[str, Any]:
        """Register model using ring buffer for streaming."""
        
        if model is None:
            raise RuntimeError("RING_MODEL_REQUIRED: attachment requires a concrete model")
        try:
            # Initialize ring buffer if needed
            if self.ring_buffer is None:
                capacity_bytes = int(
                    self.ring_buffer_config.capacity_gb * 1024 ** 3
                )
                # Take the ring window FROM the VMU Text segment rather than
                # allocating a second slab of the same size beside it. The VMU
                # is a live singleton in the server path (state_cache,
                # hybrid_executor, meta_simulator all call get_vmu()), so its
                # Text slab is already resident; a private ring allocation would
                # double-book the Text budget on the same card.
                external = None
                try:
                    from ..backend.runtime.unified_vmu import get_vmu
                    vmu = get_vmu(self.device.index or 0)
                    text_segment = vmu.text_segment
                except (ImportError, AttributeError, RuntimeError) as exc:
                    # No VMU on this device: a private slab is correct, because
                    # there is no Text budget to double-book.
                    logger.info(
                        "No VMU Text segment available (%s: %s); ring buffer will "
                        "own a private allocation.", type(exc).__name__, exc,
                    )
                else:
                    # A VMU exists, so a private ring allocation WOULD double-book
                    # the Text budget. Reservation failure is fatal, not a warning.
                    external = text_segment.reserve_tail(
                        capacity_bytes, name="weight_ring"
                    )
                self.ring_buffer = WeightRingBuffer(
                    capacity_bytes=capacity_bytes,
                    device=self.device,
                    external_buffer=external,
                )
                logger.info(
                    f"✅ Initialized ring buffer: "
                    f"{self.ring_buffer_config.capacity_gb:.1f}GB on {self.device}"
                )
            
            # Initialize weight streamer if needed
            if self.weight_streamer is None:
                self.weight_streamer = WeightStreamer(
                    ring_buffer=self.ring_buffer,
                    device=self.device,
                    prefetch_queue_size=16
                )
                self.weight_streamer.start()
                logger.info("✅ Started weight streamer (async pipelining)")
            
            # Initialize model switch coordinator if needed
            if self.switch_coordinator is None:
                from .model_weight_swap_pool import get_model_swap_pool
                from .model_switch_coordinator import ModelSwitchCoordinator
                from ..policies.model_lru import ModelLRUPolicy
                
                swap_pool = get_model_swap_pool(pool_size_gb=64.0)
                policy = ModelLRUPolicy()
                
                self.switch_coordinator = ModelSwitchCoordinator(
                    ring_buffer=self.ring_buffer,
                    swap_pool=swap_pool,
                    eviction_policy=policy
                )
                logger.info("✅ Model switch coordinator initialized")
            
            # Register model in ring buffer
            logger.info(f"Registering {fingerprint[:16]}... in ring buffer...")
            # This wrapper is a second, older route into the same ring and it
            # supplied no identity, so same-id reuse here could bind a new model
            # to a previous one's resident weights. It is the registering
            # authority on this path, so it computes the digest itself.
            from .model_cache_v23 import digest_state_dict, full_content_mode, DIGEST_MODE_FULL
            def publish(manager):
                self.hook_managers[fingerprint] = manager
                self.models_using_ring_buffer.add(fingerprint)

            _register_and_attach_ring_model(
                ring=self.ring_buffer, streamer=self.weight_streamer,
                model=model, fingerprint=fingerprint, state_dict=uncached_weights,
                content_digest=digest_state_dict(uncached_weights, full_content_mode()),
                publish=publish,
            )
            registration = self.ring_buffer.registrations[fingerprint]

            return {
                'status': 'success',
                'method': 'ring_buffer',
                'model_size_gb': model_size_gb,
                'buffer_capacity_gb': self.ring_buffer_config.capacity_gb,
                'layers': len(registration.layer_names),
                'fingerprint': fingerprint
            }
        
        except Exception:
            # Routing to the ring is a resource/identity decision. There is no
            # proven unchanged fallback state after entering this protocol.
            logger.exception("Ring registration failed for %s", fingerprint[:16])
            raise

    def _register_with_standard_cache(
        self,
        fingerprint: str,
        descriptor: Dict,
        weight_ids: Dict,
        uncached_weights: Dict[str, torch.Tensor],
        architecture_data: Optional[bytes],
        model: Optional[nn.Module]
    ) -> Dict[str, Any]:
        """Register model using standard memory-aware cache."""
        
        logger.info(f"Registering {fingerprint[:16]}... with standard cache...")
        
        result = self.standard_cache.register_model(
            fingerprint=fingerprint,
            descriptor=descriptor,
            weight_ids=weight_ids,
            uncached_weights=uncached_weights,
            architecture_data=architecture_data
        )
        
        result['method'] = 'standard_cache'
        return result
    
    async def execute(
        self,
        fingerprint: str,
        inputs: Dict[str, torch.Tensor],
        hints: Optional[Dict] = None
    ) -> torch.Tensor:
        """
        Execute model (ring buffer or standard).
        
        For ring buffer models: Ensures model is resident before execution.
        For standard models: Standard execution path.
        """
        
        if fingerprint in self.models_using_ring_buffer:
            with self.ring_buffer.lock:
                if fingerprint in self.ring_buffer._poisoned_model_ids:
                    raise RuntimeError("RING_REGISTRATION_POISONED: worker restart required")
            # Ring buffer model - ensure resident first
            logger.debug(f"Executing {fingerprint[:16]}... via ring buffer")

            if self.switch_coordinator:
                # WS-1g/H2: hold a READ PIN across the whole forward. Previously
                # ensure_model_resident() and model(**inputs) were separate
                # steps with no pin between them, so a concurrent model switch
                # could evict this model's weights mid-forward (use-after-evict).
                # read_pin keeps the model resident and excludes it from
                # select_victim until the forward completes.
                async with self.switch_coordinator.read_pin(fingerprint):
                    manager = self.hook_managers.get(fingerprint)
                    model = manager.model if manager is not None else None
                    if model is None:
                        raise ValueError(f"Model {fingerprint} not found in cache")
                    with torch.no_grad():
                        # Hooks will intercept and swap weights as needed
                        output = model(**inputs)
                    # WS-1g/H3: no blocking drain here. read_pin records a CUDA
                    # event on the compute stream when the last reader exits, and
                    # the writer path
                    # (ModelSwitchCoordinator._select_and_evict_victim) makes the
                    # swap-pool restore stream wait on that event before restoring
                    # another model into this model's freed ring-buffer region.
                    # That keeps reader compute overlapped with the reader's
                    # CPU-side return while still making reuse-before-read
                    # impossible.
                return output

            # No coordinator: fall back to direct execution.
            manager = self.hook_managers.get(fingerprint)
            model = manager.model if manager is not None else None
            if model is None:
                raise ValueError(f"Model {fingerprint} not found in cache")
            with torch.no_grad():
                output = model(**inputs)
            return output
        else:
            # Standard cache model
            logger.debug(f"Executing {fingerprint[:16]}... via standard cache")
            return self.standard_cache.execute(fingerprint, inputs, hints)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        stats = {
            'ring_buffer_models': len(self.models_using_ring_buffer),
            'standard_cache_stats': self.standard_cache.get_stats() if hasattr(self.standard_cache, 'get_stats') else {}
        }
        
        if self.ring_buffer:
            stats['ring_buffer_stats'] = {
                'capacity_gb': self.ring_buffer_config.capacity_gb,
                'models_registered': len(self.ring_buffer.registrations),
                'total_layers': sum(
                    len(m.layer_names) for m in self.ring_buffer.registrations.values()
                ),
                'resident_models': len(self.ring_buffer.get_resident_models()),
            }
        
        if self.switch_coordinator:
            stats['switch_coordinator_stats'] = self.switch_coordinator.get_stats()
        
        return stats
    
    def cleanup(self):
        """Cleanup resources."""
        if self.weight_streamer:
            self.weight_streamer.stop()
        if self.ring_buffer:
            self.ring_buffer.clear()
        self.standard_cache.clear()
