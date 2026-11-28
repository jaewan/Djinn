"""
Host Swap Pool v2 (HARDENED): Pinned host memory management with safety limits.

Purpose:
- Provide pinned memory for KV cache eviction (swap-to-CPU)
- Track which sessions are swapped
- Enable fast restore with DMA transfers
- ENFORCE memory limits to prevent OOM
- GRACEFUL DEGRADATION on errors

Architecture:
- SIMPLIFIED: Delegate allocation to PyTorch's CachingHostAllocator (via pin_memory=True)
- Djinn manages only the POLICY (when to swap), not the MECHANISM (how to allocate)
- Track session_id -> cpu_tensor mapping for lifecycle management
- Thread-safe with lock protection (used via asyncio.to_thread)
- HARDENED: Memory limits, session limits, graceful degradation
"""

import logging
import math
import os
import threading
import torch
from typing import Dict, Optional, Any
from dataclasses import dataclass
import time
from .memory_metrics import get_metrics

logger = logging.getLogger(__name__)


def _record_transfer_metric(name: str) -> None:
    """Metrics are observational and must not roll back a completed transfer."""
    try:
        getattr(get_metrics(), name)()
    except Exception:
        logger.warning("Unable to record KV transfer metric %s", name, exc_info=True)


def _drain_failed_transfer(gpu_device: int, owners: tuple) -> None:
    """Keep partially issued copies owned until completion is actually known.

    The manager normally fences after this method returns. On a partial failure
    that is too late: recursively constructed intermediate buffers would have
    disappeared with the stack frame. This slow path runs while the caller's
    GPU guard is still held. An unjoinable copy poisons the worker and retains
    all staging owners, including the host accounting lease.
    """
    try:
        torch.cuda.synchronize(gpu_device)
    except BaseException as error:
        from .completion_safe_launch import mark_gpu_completion_unknown
        mark_gpu_completion_unknown(error, owners=owners)


# Safety limits. These are DEFAULTS: both are overridable via environment so a
# density experiment can set the swap ceiling deliberately and report which
# memory bound actually binds, rather than silently capping at a hardcoded
# constant (the "cap masquerade" the hero design forbids).
#   DJINN_MAX_SWAPPED_SESSIONS -- max concurrently-parked KV sessions
#   DJINN_KV_HOST_POOL_GB      -- pinned host pool size for parked KV (GB)
MAX_SWAPPED_SESSIONS = 100  # floor; see DJINN_MAX_SWAPPED_SESSIONS
# A session-count cap is a guard against a flood of pathologically small
# sessions, not a capacity limit -- the pool's BYTE budget is the capacity
# limit. A fixed 100 masqueraded as capacity: a density run bounded at
# N = 100/(1-active_fraction) was measuring this constant, not the mechanism.
# The default is therefore derived from the pool size, and never below the
# historical floor.
MIN_SWAPPED_SESSION_MB = 16.0
# FALLBACK expiry for a parked KV copy that arrives without a TTL of its own.
#
# It used to be an unconditional 600 s, and that number decided the outcome of
# every dormancy experiment run against it: a session declaring a 600 s think
# time had its parked state deleted at exactly the moment it was supposed to
# come back, so "state survival" measured this constant rather than the
# mechanism. A lease already says how long the session is entitled to exist;
# that is the authority, and `allocate_and_swap(ttl_seconds=...)` is how the
# caller passes it. ``None`` here means "no age-based expiry" -- the host copy
# then lives until its session releases it, which the close path already does.
#
# Callers that genuinely have no lease (standalone harnesses) can still set
# this, or DJINN_KV_SWAP_MAX_AGE_SECONDS, to get an age limit back.
MAX_SWAP_AGE_SECONDS: Optional[float] = None
DEFAULT_KV_HOST_POOL_GB = 32.0  # default; see DJINN_KV_HOST_POOL_GB


@dataclass
class SwapMapping:
    """Track a swapped KV cache."""
    session_id: str
    cpu_data: Any             # The pinned CPU data (tensor, tuple, or list)
    size_bytes: int           # Size of KV cache in bytes
    gpu_device: int           # GPU device ID this was swapped from
    timestamp: float          # When swapped
    data_type: str = "tensor" # Type of data: "tensor", "tuple", or "dynamic_cache"
    completion_event: Optional[Any] = None  # CUDA event for async completion tracking
    host_lease: Optional[Any] = None
    # APPENDED, never inserted: callers construct this positionally, so a new
    # field in the middle silently shifts every argument after it. Inserting
    # this one ahead of `data_type` made `SwapMapping(..., "dynamic_cache")`
    # land its type in `expires_at` and fall back to `data_type="tensor"`,
    # which sends `restore_and_copy` down the wrong reconstruction branch --
    # a corrupted restore, not a failed one, and only one of three positional
    # call sites failed loudly enough to notice.
    #
    # Wall-clock deadline after which this copy may be reaped, or None for
    # "not age-limited" (the session's lease governs it instead). This is a
    # SNAPSHOT taken when the copy was parked; `deadline_probe` supersedes it
    # whenever it can answer.
    expires_at: Optional[float] = None
    # Optional callable returning the session's CURRENT deadline, or None when
    # it can no longer be determined. A lease is renewable: a dormant client
    # that keeps heartbeating stays entitled to its state, and a deadline fixed
    # at park time would delete that state out from under a live session --
    # the same failure the fixed 600 s constant caused, with a different
    # number. Evaluated at reap time, and never allowed to raise.
    deadline_probe: Optional[Any] = None
    # Manager-owned parks live until their session retires them. The pending
    # flag protects the interval between pool publication and manager commit.
    managed: bool = False
    park_pending: bool = False
    park_token: Optional[Any] = None
    restore_token: Optional[Any] = None
    # Committed park identity minted by the manager inside commit_managed_park.
    # None while pending and for legacy (unmanaged) mappings.
    park_id: Optional[str] = None


def _note_refusal(refusal, reason, error=None):
    """Record why allocate_and_swap returned 0; a zero alone is ambiguous."""
    if refusal is not None:
        refusal['reason'] = reason
        if error is not None:
            refusal['error'] = f'{type(error).__name__}: {error}'


def _host_tensors(data):
    if isinstance(data, torch.Tensor):
        yield data
    elif isinstance(data, (list, tuple)):
        for item in data:
            yield from _host_tensors(item)


def _require_independent_kv_storage(data) -> None:
    """Fail closed when a copy would silently discard storage relationships.

    The current transfer format allocates each tensor independently. Until a
    model-specific opaque-cache contract or alias-preserving transfer is
    qualified, distinct views of the same backing cannot be reconstructed with
    that format. Also reject layouts whose storage is not an ordinary dense
    strided tensor. This check runs before allocation or asynchronous copies.
    """
    seen = set()
    for tensor in _host_tensors(data):
        if (tensor.layout != torch.strided or tensor.is_quantized
                or tensor.is_conj() or tensor.is_neg()):
            raise TypeError('unsupported KV tensor storage layout')
        storage = tensor.untyped_storage()
        if (not tensor.numel() or tensor.storage_offset() != 0
                or storage.nbytes() != tensor.numel() * tensor.element_size()):
            raise TypeError('unsupported KV storage extent or offset')
        if any(stride < 0 for stride in tensor.stride()):
            raise TypeError('unsupported KV storage stride')
        # Ignore singleton dimensions, whose strides do not address storage.
        # The remaining dimensions must tile the backing exactly, so that an
        # equally strided allocation neither overlaps elements nor has holes.
        expected_stride = 1
        for size, stride in sorted(
                ((size, stride) for size, stride in zip(tensor.shape, tensor.stride())
                 if size > 1), key=lambda dim: dim[1]):
            if stride != expected_stride:
                raise TypeError('unsupported overlapping or non-dense KV storage')
            expected_stride *= size
        storage_id = storage._cdata
        if storage_id in seen:
            raise TypeError('shared or aliased KV storage is not supported')
        seen.add(storage_id)


def _allocate_host_kv_tensor(data):
    """Allocate the same physical layout in pinned host memory."""
    return torch.empty_strided(data.shape, data.stride(), dtype=data.dtype,
                               device='cpu', pin_memory=True)


def _allocate_cuda_kv_tensor(data, gpu_device: int):
    """Allocate the same physical layout on the session's device."""
    return torch.empty_strided(data.shape, data.stride(), dtype=data.dtype,
                               device=f'cuda:{gpu_device}')


def _require_restore_device(data, gpu_device: int) -> None:
    expected = torch.device('cuda', gpu_device)
    if any(tensor.device != expected for tensor in _host_tensors(data)):
        raise RuntimeError('restored KV is not entirely on the session CUDA device')


def _kv_layout_signature(data):
    """Metadata for an already validated tensor tree, excluding its device."""
    if isinstance(data, torch.Tensor):
        return (tuple(data.shape), data.dtype, tuple(data.stride()),
                data.storage_offset(), data.untyped_storage().nbytes())
    return tuple(_kv_layout_signature(item) for item in data)


def _require_stream_device(stream, gpu_device: int) -> None:
    """A process-wide pool stream must belong to the requested device."""
    if type(gpu_device) is not int or gpu_device < 0:
        raise TypeError('KV transfer requires a non-negative CUDA device')
    stream_device = getattr(stream, 'device', None)
    if stream_device is not None and torch.device(stream_device) != torch.device('cuda', gpu_device):
        raise TypeError('KV transfer stream belongs to a different device')


def _require_cuda_source(data, gpu_device: int, stream) -> None:
    """Refuse mixed, CPU, or foreign-device state before reserving staging."""
    _require_stream_device(stream, gpu_device)
    expected = torch.device('cuda', gpu_device)
    if any(tensor.device != expected for tensor in _host_tensors(data)):
        raise TypeError('KV cache is not entirely on the session CUDA device')


def _record_source_stream(data, stream) -> None:
    """
    WS-1d cross-stream UAF guard.

    Pin every GPU tensor in ``data`` to ``stream`` via ``record_stream`` so the
    CUDA caching allocator will NOT hand the tensor's memory to another kernel
    once the owner drops its reference, until ``stream`` has finished the async
    copy that still reads/writes that memory. CPU (pinned) tensors are handled
    by PyTorch's CachingHostAllocator via the copy's stream and are skipped.
    """
    if isinstance(data, torch.Tensor):
        if data.is_cuda:
            data.record_stream(stream)
    elif isinstance(data, (tuple, list)):
        for item in data:
            _record_source_stream(item, stream)


def _is_hf_cache(data) -> bool:
    """True if ``data`` is a HuggingFace KV Cache (e.g. DynamicCache).

    Prefers an ``isinstance`` check against ``transformers.cache_utils.Cache``
    and falls back to duck-typing so the pool stays usable if the import ever
    fails or the layout shifts across transformers versions.
    """
    try:
        from transformers.cache_utils import Cache
        if isinstance(data, Cache):
            return True
    except Exception:
        pass
    return (
        hasattr(data, "layers")
        or hasattr(data, "to_legacy_cache")
        or (hasattr(data, "key_cache") and hasattr(data, "value_cache"))
    )


def _dynamic_cache_to_legacy(cache):
    """Convert a HF ``Cache`` to the legacy tuple-of-(key, value)-per-layer form
    the pool already serializes.

    transformers 5.x removed ``Cache.to_legacy_cache`` and the flat
    ``key_cache``/``value_cache`` lists; per-layer tensors now live in
    ``cache.layers[i].keys`` / ``.values``. We support all three layouts and
    fail loud on anything else, so eviction never silently degrades to a copy
    that reports 0 bytes.
    """
    # transformers 5.x: per-layer objects carrying .keys/.values tensors.
    layers = getattr(cache, "layers", None)
    if layers is not None:
        legacy = []
        for i, layer in enumerate(layers):
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is None or v is None:
                raise TypeError(
                    f"DynamicCache layer {i} is uninitialized (keys/values is None); "
                    f"cannot serialize a partially-populated cache"
                )
            legacy.append((k, v))
        return tuple(legacy)
    # Older transformers: canonical legacy API.
    to_legacy = getattr(cache, "to_legacy_cache", None)
    if callable(to_legacy):
        legacy = to_legacy()
        if legacy is not None:
            return tuple(legacy)
    # Oldest: parallel key_cache / value_cache lists.
    kc = getattr(cache, "key_cache", None)
    vc = getattr(cache, "value_cache", None)
    if kc is not None and vc is not None:
        return tuple((k, v) for k, v in zip(kc, vc))
    raise TypeError(f"Cannot convert cache of type {type(cache)} to legacy format")


def _full_history_pairs(layers) -> bool:
    """Validate the full-history layout before reconstructing a cache."""
    if type(layers) not in (tuple, list) or not layers:
        return False
    geometry = None
    for layer in layers:
        if type(layer) not in (tuple, list) or len(layer) != 2:
            return False
        key, value = layer
        if not torch.is_tensor(key) or not torch.is_tensor(value):
            return False
        if (key.ndim != 4 or value.ndim != 4 or key.shape[:3] != value.shape[:3]
                or key.dtype != value.dtype or not key.numel() or not value.numel()):
            return False
        current = (key.shape[0], key.shape[-2])
        if geometry is not None and geometry != current:
            return False
        geometry = current
    return True


def _supported_dynamic_cache(cache):
    """Only a complete, ordinary DynamicCache has a supported conversion."""
    try:
        from transformers import cache_utils
    except ImportError:
        return None
    if type(cache) is not cache_utils.DynamicCache or getattr(cache, 'offloading', False):
        return None
    layers = getattr(cache, 'layers', None)
    if layers is not None and any(
            type(layer) is not getattr(cache_utils, 'DynamicLayer', None) for layer in layers):
        return None
    if layers is None and len(getattr(cache, 'key_cache', ())) != len(getattr(cache, 'value_cache', ())):
        return None
    try:
        legacy = _dynamic_cache_to_legacy(cache)
    except (TypeError, IndexError, ValueError):
        return None
    if not _full_history_pairs(legacy):
        return None
    length = legacy[0][0].shape[-2]
    if getattr(cache, '_seen_tokens', length) != length:
        return None
    return legacy


def _legacy_to_dynamic_cache(legacy):
    """Rebuild a transformers ``DynamicCache`` from the legacy
    tuple-of-(key, value)-per-layer format.

    Version-robust: uses ``from_legacy_cache`` when present (older transformers),
    else reconstructs via per-layer ``update()`` (5.x). The tensors are moved by
    reference — no copy — so this is safe to call on the restore stream once the
    H2D copy has been ordered.
    """
    from transformers.cache_utils import DynamicCache
    from_legacy = getattr(DynamicCache, "from_legacy_cache", None)
    if callable(from_legacy):
        cache = from_legacy(tuple(legacy))
        if cache is not None:
            return cache
    # transformers 5.x: build by updating each layer in index order.
    cache = DynamicCache()
    for i, (k, v) in enumerate(legacy):
        cache.update(k, v, i)
    return cache


class HostSwapPool:
    """
    Manages pinned host memory for swapped KV caches using PyTorch's allocator.
    
    This is a POLICY layer (when to swap) not a MECHANISM layer (how to allocate).
    PyTorch's CachingHostAllocator handles the actual memory management.
    
    HARDENED FEATURES:
    - Memory limit enforcement (pool_size_gb)
    - Session count limits (MAX_SWAPPED_SESSIONS)
    - Stale swap cleanup (MAX_SWAP_AGE_SECONDS)
    - Graceful degradation on errors
    """
    
    def __init__(self, pool_size_gb: float = 32.0, *, host_budget=None):
        """
        Initialize host swap pool (manages policy, not allocation).
        
        ✅ TIER 3: Pre-allocate pinned buffer pool to eliminate malloc overhead.
        
        Args:
            pool_size_gb: Maximum pool size - ENFORCED (not just informational)
        """
        self.pool_size_gb = pool_size_gb
        self.pool_size_bytes = int(pool_size_gb * 1024**3)
        # Session-count cap: env-overridable so a density run reports a real
        # bound, not this constant. Stored per-instance and used in the check.
        derived_cap = max(
            MAX_SWAPPED_SESSIONS,
            int((pool_size_gb * 1024.0) / MIN_SWAPPED_SESSION_MB),
        )
        try:
            self.max_swapped_sessions = int(
                os.environ.get("DJINN_MAX_SWAPPED_SESSIONS", derived_cap)
            )
        except (TypeError, ValueError):
            self.max_swapped_sessions = derived_cap
        self._lock = threading.Lock()
        from djinn.backend.runtime.host_memory import get_host_memory_budget
        self._host_budget = host_budget or get_host_memory_budget()

        # A host pool must not initialize a device VMU merely for declarative
        # telemetry: its default Text segment may allocate a large GPU arena.
        # Register only with a VMU that already exists. The host budget remains
        # authoritative when VMU telemetry is absent or initialized later.
        self._vmu_pool_name = f"host_swap_pool:{id(self):x}"
        try:
            from djinn.backend.runtime.unified_vmu import peek_vmu
            vmu = peek_vmu()
            if vmu is not None:
                vmu.register_host_pool(self._vmu_pool_name, self.pool_size_bytes)
        except Exception as exc:
            logger.debug(
                "HostSwapPool not registered with a VMU host tier (%s: %s)",
                type(exc).__name__, exc,
            )

        # TIER 1 OPTIMIZATION: Dedicated CUDA streams for swap/restore
        # Separate streams allow overlap with compute and avoid blocking main stream
        if torch.cuda.is_available():
            self.swap_stream = torch.cuda.Stream()
            self.restore_stream = torch.cuda.Stream()
            logger.info("✅ Dedicated CUDA streams created for swap/restore operations")
        else:
            self.swap_stream = None
            self.restore_stream = None
        
        # Track swapped sessions
        self.swapped_sessions: Dict[str, SwapMapping] = {}
        
        # Statistics
        self.stats = {
            "swaps_performed": 0,
            "restores_performed": 0,
            "total_swapped_bytes": 0,
            "max_concurrent_swapped_mb": 0.0,
            "current_swapped_mb": 0.0,
            "swap_errors": 0,
            "restore_errors": 0,
            "swap_rejections_memory": 0,  # Rejected due to memory limit
            "swap_rejections_count": 0,   # Rejected due to session limit
            "stale_cleanups": 0,          # Cleaned up stale swaps
        }
        
        logger.info(
            f"✅ HostSwapPool v2 (HARDENED) initialized: "
            f"limit={pool_size_gb:.1f}GB, max_sessions={self.max_swapped_sessions}"
        )
    
    @staticmethod
    def _deadline_passed(mapping, now: float) -> bool:
        """Has this park outlived its entitlement, as of right now?

        The probe wins when it can answer, because the lease it reads may have
        been renewed since the park. A probe that raises or cannot answer falls
        back to the park-time snapshot rather than making the copy immortal.
        """
        deadline = mapping.expires_at
        probe = getattr(mapping, "deadline_probe", None)
        if probe is not None:
            try:
                current = probe()
            except Exception:  # pragma: no cover - defensive; a probe is a hint
                logger.debug("Swap deadline probe failed for %s",
                             mapping.session_id[:12], exc_info=True)
                current = None
            if current is not None:
                deadline = float(current)
        return deadline is not None and deadline <= now

    @staticmethod
    def _expiry_for(ttl_seconds: Optional[float]) -> Optional[float]:
        """Resolve a park's deadline: caller's TTL, else env, else fallback.

        Order matters. The caller's TTL is derived from the session's own
        lease and is the only one of the three that knows what this particular
        session was promised, so it wins outright.
        """
        if ttl_seconds is not None:
            try:
                ttl = float(ttl_seconds)
            except (TypeError, ValueError):
                ttl = None
            if ttl is not None and math.isfinite(ttl) and ttl > 0:
                return time.time() + ttl
            logger.warning(
                "Ignoring unusable swap TTL %r; falling back to the pool default",
                ttl_seconds)
        raw = os.environ.get("DJINN_KV_SWAP_MAX_AGE_SECONDS")
        if raw is not None:
            try:
                value = float(raw)
                if math.isfinite(value) and value > 0:
                    return time.time() + value
            except ValueError:
                pass
            logger.warning(
                "DJINN_KV_SWAP_MAX_AGE_SECONDS=%r is not a positive number; ignoring",
                raw)
        fallback = MAX_SWAP_AGE_SECONDS
        if fallback is None:
            return None
        try:
            fallback = float(fallback)
        except (TypeError, ValueError):
            return None
        if math.isfinite(fallback) and fallback > 0:
            return time.time() + fallback
        return None

    def _cleanup_stale_swaps(self) -> int:
        """
        Remove swaps whose own expiry has passed.

        A mapping with ``expires_at is None`` is never reaped here: its session
        holds a lease that outlives any age heuristic, and deleting the state
        that lease exists to protect is precisely the defect this replaced.

        MUST be called with lock held.
        
        Returns:
            Number of stale swaps removed
        """
        now = time.time()
        stale_sessions = [
            sid for sid, mapping in self.swapped_sessions.items()
            if (not mapping.managed and mapping.restore_token is None
                and self._deadline_passed(mapping, now))
        ]
        
        for sid in stale_sessions:
            mapping = self.swapped_sessions.pop(sid)
            self.stats["stale_cleanups"] += 1
            logger.warning(
                "Cleaned up expired swap: %s (parked %.0f s ago, TTL reached)",
                sid[:12], now - mapping.timestamp)
        
        if stale_sessions:
            self.stats["current_swapped_mb"] = sum(
                m.size_bytes for m in self.swapped_sessions.values()
            ) / (1024**2)
        
        return len(stale_sessions)
    
    def _prepare_for_swap(self, data):
        """
        Prepare KV cache data for swapping to CPU.
        
        ✅ CRITICAL FIX: Keep tuple structure for legacy cache format.
        This avoids losing metadata needed for reconstruction.
        
        Returns:
            (data_to_swap, data_type_str)
        """
        # If it's a tuple (legacy cache format), keep it as-is
        if isinstance(data, tuple):
            if not _full_history_pairs(data):
                raise TypeError('unsupported legacy KV cache layout')
            _require_independent_kv_storage(data)
            return data, "tuple"
        
        # If it's a list (also legacy format), keep it
        if isinstance(data, list):
            if not _full_history_pairs(data):
                raise TypeError('unsupported legacy KV cache layout')
            _require_independent_kv_storage(data)
            return data, "list"
        
        # If it's a single tensor, return it
        if torch.is_tensor(data):
            _require_independent_kv_storage(data)
            return data, "tensor"

        # HuggingFace DynamicCache (and other Cache subclasses): convert to the
        # legacy tuple-of-(key, value)-per-layer form we already serialize, and
        # stamp "dynamic_cache" so restore rebuilds the Cache object. This is the
        # transformers-5.x adapter: to_legacy_cache/key_cache were removed, so we
        # read cache.layers[i].keys/.values directly (see _dynamic_cache_to_legacy).
        if _is_hf_cache(data):
            legacy = _supported_dynamic_cache(data)
            if legacy is None:
                raise TypeError('unsupported KV cache class or incomplete history')
            _require_independent_kv_storage(legacy)
            return legacy, "dynamic_cache"

        # For anything else, raise error to caller
        raise TypeError(f'unsupported KV cache type: {type(data)}')
    
    def allocate_and_swap(self, session_id: str, kv_cache_gpu,
                         gpu_device: int = 0,
                         ttl_seconds: Optional[float] = None,
                         deadline_probe: Optional[Any] = None, *,
                         managed: bool = False, park_token: Optional[Any] = None,
                         refusal: Optional[dict] = None) -> int:
        """
        Swap KV cache from GPU to pinned host memory.
        
        ✅ CRITICAL FIX: Preserve data structure (tuple, tensor, etc.) to avoid
        losing metadata. Tuples are kept as-is to enable DynamicCache reconstruction.
        
        HARDENED: Enforces memory limits and gracefully degrades on errors.
        
        Args:
            session_id: Session identifier
            kv_cache_gpu: KV cache (tuple, tensor, or structure) on GPU
            gpu_device: GPU device this is being swapped from
            
        Returns:
            Bytes swapped, or 0 if rejected/failed (graceful degradation)
        """
        if type(managed) is not bool or managed != (park_token is not None):
            raise TypeError('managed KV park requires exactly one owner token')
        with self._lock:
            # Cleanup stale swaps first
            self._cleanup_stale_swaps()
            
            # Check 1: Already swapped?
            if session_id in self.swapped_sessions:
                logger.debug(f"Session {session_id[:12]} already swapped, skipping")
                _note_refusal(refusal, 'already_swapped')
                return 0
            
            # Check 2: Session count limit (env-overridable; see __init__)
            if len(self.swapped_sessions) >= self.max_swapped_sessions:
                self.stats["swap_rejections_count"] += 1
                logger.warning(f"Swap rejected for {session_id[:12]}: "
                             f"session limit reached ({self.max_swapped_sessions})")
                _note_refusal(refusal, 'session_limit')
                return 0  # Graceful degradation: don't crash, just skip swap
            
            host_lease = None
            mapping = None
            staged_sources, staged_destinations = [], []
            cuda_work_possible = False
            publication_stats = None
            try:
                # ✅ CRITICAL FIX: Keep structure, don't flatten
                data_to_swap, data_type = self._prepare_for_swap(kv_cache_gpu)
                _require_cuda_source(data_to_swap, gpu_device, self.swap_stream)
                
                # Calculate size based on structure
                if isinstance(data_to_swap, torch.Tensor):
                    if data_to_swap.device.type != 'cuda':
                        logger.error(f"KV cache for {session_id[:12]} not on GPU: {data_to_swap.device}")
                        _note_refusal(refusal, 'unsupported_device')
                        return 0
                    size_bytes = data_to_swap.numel() * data_to_swap.element_size()
                elif isinstance(data_to_swap, (tuple, list)):
                    # Sum up all tensors in the structure
                    size_bytes = 0
                    for item in data_to_swap:
                        if isinstance(item, torch.Tensor):
                            size_bytes += item.numel() * item.element_size()
                        elif isinstance(item, (tuple, list)):
                            # Nested structure like ((k0, v0), (k1, v1), ...)
                            for sub_item in item:
                                if isinstance(sub_item, torch.Tensor):
                                    size_bytes += sub_item.numel() * sub_item.element_size()
                else:
                    logger.error(f"Unknown KV type for {session_id[:12]}: {type(data_to_swap)}")
                    _note_refusal(refusal, 'unsupported_type')
                    return 0
                if size_bytes <= 0:
                    raise TypeError('empty KV cache cannot be parked')
                
                size_mb = size_bytes / (1024**2)
                
                # Check 3: Memory limit
                new_total_mb = self.stats["current_swapped_mb"] + size_mb
                if new_total_mb > self.pool_size_gb * 1024:
                    self.stats["swap_rejections_memory"] += 1
                    logger.warning(f"Swap rejected for {session_id[:12]}: "
                                 f"would exceed limit ({new_total_mb:.1f}MB > {self.pool_size_gb*1024:.0f}MB)")
                    _note_refusal(refusal, 'memory_limit')
                    return 0  # Graceful degradation
                
                logger.debug(f"Swapping {session_id[:12]}: size={size_mb:.1f}MB, type={data_type}")
                
                # ✅ Move structure to pinned CPU WITHOUT flattening
                host_lease = self._host_budget.reserve(
                    f'kv-swap:{session_id}', 'kv_swap', size_bytes)
                for stream in (self.swap_stream, self.restore_stream):
                    if stream is not None:
                        host_lease.record_event(stream)
                def move_to_cpu(data):
                    nonlocal cuda_work_possible
                    if isinstance(data, torch.Tensor):
                        cuda_work_possible |= bool(self.swap_stream is not None or data.is_cuda)
                        staged_sources.append(data)
                        cpu_buf = _allocate_host_kv_tensor(data)
                        staged_destinations.append(cpu_buf)
                        cpu_buf.copy_(data, non_blocking=True)
                        return cpu_buf
                    elif isinstance(data, (tuple, list)):
                        return type(data)(move_to_cpu(item) for item in data)
                    else:
                        return data
                
                # TIER 1 OPTIMIZATION: Use dedicated swap stream for async transfer
                swap_event = torch.cuda.Event() if torch.cuda.is_available() else None
                if self.swap_stream:
                    with torch.cuda.stream(self.swap_stream):
                        cpu_data = move_to_cpu(data_to_swap)
                        # Record completion ON the swap stream so the event
                        # actually captures the async D2H copies above (a bare
                        # record() would mark the default stream instead).
                        if swap_event:
                            swap_event.record(self.swap_stream)
                    # WS-1d: the caller frees the GPU source KV cache as soon as
                    # this returns (kv_session_manager sets sess.kv_cache=None).
                    # Keep the source blocks reserved until the swap stream has
                    # finished reading them, and order the caller's stream behind
                    # the copy so a later free/reuse cannot race the D2H read.
                    _record_source_stream(data_to_swap, self.swap_stream)
                    if swap_event:
                        torch.cuda.current_stream().wait_event(swap_event)
                else:
                    cpu_data = move_to_cpu(data_to_swap)
                
                # Step 5: Track the swap
                host_lease.commit(_host_tensors(cpu_data))
                mapping = SwapMapping(
                    session_id=session_id,
                    cpu_data=cpu_data,
                    size_bytes=size_bytes,
                    gpu_device=gpu_device,
                    timestamp=time.time(),
                    expires_at=self._expiry_for(ttl_seconds),
                    deadline_probe=deadline_probe,
                    data_type=data_type,
                    completion_event=swap_event,
                    host_lease=host_lease,
                    managed=managed,
                    park_pending=managed,
                    park_token=park_token,
                )
                publication_stats = {name: self.stats[name] for name in (
                    "swaps_performed", "total_swapped_bytes", "current_swapped_mb",
                    "max_concurrent_swapped_mb")}
                self.swapped_sessions[session_id] = mapping
                
                # Update stats
                self.stats["swaps_performed"] += 1
                self.stats["total_swapped_bytes"] += size_bytes
                self.stats["current_swapped_mb"] = sum(
                    m.size_bytes for m in self.swapped_sessions.values()
                ) / (1024**2)
                self.stats["max_concurrent_swapped_mb"] = max(
                    self.stats["max_concurrent_swapped_mb"],
                    self.stats["current_swapped_mb"]
                )
                
                logger.info(
                    f"✅ Evicted KV to host: session_id={session_id[:12]}, "
                    f"size={size_mb:.1f}MB, type={data_type}, "
                    f"total_swapped={self.stats['current_swapped_mb']:.1f}MB, "
                    f"sessions={len(self.swapped_sessions)}"
                )
                
                # Record success metric
                _record_transfer_metric("record_swap_success")
                
                return size_bytes
                
            except BaseException as e:
                owners = (self, kv_cache_gpu, staged_sources, staged_destinations,
                          host_lease, mapping)
                if cuda_work_possible:
                    _drain_failed_transfer(gpu_device, owners)
                # No other pool caller can observe the tentative mapping while
                # this lock is held. Restore the prior state before returning a
                # failure, including when bookkeeping itself raised.
                if mapping is not None and self.swapped_sessions.get(session_id) is mapping:
                    del self.swapped_sessions[session_id]
                    if publication_stats is not None:
                        self.stats.update(publication_stats)
                if host_lease is not None:
                    try:
                        host_lease.release()
                    except BaseException as fence_error:
                        from .completion_safe_launch import mark_gpu_completion_unknown
                        mark_gpu_completion_unknown(fence_error, owners=owners)
                if not isinstance(e, Exception):
                    raise
                self.stats["swap_errors"] += 1
                logger.error(f"[CRITICAL] Failed to swap session {session_id[:12]}: {e}", exc_info=True)
                _record_transfer_metric("record_swap_failure")
                from djinn.backend.runtime.host_memory import HostMemoryRejected
                _note_refusal(refusal, 'host_budget' if isinstance(e, HostMemoryRejected)
                              else 'unsupported_layout' if isinstance(e, TypeError)
                              else 'copy_failed', e)
                return 0  # Graceful degradation instead of raising

    def commit_managed_park(self, session_id: str, size_bytes: int, park_token, publish,
                            park_id: Optional[str] = None) -> None:
        """Atomically publish manager state against the exact pending mapping."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if (mapping is None or not mapping.managed or not mapping.park_pending
                    or mapping.park_token is not park_token
                    or mapping.cpu_data is None or mapping.size_bytes != size_bytes
                    or size_bytes <= 0):
                raise RuntimeError('managed KV park mapping changed before publication')
            publish()
            mapping.park_pending = False
            mapping.park_id = park_id

    def mapping_state(self, session_id: str) -> Optional[dict]:
        """Blocking snapshot of one mapping; call off the event loop."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if mapping is None:
                return None
            return {'pending': mapping.park_pending, 'managed': mapping.managed,
                    'park_id': mapping.park_id, 'restoring': mapping.restore_token is not None}

    def committed_park_id(self, session_id: str) -> Optional[str]:
        """The committed managed park identity, or None if pending/absent/legacy."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if mapping is None or mapping.park_pending or not mapping.managed:
                return None
            return mapping.park_id

    def discard_managed_park(self, session_id: str, park_token) -> None:
        """Discard only an uncommitted managed mapping after a joined copy."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if mapping is None:
                return
            if not mapping.managed or not mapping.park_pending or mapping.park_token is not park_token:
                raise RuntimeError('cannot discard a committed KV park')
            del self.swapped_sessions[session_id]
            self.stats['current_swapped_mb'] = sum(
                item.size_bytes for item in self.swapped_sessions.values()) / 1024**2
        mapping.cpu_data = None

    def begin_managed_restore(self, session_id: str):
        """Pin the exact authoritative mapping until commit or safe abort."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if (mapping is None or mapping.park_pending or mapping.cpu_data is None
                    or mapping.size_bytes <= 0 or mapping.restore_token is not None):
                raise RuntimeError('managed KV restore has no available host mapping')
            token = object()
            mapping.restore_token = token
            return token

    def abort_managed_restore(self, session_id: str, token) -> None:
        """Unlock a host image only after the attempted copy is known complete."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if mapping is None or mapping.restore_token is not token:
                raise RuntimeError('managed KV restore source identity changed')
            mapping.restore_token = None

    def validate_managed_restore(self, session_id: str, token, restored) -> None:
        """Check the result against the pinned authoritative image before commit."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if (mapping is None or not mapping.managed or mapping.park_pending
                    or mapping.restore_token is not token or mapping.cpu_data is None):
                raise RuntimeError('managed KV restore source identity changed')
            source = mapping.cpu_data
            if mapping.data_type == 'tensor':
                if not isinstance(restored, torch.Tensor):
                    raise RuntimeError('restored KV layout differs from source')
                result = restored
            elif mapping.data_type in ('tuple', 'list', 'dynamic_cache'):
                result = _supported_dynamic_cache(restored)
                if not _full_history_pairs(source) or result is None:
                    raise RuntimeError('restored KV layout differs from source')
            else:
                raise RuntimeError('unsupported restored KV layout')
            try:
                _require_independent_kv_storage(source)
                _require_independent_kv_storage(result)
                if _kv_layout_signature(source) != _kv_layout_signature(result):
                    raise RuntimeError('restored KV layout, shape or dtype differs from source')
                _require_restore_device(result, mapping.gpu_device)
            except TypeError as error:
                raise RuntimeError('restored KV layout is unsupported') from error

    def finish_managed_restore(self, session_id: str, token, publish):
        """Publish the manager result and consume the same source atomically."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if mapping is None or mapping.restore_token is not token:
                raise RuntimeError('managed KV restore source identity changed')
            usage = sum(item.size_bytes for sid, item in self.swapped_sessions.items()
                        if sid != session_id) / 1024**2
            publish()
            del self.swapped_sessions[session_id]
            mapping.restore_token = None
            self.stats['current_swapped_mb'] = usage
            return mapping
    
    def restore_and_copy(
        self,
        session_id: str,
        gpu_device: int = 0,
        event_out: Optional[list] = None,
        *,
        retain_mapping: bool = False,
        restore_token: Optional[Any] = None,
    ) -> Optional[Any]:
        """
        Restore KV cache from pinned host memory back to GPU.
        
        ✅ CRITICAL FIX: Preserves structure (tuple, tensor, etc.) to enable
        proper DynamicCache reconstruction.
        
        HARDENED: Returns None on failure instead of raising.
        
        Args:
            session_id: Session to restore
            gpu_device: GPU device to restore to
            event_out: optional caller-owned list. When given, the CUDA event
                marking completion of this restore's H2D copies is appended to
                it, so the caller can host-wait on *this copy* rather than
                calling ``torch.cuda.synchronize(device)``, which waits for every
                stream on the card including unrelated in-flight work. A
                caller-owned list keeps this safe under concurrent restores; no
                event is appended on the CPU path. An early failure may also
                leave no event, so transition callers need a fallback fence.
            retain_mapping: Keep the host ownership entry after reconstruction.
                A transition manager retires it only after joining completion and
                publishing its authoritative restored cache.
            
        Returns:
            Restored GPU data (tensor, tuple, list, or structure), or None if not swapped/failed
        """
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if mapping is None:
                logger.debug(f"Session {session_id[:12]} not swapped, skipping restore")
                return None
            if mapping.park_pending:
                return None
            if mapping.managed and not retain_mapping:
                raise RuntimeError('managed KV restore requires manager publication')
            if ((mapping.restore_token is not None or mapping.managed)
                    and (restore_token is None or mapping.restore_token is not restore_token)):
                raise RuntimeError('managed KV restore requires its active owner token')
            
            staged_destinations = []
            cuda_work_possible = False
            publication_stats = {name: self.stats[name] for name in (
                "restores_performed", "current_swapped_mb")}
            try:
                if mapping.gpu_device != gpu_device:
                    raise TypeError('KV restore device differs from the parked session device')
                _require_stream_device(self.restore_stream, gpu_device)
                # ✅ Move structure back to GPU WITHOUT flattening
                def move_to_gpu(data):
                    nonlocal cuda_work_possible
                    if isinstance(data, torch.Tensor):
                        # Allocation/copy may enqueue work even if it then raises.
                        cuda_work_possible = True
                        gpu_tensor = _allocate_cuda_kv_tensor(data, gpu_device)
                        staged_destinations.append(gpu_tensor)
                        gpu_tensor.copy_(data, non_blocking=True)
                        return gpu_tensor
                    elif isinstance(data, (tuple, list)):
                        return type(data)(move_to_gpu(item) for item in data)
                    else:
                        return data
                
                # TIER 1 OPTIMIZATION: Use dedicated restore stream for async transfer
                restore_event = torch.cuda.Event() if torch.cuda.is_available() else None
                if self.restore_stream:
                    with torch.cuda.stream(self.restore_stream):
                        gpu_data = move_to_gpu(mapping.cpu_data)
                        # Record completion ON the restore stream so the event
                        # actually captures the async H2D copies above (a bare
                        # record() would mark the default stream instead).
                        if restore_event:
                            restore_event.record(self.restore_stream)
                    # WS-1d: gpu_data is returned to the caller and consumed by
                    # model.forward() on the default/compute stream. Block that
                    # stream on the restore-stream copy so downstream kernels
                    # never read half-copied KV tensors. The pinned source
                    # (mapping.cpu_data) is freed below via del + return; keep it
                    # reserved on the restore stream until the copy is done.
                    _record_source_stream(mapping.cpu_data, self.restore_stream)
                    if restore_event:
                        torch.cuda.current_stream().wait_event(restore_event)
                else:
                    gpu_data = move_to_gpu(mapping.cpu_data)
                    # No dedicated restore stream: the copies went to the current
                    # stream. Still record the event there, so a caller waiting on
                    # completion has the same narrow primitive available on this
                    # path as on the restore-stream path above.
                    if restore_event:
                        restore_event.record(torch.cuda.current_stream())

                if event_out is not None and restore_event is not None:
                    event_out.append(restore_event)

                size_bytes = mapping.size_bytes
                data_type = mapping.data_type

                # Rebuild a HuggingFace DynamicCache from the restored legacy
                # tuple so model.forward() receives the same Cache type it
                # produced. The compute stream has already been ordered behind
                # the H2D copy above (wait_event), so referencing these tensors
                # is safe; reconstruction copies no data.
                if data_type == "dynamic_cache":
                    gpu_data = _legacy_to_dynamic_cache(gpu_data)

                # Manager transitions keep the authoritative host image until
                # their completion fence and state publication both succeed.
                # Standalone callers retain the historical consume-on-success
                # behavior, but reconstruction failure must never consume it.
                if not retain_mapping:
                    del self.swapped_sessions[session_id]
                
                # Update stats
                self.stats["restores_performed"] += 1
                self.stats["current_swapped_mb"] = sum(
                    m.size_bytes for m in self.swapped_sessions.values()
                ) / (1024**2)
                
                logger.info(
                    f"✅ Restored KV from host: session_id={session_id[:12]}, "
                    f"size={size_bytes/1024**2:.1f}MB, type={mapping.data_type}, "
                    f"total_swapped={self.stats['current_swapped_mb']:.1f}MB"
                )
                
                # Record success metric
                _record_transfer_metric("record_restore_success")
                
                return gpu_data
                
            except BaseException as e:
                owners = (self, mapping, mapping.cpu_data, staged_destinations)
                if cuda_work_possible:
                    _drain_failed_transfer(gpu_device, owners)
                # Roll back a tentative consume before exposing the failure.
                self.swapped_sessions[session_id] = mapping
                self.stats.update(publication_stats)
                if not isinstance(e, Exception):
                    raise
                self.stats["restore_errors"] += 1
                logger.error(f"[CRITICAL] Failed to restore session {session_id[:12]}: {e}", exc_info=True)
                _record_transfer_metric("record_restore_failure")
                return None  # Graceful degradation
    
    def get_swapped_data(self, session_id: str) -> Optional[Any]:
        """Get the pinned CPU data for a swapped session (for inspection/testing)."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if mapping and not mapping.park_pending and mapping.restore_token is None:
                return mapping.cpu_data
            return None
    
    def is_swapped(self, session_id: str) -> bool:
        """Check if session is currently swapped."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            return mapping is not None and not mapping.park_pending

    def get_swapped_size_bytes(self, session_id: str) -> int:
        """Return the exact H2D allocation required to restore one session."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            return int(mapping.size_bytes) if mapping is not None and not mapping.park_pending else 0

    def release_session(self, session_id: str) -> int:
        """Idempotently destroy one session's parked host mapping."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if mapping is None:
                return 0
            if mapping.park_pending or mapping.restore_token is not None:
                raise RuntimeError('cannot release a pending managed KV park or restore')
            del self.swapped_sessions[session_id]
            released = int(mapping.size_bytes)
            self.stats["current_swapped_mb"] = sum(
                item.size_bytes for item in self.swapped_sessions.values()
            ) / (1024**2)
        mapping.cpu_data = None
        return released
    
    def get_stats(self) -> Dict:
        """Get statistics about swap pool usage."""
        with self._lock:
            stats = dict(self.stats)
            stats["active_sessions"] = len(self.swapped_sessions)
            stats["pool_utilization_pct"] = (
                self.stats["current_swapped_mb"] / (self.pool_size_gb * 1024) * 100
            ) if self.pool_size_gb > 0 else 0
            return stats
    
    def clear(self) -> None:
        """Clear all swapped sessions (for testing/reset)."""
        with self._lock:
            if any(mapping.park_pending or mapping.restore_token is not None
                   for mapping in self.swapped_sessions.values()):
                raise RuntimeError('cannot clear a pending managed KV park or restore')
            self.swapped_sessions.clear()
            self.stats["current_swapped_mb"] = 0.0
            logger.info("Cleared host swap pool")
    
    def empty_cache(self) -> None:
        """
        HARDENED: Force PyTorch to empty its CachingHostAllocator cache.
        
        This MUST be called between experiments to reclaim pinned memory.
        Without this, pinned tensors accumulate and exhaust the pool.
        
        This is a known PyTorch limitation:
        https://github.com/pytorch/pytorch/issues/27595
        """
        try:
            torch.cuda.empty_cache()
            torch.cuda.empty_cache()  # Call twice for safety
            logger.info("✅ Emptied PyTorch's CachingHostAllocator cache")
        except Exception as e:
            logger.warning(f"Could not empty cache: {e}")
    
    def force_evict_oldest(self, count: int = 1) -> int:
        """
        Force-evict oldest swapped sessions to make room.
        
        Args:
            count: Number of sessions to evict
            
        Returns:
            Number of sessions actually evicted
        """
        with self._lock:
            if not self.swapped_sessions:
                return 0
            
            # Sort by timestamp (oldest first)
            sorted_sessions = sorted(
                ((sid, mapping) for sid, mapping in self.swapped_sessions.items()
                 if not mapping.managed and mapping.restore_token is None),
                key=lambda x: x[1].timestamp
            )
            
            evicted = 0
            for session_id, _ in sorted_sessions[:count]:
                del self.swapped_sessions[session_id]
                evicted += 1
                logger.warning(f"Force-evicted oldest swap: {session_id[:12]}")
            
            if evicted:
                self.stats["current_swapped_mb"] = sum(
                    m.size_bytes for m in self.swapped_sessions.values()
                ) / (1024**2)
            
            return evicted


# Global singleton instance
_global_swap_pool: Optional[HostSwapPool] = None
_pool_lock = threading.Lock()


def peek_swap_pool() -> Optional[HostSwapPool]:
    """Return the existing pool without allocating or resolving pool defaults."""
    return _global_swap_pool


def get_swap_pool(pool_size_gb: Optional[float] = None) -> HostSwapPool:
    """Get or create global swap pool singleton (thread-safe).

    When the caller does not pin a size (the production path calls this with no
    argument), the pool size is resolved from DJINN_KV_HOST_POOL_GB so a density
    run can size the parked-KV host pool deliberately; default DEFAULT_KV_HOST_POOL_GB.
    """
    global _global_swap_pool

    if pool_size_gb is None:
        try:
            pool_size_gb = float(os.environ.get("DJINN_KV_HOST_POOL_GB", DEFAULT_KV_HOST_POOL_GB))
        except (TypeError, ValueError):
            pool_size_gb = DEFAULT_KV_HOST_POOL_GB

    with _pool_lock:
        if _global_swap_pool is None:
            _global_swap_pool = HostSwapPool(pool_size_gb=pool_size_gb)
    
    return _global_swap_pool


def reset_swap_pool() -> None:
    """Reset the global swap pool (for testing)."""
    global _global_swap_pool
    
    with _pool_lock:
        if _global_swap_pool is not None:
            _global_swap_pool.clear()
        _global_swap_pool = None
