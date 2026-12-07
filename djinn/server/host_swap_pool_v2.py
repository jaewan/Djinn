"""
Host Swap Pool v2 (HARDENED): Pinned host memory management with safety limits.

Purpose:
- Provide pinned memory for KV cache eviction (swap-to-CPU)
- Track which sessions are swapped
- Enable fast restore with DMA transfers
- Apply per-pool logical admission limits (not a host-wide physical pin cap)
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
# model-v1 pre-pins at most this much of the KV host pool at startup (see
# prepin_request); parks that do not fit fall back to per-tensor pinned memory.
DEFAULT_MODEL_V1_PREPIN_GB = 1.0


def prepin_request(pool_size_bytes: int, environ=None):
    """(bytes to pre-pin, explicitly requested) for the KV host slab.

    DJINN_KV_HOST_PREPIN_GB=x pins min(x GiB, pool); DJINN_KV_HOST_PREPIN=1 pins
    the whole pool and =0 disables it. Unset, the model-v1 serving profile pins
    min(1 GiB, pool) and other profiles pin nothing. An explicit request that
    cannot be honoured must stop the worker; the implicit default only reports.
    """
    env = os.environ if environ is None else environ
    size = env.get("DJINN_KV_HOST_PREPIN_GB")
    flag = env.get("DJINN_KV_HOST_PREPIN")
    if size is not None:
        value = float(size)
        if not math.isfinite(value) or value < 0:
            raise ValueError("DJINN_KV_HOST_PREPIN_GB must be a finite non-negative GiB value")
        return min(pool_size_bytes, int(value * 1024**3)), value > 0
    if flag is not None:
        if flag not in ("0", "1"):
            raise ValueError("DJINN_KV_HOST_PREPIN must be 0 or 1")
        return (pool_size_bytes if flag == "1" else 0), flag == "1"
    if env.get("DJINN_DEPLOYMENT_PROFILE") == "model-v1":
        return min(pool_size_bytes, int(DEFAULT_MODEL_V1_PREPIN_GB * 1024**3)), False
    return 0, False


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
    # True while the pool is allocating/issuing the copy outside its lock.
    # A staging entry is a reservation: no reader, reaper or release may touch it.
    staging: bool = False
    # Parked from Djinn-owned KV prefix views (kv_append): the host image is a
    # dense copy of the logical prefix, and restore re-reserves append capacity.
    prefix_layout: bool = False
    # Set by finish_managed_restore: the pool kept this image as clean, so the
    # caller must not clear cpu_data.
    retained: bool = False
    # The worker-owned image of a public opening this mapping references instead
    # of a private copy (SharedHostImage). Charged once, by the image.
    shared: Optional[Any] = None


class SharedHostImage:
    """One immutable host copy of a public opening, referenced by every park of it.

    Its tensors and host lease live while any mapping references it (refcount); the
    opening holds only a weak reference. Exactness is by identity: a park shares the
    image only if its KV is the very opening object the image was copied from.
    """
    __slots__ = ("cpu_data", "size_bytes", "data_type", "gpu_device", "prefix_layout",
                 "host_lease", "completion_event", "__weakref__")

    def __init__(self, mapping):
        self.cpu_data = mapping.cpu_data
        self.size_bytes = int(mapping.size_bytes)
        self.data_type = mapping.data_type
        self.gpu_device = mapping.gpu_device
        self.prefix_layout = mapping.prefix_layout
        self.host_lease = mapping.host_lease
        self.completion_event = mapping.completion_event


def shared_images_enabled() -> bool:
    return os.environ.get('DJINN_KV_SHARED_HOST_IMAGE', '0') == '1'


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


def _require_independent_kv_storage(data, owned_prefix: bool = False) -> None:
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
        from .kv_append import is_owned, is_prefix_view
        if is_prefix_view(tensor):
            # Only prefix views of buffers kv_append allocated (dense
            # [B,H,C,D] backing, offset 0, ownership tag) have a known
            # reconstruction: a dense image of the prefix, restored into a
            # fresh owned buffer. Any other prefix view is refused.
            if not (owned_prefix and is_owned(tensor)):
                raise TypeError('KV prefix storage layout is not supported for parking')
            if storage._cdata in seen:
                raise TypeError('shared or aliased KV storage is not supported')
            seen.add(storage._cdata)
            continue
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
    """Allocate the same supported physical layout in pinned host memory.

    An owned prefix view parks as a dense copy of its logical prefix.
    """
    from .kv_append import is_prefix_view
    if is_prefix_view(data):
        return torch.empty(data.shape, dtype=data.dtype, device='cpu', pin_memory=True)
    return torch.empty_strided(data.shape, data.stride(), dtype=data.dtype,
                               device='cpu', pin_memory=True)


def _allocate_cuda_kv_tensor(data, gpu_device: int):
    """Allocate the parked tensor's physical layout on the session's device."""
    return torch.empty_strided(data.shape, data.stride(), dtype=data.dtype,
                               device=f'cuda:{gpu_device}')


def _allocate_cuda_prefix_kv_tensor(data, gpu_device: int):
    """Restore a prefix-layout park into a fresh kv_append-owned buffer.

    The buffer has append capacity and a write extent equal to its length.
    """
    if data.ndim != 4:
        return _allocate_cuda_kv_tensor(data, gpu_device)
    from .kv_append import allocate_prefix
    return allocate_prefix(tuple(data.shape), data.dtype, f'cuda:{gpu_device}')


def _map_kv_tensors(data, move_tensor):
    """Map tensor leaves without a self-referential per-transfer closure.

    Source and destination staging lists must live through completion/failure
    handling, but a recursive local function can form a cycle that retains
    those lists until an unrelated Python garbage collection.
    """
    if torch.is_tensor(data):
        return move_tensor(data)
    if isinstance(data, (tuple, list)):
        return type(data)(_map_kv_tensors(item, move_tensor) for item in data)
    return data


def _require_restore_device(data, gpu_device: int) -> None:
    expected = torch.device('cuda', gpu_device)
    if any(tensor.device != expected for tensor in _host_tensors(data)):
        raise RuntimeError('restored KV is not entirely on the session CUDA device')


def _has_prefix_views(data) -> bool:
    from .kv_append import is_prefix_view
    return any(is_prefix_view(tensor) for tensor in _host_tensors(data))


def _clean_mb(pool) -> float:
    clean = getattr(pool, '_clean', None) or {}
    return sum(m.size_bytes for m, _ in clean.values()) / (1024**2)


def _forget_image(mapping) -> None:
    """Drop a retained image's backing. The host lease is released by its
    finalizer, which never blocks on an outstanding copy (an explicit release
    would synchronize the pool's streams under the pool lock)."""
    mapping.cpu_data = None
    mapping.host_lease = None
    mapping.shared = None


def _kv_logical_signature(data):
    if isinstance(data, torch.Tensor):
        return (tuple(data.shape), data.dtype)
    return tuple(_kv_logical_signature(item) for item in data)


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
    copy that still reads/writes that memory. CPU (pinned) tensors are skipped:
    a copy_ records an event on its host block, but a pitched driver copy
    (djinn.server.copy2d) does not; host images stay alive by construction (slab
    regions reclaim after their own events; non-slab images are held by a host
    lease whose release synchronizes the pool streams).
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
        # Clean host images (default on; DJINN_KV_RETAIN_CLEAN_HOST=0 disables): after a managed
        # restore the host image is kept, tagged by the caller with the state
        # identity it equals. A later park of the same unchanged state reuses
        # it instead of copying. Retained bytes count against the pool and are
        # evicted LRU before any park is refused. Never visible as swapped.
        from collections import OrderedDict
        self._clean = OrderedDict()   # session_id -> (SwapMapping, tag)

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
        
        # Optional pre-pinned slab for parked KV (see pinned_kv_slab.py).
        self._slab = None
        self._slab_lease = None
        self.slab_error = None
        self.slab_bytes_requested, self.slab_explicit = prepin_request(self.pool_size_bytes)
        if self.slab_bytes_requested > 0 and torch.cuda.is_available():
            try:
                from .pinned_kv_slab import PinnedKVSlab
                slab = PinnedKVSlab(self.slab_bytes_requested,
                                    streams=(self.swap_stream, self.restore_stream))
                # Pinned for the worker's lifetime: charge it once, up front.
                self._slab_lease = self._host_budget.retain(
                    'kv-host-slab', 'kv_host_slab', [slab._base])
                self._slab = slab
                logger.info("Pre-pinned KV host slab: %.1f MiB", slab.capacity / 1024**2)
            except Exception as error:  # reported, never silent
                self.slab_error = f"{type(error).__name__}: {error}"
                logger.error("Pre-pinned KV host slab unavailable: %s", self.slab_error)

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
            "prepinned_parks": 0,         # parks served from the pre-pinned slab
            "prepin_fallbacks": 0,        # slab enabled but no region fitted
            "clean_retained": 0,          # host images kept after a restore
            "clean_parks": 0,             # parks that reused a clean image (no copy)
            "clean_mismatches": 0,        # retained image no longer equal to the state
            "clean_evictions": 0,         # retained images dropped for capacity
            "prepin_strict_rejections": 0,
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
                and not mapping.park_pending and self._deadline_passed(mapping, now))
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
            ) / (1024**2) + _clean_mb(self)
        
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
            _require_independent_kv_storage(data, owned_prefix=True)
            return data, "tuple"
        
        # If it's a list (also legacy format), keep it
        if isinstance(data, list):
            if not _full_history_pairs(data):
                raise TypeError('unsupported legacy KV cache layout')
            _require_independent_kv_storage(data, owned_prefix=True)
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
            _require_independent_kv_storage(legacy, owned_prefix=True)
            return legacy, "dynamic_cache"

        # For anything else, raise error to caller
        raise TypeError(f'unsupported KV cache type: {type(data)}')
    
    def allocate_and_swap(self, session_id: str, kv_cache_gpu,
                         gpu_device: int = 0,
                         ttl_seconds: Optional[float] = None,
                         deadline_probe: Optional[Any] = None, *,
                         managed: bool = False, park_token: Optional[Any] = None,
                         refusal: Optional[dict] = None, chunk_hook=None,
                         clean_tag: Optional[Any] = None, opening: Optional[Any] = None) -> int:
        """
        Swap KV cache from GPU to pinned host memory.

        Three phases so the pool lock is never held across host allocation,
        copy issue or a failure drain (other sessions' commits and restores
        take this lock, some on the server event loop):

        1. under the lock: limits, then a reserved in-flight placeholder
           (``park_pending``, ``staging``, no ``cpu_data``) that every reader,
           reaper and release path already treats as unavailable;
        2. without the lock: pinned allocation and D2H issue on the swap stream;
        3. under the lock: publish into the placeholder, or remove it.

        Returns bytes swapped, or 0 if rejected/failed (graceful degradation;
        ``refusal`` says why).

        ``chunk_hook`` (transfer_chunks.ChunkYield, optional) is called before
        each tensor copy; it may complete the copies issued so far and yield
        the GPU guard to queued work. GpuCompletionUnknown raised by it (or by
        the drain) propagates after rollback instead of returning 0.

        ``clean_tag``: the identity of the state being parked. When the image
        retained by the last managed restore carries an equal tag (and the same
        logical layout), it is re-published without a copy.
        """
        if type(managed) is not bool or managed != (park_token is not None):
            raise TypeError('managed KV park requires exactly one owner token')
        from djinn.backend.runtime.host_memory import HostMemoryRejected
        from .split_kv_state import SplitKV, dense_span
        split = kv_cache_gpu if type(kv_cache_gpu) is SplitKV else None

        def refuse_failure(error):
            self.stats["swap_errors"] += 1
            logger.error(f"[CRITICAL] Failed to swap session {session_id[:12]}: {error}",
                         exc_info=(type(error), error, error.__traceback__))
            _record_transfer_metric("record_swap_failure")
            _note_refusal(refusal, 'host_budget' if isinstance(error, HostMemoryRejected)
                          else 'unsupported_layout' if isinstance(error, TypeError)
                          else 'copy_failed', error)
            return 0

        # -- Phase 1: admission and reservation under the lock ----------------
        host_lease = None
        dropped = []
        try:
            with self._lock:
                clean_parked = self._park_clean_locked(session_id, kv_cache_gpu, split, gpu_device,
                                                 clean_tag, ttl_seconds, deadline_probe,
                                                 managed, park_token, dropped)
        finally:
            del dropped
        if clean_parked is not None:
            _record_transfer_metric("record_swap_success")
            return clean_parked
        if opening is not None and (split is not None or kv_cache_gpu is not opening.cache
                                    or not shared_images_enabled()):
            opening = None
        if opening is not None:
            with self._lock:
                shared_parked = self._park_shared_locked(
                    session_id, opening, gpu_device, ttl_seconds, deadline_probe, managed, park_token)
            if shared_parked is not None:
                _record_transfer_metric("record_swap_success")
                return shared_parked
        with self._lock:
            self._cleanup_stale_swaps()
            if session_id in self.swapped_sessions:
                logger.debug(f"Session {session_id[:12]} already swapped, skipping")
                _note_refusal(refusal, 'already_swapped')
                return 0
            if len(self.swapped_sessions) >= self.max_swapped_sessions:
                self.stats["swap_rejections_count"] += 1
                logger.warning(f"Swap rejected for {session_id[:12]}: "
                             f"session limit reached ({self.max_swapped_sessions})")
                _note_refusal(refusal, 'session_limit')
                return 0
            try:
                if split is None:
                    data_to_swap, data_type = self._prepare_for_swap(kv_cache_gpu)
                    _require_cuda_source(data_to_swap, gpu_device, self.swap_stream)
                else:
                    for source in (split.base, split.tail):
                        _require_cuda_source(source, gpu_device, self.swap_stream)
                    data_to_swap = tuple(tuple(torch.empty(
                        (*t.shape[:2], split.get_seq_length(), t.shape[-1]),
                        device="meta", dtype=t.dtype) for t in pair) for pair in split.base)
                    data_type = "tuple"
                if isinstance(data_to_swap, torch.Tensor):
                    if data_to_swap.device.type != 'cuda':
                        logger.error(f"KV cache for {session_id[:12]} not on GPU: {data_to_swap.device}")
                        _note_refusal(refusal, 'unsupported_device')
                        return 0
                    size_bytes = data_to_swap.numel() * data_to_swap.element_size()
                elif isinstance(data_to_swap, (tuple, list)):
                    size_bytes = 0
                    for item in data_to_swap:
                        if isinstance(item, torch.Tensor):
                            size_bytes += item.numel() * item.element_size()
                        elif isinstance(item, (tuple, list)):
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
                # In-flight placeholders count toward the limit: they are reservations.
                new_total_mb = self._reserved_mb() + size_mb
                while new_total_mb > self.pool_size_gb * 1024 and self._evict_clean_locked():
                    new_total_mb = self._reserved_mb() + size_mb
                if new_total_mb > self.pool_size_gb * 1024:
                    self.stats["swap_rejections_memory"] += 1
                    logger.warning(f"Swap rejected for {session_id[:12]}: "
                                 f"would exceed limit ({new_total_mb:.1f}MB > {self.pool_size_gb*1024:.0f}MB)")
                    _note_refusal(refusal, 'memory_limit')
                    return 0
                region, region_offsets = None, None
                # Optional strict mode bounds this pool's own pinned KV images
                # to the slab. It does not cap other pinned allocations in the
                # process, CUDA libraries, or the rest of the host.
                strict_slab = os.environ.get('DJINN_KV_HOST_PREPIN_STRICT', '0') == '1'
                if strict_slab and self._slab is None:
                    self.stats['prepin_strict_rejections'] += 1
                    _note_refusal(refusal, 'slab_unavailable')
                    return 0
                if self._slab is not None:
                    from .pinned_kv_slab import region_layout
                    from .kv_append import is_prefix_view
                    sources = list(_host_tensors(data_to_swap))
                    region_dense = [is_prefix_view(t) for t in sources]
                    region_offsets, region_bytes = region_layout(sources, region_dense)
                    region = self._slab.allocate(region_bytes)
                    while region is None and self._evict_clean_locked():
                        region = self._slab.allocate(region_bytes)
                    if region is None:
                        if strict_slab:
                            self.stats['prepin_strict_rejections'] += 1
                            _note_refusal(refusal, 'slab_exhausted')
                            return 0
                        self.stats["prepin_fallbacks"] += 1
                # A slab region is already charged by the slab lease; the park
                # lease then only carries stream events and release ordering.
                while True:
                    try:
                        host_lease = self._host_budget.reserve(
                            f'kv-swap:{session_id}', 'kv_swap', 0 if region is not None else size_bytes)
                        break
                    except HostMemoryRejected:
                        if not self._evict_clean_locked():
                            raise
                for stream in (self.swap_stream, self.restore_stream):
                    if stream is not None:
                        host_lease.record_event(stream)
            except BaseException as error:
                if host_lease is not None:
                    host_lease.release()
                if not isinstance(error, Exception):
                    raise
                return refuse_failure(error)
            mapping = SwapMapping(
                session_id=session_id, cpu_data=None, size_bytes=size_bytes,
                gpu_device=gpu_device, timestamp=time.time(),
                expires_at=self._expiry_for(ttl_seconds), deadline_probe=deadline_probe,
                data_type=data_type, host_lease=host_lease, managed=managed,
                park_pending=True, park_token=park_token, staging=True,
                prefix_layout=_has_prefix_views(data_to_swap))
            self.swapped_sessions[session_id] = mapping
            self.stats["current_swapped_mb"] = self._reserved_mb()

        # -- Phase 2: allocation and copy issue without the lock ---------------
        staged_sources, staged_destinations = [], []
        staging_lease = None
        cuda_work_possible = False
        try:
            def move_tensor_to_cpu(data):
                nonlocal cuda_work_possible
                cuda_work_possible |= bool(self.swap_stream is not None or data.is_cuda)
                if chunk_hook is not None:
                    chunk_hook.before_copy(data.numel() * data.element_size(), self.swap_stream)
                staged_sources.append(data)
                if region is not None:
                    index = len(staged_destinations)
                    cpu_buf = region.tensor_like(data, region_offsets[index], dense=region_dense[index])
                else:
                    cpu_buf = _allocate_host_kv_tensor(data)
                staged_destinations.append(cpu_buf)
                # A prefix view parks by one pitched copy (no device temporary).
                from .copy2d import copy_2d
                if not copy_2d(cpu_buf, data):
                    if chunk_hook is not None and not data.is_contiguous():
                        chunk_hook.disable('runtime_fallback')   # stages on the device
                    cpu_buf.copy_(data, non_blocking=True)
                return cpu_buf

            def pack_split():
                from .copy2d import copy_2d
                nonlocal cuda_work_possible, staging_lease
                staging = None
                device_stage = None
                pending = []
                used = 0

                from .gpu_reservation import get_gpu_reservation_controller
                controller = get_gpu_reservation_controller()
                largest = max(_host_tensors(data_to_swap), key=lambda t: t.nbytes)
                free, _ = torch.cuda.mem_get_info(gpu_device)
                if free >= controller.safety_margin_bytes + largest.nbytes:
                    # This scratch is local to the swap stream. Split parks
                    # hold the execution guard until its transfer fence.
                    device_stage = torch.empty(largest.numel(), dtype=largest.dtype,
                                               device=f"cuda:{gpu_device}")
                    staged_sources.append(device_stage)

                def flush():
                    nonlocal used
                    if pending:
                        torch.cuda.current_stream(gpu_device).synchronize()
                    for target, source in pending:
                        target.copy_(source)
                    pending.clear()
                    used = 0

                def stage(target, source):
                    nonlocal staging, staging_lease, used
                    flat = dense_span(source)
                    if staging is None:
                        largest = max(
                            (dense_span(t) for group in (split.base, split.tail)
                             for pair in group for t in pair), key=lambda t: t.numel())
                        from .pinned_kv_slab import region_layout
                        batch_bytes = max(largest.nbytes, min(64 << 20, largest.nbytes * 4))
                        for nbytes in dict.fromkeys((batch_bytes, largest.nbytes)):
                            layout = torch.empty(nbytes // largest.element_size(), dtype=largest.dtype,
                                                 device="meta")
                            _, extent = region_layout((layout,))
                            scratch_region = self._slab.allocate(extent) if self._slab is not None else None
                            if scratch_region is not None:
                                staging = scratch_region.tensor_like(layout, 0)
                                break
                            if not strict_slab:
                                try:
                                    staging_lease = self._host_budget.reserve(
                                        f"kv-swap:{session_id}", "kv_swap_staging", extent)
                                except HostMemoryRejected:
                                    continue
                                staging = torch.empty(layout.shape, dtype=layout.dtype, pin_memory=True, device="cpu")
                                break
                        if staging is None:
                            raise HostMemoryRejected("HOST_PAYLOAD_LIMIT: split KV staging is unavailable")
                        staged_destinations.append(staging)
                    if flat.dtype != staging.dtype:
                        raise TypeError("split KV staging requires one dtype")
                    if used + flat.numel() > staging.numel():
                        flush()
                    window = staging.narrow(0, used, flat.numel())
                    window.copy_(flat, non_blocking=True)
                    pending.append((target, window.as_strided(source.shape, source.stride(),
                                                               window.storage_offset())))
                    used += flat.numel()

                output = []
                output_index = 0
                for templates, base, tail in zip(data_to_swap, split.base, split.tail, strict=True):
                    pair = []
                    for template, prefix, suffix in zip(templates, base, tail, strict=True):
                        if region is None:
                            target = torch.empty(template.shape, dtype=template.dtype,
                                                 device="cpu", pin_memory=True)
                        else:
                            target = region.tensor_like(template, region_offsets[output_index])
                        output_index += 1
                        staged_destinations.append(target)
                        cuda_work_possible = True
                        if device_stage is not None:
                            packed = device_stage[:template.numel()].view(template.shape)
                            packed.narrow(-2, 0, prefix.shape[-2]).copy_(prefix)
                            packed.narrow(-2, prefix.shape[-2], suffix.shape[-2]).copy_(suffix)
                            target.copy_(packed, non_blocking=True)
                        else:
                            offset = 0
                            for source in (prefix, suffix):
                                length = source.shape[-2]
                                destination = target.narrow(-2, offset, length)
                                if destination.is_contiguous() and source.is_contiguous():
                                    destination.copy_(source, non_blocking=True)
                                elif not copy_2d(destination, source):
                                    stage(destination, source)
                                offset += length
                        pair.append(target)
                    output.append(tuple(pair))
                flush()
                return tuple(output)

            if chunk_hook is not None:
                from . import copy2d
                if split is not None or any(copy2d.stages(t) for t in _host_tensors(data_to_swap)):
                    chunk_hook.disable('staging_copy')
            swap_event = torch.cuda.Event() if torch.cuda.is_available() else None
            if self.swap_stream:
                with torch.cuda.stream(self.swap_stream):
                    cpu_data = (pack_split() if split is not None else
                                _map_kv_tensors(data_to_swap, move_tensor_to_cpu))
                    # Record ON the swap stream so the event captures the D2H copies.
                    if swap_event:
                        swap_event.record(self.swap_stream)
                # WS-1d: the caller frees the source as soon as it publishes; keep
                # its blocks reserved until the swap stream has read them, and
                # order the caller's stream behind the copy.
                if split is None:
                    _record_source_stream(data_to_swap, self.swap_stream)
                if swap_event:
                    torch.cuda.current_stream().wait_event(swap_event)
            else:
                cpu_data = (pack_split() if split is not None else
                                _map_kv_tensors(data_to_swap, move_tensor_to_cpu))
            if staging_lease is not None:
                staging_lease.release()
                staging_lease = None
            host_lease.commit(() if region is not None else _host_tensors(cpu_data))
            # Bookkeeping before publication shares the rollback path.
            logger.info(
                f"✅ Evicted KV to host: session_id={session_id[:12]}, "
                f"size={size_mb:.1f}MB, type={data_type}")
        except BaseException as error:
            owners = (self, kv_cache_gpu, staged_sources, staged_destinations, host_lease, staging_lease, mapping)
            drained = False
            try:
                if cuda_work_possible:
                    # Device-wide drain must not run under the pool lock. If it
                    # marks completion unknown it raises and the owners above,
                    # including the host lease, stay quarantined (not released).
                    _drain_failed_transfer(gpu_device, owners)
                drained = True
            finally:
                with self._lock:
                    if self.swapped_sessions.get(session_id) is mapping:
                        del self.swapped_sessions[session_id]
                    self.stats["current_swapped_mb"] = self._reserved_mb()
                if drained:
                    try:
                        if staging_lease is not None:
                            staging_lease.release()
                        host_lease.release()
                    except BaseException as fence_error:
                        from .completion_safe_launch import mark_gpu_completion_unknown
                        mark_gpu_completion_unknown(fence_error, owners=owners)
            from .completion_safe_launch import GpuCompletionUnknown
            if not isinstance(error, Exception) or isinstance(error, GpuCompletionUnknown):
                raise
            return refuse_failure(error)

        # -- Phase 3: publication under the lock --------------------------------
        with self._lock:
            if self.swapped_sessions.get(session_id) is not mapping or not mapping.staging:
                # Nothing may remove a staging placeholder; fail closed if one did.
                raise RuntimeError('KV park placeholder changed during staging')
            mapping.cpu_data = cpu_data
            mapping.completion_event = swap_event
            mapping.staging = False
            mapping.park_pending = managed  # managed parks stay pending until commit
            if opening is not None and split is None and data_type in ('tuple', 'list', 'dynamic_cache'):
                # The first park of this opening: its copy becomes the shared image.
                import weakref
                mapping.shared = SharedHostImage(mapping)
                mapping.host_lease = None            # owned by the image now
                opening.host_image = weakref.ref(mapping.shared)
                self.stats['shared_images'] = self.stats.get('shared_images', 0) + 1
            self.stats["swaps_performed"] += 1
            self.stats["total_swapped_bytes"] += size_bytes
            if region is not None:
                self.stats["prepinned_parks"] += 1
            self.stats["current_swapped_mb"] = self._reserved_mb()
            self.stats["max_concurrent_swapped_mb"] = max(
                self.stats["max_concurrent_swapped_mb"], self.stats["current_swapped_mb"])
        _record_transfer_metric("record_swap_success")
        return size_bytes

    def _reserved_mb(self) -> float:
        """Committed, in-flight and retained clean host images. Caller holds the lock."""
        mappings = [*self.swapped_sessions.values(), *(m for m, _ in self._clean.values())]
        images = {id(m.shared): m.shared.size_bytes for m in mappings if m.shared is not None}
        return (sum(m.size_bytes for m in mappings if m.shared is None)
                + sum(images.values())) / (1024**2)

    @staticmethod
    def retain_clean_enabled() -> bool:
        return os.environ.get('DJINN_KV_RETAIN_CLEAN_HOST', '1') == '1'

    def _evict_clean_locked(self) -> bool:
        """Drop the least recently retained clean image; False if none. Lock held."""
        if not self._clean:
            return False
        _, (mapping, _) = self._clean.popitem(last=False)
        self.stats['clean_evictions'] += 1
        _forget_image(mapping)
        return True

    def _drop_clean_locked(self, session_id: str) -> None:
        entry = self._clean.pop(session_id, None)
        if entry is not None:
            mapping = entry[0]
            _forget_image(mapping)

    def _park_clean_locked(self, session_id, kv_cache_gpu, split, gpu_device, clean_tag,
                           ttl_seconds, deadline_probe, managed, park_token, dropped):
        """Re-publish a retained clean image as this park, or drop a stale one.

        Returns the parked size, or None to continue with a copying park.
        """
        entry = self._clean.pop(session_id, None)
        if entry is None:
            return None
        mapping, tag = entry
        reuse = False
        pairs = ('tuple', 'list', 'dynamic_cache')   # one host image format: (k, v) per layer
        if (clean_tag is not None and tag == clean_tag and split is None
                and session_id not in self.swapped_sessions and mapping.cpu_data is not None
                and mapping.gpu_device == gpu_device):
            try:
                data, data_type = self._prepare_for_swap(kv_cache_gpu)
                reuse = ((data_type == mapping.data_type
                          or (data_type in pairs and mapping.data_type in pairs))
                         and _kv_logical_signature(data) == _kv_logical_signature(mapping.cpu_data))
            except (TypeError, ValueError):
                reuse = False
        if not reuse:
            self.stats['clean_mismatches'] += 1
            _forget_image(mapping)
            dropped.append(mapping)
            return None
        mapping.timestamp = time.time()
        mapping.expires_at = self._expiry_for(ttl_seconds)
        mapping.deadline_probe = deadline_probe
        mapping.completion_event = None   # the image was complete before its restore
        mapping.managed = managed
        mapping.park_pending = managed
        mapping.park_token = park_token
        mapping.staging = False
        mapping.park_id = None
        mapping.restore_token = None
        # Restore must rebuild exactly what a copying park of this source would.
        mapping.data_type = data_type
        mapping.prefix_layout = _has_prefix_views(data)
        self.swapped_sessions[session_id] = mapping
        self.stats['clean_parks'] += 1
        self.stats['current_swapped_mb'] = self._reserved_mb()
        return int(mapping.size_bytes)

    def _park_shared_locked(self, session_id, opening, gpu_device, ttl_seconds, deadline_probe,
                            managed, park_token):
        """Publish a park of exactly ``opening`` as a reference to its shared image.

        Returns the parked (logical) size, or None to continue with a copying park.
        """
        ref = getattr(opening, 'host_image', None)
        image = ref() if ref is not None else None
        if (image is None or image.cpu_data is None or image.gpu_device != gpu_device
                or session_id in self.swapped_sessions
                or len(self.swapped_sessions) >= self.max_swapped_sessions):
            return None
        self._cleanup_stale_swaps()
        self.swapped_sessions[session_id] = SwapMapping(
            session_id=session_id, cpu_data=image.cpu_data, size_bytes=image.size_bytes,
            gpu_device=gpu_device, timestamp=time.time(), data_type=image.data_type,
            completion_event=image.completion_event, host_lease=None,
            expires_at=self._expiry_for(ttl_seconds), deadline_probe=deadline_probe,
            managed=managed, park_pending=managed, park_token=park_token,
            prefix_layout=image.prefix_layout, shared=image)
        self.stats['shared_parks'] = self.stats.get('shared_parks', 0) + 1
        self.stats['current_swapped_mb'] = self._reserved_mb()
        return image.size_bytes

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
            return {'pending': mapping.park_pending, 'staging': mapping.staging,
                    'managed': mapping.managed,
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
            if (not mapping.managed or not mapping.park_pending or mapping.staging
                    or mapping.park_token is not park_token):
                raise RuntimeError('cannot discard a committed or staging KV park')
            del self.swapped_sessions[session_id]
            self.stats["current_swapped_mb"] = self._reserved_mb()
        mapping.cpu_data = None
        mapping.shared = None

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

    def pinned_read_pairs(self, session_id, token):
        """Return the dense, immutable image covered by an existing managed pin."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if (mapping is None or not mapping.managed or mapping.park_pending
                    or mapping.restore_token is not token or mapping.cpu_data is None):
                raise RuntimeError("parked read no longer owns this host image")
            if mapping.data_type not in ("dynamic_cache", "legacy_tuple", "tuple", "legacy_list", "list"):
                raise ValueError("parked read requires a decoder KV pair per layer")
            return tuple(tuple(pair) for pair in mapping.cpu_data)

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
                _require_independent_kv_storage(result, owned_prefix=mapping.prefix_layout)
                if mapping.prefix_layout:
                    # Dense image restored into owned buffers with capacity:
                    # same logical shape/dtype, physical strides differ by design.
                    if _kv_logical_signature(source) != _kv_logical_signature(result):
                        raise RuntimeError('restored KV shape or dtype differs from source')
                elif _kv_layout_signature(source) != _kv_layout_signature(result):
                    raise RuntimeError('restored KV layout, shape or dtype differs from source')
                _require_restore_device(result, mapping.gpu_device)
            except TypeError as error:
                raise RuntimeError('restored KV layout is unsupported') from error

    def finish_managed_restore(self, session_id: str, token, publish, clean_tag=None):
        """Publish the manager result and consume the same source atomically.

        With ``clean_tag`` (unless DJINN_KV_RETAIN_CLEAN_HOST=0) the consumed image
        is retained as clean, tagged with the identity of the state it equals;
        the returned mapping is then still owned by the pool (the caller must
        not clear its ``cpu_data``) and ``mapping.retained`` is True.
        """
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if mapping is None or mapping.restore_token is not token:
                raise RuntimeError('managed KV restore source identity changed')
            publish()
            del self.swapped_sessions[session_id]
            mapping.restore_token = None
            retain = (clean_tag is not None and mapping.managed and mapping.cpu_data is not None
                      and self.retain_clean_enabled())
            mapping.retained = retain
            if retain:
                self._drop_clean_locked(session_id)
                self._clean[session_id] = (mapping, clean_tag)
                self.stats['clean_retained'] += 1
            self.stats['current_swapped_mb'] = self._reserved_mb()
            return mapping

    def drop_clean(self, session_id: str) -> None:
        """Forget a retained clean image (its state changed or ended)."""
        with self._lock:
            self._drop_clean_locked(session_id)
            self.stats['current_swapped_mb'] = self._reserved_mb()

    def clean_bytes(self) -> int:
        with self._lock:
            return sum(m.size_bytes for m, _ in self._clean.values())
    
    def restore_and_copy(
        self,
        session_id: str,
        gpu_device: int = 0,
        event_out: Optional[list] = None,
        *,
        retain_mapping: bool = False,
        restore_token: Optional[Any] = None,
        chunk_hook=None,
        restore_trace=None,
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
            chunk_hook: optional transfer_chunks.ChunkYield, called before each
                tensor copy (it may yield the GPU guard between chunks). Every
                destination is allocated before the first copy, so device
                memory is fully held before any yield.
            
        Returns:
            Restored GPU data (tensor, tuple, list, or structure), or None if not swapped/failed
        """
        # Phase 1 (lock): validate and pin. A managed restore is already pinned
        # by its owner token; a legacy restore gets an internal pin so no
        # release, reaper or concurrent restore can take the source mid-copy.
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
            pin = None
            if mapping.restore_token is None:
                pin = mapping.restore_token = object()
            source = mapping.cpu_data

        # Phase 2 (no lock): device allocation and H2D issue.
        staged_destinations = []
        cuda_work_possible = False
        try:
            if mapping.gpu_device != gpu_device:
                raise TypeError('KV restore device differs from the parked session device')
            _require_stream_device(self.restore_stream, gpu_device)

            pairs = []

            def allocate_on_gpu(data):
                nonlocal cuda_work_possible
                # Allocation may enqueue work even if it then raises.
                cuda_work_possible = True
                gpu_tensor = (_allocate_cuda_prefix_kv_tensor(data, gpu_device)
                              if mapping.prefix_layout
                              else _allocate_cuda_kv_tensor(data, gpu_device))
                staged_destinations.append(gpu_tensor)
                pairs.append((data, gpu_tensor))
                return gpu_tensor

            def move_tensors_to_gpu():
                # Two passes: every destination is allocated before the first
                # copy (and before any chunk yield), then the copies are issued.
                if restore_trace is not None:
                    restore_trace["allocation_start"] = time.monotonic()
                gpu_data = _map_kv_tensors(source, allocate_on_gpu)
                if restore_trace is not None:
                    restore_trace.update(allocation_end=time.monotonic(), tensor_count=len(pairs),
                                         prefix_layout=mapping.prefix_layout)
                # Destinations are allocated on restore_stream but consumed on
                # the compute stream(s) and the caller's stream: mark them used
                # there, so a block freed by compute is not reused by a later
                # restore until compute's queued work is done (I5; see
                # compute_streams). Before any copy, so failure paths are covered.
                cuda_destinations = [dst for _src, dst in pairs if getattr(dst, 'is_cuda', False)]
                if cuda_destinations:
                    from . import compute_streams
                    compute_streams.record_consumers(cuda_destinations, extra=(caller_stream,))
                from . import copy2d
                if chunk_hook is not None and any(copy2d.stages(dst, src) for src, dst in pairs):
                    # copy_ into a strided destination stages a device temporary:
                    # it must not be allocated after other work was admitted.
                    chunk_hook.disable('staging_copy')
                copy_2d = copy2d.copy_2d
                timing = None
                if restore_trace is not None:
                    restore_trace["copy_submit_start"] = time.monotonic()
                    if cuda_destinations:
                        timing = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                        timing[0].record()
                for data, gpu_tensor in pairs:
                    if chunk_hook is not None:
                        chunk_hook.before_copy(data.numel() * data.element_size(), self.restore_stream)
                    if not copy_2d(gpu_tensor, data):
                        if chunk_hook is not None and not gpu_tensor.is_contiguous():
                            chunk_hook.disable('runtime_fallback')
                        gpu_tensor.copy_(data, non_blocking=True)
                if restore_trace is not None:
                    if timing is not None:
                        timing[1].record()
                        restore_trace["_copy_events"] = timing
                    restore_trace["copy_submit_end"] = time.monotonic()
                return gpu_data

            restore_event = torch.cuda.Event() if torch.cuda.is_available() else None
            # The caller's stream, captured before entering restore_stream's
            # context (inside it, current_stream() would be restore_stream).
            # Only with real CUDA state (destinations exist by now on the
            # served path); CPU rigs that fake availability must not touch it.
            caller_stream = (torch.cuda.current_stream(gpu_device)
                             if torch.cuda.is_available() and torch.cuda.is_initialized() else None)
            if self.restore_stream:
                with torch.cuda.stream(self.restore_stream):
                    gpu_data = move_tensors_to_gpu()
                    # Record ON the restore stream so the event captures the H2D copies.
                    if restore_event:
                        restore_event.record(self.restore_stream)
                # WS-1d: keep the pinned source reserved on the restore stream
                # until it is read.
                _record_source_stream(source, self.restore_stream)
                # Orders the CALLING thread's current stream (not necessarily
                # the compute stream) behind the copies: the ordering for direct
                # callers that read the result on that stream without a sync
                # (tests/test_ws1d_kv_swap_cross_stream.py). The manager's
                # restore runs on a transfer thread and is ordered by
                # host-waiting on event_out before publication; there this
                # wait is redundant, not a substitute.
                # Destinations allocated on restore_stream are record_stream'd
                # for the registered compute streams and this caller's stream
                # (compute_streams), so block reuse no longer depends on every
                # step host-syncing before the guard is released.
                if restore_event:
                    torch.cuda.current_stream().wait_event(restore_event)
            else:
                gpu_data = move_tensors_to_gpu()
                if restore_event:
                    restore_event.record(torch.cuda.current_stream())
            if event_out is not None and restore_event is not None:
                event_out.append(restore_event)
            if mapping.data_type == "dynamic_cache":
                # Reconstruction copies no data; compute is already ordered behind H2D.
                gpu_data = _legacy_to_dynamic_cache(gpu_data)
            logger.info(
                f"✅ Restored KV from host: session_id={session_id[:12]}, "
                f"size={mapping.size_bytes/1024**2:.1f}MB, type={mapping.data_type}")
        except BaseException as e:
            owners = (self, mapping, source, staged_destinations)
            drained = False
            try:
                if cuda_work_possible:
                    # Device-wide drain must not run under the pool lock.
                    _drain_failed_transfer(gpu_device, owners)
                drained = True
            finally:
                # On unknown completion keep the pin: the source may still be read.
                with self._lock:
                    if drained and pin is not None and mapping.restore_token is pin:
                        mapping.restore_token = None
            from .completion_safe_launch import GpuCompletionUnknown
            if not isinstance(e, Exception) or isinstance(e, GpuCompletionUnknown):
                raise
            self.stats["restore_errors"] += 1
            logger.error(f"[CRITICAL] Failed to restore session {session_id[:12]}: {e}", exc_info=True)
            _record_transfer_metric("record_restore_failure")
            return None  # Graceful degradation; the host image is untouched

        # Phase 3 (lock): unpin and, for standalone callers, consume.
        with self._lock:
            if self.swapped_sessions.get(session_id) is not mapping:
                raise RuntimeError('KV restore source changed while pinned')
            if pin is not None:
                mapping.restore_token = None
            if not retain_mapping:
                del self.swapped_sessions[session_id]
            self.stats["restores_performed"] += 1
            self.stats["current_swapped_mb"] = self._reserved_mb()
        _record_transfer_metric("record_restore_success")
        return gpu_data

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

    def restore_device_bytes(self, session_id: str) -> tuple:
        """Device bytes and KV length for the preserved-layout restore."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            data = None if mapping is None else mapping.cpu_data
            prefix_layout = bool(mapping is not None and mapping.prefix_layout)
        if data is None:
            return 0, 0
        from .kv_append import chunk_tokens
        slack = chunk_tokens() if prefix_layout else 0
        total, length, staging = 0, 0, 0
        for tensor in _host_tensors(data):
            if tensor.ndim == 4:
                length = max(length, int(tensor.shape[-2]))
            if prefix_layout and tensor.ndim == 4:
                b, h, n, d = tensor.shape
                total += b * h * (n + slack) * d * tensor.element_size()
                # A non-contiguous H2D destination stages through one dense
                # device temporary of the tensor's logical size.
                staging = max(staging, tensor.numel() * tensor.element_size())
            else:
                total += tensor.untyped_storage().nbytes()
        return total + staging, int(length)

    def get_swapped_size_bytes(self, session_id: str) -> int:
        """Return the exact H2D allocation required to restore one session."""
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            return int(mapping.size_bytes) if mapping is not None and not mapping.park_pending else 0

    def release_session(self, session_id: str) -> int:
        """Idempotently destroy one session's parked host mapping."""
        with self._lock:
            self._drop_clean_locked(session_id)
            mapping = self.swapped_sessions.get(session_id)
            if mapping is None:
                self.stats["current_swapped_mb"] = self._reserved_mb()
                return 0
            if mapping.park_pending or mapping.restore_token is not None:
                raise RuntimeError('cannot release a pending managed KV park or restore')
            del self.swapped_sessions[session_id]
            released = int(mapping.size_bytes)
            self.stats["current_swapped_mb"] = self._reserved_mb()
        mapping.cpu_data = None
        mapping.shared = None
        return released
    
    def release_idle_session(self, session_id: str) -> int:
        """Release a quiescent mapping; 0 (not an error) while one is in flight.

        For orphan reconciliation, which must never take a mapping that an
        active park, staging copy or restore owns.
        """
        with self._lock:
            mapping = self.swapped_sessions.get(session_id)
            if mapping is None or mapping.park_pending or mapping.restore_token is not None:
                if session_id in self._clean:
                    self._drop_clean_locked(session_id)
                    self.stats["current_swapped_mb"] = self._reserved_mb()
                return 0
            del self.swapped_sessions[session_id]
            released = int(mapping.size_bytes)
            self.stats["current_swapped_mb"] = self._reserved_mb()
        mapping.cpu_data = None
        mapping.shared = None
        return released

    def get_stats(self) -> Dict:
        """Get statistics about swap pool usage."""
        with self._lock:
            stats = dict(self.stats)
            stats["active_sessions"] = len(self.swapped_sessions)
            stats["pool_utilization_pct"] = (
                self.stats["current_swapped_mb"] / (self.pool_size_gb * 1024) * 100
            ) if self.pool_size_gb > 0 else 0
        stats["slab"] = self._slab.snapshot() if self._slab is not None else None
        stats["slab_error"] = self.slab_error
        stats["slab_bytes_requested"] = self.slab_bytes_requested
        return stats
    
    def clear(self) -> None:
        """Clear all swapped sessions (for testing/reset)."""
        with self._lock:
            if any(mapping.park_pending or mapping.restore_token is not None
                   for mapping in self.swapped_sessions.values()):
                raise RuntimeError('cannot clear a pending managed KV park or restore')
            self.swapped_sessions.clear()
            while self._evict_clean_locked():
                pass
            self.stats["current_swapped_mb"] = 0.0
            logger.info("Cleared host swap pool")
    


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
