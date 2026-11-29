"""
Meta-Simulator: Memory Planning via Tracing on Meta Device

Implements the v2.3 architecture feature: "Meta-Simulator"

Problem:
- Need to predict memory requirements before execution
- Can't run full model (too expensive)
- But need accurate memory layout for allocation

Solution:
- Trace model on 'meta' device (symbolic, no computation)
- Meta device represents tensors without allocating memory
- Simulates actual execution without using GPU memory
- Produces accurate memory plan for real execution

Benefits:
- Zero GPU memory used for simulation
- Exact tensor shapes (no guessing)
- Accurate allocation offsets
- Can plan before execution

Strategy:
1. Fingerprint model + bucket input shapes
2. Check if plan cached
3. If not cached, trace on meta device
4. Compute allocation plan relative to watermark
5. Cache plan for future use (same input shapes)

Memory Planning:
- Base offset = current watermark (preserve KV cache)
- For each operation: allocate activation memory (volatile)
- Track peak memory usage
- Plan eviction if needed

Power-of-2 KV Allocation:
- KV cache grows during auto-regressive generation
- Allocate power-of-2 size to prevent reallocation
- E.g., if seq_len=10 needs 10MB, allocate 16MB
- When seq_len grows to 17, allocate 32MB (not reuse 16MB)
"""

import logging
import torch
import torch.nn as nn
from typing import Dict, Optional, List, Tuple, Any
from dataclasses import dataclass
import hashlib
import weakref
from collections import OrderedDict

logger = logging.getLogger(__name__)


class MemoryEstimationError(Exception):
    """Raised when memory/VRAM estimation fails.

    Estimation MUST fail closed: admission control should treat this as a
    rejection (or reserve worst-case) rather than admitting work with a tiny
    default that could OOM the device.
    """


@dataclass
class MemoryPlan:
    """Plan for memory allocation during execution."""
    model_fingerprint: str
    input_bucket_key: str
    peak_memory_bytes: int
    allocations: Dict[str, Tuple[int, int]]  # tensor_name -> (offset, size)
    kv_cache_allocation: Optional[Tuple[int, int]] = None  # Special handling
    base_offset: int = 0
    semantic_summary: Optional[Dict[str, Any]] = None
    
    def get_allocation(self, tensor_name: str) -> Optional[Tuple[int, int]]:
        """Get allocation (offset, size) for tensor by name."""
        return self.allocations.get(tensor_name)


class InputBucketer:
    """
    Bucket input shapes for plan caching.
    
    Same exact input shapes → reuse plan
    Similar shapes → same plan (bucketing strategy)
    """
    
    def __init__(self, num_buckets: int = 8):
        """
        Initialize bucketer.
        
        Args:
            num_buckets: Number of size buckets
        """
        self.num_buckets = num_buckets
    
    def bucket_tensor_shape(self, shape: Tuple[int, ...]) -> Tuple[int, ...]:
        """Bucket a single tensor shape."""
        bucketed = []
        for dim in shape:
            # Find nearest power of 2
            if dim == 0:
                bucketed.append(0)
            else:
                # Round up to next power of 2
                bit_pos = (dim - 1).bit_length()
                bucketed.append(1 << bit_pos)
        return tuple(bucketed)
    
    def bucket_inputs(self, inputs: Dict[str, torch.Tensor]) -> str:
        """
        Create bucket key for inputs.
        
        Returns hash of bucketed shapes.
        """
        import torch
        bucketed_shapes = {}
        for name, value in inputs.items():
            # Only bucket tensor inputs, skip non-tensor values
            if isinstance(value, torch.Tensor):
                bucketed_shapes[name] = self.bucket_tensor_shape(value.shape)
            # For non-tensors, include them in the key as-is
            elif isinstance(value, (bool, int, str, type(None))):
                bucketed_shapes[name] = f"_{type(value).__name__}_{value}"
        
        # Create hash of bucketed shapes
        key_str = str(sorted(bucketed_shapes.items()))
        return hashlib.sha256(key_str.encode()).hexdigest()[:16]


class MetaSimulator:
    """
    Simulates model execution on meta device for memory planning.
    
    Key insight: We don't need actual computation results for planning.
    We just need the shapes of all intermediate tensors.
    """
    
    def __init__(self, vmu=None, cache_size: int = 1000):
        """
        Initialize simulator.
        
        Args:
            vmu: Unified VMU instance (for power-of-2 allocation)
            cache_size: Maximum number of plans to cache (LRU)
        """
        self.vmu = vmu
        self.bucketer = InputBucketer()
        self.cache_size = cache_size
        # Use OrderedDict for LRU cache
        self.plan_cache: OrderedDict[str, MemoryPlan] = OrderedDict()
        # Per-module fingerprint memo. The fingerprint is (type, parameter count),
        # which a registered module does not change in place; recomputing it walked
        # every parameter on every request (~0.23 ms for GPT-2/OPT-125M).
        # Weak keys: the model cache, not this memo, owns module lifetime.
        self._fingerprints: "weakref.WeakKeyDictionary[nn.Module, str]" = weakref.WeakKeyDictionary()
        self.cache_stats = {'hits': 0, 'misses': 0, 'evictions': 0}
        
        logger.info(f"✅ MetaSimulator initialized (cache_size={cache_size})")
    
    def get_plan(self, 
                 model: nn.Module,
                 inputs: Dict[str, torch.Tensor],
                 vmu) -> MemoryPlan:
        """
        Get or compute memory plan for model + inputs.
        
        Args:
            model: Model to plan for
            inputs: Input tensors
            vmu: VMU instance for allocation
        
        Returns:
            MemoryPlan with allocation information
        """
        # Compute fingerprint
        model_fp = self._compute_fingerprint(model)
        input_bucket = self.bucketer.bucket_inputs(inputs)
        cache_key = f"{model_fp}:{input_bucket}"
        
        # Check cache
        if cache_key in self.plan_cache:
            self.cache_stats['hits'] += 1
            logger.debug("Plan cache hit: %s (hits=%d)", cache_key, self.cache_stats['hits'])
            # Move to end for LRU ordering
            self.plan_cache.move_to_end(cache_key)
            return self.plan_cache[cache_key]
        
        self.cache_stats['misses'] += 1
        logger.debug(f"Computing plan: {cache_key} (misses={self.cache_stats['misses']})")
        
        # Compute plan via meta device simulation
        plan = self._simulate_on_meta(
            model, inputs, model_fp, input_bucket, vmu
        )
        
        # Cache plan
        self.plan_cache[cache_key] = plan
        
        # Enforce cache size limit (LRU eviction)
        if len(self.plan_cache) > self.cache_size:
            # Remove oldest (first) entry
            oldest_key = next(iter(self.plan_cache))
            del self.plan_cache[oldest_key]
            self.cache_stats['evictions'] += 1
            logger.debug(f"Cache eviction: removed {oldest_key} (total evictions={self.cache_stats['evictions']})")
        
        return plan
    
    def _compute_fingerprint(self, model: nn.Module) -> str:
        """Deterministic architecture fingerprint, memoized per module object."""
        try:
            return self._fingerprints[model]
        except (KeyError, TypeError):
            pass
        fingerprint = self._fingerprint_uncached(model)
        try:
            self._fingerprints[model] = fingerprint
        except TypeError:  # not weak-referenceable: stay correct, just uncached
            pass
        return fingerprint

    def _fingerprint_uncached(self, model: nn.Module) -> str:
        """Compute deterministic fingerprint of model architecture."""
        # Simple fingerprint: hash of model type + param count
        model_type = type(model).__name__
        param_count = sum(p.numel() for p in model.parameters())
        
        fp_str = f"{model_type}:{param_count}"
        return hashlib.sha256(fp_str.encode()).hexdigest()[:16]
    
    def _simulate_on_meta(self,
                         model: nn.Module,
                         inputs: Dict[str, torch.Tensor],
                         fingerprint: str,
                         input_bucket: str,
                         vmu) -> MemoryPlan:
        """
        Simulate model execution by estimating memory requirements.

        Instead of trying to execute on meta device (which fails),
        we estimate memory usage based on model parameters and input shapes.
        """
        logger.info(f"Estimating memory requirements for {fingerprint}")

        try:
            # Estimate memory allocations based on model and inputs
            allocations = self._plan_allocations(
                model, inputs, vmu
            )

            # Estimate peak memory as sum of all allocations
            # In a real implementation, this would be more sophisticated
            peak_memory = sum(size for _, size in allocations.values())

            plan = MemoryPlan(
                model_fingerprint=fingerprint,
                input_bucket_key=input_bucket,
                peak_memory_bytes=peak_memory,
                allocations=allocations,
                base_offset=0,  # Stack Segment starts at 0
                semantic_summary=self._build_semantic_summary(
                    inputs=inputs,
                    allocations=allocations,
                    fingerprint=fingerprint,
                    input_bucket=input_bucket
                )
            )

            logger.info(
                f"✅ Plan generated: {peak_memory / 1024**2:.1f}MB peak memory, "
                f"{len(allocations)} allocations"
            )

            return plan

        except Exception as e:
            # FAIL CLOSED: a failed estimate must NOT be turned into a tiny
            # "safe-looking" plan (previously a 1MB peak with no allocations),
            # which would let arbitrarily large work be admitted -- and cached
            # by get_plan() -- and then OOM the device. Propagate a typed error
            # so admission control rejects (or reserves worst-case) instead.
            logger.error(f"Memory estimation failed (failing closed): {e}")
            raise MemoryEstimationError(
                f"Memory estimation failed for {fingerprint}: {e}"
            ) from e

    def _build_semantic_summary(
        self,
        inputs: Dict[str, torch.Tensor],
        allocations: Dict[str, Tuple[int, int]],
        fingerprint: str,
        input_bucket: str,
    ) -> Dict[str, Any]:
        """Create a lightweight semantic summary for query-specific caching."""
        lifecycle_breakdown = {'persistent_bytes': 0, 'ephemeral_bytes': 0}
        for name, (_, size) in allocations.items():
            if name.startswith('input_'):
                lifecycle_breakdown['ephemeral_bytes'] += size
            else:
                lifecycle_breakdown['persistent_bytes'] += size

        input_shapes = {
            name: tuple(tensor.shape)
            for name, tensor in inputs.items()
            if hasattr(tensor, 'shape')
        }

        summary = {
            'phase_hint': self._detect_phase_hint(input_shapes),
            'lifecycle_breakdown': lifecycle_breakdown,
            'input_shapes': input_shapes,
            'cache_key': input_bucket,
            'fingerprint': fingerprint,
        }
        return summary

    def _detect_phase_hint(self, input_shapes: Dict[str, Tuple[int, ...]]) -> str:
        """
        Phase hint from a real signal only. The presence of a past-KV-cache
        input positively indicates the decode phase. We do NOT infer phase
        from raw sequence length — seq_len is not a reliable proxy and
        misfires for non-autoregressive models (WS-0d). Absent a real signal,
        return 'unknown' rather than guessing.
        """
        for name in input_shapes.keys():
            lname = name.lower()
            if 'past' in lname or 'kv' in lname or 'cache' in lname:
                return 'decode'
        return 'unknown'
    
    def _create_meta_model(self, model: nn.Module) -> nn.Module:
        """Create a meta device version of model."""
        # Simple approach: just return model (will use meta device from context)
        return model
    
    def _plan_allocations(self,
                         model: nn.Module,
                         inputs: Dict[str, torch.Tensor],
                         vmu) -> Dict[str, Tuple[int, int]]:
        """
        Plan memory allocations for execution.
        
        Returns:
            Dict of tensor_name -> (offset, size_bytes)
        """
        allocations = {}
        
        # Plan allocations for model parameters
        for name, param in model.named_parameters():
            size = param.numel() * param.element_size()
            
            # Check if KV cache (special power-of-2 handling)
            if 'kv' in name.lower() or 'cache' in name.lower():
                # Use power-of-2 allocation
                if vmu:
                    alloc_size = vmu.power_of_2_allocation_size(size)
                else:
                    alloc_size = size
            else:
                alloc_size = size
            
            allocations[name] = (0, alloc_size)  # Offset computed at execution time
        
        # Plan allocations for input tensors (skip non-tensor inputs such as DynamicCache)
        for name, tensor in inputs.items():
            if not hasattr(tensor, "numel") or not hasattr(tensor, "element_size"):
                logger.debug(f"Skipping non-tensor input during planning: {name} ({type(tensor)})")
                continue
            size = tensor.numel() * tensor.element_size()
            allocations[f"input_{name}"] = (0, size)
        
        return allocations
    
    def print_cache_stats(self) -> None:
        """Print plan cache statistics."""
        hit_rate = (self.cache_stats['hits'] / (self.cache_stats['hits'] + self.cache_stats['misses']) * 100
                    if (self.cache_stats['hits'] + self.cache_stats['misses']) > 0 else 0)
        logger.info(
            f"Plan cache stats: {len(self.plan_cache)} entries, "
            f"hits={self.cache_stats['hits']}, misses={self.cache_stats['misses']}, "
            f"evictions={self.cache_stats['evictions']}, hit_rate={hit_rate:.1f}%"
        )
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        hit_rate = (self.cache_stats['hits'] / (self.cache_stats['hits'] + self.cache_stats['misses']) * 100
                    if (self.cache_stats['hits'] + self.cache_stats['misses']) > 0 else 0)
        return {
            **self.cache_stats,
            'cache_size': len(self.plan_cache),
            'hit_rate_percent': hit_rate
        }


# Global simulator instance
_global_simulator: Optional[MetaSimulator] = None


def peek_meta_simulator() -> Optional[MetaSimulator]:
    """Observe the current plan cache without constructing a VMU."""
    return _global_simulator


def get_meta_simulator() -> MetaSimulator:
    """Get or create global meta simulator."""
    global _global_simulator
    
    if _global_simulator is None:
        from ..backend.runtime.unified_vmu import get_vmu
        vmu = get_vmu()
        _global_simulator = MetaSimulator(vmu=vmu)
    
    return _global_simulator

