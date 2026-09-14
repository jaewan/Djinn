"""Maintenance interfaces for the disabled legacy captured-model cache.

Captured graphs contain invocation-bound model/input objects and cannot be reused
with fresh inputs. get_or_capture refuses until immutable plans and explicit
rebinding exist. Clear, invalidation and statistics remain available and share a
single lock. Historical cache estimates do not establish an execution speedup.
"""

import threading
import hashlib
import time
import psutil
import logging
from collections import OrderedDict
from typing import Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
import sys

logger = logging.getLogger(__name__)


@dataclass
class CachedGraph:
    """Metadata for cached computation graph."""
    graph: Any  # ComputationGraph
    model_hash: str
    input_shape: Tuple  # Include input shape in cache key
    operation_count: int
    creation_time: float
    last_access_time: float
    access_count: int
    size_bytes: int = 0  # Estimated graph size
    capture_time_ms: float = 0  # Time spent capturing this graph
    
    @property
    def capture_cost(self) -> float:
        """Cost metric: higher values mean more expensive to capture."""
        return self.capture_time_ms * self.operation_count


class RWLock:
    """Read-write lock for cache access.
    
    Compatibility names for a single exclusive reentrant cache lock.
    Reads also update metadata, so they require the same exclusion as writes.
    """
    
    def __init__(self):
        # Both roles share one lock: no cross-Condition missed notification or
        # unsynchronized counter transition. Cache lookups mutate LRU/statistics
        # too, so exclusive access is the honest contract for both roles.
        self._lock = threading.RLock()

    def acquire_read(self):
        self._lock.acquire()

    def release_read(self):
        self._lock.release()

    def acquire_write(self):
        self._lock.acquire()

    def release_write(self):
        self._lock.release()


class GraphCache:
    """Compatibility container; capture/reuse are explicitly unsupported."""
    
    def __init__(self, max_entries: int = 100, max_memory_mb: int = 2048):
        self.cache: Dict[str, CachedGraph] = {}
        self.max_entries = max_entries
        self.max_memory_mb = max_memory_mb
        
        # Thread safety
        self.lock = RWLock()
        
        # Statistics
        self.stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'evictions_by_lru': 0,
            'evictions_by_memory': 0,
            'evictions_by_cost': 0,
            'invalidations': 0,
            'total_capture_time_saved_ms': 0,
            'total_capture_time_ms': 0,
            'peak_memory_mb': 0,
        }
        
        # LRU tracking
        self.access_order = OrderedDict()
        
        logger.info(f"GraphCache initialized (max_entries={max_entries}, max_memory={max_memory_mb}MB)")
    
    def get_or_capture(self, model, sample_input, 
                      force_recapture: bool = False) -> Any:
        """Refuse reuse/capture until a correct plan-binding API exists."""
        raise NotImplementedError(
            "Reusable captured model graphs are not supported: the legacy cache "
            "stores bound input/model objects. Use djinn.execute_model with "
            "use_cache=False and use_blocks=False for direct model invocation."
        )

    def _compute_cache_key(self, model, sample_input) -> str:
        """
        Compute stable cache key for model.
        
        IMPROVED: Better handling of dynamic batch sizes
        
        Strategy: Hash model class name + parameter shapes + input shape signature
        
        Why this works:
        - Model class identifies architecture
        - Parameter shapes identify size/configuration
        - Input shape ensures graph structure matches
        - Doesn't change during inference (unless fine-tuned)
        - Handles variable batch sizes via shape signature
        
        Why NOT parameter values:
        - Too expensive to hash (millions of floats)
        - Changes don't affect graph structure
        - Would invalidate cache unnecessarily
        """
        # Model class name
        class_name = model.__class__.__name__
        
        # Parameter shapes (not values!)
        param_structure = []
        for name, param in model.named_parameters():
            param_structure.append(f"{name}:{tuple(param.shape)}:{param.dtype}")
        
        # Input shape signature (improved: handle batch size variations)
        input_shape_sig = self._get_input_shape_signature(sample_input)
        
        # Hash for compact key
        structure_str = f"{class_name}|{input_shape_sig}|" + "|".join(param_structure)
        hash_obj = hashlib.sha256(structure_str.encode())
        cache_key = f"{class_name}_{hash_obj.hexdigest()[:16]}"
        
        return cache_key
    
    def _get_input_shape_signature(self, sample_input) -> str:
        """
        Extract input shape signature for better batch size handling.
        
        Instead of using exact batch size, we can optionally:
        - Group batch sizes (e.g., 1, 2-8, 9-32, 33-128, etc.)
        - Use only sequence length for NLP models
        - Use spatial dimensions for vision models
        
        Current approach: Use exact input shape (can add grouping later if needed)
        """
        import torch
        
        if isinstance(sample_input, torch.Tensor):
            # For now, use exact shape; could add batching logic here
            return f"tensor:{tuple(sample_input.shape)}:{sample_input.dtype}"
        elif isinstance(sample_input, (tuple, list)):
            shapes = []
            for inp in sample_input:
                if isinstance(inp, torch.Tensor):
                    shapes.append(f"tensor:{tuple(inp.shape)}:{inp.dtype}")
                else:
                    shapes.append(f"other:{type(inp).__name__}")
            return "|".join(shapes)
        else:
            return f"other:{type(sample_input).__name__}"
    
    def _compute_model_hash(self, model) -> str:
        """Compute hash of model structure (without input shape)."""
        class_name = model.__class__.__name__
        param_structure = []
        for name, param in model.named_parameters():
            param_structure.append(f"{name}:{tuple(param.shape)}:{param.dtype}")
        
        structure_str = f"{class_name}|" + "|".join(param_structure)
        hash_obj = hashlib.sha256(structure_str.encode())
        return hash_obj.hexdigest()[:16]
    
    def _get_input_shape_string(self, sample_input) -> str:
        """Extract input shape as string for hashing."""
        return self._get_input_shape_signature(sample_input)
    
    def _extract_input_shape(self, sample_input) -> Tuple:
        """Extract input shape tuple."""
        import torch
        
        if isinstance(sample_input, torch.Tensor):
            return tuple(sample_input.shape)
        elif isinstance(sample_input, (tuple, list)):
            shapes = []
            for inp in sample_input:
                if isinstance(inp, torch.Tensor):
                    shapes.append(tuple(inp.shape))
            return tuple(shapes)
        return ()
    
    def _estimate_graph_size(self, graph) -> int:
        """Estimate graph size in bytes."""
        # Rough estimate: 1KB per operation node + node metadata
        op_count = len(graph.nodes) if hasattr(graph, 'nodes') else 0
        return (op_count * 1024) + 512  # Add overhead for graph structure
    
    def _estimate_cache_memory(self) -> int:
        """Estimate total cache memory usage in bytes."""
        total = 0
        for cached_graph in self.cache.values():
            total += cached_graph.size_bytes
        return total
    
    def _evict_entry(self):
        """
        Evict entry using cost-aware strategy.
        
        IMPROVED: Consider capture cost when deciding what to evict
        - High-cost graphs (expensive to capture) are kept longer
        - Low-access graphs are evicted first
        - LRU fallback for uniformly accessed graphs
        """
        if not self.access_order:
            return
        
        # Strategy 1: Check if we're over memory limit
        current_memory = self._estimate_cache_memory()
        if current_memory > self.max_memory_mb * 1024 * 1024:
            # Evict by memory cost: remove largest graphs first
            lru_key = self._find_largest_entry()
            logger.debug(f"Evicted by memory: {lru_key[:16]}...")
            self.stats['evictions_by_memory'] += 1
        else:
            # Strategy 2: Cost-aware eviction
            # Find entry with lowest "value" = capture_cost / access_frequency
            lru_key = self._find_lowest_value_entry()
            if lru_key is None:
                lru_key = next(iter(self.access_order))
            logger.debug(f"Evicted by cost: {lru_key[:16]}...")
            self.stats['evictions_by_cost'] += 1
        
        # Remove from both structures
        if lru_key in self.cache:
            del self.cache[lru_key]
        if lru_key in self.access_order:
            del self.access_order[lru_key]
        
        self.stats['evictions'] += 1
    
    def _find_largest_entry(self) -> Optional[str]:
        """Find entry with largest memory footprint."""
        if not self.cache:
            return None
        return max(self.cache.items(), key=lambda x: x[1].size_bytes)[0]
    
    def _find_lowest_value_entry(self) -> Optional[str]:
        """
        Find entry with lowest value score.
        
        Value = (capture_cost * access_frequency) / recency
        Higher value = worth keeping
        Lower value = safe to evict
        """
        if not self.cache:
            return None
        
        current_time = time.time()
        
        min_key = None
        min_value = float('inf')
        
        for key, cached in self.cache.items():
            # Value: how much we'd lose by evicting this
            recency_factor = max(0.1, current_time - cached.creation_time)  # Avoid division by zero
            frequency_factor = max(1, cached.access_count)
            cost_factor = cached.capture_cost + 1  # Avoid division by zero
            
            # Higher cost and frequency = higher value (keep)
            # Older = lower value (can evict)
            value = (cost_factor * frequency_factor) / recency_factor
            
            if value < min_value:
                min_value = value
                min_key = key
        
        return min_key
    
    def invalidate(self, model):
        """
        Explicitly invalidate cached graph for model.
        
        Use cases:
        - After fine-tuning (parameters changed)
        - After model architecture modification
        - Manual cache refresh
        """
        model_hash = self._compute_model_hash(model)
        
        self.lock.acquire_write()
        try:
            # Find all entries with this model hash and remove
            keys_to_remove = [
                k for k, v in self.cache.items()
                if v.model_hash == model_hash
            ]
            
            for key in keys_to_remove:
                del self.cache[key]
                del self.access_order[key]
                self.stats['invalidations'] += 1
            
            if keys_to_remove:
                logger.info(f"Invalidated {len(keys_to_remove)} cache entries for model")
        finally:
            self.lock.release_write()
    
    def clear(self):
        """Clear all cache entries."""
        self.lock.acquire_write()
        try:
            self.cache.clear()
            self.access_order.clear()
            logger.info("Graph cache cleared")
        finally:
            self.lock.release_write()
    
    def get_stats(self) -> Dict:
        """Get cache statistics."""
        self.lock.acquire_read()
        try:
            total_requests = self.stats['hits'] + self.stats['misses']
            hit_rate = self.stats['hits'] / total_requests if total_requests > 0 else 0

            return {
                'entries': len(self.cache),
                'max_entries': self.max_entries,
                'hits': self.stats['hits'],
                'misses': self.stats['misses'],
                'hit_rate': hit_rate,
                'evictions': self.stats['evictions'],
                'evictions_by_lru': self.stats['evictions_by_lru'],
                'evictions_by_memory': self.stats['evictions_by_memory'],
                'evictions_by_cost': self.stats['evictions_by_cost'],
                'invalidations': self.stats['invalidations'],
                'total_time_saved_ms': self.stats['total_capture_time_saved_ms'],
                'total_capture_time_ms': self.stats['total_capture_time_ms'],
                'peak_memory_mb': self.stats['peak_memory_mb'],
                'current_memory_mb': self._estimate_cache_memory() / (1024 * 1024),
            }

        finally:
            self.lock.release_read()

    def print_stats(self):
        """Print human-readable statistics."""
        stats = self.get_stats()
        print("\n" + "="*70)
        print("Graph Cache Statistics (Improved)")
        print("="*70)
        print(f"  Entries: {stats['entries']}/{stats['max_entries']}")
        print(f"  Memory: {stats['current_memory_mb']:.1f}MB / {self.max_memory_mb}MB (peak: {stats['peak_memory_mb']:.1f}MB)")
        print(f"  Hits: {stats['hits']}")
        print(f"  Misses: {stats['misses']}")
        print(f"  Hit rate: {stats['hit_rate']:.1%}")
        print(f"  Evictions: {stats['evictions']}")
        print(f"    - By LRU: {stats['evictions_by_lru']}")
        print(f"    - By Memory: {stats['evictions_by_memory']}")
        print(f"    - By Cost: {stats['evictions_by_cost']}")
        print(f"  Invalidations: {stats['invalidations']}")
        print(f"  Total capture time saved: {stats['total_time_saved_ms']/1000:.1f}s")
        print(f"  Total capture time spent: {stats['total_capture_time_ms']/1000:.1f}s")
        if stats['hits'] > 0:
            print(f"  Speedup: {stats['total_time_saved_ms'] / max(1, stats['total_capture_time_ms']):.1f}x")
        print("="*70)


# Global cache instance
_global_cache = None
_cache_lock = threading.Lock()


def get_graph_cache() -> GraphCache:
    """Get or create global graph cache."""
    global _global_cache
    
    if _global_cache is None:
        with _cache_lock:
            if _global_cache is None:
                _global_cache = GraphCache()
    
    return _global_cache
