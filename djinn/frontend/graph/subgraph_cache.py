"""
Compatibility facade for fresh invocation-bound subgraphs.

Bound graph caching is disabled until immutable plans support explicit rebinding.
"""

from typing import Dict, Any
from dataclasses import dataclass
import threading
import logging

logger = logging.getLogger(__name__)


@dataclass
class CachedSubgraph:
    """Cached subgraph with metadata."""
    subgraph: Any  # RemoteSubgraph
    dag_hash: str
    operation_count: int
    build_time_ms: float
    access_count: int = 0

    @property
    def hit_rate_score(self) -> float:
        """Score for LRU eviction (higher = keep longer)."""
        # Favor frequently accessed, expensive-to-build subgraphs
        return self.access_count * (self.build_time_ms / 1000.0) * self.operation_count


class SubgraphCache:
    """
    Build each invocation with fresh operation and input bindings.

    Statistics and clear() are retained for compatibility; no bound graph is reused.
    """

    def __init__(self, max_entries: int = 100):
        self.cache: Dict[str, CachedSubgraph] = {}
        self.max_entries = max_entries
        self.lock = threading.RLock()
        self.stats = {'hits': 0, 'misses': 0, 'evictions': 0}

    def get_or_build(self, target_tensor, builder) -> Any:
        """
        Build a fresh subgraph with this invocation's bindings.

        Args:
            target_tensor: LazyTensor to build subgraph for
            builder: SubgraphBuilder instance

        Returns:
            Newly built RemoteSubgraph
        """
        # A RemoteSubgraph owns live operations, constants, and state references.
        # Reusing it by structural hash replays the previous invocation's inputs.
        # Until plans have explicit rebinding, build fresh without hashing bytes.
        import time
        started = time.perf_counter()
        subgraph = builder.build_remote_subgraph(target_tensor, defer_metadata=True)
        with self.lock:
            self.stats['misses'] += 1
        logger.debug("Built fresh invocation: %d operations in %.1fms",
                     len(subgraph.operations), (time.perf_counter() - started) * 1000)
        return subgraph

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self.lock:
            return {
                'entries': len(self.cache),
                'max_entries': self.max_entries,
                'hits': self.stats['hits'],
                'misses': self.stats['misses'],
                'evictions': self.stats['evictions'],
                'hit_rate': self.stats['hits'] / max(self.stats['hits'] + self.stats['misses'], 1),
                'total_requests': self.stats['hits'] + self.stats['misses']
            }

    def clear(self):
        """Clear all cached subgraphs."""
        with self.lock:
            cleared = len(self.cache)
            self.cache.clear()
            logger.info(f"Cleared {cleared} cached subgraphs")


# Global cache instance
_subgraph_cache = SubgraphCache()


def get_subgraph_cache() -> SubgraphCache:
    """Get global subgraph cache."""
    return _subgraph_cache
