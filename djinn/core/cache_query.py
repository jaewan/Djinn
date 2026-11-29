"""Fresh cache-presence queries for the legacy tensor transport.

Presence is a point-in-time hint, not a residency lease. Every query revalidates
with the receiver; remembered hits never authorize omitting bytes. Consumers
must still handle receiver misses if eviction occurs after a response. Optional
worker-generation tokens scope local diagnostic snapshots and reject late
responses from a superseded client generation.
"""

import asyncio
import json
import logging
import time
import threading
from typing import Set, Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class CacheQueryResult:
    """Result of cache query."""
    cached_identifiers: Set[str]  # IDs server has cached
    missing_identifiers: Set[str]  # IDs server needs
    query_time_ms: float  # Time taken for query
    
    @property
    def cache_hit_rate(self) -> float:
        """Percentage of identifiers that were cached."""
        total = len(self.cached_identifiers) + len(self.missing_identifiers)
        return 100 * len(self.cached_identifiers) / total if total > 0 else 0.0


class CacheQueryClient:
    """
    Client-side cache query protocol.
    
    Before sending tensors, queries server to see what's cached.
    This is the CRITICAL optimization that enables network reduction.
    
    Thread-safe singleton for process-wide cache state tracking.
    """
    
    _instance: Optional['CacheQueryClient'] = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._init_client()
        return cls._instance
    
    def _init_client(self):
        """Initialize client state."""
        # Map server_address → cached IDs (local cache state)
        self._cache_state: Dict[str, Set[str]] = {}
        self._generations = {}
        self._query_serial = {}
        
        # Thread safety - use RLock for re-entrant locking
        self._state_lock = threading.RLock()
        
        # Statistics
        self.stats = {
            'queries': 0,
            'total_time_ms': 0.0,
            'cache_hits': 0,
            'cache_misses': 0,
            'local_cache_hits': 0,
            'server_queries': 0,
            'errors': 0
        }
    
    async def query_cached_identifiers(
        self,
        server_address: str,
        tensor_identifiers: Set[str],
        use_local_cache: bool = True,
        timeout: float = 5.0,
        worker_generation: Optional[str] = None,
    ) -> CacheQueryResult:
        """
        Query server for cached tensor identifiers.
        
        Args:
            server_address: Server to query (e.g., "localhost:5556")
            tensor_identifiers: Set of tensor identifiers to check
            use_local_cache: Retained for compatibility; positive hints are always revalidated
            timeout: Timeout for server query in seconds
        
        Returns:
            CacheQueryResult with cached/missing IDs
        """
        start_time = time.perf_counter()
        
        with self._state_lock:
            self.stats['queries'] += 1
        
        tensor_identifiers = set(tensor_identifiers)
        if not tensor_identifiers:
            return CacheQueryResult(set(), set(), 0.0)
        # Presence is a hint, not a lease. Without receiver-side miss recovery a
        # remembered hit cannot authorize omitting tensor bytes after eviction.
        # Retain use_local_cache for call compatibility, but revalidate every
        # query. Generation changes also invalidate the diagnostic snapshot.
        with self._state_lock:
            if self._generations.get(server_address) != worker_generation:
                self._cache_state.pop(server_address, None)
            self._generations[server_address] = worker_generation
            serial = self._query_serial.get(server_address, 0) + 1
            self._query_serial[server_address] = serial

        # Make RPC query to server
        try:
            with self._state_lock:
                self.stats['server_queries'] += 1
            
            cached_ids = await self._query_server(server_address, tensor_identifiers, timeout)
            cached_ids = set(cached_ids) & tensor_identifiers
            missing_ids = tensor_identifiers - cached_ids
            
            # Update local cache state
            with self._state_lock:
                if (self._query_serial.get(server_address) != serial or
                        self._generations.get(server_address) != worker_generation):
                    cached_ids = set()
                    missing_ids = tensor_identifiers
                if (self._query_serial.get(server_address) == serial and
                        self._generations.get(server_address) == worker_generation):
                    known = self._cache_state.setdefault(server_address, set())
                    known.difference_update(tensor_identifiers)
                    known.update(cached_ids)
                
                # Update stats
                self.stats['cache_hits'] += len(cached_ids)
                self.stats['cache_misses'] += len(missing_ids)
            
            query_time = (time.perf_counter() - start_time) * 1000
            with self._state_lock:
                self.stats['total_time_ms'] += query_time
            
            logger.info(
                f"Cache query: {len(cached_ids)}/{len(tensor_identifiers)} cached "
                f"(hit rate: {100*len(cached_ids)/len(tensor_identifiers):.1f}%, "
                f"query time: {query_time:.1f}ms)"
            )
            
            return CacheQueryResult(
                cached_identifiers=cached_ids,
                missing_identifiers=missing_ids,
                query_time_ms=query_time
            )
        
        except Exception as e:
            logger.warning(f"Cache query failed: {e}, assuming nothing cached")
            query_time = (time.perf_counter() - start_time) * 1000
            
            with self._state_lock:
                self.stats['total_time_ms'] += query_time
                self.stats['errors'] += 1
                if self._query_serial.get(server_address) == serial:
                    self._cache_state.pop(server_address, None)
            
            # On error, assume nothing is cached (safe fallback)
            return CacheQueryResult(
                cached_identifiers=set(),
                missing_identifiers=tensor_identifiers,
                query_time_ms=query_time
            )
    
    async def _query_server(
        self, 
        server_address: str, 
        tensor_identifiers: Set[str],
        timeout: float = 5.0
    ) -> Set[str]:
        """
        Make RPC call to server to query cache.
        
        Protocol:
        - Message type: 0x04 (CACHE_QUERY)
        - Format: JSON with {'identifiers': [...]}
        - Response: JSON with {'cached_identifiers': [...]}
        
        Args:
            server_address: Server address (e.g., "localhost:5556")
            tensor_identifiers: Set of identifiers to check
            timeout: Connection timeout in seconds
        
        Returns:
            Set of cached identifiers
        """
        host, port_str = server_address.rsplit(':', 1)
        query_json = json.dumps({'identifiers': sorted(tensor_identifiers)}).encode()
        if len(query_json) > 1024 * 1024:
            raise ValueError("cache query exceeds the server's 1 MiB request limit")
        writer = None
        completed = False
        try:
            async with asyncio.timeout(timeout):
                reader, writer = await asyncio.open_connection(host, int(port_str))
                writer.write(b"\x04" + len(query_json).to_bytes(8, 'big'))
                writer.write(query_json)
                await writer.drain()
                if await reader.readexactly(1) != b"\x04":
                    raise ValueError("unexpected cache query response type")
                length = int.from_bytes(await reader.readexactly(8), 'big')
                if length > 1024 * 1024:
                    raise ValueError("cache query response exceeds 1 MiB")
                response = json.loads(await reader.readexactly(length))
                identifiers = response.get('cached_identifiers')
                if not isinstance(identifiers, list) or any(type(item) is not str for item in identifiers):
                    raise ValueError("invalid cache presence response")
                completed = True
                return set(identifiers)
        finally:
            if writer is not None:
                transport = writer.transport
                if not completed:
                    transport.abort()
                writer.close()
                try:
                    async with asyncio.timeout(min(.1, max(.01, timeout))):
                        await writer.wait_closed()
                except asyncio.CancelledError:
                    transport.abort()
                    raise
                except Exception:
                    transport.abort()

    def invalidate_cache(self, server_address: Optional[str] = None):
        """
        Invalidate local cache state.
        
        Args:
            server_address: If specified, invalidate only for this server.
                           If None, invalidate all.
        """
        with self._state_lock:
            if server_address:
                self._cache_state.pop(server_address, None)
                self._generations.pop(server_address, None)
                self._query_serial[server_address] = self._query_serial.get(server_address, 0) + 1
            else:
                self._cache_state.clear()
                self._generations.clear()
                for key in self._query_serial:
                    self._query_serial[key] += 1
            logger.debug(f"Cache invalidated for {server_address or 'all servers'}")
    
    def get_stats(self) -> Dict[str, any]:
        """Get client statistics."""
        with self._state_lock:
            stats = self.stats.copy()
            
            # Calculate averages
            if stats['queries'] > 0:
                stats['avg_query_time_ms'] = stats['total_time_ms'] / stats['queries']
            else:
                stats['avg_query_time_ms'] = 0.0
            
            return stats


# Global singleton accessor
_cache_query_client: Optional[CacheQueryClient] = None
_cache_query_lock = threading.Lock()


def get_cache_query_client() -> CacheQueryClient:
    """Get the global cache query client."""
    global _cache_query_client
    if _cache_query_client is None:
        with _cache_query_lock:
            if _cache_query_client is None:
                _cache_query_client = CacheQueryClient()
    return _cache_query_client

