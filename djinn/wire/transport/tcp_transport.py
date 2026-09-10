"""
TCP transport for Djinn.

Registered model/subgraph/state RPCs use their versioned coordinator protocols.
The historical raw tensor-transfer sender has no compatible server and refuses
before effects; this module does not claim a measured transport throughput.
"""

import asyncio
import struct
import logging
import json
from typing import Dict, Any, List, Optional, Callable
import torch

# Client-safe siblings only: importing a djinn.server module here would break the
# CPU-only client boundary that M0 requires.
from .base import Transport
from .protocol import MessageType

logger = logging.getLogger(__name__)


class TCPTransport(Transport):
    """TCP transport implementation with length-prefixed framing."""

    supports_tensor_transfer = False

    @property
    def name(self) -> str:
        return "TCP"

    def __init__(self, config):
        self.config = config

        # Get centralized configuration (imported lazily to avoid an import cycle)
        from djinn.config import get_config
        self._central_config = get_config()

        # ✅ FIX: Properly extract data_port from config
        if hasattr(config, 'get_network_config'):
            # CoordinatorConfig style - use explicit config values
            network_config = config.get_network_config()
            self.data_port = network_config['data_port']
            logger.debug(f"TCP Transport using network_config data_port: {self.data_port}")
            logger.debug(f"Network config: {network_config}")
        else:
            # Direct config style - check if it's a simple config object
            self.data_port = getattr(config, 'data_port', self._central_config.network.data_port)
            logger.debug(f"TCP Transport using direct config data_port: {self.data_port}")
            logger.debug(f"Direct config attributes: {dir(config)}")

        logger.info(f"TCP Transport will listen on port {self.data_port}")
        logger.debug(f"TCP Transport config object: {config}")
        logger.debug(f"TCP Transport config type: {type(config)}")
        self.server = None

        # Receive handlers
        self._receive_handlers: Dict[str, asyncio.Future] = {}
        self._received_tensors: Dict[str, torch.Tensor] = {}

        # ✅ ADD: Result callback
        self._result_callback: Optional[Callable] = None

        # ✅ ADD: Operation callback
        self._operation_callback: Optional[Callable] = None

        # ✅ ADD: Connection pool (CRITICAL for performance)
        from .connection_pool import ConnectionPool
        self._connection_pool = ConnectionPool(
            max_per_target=self._central_config.network.max_connections_per_target
        )

        # ✅ OPTIMIZATION: Operation batching for small operations
        self._pending_batches: Dict[str, List] = {}  # target -> list of operations
        self._batch_timer: Optional[asyncio.Task] = None
        self._batch_timeout = self._central_config.network.batch_timeout
        self._batch_size_threshold = self._central_config.network.batch_size_threshold

    async def initialize(self) -> bool:
        """Initialize TCP transport.
        
        NOTE: Message-type protocol (REGISTER_MODEL, EXECUTE_MODEL) is handled by DjinnServer
        on data_port. This transport doesn't start a separate server to avoid port conflicts.
        """
        try:
            # Don't start server if is_server=False (client-side transport)
            if not getattr(self.config, 'is_server', False):
                logger.debug("TCP transport: client-side, not starting server")
                self.server = None
                return True
            
            # Skip starting server - main DjinnServer handles data_port for message-type protocol
            logger.info(f"TCP transport initialized (server-side, but not starting separate listener)")
            logger.info(f"Message-type protocol handled by DjinnServer on data_port {self.data_port}")
            self.server = None
            return True

        except Exception as e:
            logger.error(f"TCP transport initialization failed: {e}")
            return False

    async def send(
        self,
        tensor: torch.Tensor,
        target: str,
        transfer_id: str,
        metadata: Dict
    ) -> bool:
        """Refuse the retired transfer-ID protocol before any I/O or allocation.

        The active worker accepts MessageType framing. This legacy transport's
        transfer-ID-first format has no matching listener; a local write must
        never masquerade as successful server acceptance. Registered model,
        subgraph and versioned-state RPCs use the supported coordinator paths.
        """
        raise NotImplementedError(
            'legacy TCP tensor-transfer protocol is unsupported; use registered '
            'model, subgraph or versioned-state RPCs'
        )

    async def send_multi_tensor(
        self,
        tensors: list,
        target: str,
        transfer_id: str,
        metadata: Dict,
        max_retries: Optional[int] = None  # ✅ NEW: Retry on transient failures
    ) -> bool:
        """Refuse the retired transfer-ID protocol before any I/O or allocation.

        The active worker accepts MessageType framing. This legacy transport's
        transfer-ID-first format has no matching listener; a local write must
        never masquerade as successful server acceptance. Registered model,
        subgraph and versioned-state RPCs use the supported coordinator paths.
        """
        raise NotImplementedError(
            'legacy TCP tensor-transfer protocol is unsupported; use registered '
            'model, subgraph or versioned-state RPCs'
        )

    async def receive(
        self,
        transfer_id: str,
        metadata: Dict
    ) -> torch.Tensor:
        """
        Wait for tensor to be received.

        This is called AFTER negotiate() has set up the receiver.
        """
        # Create future
        future = asyncio.Future()
        self._receive_handlers[transfer_id] = future

        try:
            # Wait for tensor (timeout from config)
            await asyncio.wait_for(future, timeout=self._central_config.performance.transfer_timeout)

            # Get tensor
            tensor = self._received_tensors.pop(transfer_id)
            return tensor

        except asyncio.TimeoutError:
            raise RuntimeError(f"Timeout waiting for {transfer_id}")
        finally:
            self._receive_handlers.pop(transfer_id, None)

    def is_available(self) -> bool:
        """TCP is always available."""
        return True

    def get_connection_pool_stats(self) -> Dict:
        """Get connection pool statistics for performance monitoring."""
        if hasattr(self, '_connection_pool'):
            return self._connection_pool.get_stats()
        return {'error': 'Connection pool not available'}

    # ✅ OPTIMIZATION: Operation batching methods
    async def _flush_batch(self, target: str):
        """Flush pending operations for a target."""
        if target not in self._pending_batches or not self._pending_batches[target]:
            return

        batch = self._pending_batches[target]
        self._pending_batches[target] = []

        if not batch:
            return

        logger.debug(f"Flushing batch of {len(batch)} operations to {target}")

        # Execute all operations in the batch
        for operation_data in batch:
            transfer_id, metadata, tensors = operation_data
            try:
                # Process each operation in the batch
                await self._execute_batch_operation(transfer_id, metadata, tensors)
            except Exception as e:
                logger.error(f"Batch operation failed: {e}")

    async def _execute_batch_operation(self, transfer_id: str, metadata: Dict, tensors: list):
        """Execute a single operation from a batch."""
        # This would route to the appropriate server-side execution
        # For now, just log that we would execute it
        operation = metadata.get('operation', 'unknown')
        logger.debug(f"Would execute batched operation: {operation} with {len(tensors)} tensors")

        # In a real implementation, this would:
        # 1. Route to appropriate server
        # 2. Execute operation on GPU
        # 3. Send result back to client
        # 4. Clean up resources

    def _should_batch(self, target: str, metadata: Dict) -> bool:
        """Determine if operation should be batched."""
        # Only batch small operations
        total_bytes = sum(
            shape[0] * shape[1] * 4  # Assume float32, rough estimate
            for shape in metadata.get('input_shapes', [])
        )

        # Batch small operations (< 10MB) that aren't time-sensitive
        return (total_bytes < 10_000_000 and  # 10MB threshold
                metadata.get('phase', '') not in ['realtime', 'interactive'])

    async def _start_batch_timer(self, target: str):
        """Start batch timer for a target."""
        if self._batch_timer and not self._batch_timer.done():
            self._batch_timer.cancel()

        self._batch_timer = asyncio.create_task(self._batch_timer_task(target))

    async def _batch_timer_task(self, target: str):
        """Timer task that flushes batches after timeout."""
        await asyncio.sleep(self._batch_timeout)
        await self._flush_batch(target)

    def get_batch_stats(self) -> Dict[str, Any]:
        """Get batching statistics."""
        total_pending = sum(len(batch) for batch in self._pending_batches.values())
        batches_active = len([b for b in self._pending_batches.values() if b])

        return {
            'pending_operations': total_pending,
            'active_batches': batches_active,
            'batch_timeout_ms': self._batch_timeout * 1000,
            'batch_size_threshold': self._batch_size_threshold
        }