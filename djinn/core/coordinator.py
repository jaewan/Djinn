"""
THE coordinator. All tensor transfers go through here.

Design principles:
1. Try DPDK first (if GPU + hardware available)
2. Automatic TCP fallback (always works)
3. Semantic metadata tracking
4. Simple > Complex
"""

import threading
import logging
import time
import json
import os
from dataclasses import dataclass
from typing import Optional, Dict, Callable, Any, List, Tuple, Sequence
import asyncio
import uuid
import torch
from ..scheduler import Scheduler
from .metadata_types import OperationMetadata, create_operation_metadata
from .worker_registry import WorkerAddressSpec, WorkerRegistry

logger = logging.getLogger(__name__)

# Explicitly selected, disclosed execution budget. Unset means unchanged
# behaviour: the ordinary MODEL_RPC_TIMEOUT_SECONDS default applies, so no
# existing request silently gains a longer deadline by upgrading.
EXECUTION_TIMEOUT_ENV = "DJINN_MODEL_EXECUTION_TIMEOUT_S"


def _validated_execution_budget(msg_type, budget):
    """Refuse a budget that is not a finite positive number on EXECUTE_MODEL.

    Deliberately strict, in the shape of the registration budget: a silently
    coerced or misapplied deadline is how a long request ends up cut off at a
    default it was supposed to replace, or how an unrelated control operation
    quietly loses its cap.
    """
    import math
    from djinn.wire.transport.protocol import MessageType
    if (msg_type != MessageType.EXECUTE_MODEL
            or isinstance(budget, bool)
            or not isinstance(budget, (float, int))
            or not math.isfinite(budget) or budget <= 0):
        raise ValueError(
            'execution timeout requires EXECUTE_MODEL and a finite positive budget')
    return float(budget)


def _configured_execution_budget():
    """The selected budget, or None to leave this request's deadline unchanged.

    A malformed value is refused rather than rounded to a default: choosing the
    limit is the point of setting it.
    """
    import math
    raw = os.environ.get(EXECUTION_TIMEOUT_ENV)
    if raw is None or not str(raw).strip():
        return None
    try:
        budget = float(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f'{EXECUTION_TIMEOUT_ENV}={raw!r} is not a number') from None
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError(
            f'{EXECUTION_TIMEOUT_ENV}={raw!r} must be finite and positive')
    return budget


def _raise_worker_generation_failure(response: Dict[str, Any]) -> None:
    if response.get("code") != "WORKER_GENERATION_FAILED":
        return
    from ..errors import WorkerGenerationFailedError

    raise WorkerGenerationFailedError(
        response.get("message", "CUDA worker generation failed"),
        reason=response.get("reason"),
        generation=response.get("worker_generation"),
        process_epoch=response.get("worker_process_epoch"),
    )

# ==========================================
# SINGLETON PATTERN FOR COORDINATOR
# ==========================================

_coordinator_instance: Optional['DjinnCoordinator'] = None
_coordinator_lock = threading.Lock()

def get_coordinator() -> 'DjinnCoordinator':
    """Get global coordinator instance."""
    global _coordinator_instance
    if _coordinator_instance is None:
        raise RuntimeError(
            "Coordinator not initialized. "
            "Call DjinnCoordinator(config).start() first."
        )
    return _coordinator_instance

def set_coordinator(coordinator: 'DjinnCoordinator'):
    """Set global coordinator (called by __init__)."""
    global _coordinator_instance
    with _coordinator_lock:
        _coordinator_instance = coordinator

@dataclass
class CoordinatorConfig:
    """Configuration for Djinn coordinator."""
    node_id: str

    # Network configuration (delegated to centralized config)
    control_port: Optional[int] = None  # Use centralized config if None
    data_port: Optional[int] = None     # Use centralized config if None

    # Transport preferences (delegated to centralized config)
    prefer_dpdk: Optional[bool] = None      # Use centralized config if None
    require_dpdk: Optional[bool] = None    # Use centralized config if None
    tcp_fallback: Optional[bool] = None    # Use centralized config if None

    # DPDK config (if available)
    dpdk_eal_args: Optional[list] = None
    dpdk_port_id: int = 0

    # Profiling configuration (delegated to centralized config)
    enable_profiling: Optional[bool] = None  # Use centralized config if None

    # Server configuration
    is_server: bool = False  # True if this coordinator is used by a server
    server_address: Optional[WorkerAddressSpec] = None

    def get_network_config(self):
        """Get network configuration, using centralized config as fallback."""
        from ..config import get_config
        config = get_config()

        # ✅ FIX: Always prefer explicit config values over defaults
        network_config = {
            'control_port': self.control_port or config.network.control_port,
            'data_port': self.data_port or config.network.data_port,
            'prefer_dpdk': self.prefer_dpdk if self.prefer_dpdk is not None else config.network.prefer_dpdk,
            'require_dpdk': self.require_dpdk if self.require_dpdk is not None else config.network.require_dpdk,
            'tcp_fallback': self.tcp_fallback if self.tcp_fallback is not None else config.network.tcp_fallback,
        }

        logger.debug(f"CoordinatorConfig network config: control_port={self.control_port}, data_port={self.data_port}")
        logger.debug(f"Final network config: {network_config}")
        return network_config

    def get_performance_config(self):
        """Get performance configuration."""
        from ..config import get_config
        config = get_config()

        return {
            'enable_profiling': self.enable_profiling if self.enable_profiling is not None else config.performance.enable_profiling,
            'operation_timeout': config.performance.operation_timeout,
            'transfer_timeout': config.performance.transfer_timeout,
        }

class DjinnCoordinator:
    """
    The ONE coordinator for all tensor transfers.
    
    Usage:
        coordinator = DjinnCoordinator(config)
        await coordinator.start()
        
        # Send tensor (tries DPDK, falls back to TCP)
        transfer_id = await coordinator.send_tensor(
            tensor, 
            target="node-2:5556"
        )
    """
    
    def __init__(self, config: CoordinatorConfig):
        self.config = config
        self.node_id = config.node_id
        self.workers = WorkerRegistry(config.server_address)
        self._worker_capabilities: Dict[str, Dict[str, Any]] = {}
        self._resource_report_watermarks: Dict[str, Tuple[str, int]] = {}

        # Get centralized configuration
        from ..config import get_config
        self._central_config = get_config()

        # Components (initialized in start())
        self.control_plane = None
        self.transports = {}
        self.memory_manager = None
        self.active_transfers = {}
        self._state_program_connections: Dict[
            str, Tuple[asyncio.StreamReader, asyncio.StreamWriter]
        ] = {}
        self._state_program_connection_locks: Dict[str, asyncio.Lock] = {}
        # Dedicated Tensor Process channel (0x1E/0x1F). Never multiplex onto 0x1D.
        self._tensor_process_connections: Dict[
            str, Tuple[asyncio.StreamReader, asyncio.StreamWriter]
        ] = {}
        self._tensor_process_connection_locks: Dict[str, asyncio.Lock] = {}

        # ✅ ADD: Result management (refactored to separate module)
        from .coordinator_result import ResultManager
        self._result_manager = ResultManager()
        
        # ✅ ADD: Batching configuration
        self.batch_window_ms = 10  # Wait up to 10ms to collect batch
        self.batch_size = 4  # Max batch size
        self._pending_batch = []  # List of pending requests
        self._batch_timer = None  # Timer for batch window
        self._batch_lock = asyncio.Lock()  # Thread-safe batch management
        self._enable_async_mode = True  # Enable async execution on server

        # ✅ ADD: Scheduler integration (CRITICAL for semantic awareness)
        self.scheduler = Scheduler()

        # ✅ ADD: Profiling integration (CRITICAL for performance analysis)
        network_config = self._central_config.get_network_config()
        perf_config = self._central_config.get_performance_config()
        self.enable_profiling = perf_config.enable_profiling

        # Profiling is handled via ProfilingContext (djinn/server/profiling_context.py)
        # No need for separate profiler instance here
        if self.enable_profiling:
            logger.info("✓ Profiling enabled (via ProfilingContext)")

        # ✅ ADD: Global Fleet Coordinator integration (Phase 3)
        self.global_coordinator = None
        self._init_global_coordinator()

        # ✅ Register as global instance
        set_coordinator(self)

    def _get_server_address(self, worker_id: Optional[str] = None) -> str:
        """Get server address from config, handling both old and new config formats."""
        # Check if config has server_address and it's a string
        if getattr(self.config, 'server_address', None) is not None:
            return self.workers.resolve(worker_id).address
        # Check for new config format (DjinnConfig object)
        elif hasattr(self._central_config, 'network') and hasattr(self._central_config.network, 'remote_server_address'):
            addr = self._central_config.network.remote_server_address
            if addr and isinstance(addr, str):
                return addr
        # Default fallback
        return 'localhost:5556'

    def _target_request(self, request: Dict[str, Any], worker_id: Optional[str]) -> Dict[str, Any]:
        """Bind a request to its resolved worker in a multi-worker deployment."""
        result = dict(request)
        if not hasattr(self, 'workers'):
            return result
        endpoint = self.workers.resolve(worker_id)
        if len(self.workers.endpoints()) > 1 or endpoint.worker_id != 'default':
            result['_worker_id'] = endpoint.worker_id
        return result

    def _address_for(self, worker_id: Optional[str]) -> str:
        # Calling the legacy zero-argument form matters to test doubles and
        # third-party coordinator subclasses written before multi-worker N1.
        return self._get_server_address() if worker_id is None else self._get_server_address(worker_id)
    
    def _init_global_coordinator(self):
        """Initialize global fleet coordinator if enabled."""
        fleet_config = self._central_config.fleet
        
        if not fleet_config.enable_global_coordinator:
            logger.debug("Global fleet coordinator disabled")
            return
        
        if not fleet_config.global_coordinator_address:
            logger.debug("Global fleet coordinator address not configured, using direct server mode")
            return
        
        try:
            from ..fleet import GlobalFleetCoordinator
            from ..fleet.model_registry import GlobalModelRegistry
            
            # Initialize global coordinator with Redis backend if available
            model_registry = GlobalModelRegistry(
                backend=None,  # Auto-detect
                redis_url=fleet_config.redis_url
            )
            
            self.global_coordinator = GlobalFleetCoordinator(
                model_registry=model_registry,
                redis_url=fleet_config.redis_url
            )
            
            logger.info(
                f"✅ Global fleet coordinator initialized "
                f"(address={fleet_config.global_coordinator_address})"
            )
        except Exception as e:
            logger.warning(f"⚠️  Failed to initialize global fleet coordinator: {e}")
            logger.warning("Falling back to direct server mode")
            self.global_coordinator = None
    
    def start_sync(self):
        """Synchronous wrapper for start()."""
        try:
            # Try to get existing event loop
            loop = asyncio.get_running_loop()
            logger.warning("Cannot start coordinator from running event loop")
            return False
        except RuntimeError:
            # No running loop, create new one
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(self.start())
                return True
            except Exception as e:
                logger.error(f"Failed to start coordinator: {e}")
                return False

    async def start(self):
        """Initialize coordinator and all transports."""
        logger.info(f"Starting DjinnCoordinator: {self.node_id}")

        # Check if this is a server or client coordinator
        is_server = getattr(self.config, 'is_server', False)
        
        # 1. Initialize control plane (only for servers, not for clients connecting to remote server)
        if is_server:
            try:
                from djinn.backend.runtime.control_plane import ControlPlane
            except ImportError:
                from ...backend.runtime.control_plane import ControlPlane
            network_config = self.config.get_network_config()
            logger.debug(f"Coordinator network config: {network_config}")
            self.control_plane = ControlPlane(
                self.node_id,
                network_config.get('control_port', 5555)
            )
            await self.control_plane.start()
            logger.info("✓ Control plane started")
        else:
            logger.info("✓ Client coordinator (no control plane server needed)")
        
        # 2. Initialize memory manager (only for servers)
        if is_server:
            try:
                from djinn.backend.memory import GPUMemoryManager
            except ImportError:
                from ...backend.memory import GPUMemoryManager
            self.memory_manager = GPUMemoryManager()
            logger.info("✓ Memory manager initialized")
            
            # Register cleanup hook for graceful shutdown
            self._register_cleanup_hook()
        else:
            logger.debug("✓ Client coordinator (no memory manager needed)")
        
        # 3. Try to initialize DPDK transport (only for servers)
        if is_server and self.config.prefer_dpdk:
            try:
                try:
                    from djinn.wire.transport.dpdk_transport import DPDKTransport
                except ImportError:
                    from djinn.wire.transport.dpdk_transport import DPDKTransport
                self.transports['dpdk'] = DPDKTransport(self.config)
                await self.transports['dpdk'].initialize()
                logger.info("✓ DPDK transport available (GPU Direct)")
            except Exception as e:
                logger.warning(f"✗ DPDK not available: {e}")
                if self.config.require_dpdk:
                    raise
                logger.info("  → Will use TCP fallback")

        # 4. Initialize TCP fallback
        if not is_server and self.config.tcp_fallback:
            # Client-only: just initialize TCP for sending requests, no server
            try:
                from djinn.wire.transport.tcp_transport import TCPTransport
            except ImportError:
                from djinn.wire.transport.tcp_transport import TCPTransport
            self.transports['tcp'] = TCPTransport(self.config)
            # Register callback BEFORE initialize() to avoid race condition
            self.transports['tcp']._result_callback = self._result_manager.handle_result_received
            logger.info("✓ Result callback registered")
            
            # Client coordinators need to initialize TCP to receive results from servers
            success = await self.transports['tcp'].initialize()
            if success:
                logger.info("✓ TCP fallback available")
                # Add operation callback to handle incoming operation requests
                self.transports['tcp']._operation_callback = self._handle_operation_request
                logger.info("✓ Operation callback registered")
            else:
                logger.warning("✗ TCP transport initialization failed, removing transport")
                del self.transports['tcp']
        elif is_server and self.config.tcp_fallback:
            # Server-only: initialize TCP for server operations
            try:
                from djinn.wire.transport.tcp_transport import TCPTransport
            except ImportError:
                from djinn.wire.transport.tcp_transport import TCPTransport
            self.transports['tcp'] = TCPTransport(self.config)
            logger.info("✓ TCP transport initialized (server-side)")
        
        if not self.transports:
            raise RuntimeError("No transports available!")
            
        logger.info(f"DjinnCoordinator ready: {list(self.transports.keys())}")
    
    async def get_capabilities(self) -> Dict[str, Any]:
        """
        Get server capabilities from remote server.
        
        Returns:
            Dictionary with server capabilities (gpu_count, gpus, etc.)
            
        For servers: queries the local control plane.
        For clients: queries the remote server via GET_CAPABILITIES RPC.
        """
        # For servers with local control plane
        if self.control_plane is not None:
            try:
                capabilities = self.control_plane.get_capabilities()
                
                # Handle None case (capabilities not yet exchanged)
                if capabilities is None:
                    logger.debug("Control plane capabilities not yet available (capability exchange may not have completed)")
                    return {
                        'gpu_count': 0,
                        'gpus': [],
                        'networks': [],
                        'total_memory_gb': 0,
                        'supported_transports': ['tcp'],
                        'hostname': 'unknown',
                        'node_id': 'unknown',
                    }
                
                # Convert NodeCapabilities dataclass to dict
                from dataclasses import asdict
                try:
                    caps_dict = asdict(capabilities)
                    if 'gpu_count' not in caps_dict:
                        caps_dict['gpu_count'] = getattr(capabilities, 'gpu_count', 0)
                    return caps_dict
                except Exception:
                    # Fallback: manual conversion
                    return {
                        'gpu_count': getattr(capabilities, 'gpu_count', 0),
                        'gpus': [],
                        'networks': [],
                        'total_memory_gb': 0,
                        'supported_transports': ['tcp'],
                        'hostname': getattr(capabilities, 'node_id', 'unknown'),
                        'node_id': getattr(capabilities, 'node_id', 'unknown'),
                    }
                
            except Exception as e:
                logger.warning(f"Failed to get capabilities from control plane: {e}")
                return {
                    'gpu_count': 0,
                    'gpus': [],
                    'networks': [],
                    'total_memory_gb': 0,
                    'supported_transports': ['tcp'],
                    'hostname': 'unknown',
                    'node_id': 'unknown',
                }
        
        # For clients without local control plane: query server via RPC
        else:
            logger.debug("Client mode: querying server for capabilities via RPC...")
            endpoints = self.workers.endpoints()
            reports = await asyncio.gather(*(
                self._query_remote_capabilities(endpoint.worker_id)
                for endpoint in endpoints
            ))
            self._worker_capabilities = {
                endpoint.worker_id: report
                for endpoint, report in zip(endpoints, reports)
            }
            primary = dict(self._worker_capabilities[self.workers.default_worker_id])
            primary['workers'] = dict(self._worker_capabilities)
            return primary
    
    async def _query_remote_capabilities(self, worker_id: Optional[str] = None) -> Dict[str, Any]:
        """Query remote server for capabilities via GET_CAPABILITIES RPC.

        Raises the underlying transport/protocol error when the worker cannot be
        reached or reports failure.  Callers must treat that as an unusable
        worker rather than as a worker with zero GPUs.
        """
        from .secure_serializer import SecureSerializer
        from djinn.wire.transport.protocol import (
            MessageType, WIRE_PROTOCOL_MIN_VERSION, WIRE_PROTOCOL_VERSION,
        )
        
        try:
            endpoint = self.workers.resolve(worker_id)
            server_address = endpoint.address
            request = self._target_request({
                'type': 'GET_CAPABILITIES',
                '_request_id': str(uuid.uuid4()),
                'protocol_min_version': WIRE_PROTOCOL_MIN_VERSION,
                'protocol_max_version': WIRE_PROTOCOL_VERSION,
            }, worker_id)
            
            serialized = SecureSerializer.serialize_request(request)
            
            try:
                response_msg_type, response_data = await asyncio.wait_for(
                    self._send_tcp_request(
                        server_address,
                        MessageType.GET_CAPABILITIES,
                        serialized
                    ),
                    timeout=5.0
                )
            except asyncio.TimeoutError:
                raise RuntimeError("Capabilities query timed out after 5s")
            
            if response_msg_type == MessageType.ERROR:
                error = SecureSerializer.deserialize_response(response_data)
                _raise_worker_generation_failure(error)
                raise RuntimeError(f"Server error: {error.get('message', 'Unknown error')}")
            
            response = SecureSerializer.deserialize_response(response_data)
            if response.get('status') == 'success':
                if response.get('protocol_version') != WIRE_PROTOCOL_VERSION:
                    from ..errors import IncompatibleProtocolError
                    raise IncompatibleProtocolError(
                        f"worker {endpoint.worker_id!r} did not negotiate wire protocol "
                        f"version {WIRE_PROTOCOL_VERSION}"
                    )
                reported_id = response.get('node_id')
                if endpoint.worker_id != 'default' and reported_id not in (None, 'unknown', endpoint.worker_id):
                    raise RuntimeError(
                        f"worker identity mismatch: endpoint {endpoint.worker_id!r} "
                        f"reported {reported_id!r}"
                    )
                logger.info(f"✅ Capabilities retrieved from server: {response.get('gpu_count', 0)} GPUs")
                return response
            else:
                if response.get('code') == 'INCOMPATIBLE_VERSION':
                    from ..errors import IncompatibleProtocolError
                    raise IncompatibleProtocolError(response.get('message', 'incompatible wire protocol'))
                raise RuntimeError(response.get('message', 'Failed to get capabilities'))
                
        except Exception as e:
            # Fail closed. A fabricated zero-GPU dict here is indistinguishable
            # from a real answer, so it used to report an unreachable worker as a
            # connected one with no GPUs.
            logger.error(f"Failed to query server capabilities: {e}")
            raise
    
    async def send_tensor(
        self, 
        tensor: torch.Tensor,
        target: str,  # "hostname:port" or node_id
        semantic_metadata: Optional[Dict] = None
    ) -> str:
        """
        Send tensor to target node.
        
        This is the ONLY public send API.
        
        Args:
            tensor: PyTorch tensor (CPU or GPU)
            target: Target node (IP:port or node_id)
            semantic_metadata: Optional metadata (phase, dtype, etc.)
            
        Returns:
            transfer_id for tracking
        """
        # Generate transfer ID
        transfer_id = str(uuid.uuid4())
        
        # Extract/enrich semantic metadata
        from .coordinator_transport import MetadataExtractor, TransportSelector
        metadata_extractor = MetadataExtractor(self.scheduler)
        transport_selector = TransportSelector(self.transports)
        
        metadata = metadata_extractor.extract_metadata(tensor, semantic_metadata)
        
        print(f"\n=== Transfer {transfer_id} ===")
        print(f"  Tensor: {tensor.shape} {tensor.dtype} on {tensor.device}")
        print(f"  Target: {target}")
        print(f"  Size: {metadata['size_bytes'] / 1024**2:.2f} MB")
        
        # Select best transport
        transport = transport_selector.select_transport(tensor, metadata)
        print(f"  Transport: {transport.name}")
        
        if not getattr(transport, "supports_tensor_transfer", True):
            raise NotImplementedError(
                "legacy TCP tensor-transfer protocol is unsupported; use model, subgraph or state RPCs"
            )

        # Register GPU memory (if needed)
        if tensor.is_cuda and hasattr(self.memory_manager, 'register'):
            self.memory_manager.register(tensor, transfer_id)
        
        # Negotiate with target (control plane)
        print("  Negotiating...")
        accepted = await self.control_plane.negotiate_transfer(
            transfer_id, target, metadata
        )
        if not accepted:
            raise RuntimeError(f"Transfer rejected by {target}")
        
        # Execute transfer
        print("  Sending...")
        success = await transport.send(
            tensor, target, transfer_id, metadata
        )
        
        if success:
            print(f"✓ Transfer {transfer_id} complete")
        else:
            raise RuntimeError(f"Transfer {transfer_id} failed")

        return transfer_id

    async def receive_tensor(
        self,
        transfer_id: str,
        metadata: Dict
    ) -> torch.Tensor:
        """
        Receive tensor (server-side).

        Called when control plane accepts a transfer.
        """
        print(f"\n=== Receiving {transfer_id} ===")

        # Select transport
        from .coordinator_transport import TransportSelector
        transport_selector = TransportSelector(self.transports)
        transport = transport_selector.select_transport_for_metadata(metadata)
        print(f"  Transport: {transport.name}")

        # Receive data
        tensor = await transport.receive(transfer_id, metadata)

        print(f"✓ Received: {tensor.shape}")
        return tensor

    async def send_and_execute(
        self,
        tensor: torch.Tensor,
        operation: str,
        target: str,  # "hostname:port" or node_id
        metadata: Optional[Dict] = None
    ) -> torch.Tensor:
        """
        Send tensor, execute operation remotely, receive result.

        This is the full remote execution flow:
        1. Send tensor to remote server
        2. Server executes operation on tensor
        3. Receive result back

        Args:
            tensor: PyTorch tensor to send
            operation: Operation to execute (e.g., 'aten::relu')
            target: Target server (hostname:port or node_id)
            metadata: Additional metadata for the operation

        Returns:
            Result tensor after remote execution
        """
        # Generate transfer ID
        transfer_id = str(uuid.uuid4())
        result_id = f"{transfer_id}_result"

        # Prepare metadata for send + execute
        # ✅ FIX: Use the transport's actual listening port
        client_port = self.transports['tcp'].data_port if 'tcp' in self.transports else self._central_config.network.data_port
        operation_metadata = create_operation_metadata(
            operation=operation,
            result_id=result_id,
            inputs=[tensor],
            client_port=client_port  # ✅ Actual listening port
        )
        send_metadata = self._extract_metadata(tensor, operation_metadata.to_dict())

        print(f"\n=== Remote Execution {transfer_id} ===")
        print(f"  Tensor: {tensor.shape} {tensor.dtype} on {tensor.device}")
        print(f"  Target: {target}")
        print(f"  Operation: {operation}")
        print(f"  Size: {send_metadata['size_bytes'] / 1024**2:.2f} MB")

        # Select transport for sending
        transport = self._select_transport(tensor, send_metadata)
        print(f"  Send Transport: {transport.name}")

        # Send tensor to remote server
        print("  Sending tensor...")
        success = await transport.send(
            tensor, target, transfer_id, send_metadata
        )

        if not success:
            raise RuntimeError(f"Failed to send tensor for {transfer_id}")

        # Wait for result (in practice, this would be handled by callbacks)
        print("  Waiting for result...")
        
        # Create result queue for receiving the result
        result_queue = self._create_result_queue(result_id)
        result = await asyncio.wait_for(
            result_queue.get(),
            timeout=self._central_config.performance.operation_timeout
        )

        logger.info(f"✅ Remote execution complete: {result.shape}")
        return result

    async def execute_remote_operation_async(
        self,
        operation: str,
        inputs: list,
        target: str,
        timeout: Optional[float] = None
    ) -> asyncio.Future:
        """
        Execute operation remotely asynchronously (non-blocking).

        Returns a Future that resolves to the result tensor.

        This enables parallel execution of independent operations.
        """
        # Use centralized timeout configuration
        if timeout is None:
            timeout = self._central_config.performance.operation_timeout

        # Generate IDs
        transfer_id = str(uuid.uuid4())
        result_id = f"{transfer_id}_result"

        logger.info(f"🚀 Async remote execution: {operation} with {len(inputs)} inputs → {target}")

        # Create result queue BEFORE sending
        result_queue = self._create_result_queue(result_id)

        try:
            # Prepare metadata
            primary_tensor = inputs[0]
            client_port = self.transports['tcp'].data_port if 'tcp' in self.transports else self._central_config.network.data_port
            operation_metadata = create_operation_metadata(
                operation=operation,
                result_id=result_id,
                inputs=inputs,
                client_port=client_port
            )
            metadata = self._extract_metadata(primary_tensor, operation_metadata.to_dict())

            # Register target server with scheduler
            if hasattr(self.scheduler, 'register_server'):
                self.scheduler.register_server(target)

            # Consult scheduler
            scheduling_decision = self.scheduler.schedule(
                operation=operation,
                inputs=inputs,
                metadata=metadata
            )

            # Use scheduler's device choice
            scheduled_target = scheduling_decision['device']
            logger.info(f"Scheduler placed {operation} on {scheduled_target}")

            # Select transport
            transport = self._select_transport(primary_tensor, metadata)

            # Send tensors using scheduler's target
            success = await transport.send_multi_tensor(
                inputs, scheduled_target, transfer_id, metadata
            )

            if not success:
                raise RuntimeError(f"Failed to send tensors for {operation}")

            # Return future that will resolve when result arrives
            async def wait_for_result():
                try:
                    result = await asyncio.wait_for(
                        result_queue.get(),
                        timeout=timeout
                    )

                    if isinstance(result, Exception):
                        raise result

                    return result

                except asyncio.TimeoutError:
                    raise RuntimeError(f"Async operation timeout after {timeout}s")

            return asyncio.create_task(wait_for_result())

        except Exception as e:
            logger.error(f"Async remote execution failed: {e}")
            # Return a future that raises the exception
            async def failing_future():
                raise e
            return asyncio.create_task(failing_future())
        finally:
            # Cleanup queue
            self._result_queues.pop(result_id, None)

    async def execute_remote_operation(
        self,
        operation: str,
        inputs: list,
        target: str,
        timeout: Optional[float] = None
    ) -> torch.Tensor:
        """
        Execute operation remotely and wait for result.

        This is the main client-side API for remote execution.

        Args:
            operation: ATen operation (e.g., 'aten::add', 'aten::relu')
            inputs: List of input tensors
            target: Server address ('hostname:port')
            timeout: Max wait time in seconds (uses config default if None)

        Returns:
            Result tensor (on CPU)

        Raises:
            RuntimeError: If execution fails or times out
        """
        # Use centralized timeout configuration
        if timeout is None:
            timeout = self._central_config.performance.operation_timeout

        # Profiling is handled via ProfilingContext (djinn/server/profiling_context.py)
        # No need for separate profiler instance here
        
        # Generate IDs
        transfer_id = str(uuid.uuid4())
        result_id = f"{transfer_id}_result"

        logger.info(f"🚀 Remote execution: {operation} with {len(inputs)} inputs → {target}")

        # Time scheduler decision
        t0 = time.perf_counter()
        primary_tensor = inputs[0]
        # ✅ FIX: Use the transport's actual listening port, not the config default
        client_port = self.transports['tcp'].data_port if 'tcp' in self.transports else self._central_config.network.data_port
        logger.debug(f"Using client port for operation: {client_port}")
        operation_metadata = create_operation_metadata(
            operation=operation,
            result_id=result_id,
            inputs=inputs,
            client_port=client_port  # ✅ Actual listening port
        )
        metadata = self._extract_metadata(primary_tensor, operation_metadata.to_dict())

        # ✅ Register target server with scheduler (if not already known)
        if hasattr(self.scheduler, 'register_server'):
            self.scheduler.register_server(target)

        # ✅ Consult scheduler (THIS IS THE KEY CHANGE)
        scheduling_decision = self.scheduler.schedule(
            operation=operation,
            inputs=inputs,
            metadata=metadata
        )

        # ✅ Use scheduler's device choice
        scheduled_target = scheduling_decision['device']
        logger.info(f"Scheduler placed {operation} on {scheduled_target} "
                   f"(requested: {target}, explanation: {scheduling_decision['explanation']})")

        # Step 6: Select transport
        from .coordinator_transport import TransportSelector
        transport_selector = TransportSelector(self.transports)
        transport = transport_selector.select_transport(primary_tensor, metadata)

        # Step 7: Send multiple tensors using SCHEDULER'S TARGET
        logger.debug(f"  Sending {len(inputs)} tensors to {scheduled_target}")

        # Time network transfer
        t0 = time.perf_counter()
        success = await transport.send_multi_tensor(
            inputs, scheduled_target, transfer_id, metadata
        )

        if not success:
            raise RuntimeError(f"Failed to send tensors for {operation}")

        # Step 8: Wait for result (with timeout)
        logger.debug(f"  Waiting for result (timeout={timeout}s)...")

        # Time result waiting
        t0 = time.perf_counter()
        result_queue = self._result_manager.create_result_queue(result_id)
        result = await asyncio.wait_for(
            result_queue.get(),
            timeout=timeout
        )

        # Step 9: Check if result is an exception
        if isinstance(result, Exception):
            logger.error(f"Remote execution failed: {result}")
            raise result

        logger.info(f"✅ Remote execution complete: {result.shape}")
        return result

    async def execute_remote_subgraph(self,
                                      subgraph: Dict[str, Any],
                                      input_data: Dict[str, torch.Tensor],
                                      target: str,
                                      timeout: Optional[float] = None,  # None -> resolve from config (default 300s)
                                      graph_id: Optional[str] = None,
                                      enable_differential: bool = True,
                                      model: Optional[torch.nn.Module] = None,
                                      state_inputs: Optional[Dict[str, Dict[str, str]]] = None) -> torch.Tensor:
        """
        Execute subgraph remotely (O(1) network transfer).

        This is the KEY optimization - send entire graph once!
        Reduces O(n) individual operations to O(1) subgraph execution.

        Args:
            subgraph: Serialized RemoteSubgraph from SmartSubgraphBuilder
            input_data: Dict of tensor_id -> input tensor for external inputs
            target: Server address ('hostname:port')
            timeout: Max wait time in seconds
            graph_id: Optional graph identifier for differential updates
            enable_differential: Whether to enable differential protocol
            model: Optional model instance (for model cache integration)

        Returns:
            Result tensor (on CPU)

        Raises:
            RuntimeError: If execution fails or times out
        """
        import time

        # Resolve the timeout from central config when not explicitly given, matching
        # the pattern used by the other async ops (see execute_async / call sites).
        # Config default is 300s (performance.operation_timeout / GENIE_OPERATION_TIMEOUT),
        # so large-subgraph callers are unchanged; lowering the env forces a fast
        # fail-closed instead of a ~300s hang when a worker stalls (e.g. a slice over
        # a parked state_input that returns neither RESULT nor ERROR).
        if timeout is None:
            timeout = self._central_config.performance.operation_timeout

        # ✅ NEW: Try model cache first if model is provided
        if model is not None:
            try:
                from .enhanced_model_manager import EnhancedModelManager, ModelNotRegisteredError
                from .fingerprint_policy import FingerprintPolicy

                fingerprint_policy = FingerprintPolicy()
                logging_fingerprint, _ = fingerprint_policy.compute_fingerprint(model)
                manager = EnhancedModelManager(coordinator=self)

                inputs_dict: Dict[str, torch.Tensor] = {}
                if len(input_data) == 1:
                    inputs_dict['x'] = list(input_data.values())[0]
                else:
                    inputs_dict = {k: v for k, v in input_data.items()}

                try:
                    logger.info(f"🎯 Attempting model cache execution for {logging_fingerprint}")
                    result = await manager.execute_model(model, inputs_dict)
                    logger.info(f"✅ Model cache execution successful: {result.shape}")
                    return result
                except ModelNotRegisteredError:
                    logger.debug(
                        f"Model {logging_fingerprint} not registered, "
                        "falling back to graph subgraph execution"
                    )
                except Exception as e:
                    logger.debug(f"Model cache execution failed: {e}, falling back to graph execution")
            except Exception as e:
                logger.debug(f"Model cache integration error: {e}, using graph execution")
        
        logger.info(f"🚀 Subgraph execution: {len(subgraph.get('operations', []))} ops, "
                   f"{len(input_data)} inputs → {target}")

        start_time = time.perf_counter()

        # ✅ PHASE 1: Cache query optimization (NEW)
        # Convert tensor IDs to stable identifiers and query cache
        from .cache_query import get_cache_query_client
        from .model_registry import get_model_registry
        
        cache_client = get_cache_query_client()
        registry = get_model_registry()
        
        # Map tensors to stable identifiers
        tensor_identifiers = {}  # tensor_id_str → identifier
        identifier_to_tensor_id = {}  # identifier → tensor_id_str (for server mapping)
        
        for tensor_id_str, tensor in input_data.items():
            if isinstance(tensor, torch.Tensor):
                identity = registry.get_identity(tensor)
                tensor_identifiers[tensor_id_str] = identity.identifier
                identifier_to_tensor_id[identity.identifier] = tensor_id_str
        
        # Query cache for which identifiers are cached
        query_start = time.perf_counter()
        cache_query_result = await cache_client.query_cached_identifiers(
            target,
            set(tensor_identifiers.values()),
            use_local_cache=True
        )
        query_time = (time.perf_counter() - query_start) * 1000
        
        logger.info(
            f"📊 Cache query: {len(cache_query_result.cached_identifiers)}/{len(tensor_identifiers)} cached "
            f"({cache_query_result.cache_hit_rate:.1f}% hit rate, {query_time:.1f}ms)"
        )
        
        # Filter tensors: only send uncached ones
        # Also filter out meta tensors (they have no data and can't be sent)
        tensors_to_send = {}
        meta_tensors_filtered = 0
        for tensor_id_str, identifier in tensor_identifiers.items():
            if identifier in cache_query_result.missing_identifiers:
                tensor = input_data[tensor_id_str]
                # ✅ FIX: Filter meta tensors before sending (defense in depth)
                if isinstance(tensor, torch.Tensor) and tensor.device.type == 'meta':
                    logger.warning(
                        f"⚠️  Filtering meta tensor[{tensor_id_str}] before sending to server. "
                        f"Meta tensors have no data and cannot be transferred. "
                        f"This should have been filtered earlier in subgraph building."
                    )
                    meta_tensors_filtered += 1
                    continue
                tensors_to_send[tensor_id_str] = tensor
        
        if meta_tensors_filtered > 0:
            logger.warning(
                f"⚠️  Filtered {meta_tensors_filtered} meta tensor(s) from input_data. "
                f"This may cause execution errors if these tensors are actually needed."
            )
        
        # Calculate transfer savings
        total_size = sum(t.element_size() * t.numel() for t in input_data.values())
        transfer_size = sum(t.element_size() * t.numel() for t in tensors_to_send.values())
        savings = 100 * (1 - transfer_size / total_size) if total_size > 0 else 0
        
        logger.info(
            f"💾 Transfer optimization: {len(tensors_to_send)}/{len(input_data)} tensors to send "
            f"({transfer_size / 1e6:.1f}MB / {total_size / 1e6:.1f}MB, {savings:.1f}% savings)"
        )

        try:
            # ✅ Week 3: Use DifferentialGraphProtocol for iterative workloads
            # 
            # Standard full subgraph transmission. (A differential-graph
            # protocol was prototyped but never enabled; the dead branch was
            # removed — see git history if it is ever revived.)
            message_data = {
                'type': 'full_subgraph',
                'subgraph': subgraph
            }

            # Establish connection
            host, port_str = target.split(':')
            port = int(port_str)
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port),
                timeout=5.0
            )

            # Prepare message with cached identifiers and mapping
            # Map cached identifiers to their original tensor_id_str for server resolution
            cached_identifier_map = {
                identifier: identifier_to_tensor_id[identifier]
                for identifier in cache_query_result.cached_identifiers
                if identifier in identifier_to_tensor_id
            }
            
            # Map uncached tensors to their identifiers (so server can cache them)
            uncached_identifier_map = {
                tensor_id_str: tensor_identifiers[tensor_id_str]
                for tensor_id_str in tensors_to_send.keys()
                if tensor_id_str in tensor_identifiers
            }
            
            # ✅ PHASE 2: Negotiate protocol version and serialize
            try:
                from djinn.wire.fast_serialization import (
                    FastSerializer,
                    get_protocol_negotiator,
                    SerializationVersion
                )
                
                negotiator = get_protocol_negotiator()
                version = await negotiator.negotiate_version(target)
                
                # Serialize with FastSerializer (V2_BINARY). The V1 pickle
                # wire fallback was removed for security (WS-SEC-1); on
                # serialization failure we fail closed rather than emit pickle.
                subgraph_dict = message_data.get('subgraph', {}) if isinstance(message_data, dict) else message_data
                data = FastSerializer.serialize_subgraph(
                    subgraph=subgraph_dict,
                    input_data=tensors_to_send,
                    version=SerializationVersion.V2_BINARY,
                    graph_id=graph_id,
                    cached_identifiers=list(cache_query_result.cached_identifiers),
                    cached_identifier_map=cached_identifier_map,
                    uncached_identifier_map=uncached_identifier_map,
                    state_inputs=state_inputs,
                )
                message_type = (0x03).to_bytes(1, 'big')  # EXECUTE_SUBGRAPH coordinator
            except (ImportError, TypeError, ValueError, AttributeError) as e:
                raise RuntimeError(
                    f"Subgraph serialization failed; pickle fallback removed "
                    f"for security (WS-SEC-1): {type(e).__name__}: {e}"
                )
            data_size = len(data)
            from djinn.wire.traffic_accounting import (
                frame_payload_sha256,
                record_application_frame,
                tensor_payload_bytes,
            )
            traffic_request_id = str(graph_id or "subgraph")
            record_application_frame(
                endpoint="client",
                direction="client_to_server",
                message_type=0x03,
                serialized_frame_bytes=1 + 8 + data_size,
                logical_tensor_payload_bytes=tensor_payload_bytes(tensors_to_send),
                request_id=traffic_request_id,
                frame_sha256=frame_payload_sha256(data),
            )
            # Check if message is too large
            # TODO: Implement proper model weight caching via tensor registry to avoid sending weights every time
            # For now, we use 8-byte size field to accommodate large models (GPT2-XL has ~5.8GB of weights)
            MAX_MESSAGE_SIZE = 16 * (1024**3)  # 16GB limit (8-byte size field supports up to 2^64)
            if data_size > MAX_MESSAGE_SIZE:
                raise RuntimeError(
                    f"Message too large: {data_size / (1024**3):.2f}GB "
                    f"(max {MAX_MESSAGE_SIZE / (1024**3):.2f}GB). "
                    f"Input tensors: {len(input_data)}, "
                    f"Subgraph operations: {len(subgraph.get('operations', []))}. "
                    f"Consider using model weight caching to reduce message size."
                )
            # Use 8-byte size field to support messages > 4GB
            size_bytes = data_size.to_bytes(8, 'big')

            # Protocol: message_type (1 byte) + length (8 bytes) + data
            # Updated to 8 bytes to support large messages > 4GB
            message_type = (0x03).to_bytes(1, 'big')  # EXECUTE_SUBGRAPH coordinator
            
            # ✅ PROFILING: Measure network transfer time (client→server)
            try:
                from djinn.wire.profiling_context import get_profiler, record_phase
                profiler = get_profiler()
                if profiler and profiler.enabled:
                    network_start = time.perf_counter()
                    writer.write(message_type)
                    writer.write(size_bytes)
                    writer.write(data)
                    await writer.drain()
                    network_duration_ms = (time.perf_counter() - network_start) * 1000
                    profiler.record_phase('network_c2s', network_duration_ms, 
                                        metadata={'data_size_bytes': data_size})
                else:
                    writer.write(message_type)
                    writer.write(size_bytes)
                    writer.write(data)
                    await writer.drain()
            except ImportError:
                # Fallback if profiling not available
                writer.write(message_type)
                writer.write(size_bytes)
                writer.write(data)
                await writer.drain()

            # Receive result - read message type first (with timeout)
            try:
                msg_type_bytes = await asyncio.wait_for(
                    reader.readexactly(1),
                    timeout=timeout
                )
                msg_type = msg_type_bytes[0]
            except asyncio.TimeoutError:
                writer.close()
                await writer.wait_closed()
                raise RuntimeError(
                    f"No result from worker after {timeout}s (neither RESULT 0x04 nor "
                    f"ERROR 0x05): the worker produced no output and did not refuse. "
                    f"Likely an unsupported or stalling op over a state input, or a "
                    f"genuinely large subgraph ({len(subgraph.get('operations', []))} ops, "
                    f"{len(input_data)} inputs, {len(state_inputs or {})} state inputs). "
                    f"Raise performance.operation_timeout / GENIE_OPERATION_TIMEOUT if the "
                    f"subgraph is legitimately large."
                )

            from djinn.wire.transport.protocol import SubgraphReplyType
            if msg_type == SubgraphReplyType.RESULT:
                # ✅ PROFILING: Extract profiling data from response
                # Format: [profiling_size (4)] [profiling_json] [tensor_size (4)] [tensor_bytes]
                # Wrap all reads in timeout to prevent hanging
                remaining_timeout = timeout - (time.perf_counter() - start_time)
                if remaining_timeout <= 0:
                    raise RuntimeError(f"Timeout exceeded while reading response headers")
                
                profiling_size_bytes = await asyncio.wait_for(
                    reader.readexactly(4),
                    timeout=remaining_timeout
                )
                profiling_size = int.from_bytes(profiling_size_bytes, 'big')
                profiling_json_bytes = await asyncio.wait_for(
                    reader.readexactly(profiling_size) if profiling_size > 0 else asyncio.sleep(0),
                    timeout=remaining_timeout
                ) if profiling_size > 0 else b'{}'
                
                # Parse profiling data
                server_profiling_data = {}
                if profiling_size > 0:
                    try:
                        server_profiling_data = json.loads(profiling_json_bytes.decode('utf-8'))
                        logger.debug(f"📊 Received server-side profiling data: {server_profiling_data}")
                    except Exception as e:
                        logger.debug(f"Could not parse profiling data: {e}")
                
                # Store profiling data for later retrieval
                # Attach to response or store in a global context
                try:
                    from djinn.wire.profiling_context import get_profiler
                    profiler = get_profiler()
                    if profiler and server_profiling_data:
                        # Merge server-side profiling data into client profiler
                        for phase_name, duration_ms in server_profiling_data.items():
                            profiler.record_phase(f"server_{phase_name}", duration_ms)
                except Exception as e:
                    logger.debug(f"Could not merge server profiling data: {e}")
                
                # Read tensor data (this may be large, so allow more time)
                remaining_timeout = timeout - (time.perf_counter() - start_time)
                if remaining_timeout <= 0:
                    raise RuntimeError(f"Timeout exceeded while reading tensor size")
                
                tensor_size_bytes = await asyncio.wait_for(
                    reader.readexactly(4),
                    timeout=remaining_timeout
                )
                tensor_size = int.from_bytes(tensor_size_bytes, 'big')
                
                remaining_timeout = timeout - (time.perf_counter() - start_time)
                if remaining_timeout <= 0:
                    raise RuntimeError(f"Timeout exceeded while reading tensor data (size: {tensor_size} bytes)")
                
                # ✅ PROFILING: Measure network transfer time (server→client)
                try:
                    from djinn.wire.profiling_context import get_profiler
                    profiler = get_profiler()
                    if profiler and profiler.enabled:
                        network_start = time.perf_counter()
                        result_data = await asyncio.wait_for(
                            reader.readexactly(tensor_size),
                            timeout=remaining_timeout
                        )
                        network_duration_ms = (time.perf_counter() - network_start) * 1000
                        profiler.record_phase('network_s2c', network_duration_ms,
                                            metadata={'data_size_bytes': tensor_size})
                    else:
                        result_data = await asyncio.wait_for(
                            reader.readexactly(tensor_size),
                            timeout=remaining_timeout
                        )
                except ImportError:
                    # Fallback if profiling not available
                    result_data = await asyncio.wait_for(
                        reader.readexactly(tensor_size),
                        timeout=remaining_timeout
                    )
                
                # Result is tensor bytes - deserialize with the safe numpy path.
                # No torch.load fallback (M1/WS-SEC-1): torch.load is
                # pickle-backed and would execute arbitrary code on bytes from a
                # compromised/MITM'd execution server. Fail closed instead.
                try:
                    from djinn.wire.serialization import deserialize_tensor
                except ImportError:
                    from djinn.wire.serialization import deserialize_tensor
                response = deserialize_tensor(result_data)
                record_application_frame(
                    endpoint="client",
                    direction="server_to_client",
                    message_type=0x03,
                    serialized_frame_bytes=(
                        1 + 4 + len(profiling_json_bytes) + 4 + len(result_data)
                    ),
                    logical_tensor_payload_bytes=tensor_payload_bytes(response),
                    request_id=traffic_request_id,
                    status="success",
                    frame_sha256=frame_payload_sha256(
                        profiling_json_bytes, result_data
                    ),
                )
            elif msg_type == SubgraphReplyType.ERROR:
                # Error is string bytes - read size first (with timeout)
                remaining_timeout = timeout - (time.perf_counter() - start_time)
                if remaining_timeout <= 0:
                    raise RuntimeError(f"Timeout exceeded while reading error message")
                
                size_bytes = await asyncio.wait_for(
                    reader.readexactly(4),
                    timeout=remaining_timeout
                )
                size = int.from_bytes(size_bytes, 'big')
                error_data = await asyncio.wait_for(
                    reader.readexactly(size),
                    timeout=remaining_timeout
                )
                error_message = error_data.decode()
                raise RuntimeError(f"Server error: {error_message}")
            else:
                raise RuntimeError(f"Unknown message type: {msg_type}")

            writer.close()
            await writer.wait_closed()

            execution_time = time.perf_counter() - start_time
            logger.info(
                f"✅ Subgraph execution complete: {response.shape if hasattr(response, 'shape') else 'unknown'} in {execution_time:.3f}s "
                f"(cache query: {query_time:.1f}ms, transfer savings: {savings:.1f}%)"
            )

            return response

        except Exception as e:
            execution_time = time.perf_counter() - start_time
            logger.error(f"❌ Subgraph execution failed after {execution_time:.3f}s: {e}")
            raise RuntimeError(f"Subgraph execution failed: {e}") from e

    async def _execute_internal(
        self,
        operation: str,
        inputs: list,
        target: str,
        timeout: Optional[float] = None
    ) -> torch.Tensor:
        """Internal execution without profiling."""
        # Use centralized timeout configuration
        if timeout is None:
            timeout = self._central_config.performance.operation_timeout

        # Generate IDs
        transfer_id = str(uuid.uuid4())
        result_id = f"{transfer_id}_result"

        logger.info(f"🚀 Remote execution: {operation} with {len(inputs)} inputs → {target}")

        # Step 1: Create result queue BEFORE sending
        result_queue = self._result_manager.create_result_queue(result_id)

        try:
            # Step 2: Prepare metadata (WITHOUT tensor data - tensors sent separately)
            primary_tensor = inputs[0]
            # ✅ FIX: Use the transport's actual listening port
            client_port = self.transports['tcp'].data_port if 'tcp' in self.transports else self._central_config.network.data_port
            operation_metadata = create_operation_metadata(
                operation=operation,
                result_id=result_id,
                inputs=inputs,
                client_port=client_port  # ✅ Actual listening port
            )
            from .coordinator_transport import MetadataExtractor
            metadata_extractor = MetadataExtractor(self.scheduler)
            metadata = metadata_extractor.extract_metadata(primary_tensor, operation_metadata.to_dict())
            logger.debug(f"Sending operation metadata: {metadata}")
            logger.debug(f"Client port in metadata: {metadata.get('client_port')}")

            # ✅ NEW: Step 3 - Register target server with scheduler (if not already known)
            if hasattr(self.scheduler, 'register_server'):
                self.scheduler.register_server(target)

            # ✅ NEW: Step 4 - Consult scheduler (THIS IS THE KEY CHANGE)
            scheduling_decision = self.scheduler.schedule(
                operation=operation,
                inputs=inputs,
                metadata=metadata
            )

            # ✅ NEW: Step 5 - Use scheduler's device choice
            scheduled_target = scheduling_decision['device']
            logger.info(f"Scheduler placed {operation} on {scheduled_target} "
                       f"(requested: {target}, explanation: {scheduling_decision['explanation']})")

            # Step 6: Select transport
            from .coordinator_transport import TransportSelector
            transport_selector = TransportSelector(self.transports)
            transport = transport_selector.select_transport(primary_tensor, metadata)

            # Step 7: Send multiple tensors using SCHEDULER'S TARGET
            logger.debug(f"  Sending {len(inputs)} tensors to {scheduled_target}")
            success = await transport.send_multi_tensor(
                inputs, scheduled_target, transfer_id, metadata
            )

            if not success:
                raise RuntimeError(f"Failed to send tensors for {operation}")

            # Step 8: Wait for result (with timeout)
            logger.debug(f"  Waiting for result (timeout={timeout}s)...")
            result = await asyncio.wait_for(
                result_queue.get(),
                timeout=timeout
            )

            # Step 9: Check if result is an exception
            if isinstance(result, Exception):
                logger.error(f"Remote execution failed: {result}")
                raise result

            logger.info(f"✅ Remote execution complete: {result.shape}")
            return result

        except asyncio.TimeoutError:
            # Check if result was received via callback (race condition)
            if result_id in self._result_manager._result_queues:
                # Result arrived via callback during timeout handling
                try:
                    result = await asyncio.wait_for(
                        self._result_manager._result_queues[result_id].get(),
                        timeout=0.1  # Short timeout to avoid hanging
                    )
                    logger.info(f"✅ Remote execution complete via callback: {result.shape}")
                    return result
                except asyncio.TimeoutError:
                    pass  # No result, proceed with timeout error

            # ✅ NEW: Enhanced timeout error with detailed context
            logger.error(f"Remote execution timeout after {timeout}s")
            logger.error(f"  Operation: {operation}")
            logger.error(f"  Target: {scheduled_target}")
            logger.error(f"  Input shapes: {[list(t.shape) for t in inputs]}")
            logger.error(f"  Queue status: {self._result_manager.get_active_queue_count()} active queues")

            raise RuntimeError(
                f"Remote execution timeout after {timeout}s. "
                f"Operation: {operation}, Target: {scheduled_target}. "
                f"Possible causes: server crashed, network partition, operation too slow, "
                f"or result routing failure. Check server logs and network connectivity."
            )
        except Exception as e:
            # ✅ NEW: Enhanced error context for debugging
            logger.error(f"Remote execution failed: {e}")
            logger.error(f"  Operation: {operation}")
            logger.error(f"  Target: {scheduled_target}")
            logger.error(f"  Input count: {len(inputs)}")
            logger.error(f"  Queue cleanup: {self._result_manager.get_active_queue_count()} queues remain")

            # Re-raise with enhanced context
            raise RuntimeError(
                f"Remote execution failed for {operation}: {e}. "
                f"Target: {scheduled_target}, Inputs: {len(inputs)} tensors. "
                f"Check server status and network connectivity."
            ) from e
        finally:
            # Step 10: Cleanup queue
            self._result_manager.cleanup_queue(result_id)

    # Result management methods moved to coordinator_result.py
    # Kept as aliases for backward compatibility
    def _create_result_queue(self, result_id: str) -> asyncio.Queue:
        """Create result queue for operation (delegates to ResultManager)."""
        return self._result_manager.create_result_queue(result_id)
    
    async def _handle_result_received(self, result_id: str, result):
        """Handle result from transport (delegates to ResultManager)."""
        return await self._result_manager.handle_result_received(result_id, result)

    async def _handle_operation_request(self, transfer_id: str, tensor_or_tensors, metadata: Dict):
        """
        Handle incoming operation request (for client acting as server).

        This allows the client coordinator to also act as a server in peer-to-peer scenarios.
        """
        import logging
        logger = logging.getLogger(__name__)

        operation = metadata.get('operation')
        if not operation:
            logger.warning(f"Operation request missing operation field: {transfer_id}")
            return

        logger.info(f"Received operation request: {operation} for {transfer_id}")

        # For now, delegate to a simple execution (could be enhanced)
        try:
            # This is a basic implementation - in practice, might want to use the executor
            if isinstance(tensor_or_tensors, list):
                inputs = tensor_or_tensors
            else:
                inputs = [tensor_or_tensors]

            # Execute using universal dispatcher
            from ..frontend.core.universal_dispatcher import get_universal_dispatcher
            dispatcher = get_universal_dispatcher()
            result = dispatcher.dispatch(operation, inputs, {})

            # Send result back (using the metadata's client_port if available)
            result_id = metadata.get('result_id', f"{transfer_id}_result")
            client_port = metadata.get('client_port')

            if client_port:
                # This is a simplified response - in practice would need proper transport setup
                logger.info(f"Would send result back to client on port {client_port}")
            else:
                logger.warning(f"No client_port in operation metadata for {transfer_id}")

        except Exception as e:
            logger.error(f"Failed to execute operation {operation}: {e}")
            # In practice, would send error response back

    # Transport and metadata methods moved to coordinator_transport.py
    # Kept as aliases for backward compatibility
    def _select_transport(self, tensor, metadata):
        """Select best transport (delegates to TransportSelector)."""
        from .coordinator_transport import TransportSelector
        selector = TransportSelector(self.transports)
        return selector.select_transport(tensor, metadata)
    
    def _select_transport_for_metadata(self, metadata):
        """Select transport based on metadata (delegates to TransportSelector)."""
        from .coordinator_transport import TransportSelector
        selector = TransportSelector(self.transports)
        return selector.select_transport_for_metadata(metadata)
    
    def _extract_metadata(self, tensor, user_metadata):
        """Extract semantic metadata (delegates to MetadataExtractor)."""
        from .coordinator_transport import MetadataExtractor
        extractor = MetadataExtractor(self.scheduler)
        return extractor.extract_metadata(tensor, user_metadata)
    
    def _infer_phase(self, tensor):
        """Execution phase is only set from an explicit signal; we do not
        guess it from tensor shape (WS-0d). Returns 'unknown' absent a signal."""
        return "unknown"
    
    async def _send_tcp_request(self, server_address: str, msg_type: int, data: bytes,
                                *, registration_timeout: Optional[float] = None,
                                execution_timeout: Optional[float] = None):
        """Bound connection, channel admission, request, response and cleanup."""
        from djinn.wire.owned_response import MODEL_RPC_TIMEOUT_SECONDS
        timeout = MODEL_RPC_TIMEOUT_SECONDS
        stage = 'model_rpc_default'
        if registration_timeout is not None and execution_timeout is not None:
            raise ValueError('a request has one deadline: registration or execution, not both')
        if registration_timeout is not None:
            import math
            from djinn.wire.transport.protocol import MessageType
            if (msg_type != MessageType.REGISTER_MODEL
                    or isinstance(registration_timeout, bool)
                    or not isinstance(registration_timeout, (float, int))
                    or not math.isfinite(registration_timeout) or registration_timeout <= 0):
                raise ValueError('registration timeout requires REGISTER_MODEL and a finite positive budget')
            # Ghost loading already has a model-size-aware outer budget. Do not
            # truncate it to the model-execution default inside this wrapper.
            # Ordinary execution and other control operations retain their cap.
            timeout = registration_timeout
            stage = 'model_registration'
        if execution_timeout is not None:
            # The registration repair deliberately left execution alone, so a
            # long generation still met this wrapper's 300 s default and then
            # the owning receiver's identical default inside it. A measured
            # native G50 of 758.223 s cannot complete under either. This budget
            # is an explicitly selected engineering limit that must reach BOTH
            # waits; it is not a service-level objective, and it enables no
            # retry.
            timeout = _validated_execution_budget(msg_type, execution_timeout)
            stage = 'model_execution'
        start = time.perf_counter()
        try:
            async with asyncio.timeout(timeout):
                return await self._send_tcp_request_impl(
                    server_address, msg_type, data,
                    execution_timeout=execution_timeout)
        except asyncio.TimeoutError:
            # Which deadline fired is part of the evidence: a queueing, transfer
            # or acquisition wait inside the worker is a different finding from
            # this transport budget expiring.
            raise TimeoutError(
                f'DJINN_DEADLINE stage={stage} budget={timeout:.3f}s '
                f'elapsed={time.perf_counter() - start:.3f}s msg_type={int(msg_type)}'
            ) from None

    async def _send_tcp_request_impl(self, server_address: str, msg_type: int, data: bytes,
                                     *, execution_timeout: Optional[float] = None):
        """
        Send TCP request to server using message-type protocol.

        State-program transitions use their dedicated replay-safe persistent
        channel. Tensor Process adopt/execute (0x1E/0x1F) use a separate
        persistent channel. Other operations retain the legacy
        one-request-per-connection behavior.
        
        Args:
            server_address: Server address (host:port)
            msg_type: Message type byte (from MessageType enum)
            data: Serialized request data
            
        Returns:
            Tuple of (response_msg_type, response_data)
        """
        import struct
        if int(msg_type) == 0x1D:
            return await self._send_state_program_request(
                server_address, int(msg_type), data
            )
        if int(msg_type) in (0x1E, 0x1F):
            return await self._send_tensor_process_request(
                server_address, int(msg_type), data
            )
        if int(msg_type) == 0x06:
            # Same wire-v2 response, with final client tensor storage filled
            # directly. Control/test adapters may still return legacy bytes;
            # execute_remote_model accepts either representation explicitly.
            from djinn.wire.owned_response import request_owned_model, OwnedModelResponse
            enabled = bool(os.environ.get('DJINN_TRAFFIC_RECEIPTS_PATH'))
            on_sent = None
            if enabled:
                from djinn.wire.traffic_accounting import frame_payload_sha256, record_application_frame
                request_id = 'transport:6'
                try:
                    from .secure_serializer import SecureSerializer
                    fields = SecureSerializer.deserialize_request(data)
                    request_id = str(fields.get('_request_id') or request_id)
                except Exception:
                    # Existing binary requests have no generic control ID.
                    pass
                def on_sent():
                    record_application_frame(
                        endpoint='client', direction='client_to_server', message_type=6,
                        serialized_frame_bytes=9 + len(data), logical_tensor_payload_bytes=0,
                        request_id=request_id, category='control', frame_sha256=frame_payload_sha256(data),
                    )
            response_type, response = await request_owned_model(
                server_address, data, hash_frame=enabled, on_request_sent=on_sent,
                timeout=execution_timeout,
            )
            if enabled:
                owned = isinstance(response, OwnedModelResponse)
                record_application_frame(
                    endpoint='client', direction='server_to_client', message_type=6,
                    serialized_frame_bytes=9 + (response.wire_body_bytes if owned else len(response)),
                    logical_tensor_payload_bytes=0, request_id=request_id, category='control',
                    frame_sha256=response.frame_sha256 if owned else frame_payload_sha256(response),
                )
            return response_type, response
        # State, phase, and raw-subgraph paths attach richer receipts at their
        # own boundary.  All remaining framed RPCs are control traffic and must
        # still be visible to the experiment (notably capability negotiation).
        _already_accounted = {0x03, 0x10, 0x13, 0x14, 0x15, 0x16, 0x1C, 0x1D}
        traffic_request_id = "transport:{}".format(int(msg_type))
        if (
            int(msg_type) not in _already_accounted
            and os.environ.get("DJINN_TRAFFIC_RECEIPTS_PATH")
        ):
            try:
                from .secure_serializer import SecureSerializer

                traffic_request = SecureSerializer.deserialize_request(data)
                traffic_request_id = str(
                    traffic_request.get("_request_id") or traffic_request_id
                )
            except Exception:
                # Binary model-execution frames do not use SecureSerializer. They
                # retain a visibly non-unique transport ID and therefore fail a
                # strict evidence protocol instead of inventing correlation.
                pass
        
        host, port = server_address.split(':')
        port = int(port)
        
        try:
            # ✅ FIX: Always create fresh connection
            # Server explicitly closes connections after each response to prevent buffer pollution
            # Connection pooling would reuse stale connections causing "0 bytes read" errors
            reader, writer = await asyncio.open_connection(host, port)
            logger.debug(f"Created fresh connection to {server_address}")
            
            # Send message type (1 byte)
            writer.write(struct.pack('B', msg_type))
            
            # Send data length (8 bytes, big-endian)
            length = len(data)
            writer.write(struct.pack('>Q', length))
            
            # Send data
            writer.write(data)
            await writer.drain()
            # Match the receipt sink's opt-in before constructing its digest.
            # A model response can contain hundreds of MiB of tensor bytes.
            if (
                int(msg_type) not in _already_accounted
                and os.environ.get("DJINN_TRAFFIC_RECEIPTS_PATH")
            ):
                from djinn.wire.traffic_accounting import (
                    frame_payload_sha256,
                    record_application_frame,
                )
                record_application_frame(
                    endpoint="client", direction="client_to_server",
                    message_type=int(msg_type), serialized_frame_bytes=1 + 8 + length,
                    logical_tensor_payload_bytes=0,
                    request_id=traffic_request_id,
                    category="control",
                    frame_sha256=frame_payload_sha256(data),
                )
            
            logger.debug(f"Sent {length} bytes to {server_address}")
            
            # Read response message type (1 byte)
            response_msg_type_data = await reader.readexactly(1)
            response_msg_type = struct.unpack('B', response_msg_type_data)[0]
            logger.debug(f"Response message type: 0x{response_msg_type:02x}")
            
            # Read response length (8 bytes)
            length_data = await reader.readexactly(8)
            response_length = struct.unpack('>Q', length_data)[0]
            
            logger.debug(f"Expecting {response_length} bytes response")
            
            # Sanity check
            if response_length > 1024 * 1024 * 1024:  # > 1GB is suspicious
                logger.error(f"❌ Suspicious response length: {response_length} bytes")
                raise RuntimeError(f"Invalid response length: {response_length}")
            
            # Read response data
            response_data = await reader.readexactly(response_length)
            if (
                int(msg_type) not in _already_accounted
                and os.environ.get("DJINN_TRAFFIC_RECEIPTS_PATH")
            ):
                from djinn.wire.traffic_accounting import (
                    frame_payload_sha256,
                    record_application_frame,
                )
                record_application_frame(
                    endpoint="client", direction="server_to_client",
                    message_type=int(msg_type), serialized_frame_bytes=1 + 8 + response_length,
                    logical_tensor_payload_bytes=0,
                    request_id=traffic_request_id,
                    category="control",
                    frame_sha256=frame_payload_sha256(response_data),
                )
            logger.debug(f"Read {len(response_data)} bytes response")
            
            return response_msg_type, response_data
            
        finally:
            # ✅ ALWAYS close connection (server closes its end too)
            try:
                if 'writer' in locals() and writer is not None and not writer.is_closing():
                    # Failed or cancelled sends may have an unflushable queue.
                    # Abort it before awaiting bounded close; never let cleanup
                    # defeat an enclosing RPC timeout.
                    from djinn.wire.response_framing import close_bounded_writer
                    await close_bounded_writer(writer, abort=True)
            except Exception as e:
                logger.debug(f"Error closing connection: {e}")

    async def _send_state_program_request(
        self, server_address: str, msg_type: int, data: bytes
    ) -> tuple[int, bytes]:
        """Send one framed replay-safe RPC over a serialized persistent channel.

        The per-worker lock is part of the protocol boundary: only one request
        can be outstanding on an untagged response stream, and transitions
        cannot overtake one another. A transport failure evicts the channel and
        remains visible to the caller; retry policy stays at the invocation-ID
        layer where acknowledgement ambiguity can be resolved safely.
        """
        import struct

        lock = self._state_program_connection_locks.setdefault(
            server_address, asyncio.Lock()
        )
        async with lock:
            connection = self._state_program_connections.get(server_address)
            if connection is None or connection[1].is_closing():
                host, port_text = server_address.split(":")
                connection = await asyncio.open_connection(host, int(port_text))
                self._state_program_connections[server_address] = connection
            reader, writer = connection
            try:
                frame = struct.pack("B", msg_type) + struct.pack(">Q", len(data)) + data
                writer.write(frame)
                await writer.drain()
                response_msg_type = struct.unpack(
                    "B", await reader.readexactly(1)
                )[0]
                response_length = struct.unpack(
                    ">Q", await reader.readexactly(8)
                )[0]
                if response_length > 1024 * 1024 * 1024:
                    raise RuntimeError(
                        f"Invalid persistent response length: {response_length}"
                    )
                response_data = await reader.readexactly(response_length)
                return response_msg_type, response_data
            except BaseException:
                self._state_program_connections.pop(server_address, None)
                from djinn.wire.response_framing import abort_response
                abort_response(writer)
                raise

    async def _send_tensor_process_request(
        self, server_address: str, msg_type: int, data: bytes
    ) -> tuple[int, bytes]:
        """Send one framed Tensor Process RPC on a dedicated persistent channel.

        Separate from the 0x1D state-program channel so framing and keep-alive
        policy cannot collide. One outstanding request per worker address;
        transport failure evicts the channel.
        """
        import struct

        lock = self._tensor_process_connection_locks.setdefault(
            server_address, asyncio.Lock()
        )
        async with lock:
            connection = self._tensor_process_connections.get(server_address)
            if connection is None or connection[1].is_closing():
                host, port_text = server_address.split(":")
                connection = await asyncio.open_connection(host, int(port_text))
                self._tensor_process_connections[server_address] = connection
            reader, writer = connection
            try:
                frame = struct.pack("B", msg_type) + struct.pack(">Q", len(data)) + data
                writer.write(frame)
                await writer.drain()
                response_msg_type = struct.unpack(
                    "B", await reader.readexactly(1)
                )[0]
                response_length = struct.unpack(
                    ">Q", await reader.readexactly(8)
                )[0]
                if response_length > 1024 * 1024 * 1024:
                    raise RuntimeError(
                        f"Invalid Tensor Process response length: {response_length}"
                    )
                response_data = await reader.readexactly(response_length)
                return response_msg_type, response_data
            except BaseException:
                self._tensor_process_connections.pop(server_address, None)
                from djinn.wire.response_framing import abort_response
                abort_response(writer)
                raise

    async def _state_request(
        self,
        message_type: int,
        request: Dict[str, Any],
        *,
        timeout: float = 30.0,
        worker_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send one persistent-state request and return the decoded response.

        Fails closed: a worker error, a missing state, or an unusable response
        raises rather than yielding an empty tensor, because a zero-filled
        "restore" is indistinguishable from real data.
        """
        from djinn.wire.transport.protocol import MessageType
        from .secure_serializer import SecureSerializer
        from ..errors import (
            RemoteExecutionError, StateNotFoundError, StaleEpochError,
            StateTransferError,
        )

        server_address = self._address_for(worker_id)
        request = self._target_request(request, worker_id)
        if int(message_type) in (
            int(MessageType.EXECUTE_STATE_PROGRAM),
            int(MessageType.TENSOR_PROCESS_ADOPT),
            int(MessageType.TENSOR_PROCESS_EXECUTE),
        ):
            request["_keep_alive"] = True
        request.setdefault('_request_id', str(uuid.uuid4()))
        request_id = str(request['_request_id'])
        serialized_request = SecureSerializer.serialize_request(request)
        from djinn.wire.traffic_accounting import (
            frame_payload_sha256,
            record_application_frame,
            tensor_payload_bytes,
            traffic_receipts_enabled,
        )
        _traffic = traffic_receipts_enabled()
        if _traffic:
            record_application_frame(
                endpoint="client",
                direction="client_to_server",
                message_type=int(message_type),
                serialized_frame_bytes=1 + 8 + len(serialized_request),
                logical_tensor_payload_bytes=tensor_payload_bytes(request),
                request_id=request_id,
                frame_sha256=frame_payload_sha256(serialized_request),
            )

        try:
            response_msg_type, response_data = await asyncio.wait_for(
                self._send_tcp_request(
                    server_address,
                    message_type,
                    serialized_request,
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise RemoteExecutionError(
                f"persistent-state request {request.get('type')} to {server_address} "
                f"timed out after {timeout}s"
            ) from exc

        response = SecureSerializer.deserialize_response(response_data)
        if _traffic:
            record_application_frame(
                endpoint="client",
                direction="server_to_client",
                message_type=int(message_type),
                serialized_frame_bytes=1 + 8 + len(response_data),
                logical_tensor_payload_bytes=tensor_payload_bytes(response),
                request_id=request_id,
                status=str(response.get('status', 'unknown')),
                frame_sha256=frame_payload_sha256(response_data),
            )
        status = response.get('status')

        if response_msg_type == MessageType.ERROR or status != 'success':
            _raise_worker_generation_failure(response)
            message = response.get('message', 'unknown error')
            if response.get('code') == 'STALE_EPOCH' or response.get('reason') == 'stale_epoch':
                raise StaleEpochError(message)
            if (response.get('code') == 'SESSION_NOT_FOUND' or response.get('reason') == 'not_found'
                    or 'not found' in str(message).lower()):
                raise StateNotFoundError(
                    f"persistent state {request.get('state_id')} is no longer held by "
                    f"{server_address}: {message}"
                )
            if response.get('code') == 'STATE_VERSION_CONFLICT':
                from ..errors import StateVersionConflictError

                raise StateVersionConflictError(
                    message,
                    versions={
                        str(response.get('state_id')): response.get('actual_version')
                    },
                )
            if response.get('code') == 'STATE_TRANSITION_COLLISION':
                from ..errors import StateTransitionCollisionError

                raise StateTransitionCollisionError(message)
            if str(response.get('code', '')).startswith('STATE_'):
                raise StateTransferError(message)
            raise RemoteExecutionError(
                f"persistent-state request {request.get('type')} failed on "
                f"{server_address}: {message}"
            )
        if message_type == MessageType.RELEASE_ACTIVATION and (
                response_msg_type != message_type or response.get('_request_id') != request_id):
            raise RemoteExecutionError("worker reply does not match the activation release request")
        return response

    async def persist_remote_state(
        self,
        *,
        state_id: str,
        session_id: str,
        name: Optional[str],
        tensor: torch.Tensor,
        epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
    ) -> int:
        """Place explicitly designated private state on the worker."""
        from djinn.wire.transport.protocol import MessageType

        request = {
            'type': 'PERSIST_STATE',
            'state_id': state_id,
            'session_id': session_id,
            'name': name,
            'tensor': tensor,
        }
        if epoch is not None:
            request['epoch'] = epoch
        response = await self._state_request(
            MessageType.PERSIST_STATE,
            request,
            worker_id=worker_id,
        )
        return int(response.get("version", 0))

    async def read_remote_state(
        self,
        *,
        state_id: str,
        session_id: str,
        epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
    ) -> torch.Tensor:
        """Read designated state back, transparently to any parking."""
        from djinn.wire.transport.protocol import MessageType
        from ..errors import RemoteExecutionError, WorkerRoutingError

        request = {
            'type': 'READ_STATE',
            'state_id': state_id,
            'session_id': session_id,
        }
        if epoch is not None:
            request['epoch'] = epoch
        tensor, _version = await self.read_remote_state_versioned(
            state_id=state_id,
            session_id=session_id,
            epoch=epoch,
            worker_id=worker_id,
        )
        return tensor

    async def read_remote_state_versioned(
        self,
        *,
        state_id: str,
        session_id: str,
        epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
    ) -> tuple[torch.Tensor, int]:
        """Read one state tensor and the version linearized with that snapshot."""
        from djinn.wire.transport.protocol import MessageType
        from ..errors import WorkerRoutingError

        request = {
            'type': 'READ_STATE',
            'state_id': state_id,
            'session_id': session_id,
        }
        if epoch is not None:
            request['epoch'] = epoch
        response = await self._state_request(
            MessageType.READ_STATE,
            request,
            worker_id=worker_id,
        )
        tensor = response.get('tensor')
        if not torch.is_tensor(tensor):
            raise WorkerRoutingError(
                f"worker returned no tensor for persistent state {state_id} "
                f"(got {type(tensor).__name__})"
            )
        return tensor, int(response.get("version", 0))

    async def write_remote_state(
        self,
        *,
        state_id: str,
        session_id: str,
        tensor: torch.Tensor,
        epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
    ) -> int:
        """Replace the value of designated state the caller owns."""
        from djinn.wire.transport.protocol import MessageType

        request = {
            'type': 'WRITE_STATE',
            'state_id': state_id,
            'session_id': session_id,
            'tensor': tensor,
        }
        if epoch is not None:
            request['epoch'] = epoch
        response = await self._state_request(
            MessageType.WRITE_STATE,
            request,
            worker_id=worker_id,
        )
        return int(response.get("version", 0))

    async def compare_and_swap_remote_states(
        self,
        *,
        session_id: str,
        updates: Dict[str, tuple[int, torch.Tensor]],
        transition_id: Optional[str] = None,
        epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically publish a version-checked logical state transition."""
        from djinn.wire.transport.protocol import MessageType
        from .state_transition import state_transition_digest

        if not updates:
            raise ValueError("a state transition requires at least one update")
        if epoch is None:
            raise ValueError("versioned state transitions require a session epoch")
        transition_id = transition_id or str(uuid.uuid4())
        tensors = {}
        expected_versions = {}
        for state_id in sorted(updates):
            expected_version, tensor = updates[state_id]
            if not torch.is_tensor(tensor):
                raise TypeError(f"replacement for {state_id} must be a tensor")
            value = tensor.detach().to("cpu").contiguous()
            tensors[state_id] = value
            expected_versions[state_id] = expected_version
        request = {
            "type": "COMPARE_AND_SWAP_STATE",
            "session_id": session_id,
            "tensors": tensors,
            "expected_versions": expected_versions,
            "transition_id": transition_id,
            "transition_digest": state_transition_digest(
                session_id=session_id,
                transition_id=transition_id,
                expected_versions=expected_versions,
                tensors=tensors,
            ),
        }
        request["epoch"] = epoch
        return await self._state_request(
            MessageType.COMPARE_AND_SWAP_STATE,
            request,
            timeout=self._central_config.performance.operation_timeout,
            worker_id=worker_id,
        )

    async def execute_remote_state_program(
        self,
        *,
        session_id: str,
        epoch: int,
        transition_id: str,
        expected_versions: Dict[str, int],
        state_inputs: Dict[int, str],
        input_tensors: Dict[int, torch.Tensor],
        operations: list[Dict[str, Any]],
        state_outputs: Dict[str, int],
        result_outputs: Optional[Dict[str, int]] = None,
        chain_step: Optional[int] = None,
        prior_chain_digest: Optional[str] = None,
        chain_input_names: Optional[Dict[int, str]] = None,
        chain_state_names: Optional[Dict[str, str]] = None,
        worker_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute a declarative worker-local transition and publish atomically."""
        from djinn.wire.transport.protocol import MessageType
        from .state_program import STATE_PROGRAM_SCHEMA_VERSION, state_program_digest

        concrete_inputs = {
            int(tensor_id): tensor.detach().to("cpu").contiguous()
            for tensor_id, tensor in input_tensors.items()
        }
        request = {
            "type": "EXECUTE_STATE_PROGRAM",
            "schema_version": STATE_PROGRAM_SCHEMA_VERSION,
            "session_id": session_id,
            "epoch": epoch,
            "transition_id": transition_id,
            "expected_versions": dict(expected_versions),
            "state_inputs": {int(key): value for key, value in state_inputs.items()},
            "input_tensors": concrete_inputs,
            "operations": operations,
            "state_outputs": dict(state_outputs),
            "result_outputs": dict(result_outputs or {}),
        }
        if (
            chain_step is not None
            or prior_chain_digest is not None
            or chain_input_names is not None
            or chain_state_names is not None
        ):
            request["chain_step"] = chain_step
            request["prior_chain_digest"] = prior_chain_digest
            request["chain_input_names"] = dict(chain_input_names or {})
            request["chain_state_names"] = dict(chain_state_names or {})
        request["program_digest"] = state_program_digest(
            session_id=session_id,
            transition_id=transition_id,
            expected_versions=request["expected_versions"],
            operations=operations,
            state_inputs=request["state_inputs"],
            state_outputs=request["state_outputs"],
            input_tensors=concrete_inputs,
            result_outputs=request["result_outputs"],
            chain_step=chain_step,
            prior_chain_digest=prior_chain_digest,
            chain_input_names=chain_input_names,
            chain_state_names=chain_state_names,
        )
        return await self._state_request(
            MessageType.EXECUTE_STATE_PROGRAM,
            request,
            timeout=self._central_config.performance.operation_timeout,
            worker_id=worker_id,
        )

    def _tensor_process_identity(
        self,
        *,
        worker_id: Optional[str],
        session_id: str,
        session_epoch: int,
        certificate_identity_digest: str,
        text_artifact_digest: str,
        graph_id: Optional[str],
        continuation_id: Optional[str],
        request_id: str,
        expected_logical_data_versions: Optional[Dict[str, int]],
        expected_text_generation: int,
        output_mode: str,
    ) -> Dict[str, Any]:
        from djinn.core.tensor_process_wire import TENSOR_PROCESS_PROTOCOL_VERSION

        capabilities = {}
        if hasattr(self, "_worker_capabilities"):
            endpoint = self.workers.resolve(worker_id)
            capabilities = dict(self._worker_capabilities.get(endpoint.worker_id) or {})
            if not capabilities and self._worker_capabilities:
                capabilities = dict(next(iter(self._worker_capabilities.values())))
        generation = capabilities.get("worker_generation")
        process_epoch = capabilities.get("worker_process_epoch")
        reported_id = capabilities.get("node_id")
        if generation is None or process_epoch is None or not reported_id:
            raise RuntimeError(
                "tensor process requests require GET_CAPABILITIES worker identity"
            )
        negotiated = capabilities.get("protocol_version")
        if negotiated is not None and int(negotiated) < TENSOR_PROCESS_PROTOCOL_VERSION:
            from ..errors import IncompatibleProtocolError
            raise IncompatibleProtocolError(
                "tensor process operations require negotiated wire protocol >= 6"
            )
        return {
            "worker_id": reported_id,
            "worker_generation": int(generation),
            "worker_process_epoch": str(process_epoch),
            "session_id": session_id,
            "session_epoch": int(session_epoch),
            "certificate_identity_digest": certificate_identity_digest,
            "text_artifact_digest": text_artifact_digest,
            "graph_id": graph_id,
            "continuation_id": continuation_id,
            "request_id": request_id,
            "expected_logical_data_versions": expected_logical_data_versions,
            "expected_text_generation": int(expected_text_generation),
            "output_mode": output_mode,
        }

    async def adopt_remote_tensor_process(
        self,
        *,
        session_id: str,
        session_epoch: int,
        certificate_identity_digest: str,
        text_artifact_digest: str,
        request_id: str,
        output_mode: str = "materialize",
        expected_text_generation: int = 0,
        worker_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Bind a session to a worker-deployed Tensor Process certificate."""
        from djinn.wire.transport.protocol import MessageType
        from djinn.core.tensor_process_wire import tensor_process_request_digest

        envelope = self._tensor_process_identity(
            worker_id=worker_id,
            session_id=session_id,
            session_epoch=session_epoch,
            certificate_identity_digest=certificate_identity_digest,
            text_artifact_digest=text_artifact_digest,
            graph_id=None,
            continuation_id=None,
            request_id=request_id,
            expected_logical_data_versions=None,
            expected_text_generation=expected_text_generation,
            output_mode=output_mode,
        )
        envelope["request_digest"] = tensor_process_request_digest(
            **{key: envelope[key] for key in envelope},
        )
        request = {
            "type": "TENSOR_PROCESS_ADOPT",
            **envelope,
        }
        return await self._state_request(
            MessageType.TENSOR_PROCESS_ADOPT,
            request,
            timeout=self._central_config.performance.operation_timeout,
            worker_id=worker_id,
        )

    async def execute_remote_tensor_process(
        self,
        *,
        session_id: str,
        session_epoch: int,
        certificate_identity_digest: str,
        text_artifact_digest: str,
        graph_id: str,
        continuation_id: str,
        request_id: str,
        expected_logical_data_versions: Dict[str, int],
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
        output_mode: str = "materialize",
        expected_text_generation: int = 0,
        worker_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute one Tensor Process transaction on the production worker."""
        from djinn.wire.transport.protocol import MessageType
        from djinn.core.tensor_process_wire import tensor_process_request_digest

        envelope = self._tensor_process_identity(
            worker_id=worker_id,
            session_id=session_id,
            session_epoch=session_epoch,
            certificate_identity_digest=certificate_identity_digest,
            text_artifact_digest=text_artifact_digest,
            graph_id=graph_id,
            continuation_id=continuation_id,
            request_id=request_id,
            expected_logical_data_versions=dict(expected_logical_data_versions),
            expected_text_generation=expected_text_generation,
            output_mode=output_mode,
        )
        if torch.is_tensor(inputs):
            input_seq = (inputs,)
        else:
            input_seq = tuple(inputs)
        if not input_seq or any(not torch.is_tensor(tensor) for tensor in input_seq):
            raise TypeError("tensor process inputs must be a Tensor or a sequence of Tensors")
        concrete_inputs = tuple(
            tensor.detach().to("cpu").contiguous() for tensor in input_seq
        )
        concrete_target = target.detach().to("cpu").contiguous()
        envelope["request_digest"] = tensor_process_request_digest(
            **{key: envelope[key] for key in envelope},
            inputs=concrete_inputs,
            target=concrete_target,
        )
        request = {
            "type": "TENSOR_PROCESS_EXECUTE",
            **envelope,
            "inputs": {str(index): tensor for index, tensor in enumerate(concrete_inputs)},
            "target": concrete_target,
        }
        return await self._state_request(
            MessageType.TENSOR_PROCESS_EXECUTE,
            request,
            timeout=self._central_config.performance.operation_timeout,
            worker_id=worker_id,
        )

    async def execute_remote_state_program_batch(
        self,
        *,
        session_id: str,
        epoch: int,
        state_inputs: Dict[int, str],
        operations: list[Dict[str, Any]],
        state_outputs: Dict[str, int],
        steps: list[Dict[str, Any]],
        result_outputs: Optional[Dict[str, int]] = None,
        prior_chain_digest: Optional[str] = None,
        chain_input_names: Optional[Dict[int, str]] = None,
        chain_state_names: Optional[Dict[str, str]] = None,
        worker_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute ordered resident transitions with one transport admission.

        Batching changes neither the transaction boundary nor replay identity:
        every step carries its own invocation ID and expected versions. The
        worker may commit a prefix, and an identical retry replays that prefix
        before continuing.
        """
        from djinn.wire.transport.protocol import MessageType
        from .state_program import (
            STATE_PROGRAM_SCHEMA_VERSION,
            state_program_batch_digest,
        )

        if result_outputs:
            raise ValueError(
                "state-program batches cannot return per-step result tensors"
            )

        concrete_steps = []
        for step in steps:
            concrete_steps.append(
                {
                    "transition_id": step.get("transition_id"),
                    "expected_versions": dict(step.get("expected_versions", {})),
                    "input_tensors": {
                        int(tensor_id): tensor.detach().to("cpu").contiguous()
                        for tensor_id, tensor in step.get("input_tensors", {}).items()
                    },
                    "chain_step": step.get("chain_step"),
                }
            )
        batch_input_tensors = {}
        wire_steps = []
        for index, step in enumerate(concrete_steps):
            input_tensor_keys = {}
            for tensor_id, tensor in step["input_tensors"].items():
                wire_key = f"{index}:{int(tensor_id)}"
                batch_input_tensors[wire_key] = tensor
                input_tensor_keys[str(int(tensor_id))] = wire_key
            wire_steps.append(
                {
                    key: value
                    for key, value in step.items()
                    if key != "input_tensors"
                }
                | {"input_tensor_keys": input_tensor_keys}
            )
        request = {
            "type": "EXECUTE_STATE_PROGRAM_BATCH",
            "schema_version": STATE_PROGRAM_SCHEMA_VERSION,
            "session_id": session_id,
            "epoch": epoch,
            "state_inputs": {int(key): value for key, value in state_inputs.items()},
            "operations": operations,
            "state_outputs": dict(state_outputs),
            "result_outputs": dict(result_outputs or {}),
            "steps": wire_steps,
            "batch_input_tensors": batch_input_tensors,
        }
        if (
            prior_chain_digest is not None
            or chain_input_names is not None
            or chain_state_names is not None
            or any(step.get("chain_step") is not None for step in concrete_steps)
        ):
            request["prior_chain_digest"] = prior_chain_digest
            request["chain_input_names"] = dict(chain_input_names or {})
            request["chain_state_names"] = dict(chain_state_names or {})
        request["batch_digest"] = state_program_batch_digest(
            session_id=session_id,
            operations=operations,
            state_inputs=request["state_inputs"],
            state_outputs=request["state_outputs"],
            steps=concrete_steps,
            result_outputs=request["result_outputs"],
            prior_chain_digest=prior_chain_digest,
            chain_input_names=chain_input_names,
            chain_state_names=chain_state_names,
        )
        return await self._state_request(
            MessageType.EXECUTE_STATE_PROGRAM,
            request,
            timeout=self._central_config.performance.operation_timeout,
            worker_id=worker_id,
        )

    async def release_remote_state(
        self,
        *,
        state_id: str,
        session_id: str,
        epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
        expected_version: Optional[int] = None,
    ) -> None:
        """Destroy designated state. Distinct from parking it."""
        from djinn.wire.transport.protocol import MessageType

        request = {
            'type': 'RELEASE_ACTIVATION' if expected_version is not None else 'RELEASE_STATE',
            'state_id': state_id,
            'session_id': session_id,
        }
        if epoch is not None:
            request['epoch'] = epoch
        if expected_version is not None:
            request['expected_version'] = expected_version
        response = await self._state_request(
            MessageType.RELEASE_ACTIVATION if expected_version is not None else MessageType.RELEASE_STATE,
            request,
            worker_id=worker_id,
        )
        if expected_version is not None and (
                type(response.get('released')) is not bool
                or response.get('state_id') != state_id or response.get('session_id') != session_id
                or 'epoch' not in response or type(response['epoch']) is not type(epoch)
                or response['epoch'] != epoch or type(response.get('expected_version')) is not int
                or response['expected_version'] != expected_version):
            from ..errors import RemoteExecutionError
            raise RemoteExecutionError("worker did not acknowledge this activation and revision")

    async def renew_remote_state_session(
        self, session_id: str, epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
    ) -> bool:
        """Renew explicit-state liveness without a scheduler phase signal.

        The reserved state id tunnels this internal operation through the
        existing RELEASE_STATE dispatch.  This avoids treating a keepalive as
        an application IO_WAIT/COMPUTE hint and does not consume a new byte in
        the draft wire namespace.
        """
        from djinn.wire.transport.protocol import LEASE_RENEW_STATE_ID, MessageType

        request = {
            'type': 'LEASE_RENEW',
            'state_id': LEASE_RENEW_STATE_ID,
            'session_id': session_id,
        }
        if epoch is not None:
            request['epoch'] = epoch
        response = await self._state_request(
            MessageType.RELEASE_STATE,
            request,
            worker_id=worker_id,
        )
        return bool(response.get('released'))

    async def fence_remote_session(
        self, session_id: str, epoch: int, *, worker_id: Optional[str] = None
    ) -> int:
        """Advance one worker-side session fence and return the accepted epoch."""
        if not session_id:
            raise ValueError("session_id is required")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")

        from djinn.wire.transport.protocol import MessageType
        from .secure_serializer import SecureSerializer
        from ..errors import RemoteExecutionError, StaleEpochError

        response_type, response_data = await self._send_tcp_request(
            self._address_for(worker_id),
            MessageType.FENCE,
            SecureSerializer.serialize_request(self._target_request({
                'type': 'FENCE',
                'session_id': session_id,
                'epoch': epoch,
                '_request_id': str(uuid.uuid4()),
            }, worker_id)),
        )
        response = SecureSerializer.deserialize_response(response_data)
        if response.get('code') == 'STALE_EPOCH' or response.get('reason') == 'stale_epoch':
            raise StaleEpochError(response.get('message', 'stale session epoch'))
        if response_type == MessageType.ERROR or response.get('status') != 'success':
            _raise_worker_generation_failure(response)
            raise RemoteExecutionError(response.get('message', 'FENCE failed'))
        return int(response['epoch'])

    async def get_worker_resource_report(
        self, worker_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Fetch one live, monotonic resource sample from a named worker."""
        from djinn.wire.transport.protocol import MessageType
        from .secure_serializer import SecureSerializer
        from ..errors import RemoteExecutionError, WorkerRoutingError

        request = self._target_request({
            'type': 'RESOURCE_REPORT', '_request_id': str(uuid.uuid4()),
        }, worker_id)
        response_type, response_data = await self._send_tcp_request(
            self._address_for(worker_id), MessageType.RESOURCE_REPORT,
            SecureSerializer.serialize_request(request),
        )
        response = SecureSerializer.deserialize_response(response_data)
        if response_type == MessageType.ERROR or response.get('status') != 'success':
            _raise_worker_generation_failure(response)
            raise RemoteExecutionError(response.get('message', 'RESOURCE_REPORT failed'))
        endpoint = self.workers.resolve(worker_id)
        if endpoint.worker_id != 'default' and response.get('worker_id') != endpoint.worker_id:
            raise WorkerRoutingError(
                f"resource report identity mismatch for {endpoint.worker_id!r}: "
                f"got {response.get('worker_id')!r}"
            )
        process_epoch = response.get('worker_process_epoch')
        generation = response.get('generation')
        if (
            response.get('schema') != 'djinn.worker-resource/v1'
            or not isinstance(process_epoch, str) or not process_epoch
            or isinstance(generation, bool) or not isinstance(generation, int)
            or generation < 1
        ):
            raise RemoteExecutionError('worker returned an invalid resource-report contract')
        watermark_key = endpoint.worker_id
        previous = self._resource_report_watermarks.get(watermark_key)
        if previous is not None and previous[0] == process_epoch and generation <= previous[1]:
            raise RemoteExecutionError(
                f"worker {endpoint.worker_id!r} returned stale resource generation {generation} "
                f"after {previous[1]}"
            )
        self._resource_report_watermarks[watermark_key] = (process_epoch, generation)
        return response

    async def export_remote_session_state(
        self, *, worker_id: str, session_id: str, epoch: int
    ) -> Dict[str, Any]:
        """Export an immutable state bundle while retaining the source copy."""
        from djinn.wire.transport.protocol import MessageType
        return await self._state_request(
            MessageType.EXPORT_STATE,
            {'type': 'EXPORT_STATE', 'session_id': session_id, 'epoch': epoch},
            timeout=120.0, worker_id=worker_id,
        )

    async def import_remote_session_state(
        self, *, worker_id: str, bundle: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate and atomically publish an exported bundle on a target."""
        from djinn.wire.transport.protocol import MessageType
        required = {
            'schema', 'session_id', 'epoch', 'manifest', 'bundle_digest', 'bundle_data'
        }
        missing = required.difference(bundle)
        if missing:
            raise ValueError(f"state-transfer bundle is missing {sorted(missing)}")
        request = {key: bundle[key] for key in required}
        request['type'] = 'IMPORT_STATE'
        return await self._state_request(
            MessageType.IMPORT_STATE, request, timeout=120.0, worker_id=worker_id,
        )

    async def commit_remote_session_export(
        self, *, worker_id: str, session_id: str, epoch: int, bundle_digest: str
    ) -> Dict[str, Any]:
        """Atomically relinquish source ownership after target publication."""
        from djinn.wire.transport.protocol import MessageType
        return await self._state_request(
            MessageType.EXPORT_STATE,
            {
                'type': 'EXPORT_STATE', 'action': 'commit',
                'session_id': session_id, 'epoch': epoch,
                'bundle_digest': bundle_digest,
            },
            timeout=120.0, worker_id=worker_id,
        )

    async def abort_remote_session_export(
        self, *, worker_id: str, session_id: str, epoch: int, bundle_digest: str
    ) -> Dict[str, Any]:
        """Idempotently discard a preparation and make the source usable again."""
        from djinn.wire.transport.protocol import MessageType
        return await self._state_request(
            MessageType.EXPORT_STATE,
            {
                'type': 'EXPORT_STATE', 'action': 'abort',
                'session_id': session_id, 'epoch': epoch,
                'bundle_digest': bundle_digest,
            },
            timeout=120.0, worker_id=worker_id,
        )

    async def move_remote_session_state(
        self, *, source_worker_id: str, target_worker_id: str,
        session_id: str, epoch: int, release_source: bool = True,
    ) -> Dict[str, Any]:
        """Move explicit state with target-before-source commit ordering.

        The source remains authoritative until the target has validated and
        atomically published the entire bundle.  Import replay is keyed by the
        immutable bundle digest; the source commit is atomic and idempotent,
        making acknowledgement-loss retries safe without a distributed lock.
        A failed target publication rolls back the source preparation.  A copy
        (``release_source=False``) also aborts the preparation after publication
        so retaining the source never leaves it fenced.
        """
        if source_worker_id == target_worker_id:
            raise ValueError("source and target workers must differ")
        await asyncio.gather(
            self.fence_remote_session(session_id, epoch, worker_id=source_worker_id),
            self.fence_remote_session(session_id, epoch, worker_id=target_worker_id),
        )
        bundle = await self.export_remote_session_state(
            worker_id=source_worker_id, session_id=session_id, epoch=epoch,
        )
        try:
            imported = await self.import_remote_session_state(
                worker_id=target_worker_id, bundle=bundle,
            )
        except BaseException:
            try:
                await asyncio.shield(self.abort_remote_session_export(
                    worker_id=source_worker_id, session_id=session_id, epoch=epoch,
                    bundle_digest=bundle['bundle_digest'],
                ))
            except BaseException:
                logger.exception(
                    "Failed to abort source state-export preparation after target "
                    "publication failure; retry the move or abort explicitly"
                )
            raise
        released = 0
        if release_source:
            committed = await self.commit_remote_session_export(
                worker_id=source_worker_id, session_id=session_id, epoch=epoch,
                bundle_digest=bundle['bundle_digest'],
            )
            released = committed['released_states']
        else:
            await self.abort_remote_session_export(
                worker_id=source_worker_id, session_id=session_id, epoch=epoch,
                bundle_digest=bundle['bundle_digest'],
            )
        return {
            'status': 'success', 'session_id': session_id, 'epoch': epoch,
            'source_worker_id': source_worker_id,
            'target_worker_id': target_worker_id,
            'bundle_digest': bundle['bundle_digest'],
            'imported_states': imported['imported_states'],
            'released_source_states': released,
            'source_retained': not release_source,
        }

    async def register_remote_model(
        self,
        fingerprint: str,
        model,
        model_id: Optional[str] = None,
        ghost_metadata: Optional[Dict[str, Any]] = None,
        worker_id: Optional[str] = None,
    ):
        """
        Register model with remote server.
        
        Sends model to server for caching in VMU.
        Server will load model into GPU memory and keep it ready for execution.
        
        Args:
            fingerprint: Model fingerprint
            model: PyTorch model
            model_id: Optional model identifier
        """
        import time
        start_time = time.perf_counter()
        logger.info(f"Registering model {fingerprint[:8]} with remote server...")
        
        from djinn.wire.transport.protocol import MessageType
        from ..core.secure_serializer import SecureSerializer
        from ..core.weight_serializer import serialize_weights_binary
        
        model_class = f"{model.__class__.__module__}.{model.__class__.__name__}"
        model_config = getattr(model, 'config', None)
        serialized_config = (
            model_config.to_dict() if hasattr(model_config, 'to_dict') else None
        )
        resolved_model_id = (
            model_id
            or getattr(getattr(model, "config", None), "_name_or_path", None)
            or getattr(model, "model_id", None)
        )
        if not resolved_model_id:
            raise ValueError(
                "Model ID is required for remote registration. "
                "Provide model_id when calling register_model."
            )

        ghost_info = ghost_metadata or getattr(model, "_djinn_ghost_metadata", None)
        if ghost_info:
            hf_token = os.environ.get("HUGGINGFACE_HUB_TOKEN")
            descriptor = ghost_info.get("descriptor") or {
                "framework": ghost_info.get("framework"),
                "model_class": ghost_info.get("model_class", model_class),
                "config": ghost_info.get("config"),
                "ghost": True,
            }
            request = {
                'type': 'REGISTER_MODEL',
                'fingerprint': fingerprint,
                'model_id': ghost_info.get("model_id", resolved_model_id),
                'model_class': ghost_info.get("model_class", model_class),
                'config': ghost_info.get("config"),
                'revision': ghost_info.get("revision"),
                'descriptor': descriptor,
                'ghost': True,
                'weight_ids': ghost_info.get("weight_ids") or [],
                '_request_id': str(uuid.uuid4()),
            }
            if hf_token:
                request['hf_access_token'] = hf_token
            request = DjinnCoordinator._target_request(self, request, worker_id)
            server_address = DjinnCoordinator._address_for(self, worker_id)
            try:
                serialize_start = time.perf_counter()
                serialized = SecureSerializer.serialize_request(request)
                serialize_time = (time.perf_counter() - serialize_start) * 1000.0
                logger.info(f"✅ Ghost request serialized in {serialize_time:.1f}ms ({len(serialized) / (1024*1024):.2f} MB total)")

                send_start = time.perf_counter()
                # Timeout for model registration: the server may need time to
                # load weights (a 7B fp16 checkpoint takes well over 2 min to
                # read + place on first registration). Env-overridable via
                # DJINN_MODEL_REGISTRATION_TIMEOUT_S; default 120s preserved.
                try:
                    _reg_timeout = float(os.environ.get("DJINN_MODEL_REGISTRATION_TIMEOUT_S", "120"))
                except (TypeError, ValueError):
                    _reg_timeout = 120.0
                import math
                if not math.isfinite(_reg_timeout) or _reg_timeout <= 0:
                    raise ValueError('model registration timeout must be finite and positive')
                try:
                    response_msg_type, response_data = await asyncio.wait_for(
                        self._send_tcp_request(
                            server_address,
                            MessageType.REGISTER_MODEL,
                            serialized,
                            registration_timeout=_reg_timeout,
                        ),
                        timeout=_reg_timeout
                    )
                except asyncio.TimeoutError:
                    raise RuntimeError(
                        f"Model registration timed out after {time.perf_counter() - send_start:.1f}s "
                        f"(configured budget {_reg_timeout:.0f}s). "
                        f"Server may be loading model {resolved_model_id} from HuggingFace. "
                        f"This is expected for large models on first registration."
                    )
                send_time = (time.perf_counter() - send_start) * 1000.0
                logger.info(f"✅ Ghost request sent and response received in {send_time:.1f}ms")

                if response_msg_type == MessageType.ERROR:
                    error = SecureSerializer.deserialize_response(response_data)
                    _raise_worker_generation_failure(error)
                    raise RuntimeError(error.get('message', 'Unknown error'))

                response = SecureSerializer.deserialize_response(response_data)
                if response.get('status') == 'success':
                    total_time = (time.perf_counter() - start_time) * 1000.0
                    logger.info(f"✅ Ghost model {fingerprint[:8]} registered on server (total: {total_time:.1f}ms)")
                    return
                raise RuntimeError(response.get('message', 'Unknown error'))
            except Exception as e:
                total_time = (time.perf_counter() - start_time) * 1000.0
                logger.warning(f"Failed to register ghost model after {total_time:.1f}ms: {e}")
                import traceback
                logger.debug(traceback.format_exc())
                raise
        
        # Extract model weights
        weights_start = time.perf_counter()
        logger.info(f"Extracting model state_dict...")
        state_dict = model.state_dict()
        logger.info(f"State dict extracted: {len(state_dict)} parameters")
        
        logger.info(f"Serializing weights to binary format...")
        weights_bytes = serialize_weights_binary(state_dict)
        weights_time = (time.perf_counter() - weights_start) * 1000.0
        logger.info(f"✅ Serialized {len(state_dict)} weights in {weights_time:.1f}ms ({len(weights_bytes) / (1024*1024):.2f} MB)")
        
        # Serialize architecture for model reconstruction.
        # JSON (not pickle) so the server never executes attacker-controlled
        # reducers when deserializing this network payload (WS-SEC-1).
        architecture_start = time.perf_counter()
        architecture_data = json.dumps({
            'type': 'structure',
            'class_name': model.__class__.__name__,
            'class_module': model.__class__.__module__,
            'config': serialized_config,
            'model_id': resolved_model_id,
        }).encode('utf-8')
        architecture_time = (time.perf_counter() - architecture_start) * 1000.0
        logger.info(f"✅ Serialized architecture in {architecture_time:.1f}ms ({len(architecture_data) / 1024:.2f} KB)")
        
        # Determine framework from model class
        framework = 'transformers' if 'transformers' in model_class.lower() else 'pytorch'
        
        request = {
            'type': 'REGISTER_MODEL',
            'fingerprint': fingerprint,
            'model_id': resolved_model_id,
            'model_class': model_class,
            'config': serialized_config,
            'weights_binary': weights_bytes,  # ✅ FIX: Include serialized weights
            'architecture_data': architecture_data,  # ✅ FIX: Include architecture for reconstruction
            'descriptor': {
                'num_weights': len(state_dict),
                'model_class': model_class,
                'framework': framework,  # ✅ FIX: Include framework for builder selection
                'config': serialized_config,  # ✅ FIX: Include config in descriptor for transformers builder
                'class_name': model.__class__.__name__,
            },
            'weight_ids': list(state_dict.keys()),  # Server expects this
            '_request_id': str(uuid.uuid4()),
        }
        
        request = DjinnCoordinator._target_request(self, request, worker_id)
        server_address = DjinnCoordinator._address_for(self, worker_id)
        
        try:
            # Serialize request
            serialize_start = time.perf_counter()
            serialized = SecureSerializer.serialize_request(request)
            serialize_time = (time.perf_counter() - serialize_start) * 1000.0
            logger.info(f"✅ Request serialized in {serialize_time:.1f}ms ({len(serialized) / (1024*1024):.2f} MB total)")
            
            # Send request
            send_start = time.perf_counter()
            response_msg_type, response_data = await self._send_tcp_request(
                server_address,
                MessageType.REGISTER_MODEL,
                serialized
            )
            send_time = (time.perf_counter() - send_start) * 1000.0
            logger.info(f"✅ Request sent and response received in {send_time:.1f}ms")
            
            if response_msg_type == MessageType.ERROR:
                error = SecureSerializer.deserialize_response(response_data)
                _raise_worker_generation_failure(error)
                raise RuntimeError(error.get('message', 'Unknown error'))
            
            response = SecureSerializer.deserialize_response(response_data)
            if response.get('status') == 'success':
                total_time = (time.perf_counter() - start_time) * 1000.0
                logger.info(f"✅ Model {fingerprint[:8]} registered on server (total: {total_time:.1f}ms)")
            else:
                raise RuntimeError(response.get('message', 'Unknown error'))
        except Exception as e:
            total_time = (time.perf_counter() - start_time) * 1000.0
            logger.warning(f"Failed to register with server after {total_time:.1f}ms: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            raise
    
    async def warmup_remote_gpu(self) -> Dict[str, Any]:
        """
        Request GPU warmup on the remote server (one-time shared operation).
        """
        import time
        start_time = time.perf_counter()
        from djinn.wire.transport.protocol import MessageType
        from ..core.secure_serializer import SecureSerializer
        
        server_address = self._get_server_address()
        request = {'type': 'WARMUP_GPU', '_request_id': str(uuid.uuid4())}
        
        logger.debug("Requesting remote GPU warmup...")
        try:
            serialize_start = time.perf_counter()
            serialized = SecureSerializer.serialize_request(request)
            serialize_time = (time.perf_counter() - serialize_start) * 1000.0
            logger.debug(f"Warmup request serialized in {serialize_time:.2f}ms")
            
            send_start = time.perf_counter()
            msg_type, response_data = await self._send_tcp_request(
                server_address,
                MessageType.WARMUP_GPU,
                serialized
            )
            send_time = (time.perf_counter() - send_start) * 1000.0
            logger.debug(f"Warmup request sent and response received in {send_time:.2f}ms")
            
            if msg_type == MessageType.ERROR:
                error = SecureSerializer.deserialize_response(response_data)
                _raise_worker_generation_failure(error)
                raise RuntimeError(error.get('message', 'Unknown error'))
            
            response = SecureSerializer.deserialize_response(response_data)
            total_time = (time.perf_counter() - start_time) * 1000.0
            if response.get('status') == 'success':
                logger.debug(f"✅ Remote GPU warmup complete ({total_time:.1f}ms)")
            else:
                logger.warning(f"⚠️  Remote GPU warmup reported: {response.get('message', 'Unknown error')}")
            return response
        except Exception as e:
            total_time = (time.perf_counter() - start_time) * 1000.0
            logger.warning(f"⚠️  Remote GPU warmup failed after {total_time:.1f}ms: {e}")
            return {'status': 'error', 'message': str(e)}
    
    async def execute_remote_stage(
        self,
        fingerprint: str,
        stage: str,
        inputs: Dict[str, torch.Tensor],
        *,
        session_id: Optional[str] = None,
        state_handle: Optional[Dict[str, Any]] = None,
        stage_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute a partial model stage (encoder/decoder) remotely."""
        from djinn.wire.transport.protocol import MessageType
        from ..core.secure_serializer import SecureSerializer
        from .model_execution_serializer import ModelExecutionSerializer

        server_address = self._get_server_address()
        extra_metadata: Dict[str, Any] = {'stage': stage}
        if session_id:
            extra_metadata['session_id'] = session_id
        if state_handle:
            extra_metadata['state_handle'] = state_handle
        if stage_options:
            extra_metadata['stage_options'] = stage_options

        serialized = ModelExecutionSerializer.serialize_execute_request(
            fingerprint=fingerprint,
            inputs=inputs,
            extra_metadata=extra_metadata,
        )

        response_msg_type, response_data = await self._send_tcp_request(
            server_address,
            MessageType.EXECUTE_STAGE,
            serialized,
        )

        if response_msg_type == MessageType.ERROR:
            error_response = SecureSerializer.deserialize_response(response_data)
            _raise_worker_generation_failure(error_response)
            raise RuntimeError(error_response.get('message', 'Unknown error'))

        return SecureSerializer.deserialize_response(response_data)
    
    async def execute_remote_model(self, fingerprint: str, inputs: Dict[str, torch.Tensor], 
                                   profile_id: Optional[str] = None,
                                   qos_class: Optional[str] = None,
                                   deadline_ms: Optional[int] = None,
                                   return_metrics: bool = False,
                                   semantic_hints: Optional[Dict[str, Any]] = None,
                                   execution_id: Optional[str] = None,
                                   async_mode: bool = False,
                                   worker_id: Optional[str] = None,
                                   request_timeout_ms: Optional[int] = None):
        """
        Execute registered model on remote server via RPC.
        
        Args:
            fingerprint: Model fingerprint
            inputs: Input tensors
            profile_id: Optional profile ID for tracing
            qos_class: Optional QoS hint ("realtime", "interactive", "batch")
            deadline_ms: Optional latency target used for QoS heuristics
            semantic_hints: Optional semantic hints (e.g., execution_phase, priority, kv_cache_size_mb)
            
        Returns:
            Output tensor
        """
        logger.info("Executing model %s on remote server...", fingerprint[:8])
        
        from djinn.wire.transport.protocol import MessageType
        from ..core.secure_serializer import SecureSerializer
        
        # Prepare request
        request = {
            'fingerprint': fingerprint,
            'inputs': inputs,
            'profile_id': profile_id,
            'qos_class': qos_class,
            'deadline_ms': deadline_ms
        }
        
        # Get server address
        server_address = self._address_for(worker_id)
        
        try:
            # Use binary protocol (2-3x faster than pickle)
            from .model_execution_serializer import ModelExecutionSerializer
            
            # Prepare extra metadata with semantic hints
            extra_metadata = {}
            if semantic_hints:
                extra_metadata.update(semantic_hints)
            endpoint = self.workers.resolve(worker_id)
            if len(self.workers.endpoints()) > 1 or endpoint.worker_id != 'default':
                extra_metadata['_worker_id'] = endpoint.worker_id
            if async_mode:
                if not isinstance(execution_id, str) or not execution_id:
                    raise ValueError(
                        "async execution requires a non-empty caller-supplied execution_id"
                    )
                extra_metadata['async_mode'] = True
                extra_metadata['execution_id'] = execution_id
            if request_timeout_ms is not None:
                if (isinstance(request_timeout_ms, bool)
                        or not isinstance(request_timeout_ms, int)
                        or request_timeout_ms <= 0):
                    raise ValueError('request_timeout_ms must be a positive integer')
                extra_metadata['request_timeout_ms'] = request_timeout_ms
            
            profiler = None
            try:
                from djinn.wire.profiling_context import get_profiler
                profiler = get_profiler()
            except ImportError:
                profiler = None

            def _serialize_request():
                return ModelExecutionSerializer.serialize_execute_request(
                    fingerprint=fingerprint,
                    inputs=inputs,
                    profile_id=profile_id,
                    qos_class=qos_class,
                    deadline_ms=deadline_ms,
                    extra_metadata=extra_metadata if extra_metadata else None
                )

            if profiler and profiler.enabled:
                serialize_start = time.perf_counter()
                serialized = _serialize_request()
                tensor_bytes = 0
                tensor_count = 0
                for value in inputs.values():
                    if torch.is_tensor(value):
                        tensor_bytes += value.element_size() * value.numel()
                        tensor_count += 1
                profiler.record_phase(
                    'client_serialize',
                    (time.perf_counter() - serialize_start) * 1000,
                    metadata={
                        'tensor_count': tensor_count,
                        'tensor_bytes': tensor_bytes,
                    },
                )
            else:
                serialized = _serialize_request()

            # Send with EXECUTE_MODEL message type
            logger.debug("Sending EXECUTE_MODEL request to %s", server_address)
            response_msg_type, response_data = await self._send_tcp_request(
                server_address,
                MessageType.EXECUTE_MODEL,
                serialized,
                execution_timeout=_configured_execution_budget(),
            )
            
            if response_msg_type == MessageType.ERROR:
                error_response = SecureSerializer.deserialize_response(response_data)
                _raise_worker_generation_failure(error_response)
                raise RuntimeError(error_response.get('message', 'Unknown error'))
            
            # Deserialize response using binary protocol
            try:
                from djinn.wire.owned_response import OwnedModelResponse
                if isinstance(response_data, OwnedModelResponse):
                    result, metrics, status, error_message = (
                        response_data.result, response_data.metrics,
                        response_data.status, response_data.message,
                    )
                    if profiler and profiler.enabled:
                        profiler.record_phase('client_owned_receive',
                            response_data.timings_ms['body_receive_and_parse_ms'],
                            metadata=dict(response_data.timings_ms, response_bytes=response_data.wire_body_bytes))
                elif profiler and profiler.enabled:
                    deserialize_start = time.perf_counter()
                    result, metrics, status, error_message = ModelExecutionSerializer.deserialize_execute_response(response_data)
                    profiler.record_phase(
                        'client_deserialize',
                        (time.perf_counter() - deserialize_start) * 1000,
                        metadata={'response_bytes': len(response_data)},
                    )
                else:
                    result, metrics, status, error_message = ModelExecutionSerializer.deserialize_execute_response(response_data)
            except Exception:
                logger.error('Failed to parse EXECUTE_MODEL response')
                raise

            if status == 'success':
                logger.info(f"✅ Remote execution successful: {metrics.get('duration_ms', 0):.2f}ms")
                if return_metrics:
                    return result, metrics
                return result

            elif status == 'queued':
                return {
                    'status': 'queued',
                    'execution_id': metrics.get('execution_id') or execution_id,
                }
            else:
                message = error_message or 'Unknown error'
                error_code = metrics.get('error_code')
                if error_code == 'STALE_EPOCH':
                    from ..errors import StaleEpochError

                    raise StaleEpochError(message)
                if error_code == 'RESOURCE_EXHAUSTED':
                    from ..errors import ResourceExhaustedError

                    raise ResourceExhaustedError(
                        message,
                        reason=metrics.get('error_reason'),
                        metrics=metrics,
                        worker_id=worker_id,
                    )
                raise RuntimeError(f"Remote execution failed with status: {status} ({message})")
                
        except Exception as e:
            logger.error(f"RPC execution failed: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            raise

    async def query_execution_result(
        self,
        execution_id: str,
        *,
        session_id: Optional[str] = None,
        epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Poll the process-local outcome for a submitted execution identifier."""
        if not isinstance(execution_id, str) or not execution_id:
            raise ValueError("execution_id must be a non-empty string")

        from djinn.wire.transport.protocol import MessageType
        from .secure_serializer import SecureSerializer

        request = {
            'type': 'QUERY_RESULT',
            'execution_id': execution_id,
            '_request_id': str(uuid.uuid4()),
        }
        if session_id is not None:
            request['session_id'] = session_id
        if epoch is not None:
            request['epoch'] = epoch
        request = self._target_request(request, worker_id)
        response_type, response_data = await self._send_tcp_request(
            self._address_for(worker_id),
            MessageType.QUERY_RESULT,
            SecureSerializer.serialize_request(request),
        )
        response = SecureSerializer.deserialize_response(response_data)
        if response.get('code') == 'STALE_EPOCH' or response.get('reason') == 'stale_epoch':
            from ..errors import StaleEpochError

            raise StaleEpochError(response.get('message', 'stale session epoch'))
        if response_type == MessageType.ERROR:
            _raise_worker_generation_failure(response)
            raise RuntimeError(response.get('message', 'QUERY_RESULT failed'))
        return response

    async def execute_remote_model_with_breakpoint(
        self,
        fingerprint: str,
        inputs: Dict[str, torch.Tensor],
        breakpoint_layer_index: int,
        wait_for_resume: bool = True,
        session_id: Optional[str] = None,
        profile_id: Optional[str] = None,
        qos_class: Optional[str] = None,
        deadline_ms: Optional[int] = None,
        return_activation: bool = True,
        return_last_token_only: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
        """
        Execute registered model on remote server with breakpoint pause/resume.
        
        Args:
            fingerprint: Model fingerprint
            inputs: Input tensors
            breakpoint_layer_index: Layer to pause at
            wait_for_resume: Whether to wait for resume signal
            session_id: Optional session ID for persistence
            profile_id: Optional profile ID for tracing
            qos_class: Optional QoS hint
            deadline_ms: Optional latency target
            return_activation: Whether to return checkpoint activation (default True for backward compat)
            return_last_token_only: Whether to return only last token logits (not full sequence)
            
        Returns:
            (model_output, metrics_dict) where output is None if wait_for_resume=False
        """
        from ..frontend.core.response_contract import refuse_bitwise_for
        refuse_bitwise_for("breakpoint execution")
        logger.info(
            f"Executing model {fingerprint[:8]} on remote server with breakpoint at layer {breakpoint_layer_index}..."
        )
        
        from djinn.wire.transport.protocol import MessageType
        from .model_execution_serializer import ModelExecutionSerializer

        # Get server address
        server_address = self._get_server_address()
        
        try:
            # Serialize request
            serialized = ModelExecutionSerializer.serialize_execute_with_breakpoint_request(
                fingerprint=fingerprint,
                inputs=inputs,
                breakpoint_layer_index=breakpoint_layer_index,
                wait_for_resume=wait_for_resume,
                session_id=session_id,
                profile_id=profile_id,
                qos_class=qos_class,
                deadline_ms=deadline_ms,
                return_activation=return_activation,
                return_last_token_only=return_last_token_only,
            )

            # Send with EXECUTE_WITH_BREAKPOINT message type
            logger.debug(f"Sending EXECUTE_WITH_BREAKPOINT request to {server_address}")
            response_msg_type, response_data = await self._send_tcp_request(
                server_address,
                MessageType.EXECUTE_WITH_BREAKPOINT,
                serialized
            )
            
            if response_msg_type == MessageType.ERROR:
                from ..core.secure_serializer import SecureSerializer
                error_response = SecureSerializer.deserialize_response(response_data)
                _raise_worker_generation_failure(error_response)
                raise RuntimeError(error_response.get('message', 'Unknown error'))
            
            # Deserialize response using binary protocol
            try:
                result, checkpoint_time_ms, restore_time_ms, checkpoint_size_mb, overhead_percent, metrics, status, error_message = ModelExecutionSerializer.deserialize_execute_with_breakpoint_response(response_data)
            except Exception:
                logger.error(f"⚠️  Failed to parse EXECUTE_WITH_BREAKPOINT response ({len(response_data)} bytes)")
                logger.error(f"Response head: {response_data[:32].hex()}")
                raise

            if status == 'success':
                # Build comprehensive metrics dict
                metrics_dict = {
                    'checkpoint_time_ms': checkpoint_time_ms,
                    'restore_time_ms': restore_time_ms,
                    'checkpoint_size_mb': checkpoint_size_mb,
                    'overhead_percent': overhead_percent,
                    'breakpoint_layer': breakpoint_layer_index,
                    'wait_for_resume': wait_for_resume,
                }
                metrics_dict.update(metrics)
                
                # ✅ When wait_for_resume=False, extract checkpoint_activation from result dict
                checkpoint_activation = None
                logger.debug(f"[Activation Debug] wait_for_resume={wait_for_resume}, result_type={type(result)}, result_keys={result.keys() if isinstance(result, dict) else 'N/A'}")
                if not wait_for_resume and isinstance(result, dict) and 'checkpoint_activation' in result:
                    checkpoint_activation = result['checkpoint_activation']
                    metrics_dict['checkpoint_activation'] = checkpoint_activation
                    logger.info(
                        f"✅ Extracted checkpoint_activation for steering "
                        f"(shape={checkpoint_activation.shape if hasattr(checkpoint_activation, 'shape') else 'N/A'})"
                    )
                elif not wait_for_resume:
                    logger.warning(f"[Activation Debug] Expected checkpoint_activation but got: result_type={type(result)}, result_content={result if isinstance(result, dict) else 'not a dict'}")
                
                logger.info(
                    f"✅ Breakpoint execution successful:\n"
                    f"   Checkpoint: {checkpoint_time_ms:.1f}ms\n"
                    f"   Restore: {restore_time_ms:.1f}ms\n"
                    f"   Overhead: {overhead_percent:.1f}%"
                )
                return result, metrics_dict
            else:
                message = error_message or 'Unknown error'
                raise RuntimeError(f"Remote breakpoint execution failed with status: {status} ({message})")
                
        except Exception as e:
            logger.error(f"RPC breakpoint execution failed: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            raise
    
    async def resume_from_checkpoint(
        self,
        fingerprint: str,
        session_id: str,
        modified_activation: Optional[torch.Tensor] = None,
        layer_index: int = 0,
        use_stored_activation: bool = False,
        return_last_token_only: bool = False,
    ) -> Any:
        """
        Resume model execution from a paused checkpoint with modified activations.

        This enables the "Activation Steering" workflow:
        1. Pause at layer N with checkpoint_activation
        2. User modifies checkpoint_activation
        3. Resume from layer N+1 with modified activation
        4. Get final output reflecting the modification
        
        Args:
            fingerprint: Model fingerprint associated with the session
            session_id: Session ID (must match the paused session)
            modified_activation: Modified activation tensor to resume from
            layer_index: Layer where we're resuming from
        
        Returns:
            Model output (tensor or dict) reflecting the modified activation
        """
        from ..frontend.core.response_contract import refuse_bitwise_for
        refuse_bitwise_for("checkpoint resume")
        activation_info = (
            "using stored server-side activation" if use_stored_activation 
            else f"activation_shape={modified_activation.shape if modified_activation is not None else 'None'}"
        )
        logger.info(
            f"Resuming from checkpoint for session {session_id} "
            f"(layer={layer_index}, {activation_info})"
        )
        
        from djinn.wire.transport.protocol import MessageType
        from .model_execution_serializer import ModelExecutionSerializer
        
        server_address = self._get_server_address()
        
        try:
            # Serialize the resume request
            serialized = ModelExecutionSerializer.serialize_resume_from_checkpoint_request(
                session_id=session_id,
                fingerprint=fingerprint,
                modified_activation=modified_activation,
                layer_index=layer_index,
                use_stored_activation=use_stored_activation,
                return_last_token_only=return_last_token_only,
            )
            
            # Send request to server
            logger.debug(f"Sending resume request to {server_address}")
            response_msg_type, response_data = await self._send_tcp_request(
                server_address,
                MessageType.RESUME_FROM_CHECKPOINT,
                serialized
            )
            
            if response_msg_type == MessageType.ERROR:
                from .secure_serializer import SecureSerializer
                error_response = SecureSerializer.deserialize_response(response_data)
                _raise_worker_generation_failure(error_response)
                raise RuntimeError(error_response.get('message', 'Unknown error'))
            
            # Deserialize response
            result, metrics, status, message = ModelExecutionSerializer.deserialize_resume_from_checkpoint_response(response_data)
            if status != 'success':
                raise RuntimeError(message or 'Resume from checkpoint failed')
            
            logger.info(f"✅ Resume from checkpoint successful for session {session_id}")
            return result, metrics
            
        except Exception as e:
            logger.error(f"Resume from checkpoint failed: {e}")
            raise
    async def send_signal_phase_detail(
        self,
        session_id: str,
        phase: str,
        estimated_resume_ms: Optional[int] = None,
        epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
        *, kv_park: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Send a semantic phase signal and wait for the worker response.
        
        This request tells the server:
        - phase="IO_WAIT": Session is entering idle/think phase → evict KV cache immediately
          (optional: provide estimated_resume_ms for proactive pre-fetch scheduling)
        - phase="COMPUTE": Session is resuming → pre-fetch KV cache in background
        
        Args:
            session_id: Session ID to signal
            phase: Phase name ("IO_WAIT" or "COMPUTE")
            estimated_resume_ms: Optional hint for IO_WAIT - ms until COMPUTE signal (enables proactive pre-fetch)
        
        Returns:
            The worker's response dict. `status == 'ok'` means the transition
            completed; `kv_action` names WHERE the session's KV actually was
            (restored / already_resident / no_kv_state / swapped_not_restored).

            That field is the whole point of returning a dict. The bool wrapper
            below cannot express it, and a caller measuring whether dormant
            state survived non-residency has no other way to ask: 'the signal
            succeeded' and 'the state was still there' are different facts, and
            a successful COMPUTE on a session whose KV was dropped looks
            identical to one that restored.
        """
        from ..errors import (
            RemoteExecutionError,
            ResourceExhaustedError,
            StaleEpochError,
            WorkerGenerationFailedError,
        )

        try:
            from djinn.wire.transport.protocol import MessageType
            from .secure_serializer import SecureSerializer
            
            server_address = self._address_for(worker_id)
            
            # Prepare signal request
            request = {
                'session_id': session_id,
                'phase': phase,
                'estimated_resume_ms': estimated_resume_ms,
                '_request_id': str(uuid.uuid4()),
            }
            if epoch is not None:
                request['epoch'] = epoch
            if kv_park is not None:
                request['kv_park'] = kv_park
            request = self._target_request(request, worker_id)
            
            # Serialize and send
            request_data = SecureSerializer.serialize_request(request)
            from djinn.wire.traffic_accounting import (
                frame_payload_sha256,
                record_application_frame,
            )
            record_application_frame(
                endpoint="client",
                direction="client_to_server",
                message_type=int(MessageType.SIGNAL_PHASE),
                serialized_frame_bytes=1 + 8 + len(request_data),
                logical_tensor_payload_bytes=0,
                request_id=request['_request_id'],
                category="control",
                frame_sha256=frame_payload_sha256(request_data),
            )
            
            # The transport request completes only after the worker response.
            try:
                response_msg_type, response_data = await asyncio.wait_for(
                    self._send_tcp_request(
                        server_address,
                        MessageType.SIGNAL_PHASE,
                        request_data,
                    ),
                    timeout=self._central_config.performance.operation_timeout,
                )
                
                # Check for error response (message type 0x01 = ERROR)
                if response_msg_type == MessageType.ERROR:
                    error = SecureSerializer.deserialize_response(response_data)
                    _raise_worker_generation_failure(error)
                    if error.get('code') == 'STALE_EPOCH' or error.get('reason') == 'stale_epoch':
                        raise StaleEpochError(error.get('message', 'stale session epoch'))
                    if error.get('code') == 'RESOURCE_EXHAUSTED':
                        raise ResourceExhaustedError(
                            error.get('message', 'worker resource exhausted'),
                            reason=error.get('reason'),
                            metrics=error.get('metrics'),
                            worker_id=worker_id,
                        )
                    logger.warning(f"Signal {phase} error: {error.get('message', 'Unknown')}")
                    return {"status": "error", "reason": "worker_error",
                            "message": error.get("message"), "code": error.get("code")}
                
                # Any non-error response indicates success
                response = SecureSerializer.deserialize_response(response_data)
                record_application_frame(
                    endpoint="client",
                    direction="server_to_client",
                    message_type=int(MessageType.SIGNAL_PHASE),
                    serialized_frame_bytes=1 + 8 + len(response_data),
                    logical_tensor_payload_bytes=0,
                    request_id=request['_request_id'],
                    category="control",
                    status=str(response.get('status', 'unknown')),
                    frame_sha256=frame_payload_sha256(response_data),
                )
                if response.get('code') == 'STALE_EPOCH' or response.get('reason') == 'stale_epoch':
                    raise StaleEpochError(response.get('message', 'stale session epoch'))
                if response.get('code') == 'RESOURCE_EXHAUSTED':
                    raise ResourceExhaustedError(
                        response.get('message', 'worker resource exhausted'),
                        reason=response.get('reason'),
                        metrics=response.get('metrics'),
                        worker_id=worker_id,
                    )
                if response.get('status') == 'ok':
                    logger.info(f"✅ Signal {phase} sent for session {session_id[:12]}, "
                               f"estimated_resume_ms={estimated_resume_ms}")
                    return response
                else:
                    logger.warning(f"Signal {phase} failed: {response}")
                    return response
            except (
                ResourceExhaustedError,
                StaleEpochError,
                WorkerGenerationFailedError,
            ):
                raise
            except asyncio.TimeoutError as exc:
                raise RemoteExecutionError(
                    f"signal {phase} to {server_address} timed out after "
                    f"{self._central_config.performance.operation_timeout}s"
                ) from exc
            except Exception as e:
                logger.debug(f"Signal {phase} send error: {e}")
                return {"status": "error", "reason": "send_failed", "message": str(e)}

        except (ResourceExhaustedError, StaleEpochError, RemoteExecutionError):
            raise
        except Exception as e:
            logger.debug(f"send_signal_phase error: {e}")
            return {"status": "error", "reason": "signal_failed", "message": str(e)}

    async def send_signal_phase(
        self,
        session_id: str,
        phase: str,
        estimated_resume_ms: Optional[int] = None,
        epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
    ) -> bool:
        """Did the worker complete the phase transition? See send_signal_phase_detail."""
        response = await self.send_signal_phase_detail(
            session_id, phase, estimated_resume_ms, epoch, worker_id=worker_id,
        )
        return response.get("status") == "ok"

    async def close_remote_session(
        self,
        session_id: str,
        *,
        epoch: Optional[int] = None,
        worker_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Close worker-owned session state without launching GPU execution."""
        from djinn.wire.transport.protocol import MessageType

        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id must be a non-empty string")
        request: Dict[str, Any] = {"session_id": session_id}
        if epoch is not None:
            request["epoch"] = epoch
        response = await self._state_request(
            MessageType.CLOSE_SESSION,
            request,
            timeout=self._central_config.performance.operation_timeout,
            worker_id=worker_id,
        )
        # Adopted handles select this coordinator's default endpoint. A close
        # aimed at another worker does not own their keepalives.
        workers = getattr(self, 'workers', None)
        if worker_id is None or (workers is not None and workers.resolve(worker_id) == workers.resolve()):
            from .session_lease import retire_closed_session
            retire_closed_session(session_id, self, epoch)
        return response

    async def stop(self):
        """Shutdown coordinator."""
        logger.info("Stopping DjinnCoordinator...")

        for reader, writer in tuple(self._state_program_connections.values()):
            del reader
            if not writer.is_closing():
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
        self._state_program_connections.clear()
        self._state_program_connection_locks.clear()

        for reader, writer in tuple(self._tensor_process_connections.values()):
            del reader
            if not writer.is_closing():
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
        self._tensor_process_connections.clear()
        self._tensor_process_connection_locks.clear()

        # Stop control plane
        if self.control_plane:
            try:
                await self.control_plane.stop()
            except Exception as e:
                logger.warning(f"Error stopping control plane: {e}")

        # Stop transports
        for name, transport in self.transports.items():
            if hasattr(transport, 'stop'):
                try:
                    await transport.stop()
                except Exception as e:
                    logger.warning(f"Error stopping transport {name}: {e}")

        logger.info("DjinnCoordinator stopped")
    
    def _register_cleanup_hook(self):
        """
        Register cleanup hook to ensure graceful shutdown.
        
        Note: Tasks handle CancelledError properly in their loops.
        The key is ensuring stop() is called before event loop closes.
        This is a placeholder for future improvements if needed.
        """
        # Tasks already handle cancellation in their loops
        # The real fix is in ControlPlaneServer.stop() which properly cancels tasks
        pass
