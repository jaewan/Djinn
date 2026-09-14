"""
Djinn Runtime Initialization Module

DESIGN PRINCIPLES (Senior Engineer):
1. Async-first: Non-blocking initialization on first Djinn API use
2. Early trigger: Initialize when ANY Djinn code is first invoked, not at materialize
3. Once-only: Guarantee single initialization with double-check locking
4. Transparent: Automatic for users, but explicit control available
5. Measurable: Initialization cost tracked separately from workload

INITIALIZATION TRIGGERS:
- FactoryInterceptor.wrap() - tensor creation
- LazyTensor.__torch_dispatch__() - operations
- capture context entry - graph capture
- ensure_initialized() - explicit call

FLOW:
  User imports Djinn
    ↓
  _initialize() wraps factories (synchronous, fast)
    ↓
  User creates tensor / captures / runs operation
    ↓
  Interception code calls _ensure_async_init()
    ↓
  Async init happens once, non-blocking
    ↓
  Operation continues
"""

import asyncio
import logging
import threading
import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Callable, List
from concurrent.futures import ThreadPoolExecutor
from ...core.worker_registry import WorkerAddressSpec

logger = logging.getLogger(__name__)

# Re-exported so `from djinn.backend.runtime.initialization import
# RemoteConnectionRequiredError` keeps working; the type is defined in the
# dependency-free public error module.
from ...errors import RemoteConnectionRequiredError  # noqa: E402,F401

# ============================================================================
# GLOBAL RUNTIME STATE
# ============================================================================

@dataclass
class DjinnRuntimeState:
    """Global runtime state singleton."""
    initialized: bool = False
    coordinator: Optional[Any] = None  # DjinnCoordinator instance
    thread_pool: Optional[ThreadPoolExecutor] = None
    server_address: Optional[WorkerAddressSpec] = None
    gpu_capabilities: Optional[Dict[str, Any]] = None
    config: Optional[Any] = None
    event_loop: Optional[asyncio.AbstractEventLoop] = None
    intercept_huggingface: bool = False
    auto_connect: bool = False
    thread_pool_size: Optional[int] = None
    profiling: bool = False
    connection_status: str = "uninitialized"
    # Address of a requested remote connection that could not be established.
    # While set, the runtime refuses to auto-initialize into local execution.
    failed_remote_request: Optional[str] = None
    
    # Initialization tracking
    initialization_lock: threading.Lock = field(default_factory=threading.Lock)
    initialization_event: Optional[asyncio.Event] = None
    initialization_task: Optional[asyncio.Task] = None
    initialization_error: Optional[Exception] = None
    
    # Initialization timing
    init_start_time: Optional[float] = None
    init_end_time: Optional[float] = None


# Global state instance
_runtime_state = DjinnRuntimeState()

# Initialization hooks registry
_init_hooks: List[Callable] = []


# ============================================================================
# REGISTRATION SYSTEM FOR EARLY INITIALIZATION
# ============================================================================

def register_init_hook(hook: Callable) -> None:
    """
    Register a callback to be called during initialization.
    
    This allows different parts of the library to hook into initialization
    and perform setup tasks.
    
    Args:
        hook: Callable that takes (runtime_state, config) and returns None
    """
    _init_hooks.append(hook)


def _call_init_hooks(runtime_state: DjinnRuntimeState, config: Any) -> None:
    """Call all registered initialization hooks."""
    for hook in _init_hooks:
        try:
            hook(runtime_state, config)
            logger.debug(f"✓ Init hook {hook.__name__} completed")
        except Exception as e:
            logger.warning(f"Init hook {hook.__name__} failed: {e}")


# ============================================================================
# PUBLIC API - EXPLICIT INITIALIZATION
# ============================================================================

def init(
    server_address: Optional[WorkerAddressSpec] = None,
    auto_connect: bool = True,
    thread_pool_size: int = 4,
    profiling: bool = False,
    intercept_huggingface: bool = False,
) -> Dict[str, Any]:
    """
    Initialize Djinn runtime explicitly.
    
    Call this BEFORE your benchmarks/workload for better control and measurement.
    If not called, auto-init will trigger on first Djinn API call.
    
    DESIGN NOTE (Senior Engineer):
    - This is a convenience wrapper around async initialization
    - For async code, use init_async() instead for non-blocking init
    - Blocking this call for synchronous compatibility
    
    Args:
        server_address: Remote server address (e.g., 'localhost:5556')
                       If None, checks GENIE_SERVER_ADDRESS env var
        auto_connect: Whether to connect to remote server automatically
        thread_pool_size: Number of threads in execution pool
        profiling: Enable performance profiling
        intercept_huggingface: Explicitly replace supported Hugging Face
            ``from_pretrained`` loaders with Djinn ghost-model loaders. The
            opt-in fails closed if interception cannot be installed.

    Returns:
        Dictionary with initialization result

    Fails closed: when a server address is resolved and ``auto_connect`` is
    true, a connection that cannot be established returns ``status='error'``
    and leaves the runtime uninitialized instead of degrading silently to local
    execution.
    """
    try:
        # Get or create event loop
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        else:
            raise RuntimeError(
                "Cannot call djinn.init() from within an async context. "
                "Use 'await djinn.init_async()' instead."
            )
        
        # Run async initialization
        result = loop.run_until_complete(
            init_async(
                server_address=server_address,
                auto_connect=auto_connect,
                thread_pool_size=thread_pool_size,
                profiling=profiling,
                intercept_huggingface=intercept_huggingface,
            )
        )
        
        return result
    
    except Exception as e:
        logger.error(f"Failed to initialize Djinn: {e}", exc_info=True)
        return {
            'status': 'error',
            'initialized': False,
            'error': str(e)
        }


async def init_async(
    server_address: Optional[WorkerAddressSpec] = None,
    auto_connect: bool = True,
    thread_pool_size: int = 4,
    profiling: bool = False,
    intercept_huggingface: bool = False,
) -> Dict[str, Any]:
    """
    Initialize Djinn runtime asynchronously (non-blocking).
    
    DESIGN NOTE (Senior Engineer):
    - This is the core async initialization
    - Allows clean integration with async code
    - Guarantees once-only initialization
    - Waits for any in-progress initialization
    
    Args:
        server_address: Remote server address
        auto_connect: Whether to auto-connect to remote server
        thread_pool_size: Number of threads in execution pool
        profiling: Enable performance profiling
        intercept_huggingface: Explicitly install the supported Hugging Face
            ghost-model loaders before returning.

    Returns:
        Dictionary with initialization result

    Fails closed: a requested remote connection that cannot be established
    returns ``status='error'`` rather than silently using local execution.
    """
    if (
        isinstance(thread_pool_size, bool)
        or not isinstance(thread_pool_size, int)
        or thread_pool_size < 1
    ):
        return {
            'status': 'error',
            'initialized': _runtime_state.initialized,
            'error': 'thread_pool_size must be a positive integer',
            'intercept_huggingface': _runtime_state.intercept_huggingface,
        }

    installed_loader_hooks_now = False
    if intercept_huggingface:
        try:
            from ...frontend.core.model_loader_interceptor import (
                install_model_loader_hooks_with_status,
            )

            hook_result = install_model_loader_hooks_with_status()
            if not hook_result.installed:
                return {
                    'status': 'error',
                    'initialized': _runtime_state.initialized,
                    'error': (
                        "Hugging Face interception was requested but could not be "
                        "installed; ensure transformers is installed"
                    ),
                    'intercept_huggingface': False,
                }
            installed_loader_hooks_now = hook_result.installed_now
            _runtime_state.intercept_huggingface = True
        except Exception as e:
            logger.error("Failed to enable Hugging Face interception: %s", e, exc_info=True)
            return {
                'status': 'error',
                'initialized': _runtime_state.initialized,
                'error': f"Failed to enable Hugging Face interception: {e}",
                'intercept_huggingface': False,
            }

    def finish(result: Dict[str, Any]) -> Dict[str, Any]:
        """Attach loader state and roll back mutations owned by a failed call."""
        if result.get('status') != 'success' and installed_loader_hooks_now:
            from ...frontend.core.model_loader_interceptor import (
                uninstall_model_loader_hooks,
            )

            uninstall_model_loader_hooks()
            _runtime_state.intercept_huggingface = False
        completed = dict(result)
        completed['intercept_huggingface'] = _runtime_state.intercept_huggingface
        return completed

    task: Optional[asyncio.Task]
    created_task = False
    old_thread_pool: Optional[ThreadPoolExecutor] = None
    with _runtime_state.initialization_lock:
        if _runtime_state.initialized:
            requested_address = server_address or _runtime_state.server_address
            wants_remote_retry = (
                auto_connect
                and bool(requested_address)
                and _runtime_state.coordinator is None
            )
            same_configuration = (
                (server_address is None or server_address == _runtime_state.server_address)
                and auto_connect == _runtime_state.auto_connect
                and thread_pool_size == _runtime_state.thread_pool_size
                and profiling == _runtime_state.profiling
            )

            if wants_remote_retry:
                logger.info("Retrying Djinn remote connection initialization")
                server_address = requested_address
                old_thread_pool = _runtime_state.thread_pool
                _runtime_state.thread_pool = None
                _runtime_state.initialized = False
                _runtime_state.connection_status = "uninitialized"
            elif not same_configuration:
                return finish({
                    'status': 'error',
                    'initialized': True,
                    'error': (
                        "Djinn is already initialized with different settings; "
                        "runtime reconfiguration is unsupported"
                    ),
                })
            else:
                logger.debug("Djinn runtime already initialized")
                duration_ms = None
                if _runtime_state.init_start_time and _runtime_state.init_end_time:
                    duration_ms = (
                        _runtime_state.init_end_time - _runtime_state.init_start_time
                    ) * 1000
                return finish({
                    'status': 'success',
                    'initialized': True,
                    'server_address': _runtime_state.server_address,
                    'gpu_count': (
                        _runtime_state.gpu_capabilities.get('gpu_count')
                        if _runtime_state.gpu_capabilities
                        else None
                    ),
                    'thread_pool_size': _runtime_state.thread_pool_size,
                    'profiling': _runtime_state.profiling,
                    'duration_ms': duration_ms,
                })

        task = _runtime_state.initialization_task
        if task is None:
            task = asyncio.create_task(
                _genie_init_async_impl(
                    server_address=server_address,
                    auto_connect=auto_connect,
                    thread_pool_size=thread_pool_size,
                    profiling=profiling,
                )
            )
            _runtime_state.initialization_task = task
            created_task = True
        else:
            logger.debug("Initialization in progress, waiting...")

    current_loop = asyncio.get_running_loop()
    if task.get_loop() is not current_loop:
        return finish({
            'status': 'error',
            'initialized': False,
            'error': 'Initialization is already running in another event loop',
        })

    try:
        if old_thread_pool is not None:
            await asyncio.to_thread(old_thread_pool.shutdown, wait=True)
        if created_task:
            result = await task
        else:
            result = await asyncio.wait_for(asyncio.shield(task), timeout=30.0)
    except asyncio.CancelledError:
        if created_task:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await _cleanup_runtime_resources("cancelled initialization caller")
            _runtime_state.initialized = False
            _runtime_state.connection_status = "uninitialized"
        finish({
            'status': 'error',
            'initialized': False,
            'error': 'Initialization was cancelled',
        })
        raise
    except asyncio.TimeoutError:
        return finish({
            'status': 'error',
            'initialized': False,
            'error': 'Initialization timeout after 30 seconds',
        })
    finally:
        if task.done():
            with _runtime_state.initialization_lock:
                if _runtime_state.initialization_task is task:
                    _runtime_state.initialization_task = None

    if not isinstance(result, dict):
        return finish({
            'status': 'error',
            'initialized': False,
            'error': 'Initialization returned an invalid result',
        })
    return finish(result)


async def _cleanup_runtime_resources(context: str) -> None:
    """Detach and stop partially or fully initialized runtime resources."""
    coordinator = _runtime_state.coordinator
    thread_pool = _runtime_state.thread_pool
    _runtime_state.coordinator = None
    _runtime_state.thread_pool = None

    # Lease renewal uses the coordinator through the blocking async bridge.
    # Stop it before either dependency so shutdown cannot strand an in-flight
    # renewal or keep a worker session alive after this runtime is gone.
    try:
        from ...core.session_lease import shutdown_session_lease_renewer

        if not shutdown_session_lease_renewer():
            logger.warning("Session lease renewer did not stop during %s", context)
    except Exception as cleanup_error:
        logger.warning(
            "Session lease renewer cleanup during %s failed: %s",
            context,
            cleanup_error,
        )

    if coordinator is not None:
        try:
            await coordinator.stop()
        except Exception as cleanup_error:
            logger.warning(
                "Coordinator cleanup during %s failed: %s",
                context,
                cleanup_error,
            )
    if thread_pool is not None:
        try:
            await asyncio.to_thread(thread_pool.shutdown, wait=True)
        except Exception as cleanup_error:
            logger.warning(
                "Thread-pool cleanup during %s failed: %s",
                context,
                cleanup_error,
            )


async def _fail_closed_remote_request(
    server_address: Optional[WorkerAddressSpec],
    error: BaseException,
) -> Dict[str, Any]:
    """Roll back a requested remote connection that could not be established.

    An explicitly requested remote connection must never degrade silently to
    local execution.  A CPU-only client that quietly runs locally still returns
    results that match a fully resident local reference, so a silent fallback
    can make a broken remote path look like a passing end-to-end run.  Fail
    closed instead and leave the runtime uninitialized so the caller can retry.
    """
    import time

    await _cleanup_runtime_resources(
        f"unreachable remote server {server_address}"
    )
    _runtime_state.initialized = False
    _runtime_state.connection_status = "failed"
    _runtime_state.gpu_capabilities = None
    _runtime_state.initialization_error = error
    _runtime_state.init_end_time = time.time()
    # Block background auto-initialization from quietly resurrecting this
    # runtime in local mode; only an explicit init call may clear this.
    _runtime_state.failed_remote_request = server_address or "the configured remote server"

    return {
        'status': 'error',
        'initialized': False,
        'server_address': server_address,
        'error': (
            f"Djinn could not establish the requested remote connection to "
            f"{server_address}: {error}"
        ),
    }


async def _genie_init_async_impl(
    server_address: Optional[WorkerAddressSpec] = None,
    auto_connect: bool = True,
    thread_pool_size: int = 4,
    profiling: bool = False
) -> Dict[str, Any]:
    """
    Core async initialization implementation.
    
    This is called by init_async() and _ensure_async_init().
    """
    import time
    _runtime_state.init_start_time = time.time()
    _runtime_state.initialization_error = None
    
    try:
        with _runtime_state.initialization_lock:
            if _runtime_state.initialized:
                return {'status': 'success', 'initialized': True}
        
        logger.info("=" * 80)
        logger.info("🚀 Initializing Djinn Runtime")
        logger.info("=" * 80)
        
        # Step 1: Load configuration
        logger.info("[1/5] Loading configuration...")
        from ...config import get_config
        config = get_config()
        
        # Resolve server address (from param > env > config > None)
        if server_address is None:
            server_address = os.environ.get('GENIE_SERVER_ADDRESS')
        if server_address is None and hasattr(config, 'network'):
            if hasattr(config.network, 'remote_server_address'):
                server_address = config.network.remote_server_address
        
        _runtime_state.config = config
        _runtime_state.server_address = server_address
        _runtime_state.auto_connect = auto_connect
        _runtime_state.thread_pool_size = thread_pool_size
        _runtime_state.profiling = profiling
        _runtime_state.connection_status = "uninitialized"
        logger.info(f"  ✓ Configuration loaded")
        if server_address:
            logger.info(f"  ✓ Remote server: {server_address}")
        
        # Step 2: Create thread pool
        logger.info(f"[2/5] Creating thread pool (size={thread_pool_size})...")
        _runtime_state.thread_pool = ThreadPoolExecutor(
            max_workers=thread_pool_size,
            thread_name_prefix="genie-worker-"
        )
        logger.info(f"  ✓ Thread pool created")
        
        # Step 3: Call initialization hooks
        logger.info("[3/7] Calling initialization hooks...")
        _call_init_hooks(_runtime_state, config)
        logger.info(f"  ✓ {len(_init_hooks)} hooks executed")
        
        # Step 4: Install vmap compatibility layer (silent, automatic)
        try:
            from ...frontend.core.vmap_compat import install
            install()
        except Exception as e:
            # Silent failure - vmap will work with regular tensors, just not LazyTensors
            logger.debug(f"vmap compatibility installation failed: {e}")
        
        # Step 5: Connect to remote server (if configured)
        if server_address and auto_connect:
            logger.info(f"[5/7] Connecting to remote server at {server_address}...")
            try:
                from ...core.coordinator import DjinnCoordinator, CoordinatorConfig
                import socket  # Import at module level for port finding

                # Get network config to use configured ports or find free ones
                from ...config import get_config
                network_config = get_config().network
                
                # Try to use configured ports, or find free ports if defaults are in use
                def find_free_port():
                    """Find an available port."""
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(1)
                    try:
                        sock.bind(('', 0))
                        port = sock.getsockname()[1]
                        sock.close()
                        return port
                    except Exception:
                        sock.close()
                        return None
                
                # Use configured control port, or find a free one
                control_port = network_config.control_port
                if control_port == 5555:  # Default - might conflict
                    # Try to find a free port in a higher range
                    for test_port in range(5560, 5600):
                        try:
                            test_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                            test_sock.settimeout(0.1)
                            test_sock.bind(('', test_port))
                            test_sock.close()
                            control_port = test_port
                            break
                        except OSError:
                            continue
                    else:
                        # Fallback: let OS assign port
                        control_port = find_free_port() or 0
                
                data_port = network_config.data_port
                if data_port == 5556:  # Default - might conflict
                    # Use a port offset from control port
                    data_port = control_port + 1 if control_port != 0 else find_free_port() or 0
                
                coordinator_config = CoordinatorConfig(
                    node_id='djinn-client',
                    is_server=False,  # Client mode - don't start control plane server
                    tcp_fallback=True,
                    control_port=control_port,  # Use free port or configured port
                    data_port=data_port,        # Use free port or configured port
                    server_address=server_address  # Server address for RPC
                )

                coordinator = DjinnCoordinator(coordinator_config)

                # Try async start first, fall back to sync
                try:
                    await coordinator.start()
                except RuntimeError as e:
                    if "Cannot start coordinator from running event loop" in str(e):
                        logger.warning("Async start failed, trying sync start")
                        if not coordinator.start_sync():
                            raise RuntimeError("Both async and sync coordinator start failed")
                    else:
                        raise

                _runtime_state.coordinator = coordinator
                _runtime_state.connection_status = "connected"
                logger.info(f"  ✓ Connected to remote server")
                
                # ✅ NEW: Warm up GPU on server (one-time, benefits all clients)
                skip_warmup = os.getenv("GENIE_SKIP_REMOTE_WARMUP") in {"1", "true", "TRUE"}
                if skip_warmup:
                    logger.info("[6/7] Skipping GPU warmup (GENIE_SKIP_REMOTE_WARMUP set)")
                else:
                    logger.info("[6/7] Warming up GPU on server...")
                    try:
                        # Add timeout to prevent hanging
                        warmup_response = await asyncio.wait_for(
                            coordinator.warmup_remote_gpu(),
                            timeout=5.0  # 5 second timeout
                        )
                        if warmup_response.get('status') == 'success':
                            if warmup_response.get('already_warmed'):
                                logger.info("  ✓ GPU already warmed up (shared across clients)")
                            else:
                                logger.info("  ✓ GPU warmed up successfully (one-time, shared)")
                        else:
                            logger.warning(f"  ⚠️  GPU warmup failed: {warmup_response.get('message', 'Unknown error')}")
                    except asyncio.TimeoutError:
                        logger.warning("  ⚠️  GPU warmup timed out (non-critical, continuing)")
                        # Don't fail initialization - warmup is optional
                    except Exception as e:
                        logger.warning(f"  ⚠️  GPU warmup failed: {e}")
                        # Don't fail initialization - warmup is optional

            except Exception as e:
                logger.error(f"  ✗ Failed to connect: {e}")
                return await _fail_closed_remote_request(server_address, e)
        else:
            logger.info("[5/7] Remote server not configured, using local execution")
            _runtime_state.connection_status = "local"

        # Step 7: Query GPU capabilities (if remote connected)
        logger.info("[7/7] Querying capabilities...")
        if _runtime_state.coordinator:
            # This is also the reachability probe: a client-side TCP transport
            # opens no socket during start(), so this is the first exchange that
            # can prove the worker is actually there.
            try:
                capabilities = await _runtime_state.coordinator.get_capabilities()
            except Exception as e:
                logger.error(f"  ✗ Failed to query capabilities: {e}")
                return await _fail_closed_remote_request(server_address, e)
            _runtime_state.gpu_capabilities = capabilities
            gpu_count = capabilities.get('gpu_count', '?')
            logger.info(f"  ✓ Remote has {gpu_count} GPUs")
        else:
            logger.info("  ℹ Using local execution (no remote capabilities)")
        
        # Mark as initialized. An explicit init that reaches this point is the
        # only way to clear a previously failed remote request.
        _runtime_state.initialized = True
        _runtime_state.failed_remote_request = None
        _runtime_state.init_end_time = time.time()
        
        init_duration = (_runtime_state.init_end_time - _runtime_state.init_start_time) * 1000
        logger.info("=" * 80)
        logger.info(f"✅ Djinn runtime initialized in {init_duration:.1f}ms")
        logger.info("=" * 80)
        
        return {
            'status': 'success',
            'initialized': True,
            'server_address': _runtime_state.server_address,
            'gpu_count': _runtime_state.gpu_capabilities.get('gpu_count') if _runtime_state.gpu_capabilities else None,
            'thread_pool_size': thread_pool_size,
            'profiling': profiling,
            'duration_ms': init_duration,
        }
    
    except asyncio.CancelledError:
        await _cleanup_runtime_resources("cancelled initialization")
        _runtime_state.initialized = False
        _runtime_state.connection_status = "uninitialized"
        raise
    except Exception as e:
        logger.error(f"Initialization failed: {e}", exc_info=True)
        await _cleanup_runtime_resources("failed initialization")
        _runtime_state.initialized = False
        _runtime_state.connection_status = "uninitialized"
        _runtime_state.initialization_error = e
        _runtime_state.init_end_time = time.time()
        
        return {
            'status': 'error',
            'initialized': False,
            'error': str(e),
        }


# ============================================================================
# AUTOMATIC INITIALIZATION - Triggered on First Djinn API Call
# ============================================================================

_auto_init_task: Optional[asyncio.Task] = None
_auto_init_lock = threading.Lock()


def _ensure_async_init() -> None:
    """
    DESIGN NOTE (Senior Engineer):
    
    This is the KEY to the entire system. It's called from:
    - FactoryInterceptor._create_wrapper() - tensor creation
    - LazyTensor.__torch_dispatch__() - operations
    - capture() context manager - graph capture
    
    It ensures:
    1. Non-blocking initialization (returns immediately)
    2. Actually starts async initialization if needed
    3. Continues with user's operation (doesn't block)
    4. Initialization happens concurrently
    
    For proper timing measurement in benchmarks:
    - Call genie.init() explicitly BEFORE benchmarks
    - This way benchmarks don't include init time
    """
    global _auto_init_task

    # Quick check without lock
    if _runtime_state.initialized:
        return

    # A requested remote connection already failed. Auto-initializing now would
    # resolve no address (or the same unreachable one) and silently succeed in
    # local mode, which is exactly the degradation the caller must be told about.
    if _runtime_state.failed_remote_request is not None:
        return

    # Check if initialization is already in progress
    with _auto_init_lock:
        if _runtime_state.initialized or _auto_init_task is not None:
            return
        
        logger.debug("🚀 Auto-initialization triggered on first Djinn API call")
        
        try:
            # Get or create event loop
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                # No running loop, create one in background thread
                loop = asyncio.new_event_loop()
                
                def run_background_init():
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(_create_auto_init_task())
                
                thread = threading.Thread(target=run_background_init, daemon=True)
                thread.start()
                return
            
            # We're in an async context, create task
            _auto_init_task = loop.create_task(_create_auto_init_task())
        
        except Exception as e:
            logger.warning(f"Failed to start auto-init: {e}")


async def _create_auto_init_task() -> None:
    """Create and run auto-initialization task."""
    try:
        # Load server address from config/env
        server_address = os.environ.get('GENIE_SERVER_ADDRESS')
        
        if server_address is None:
            from ...config import get_config
            config = get_config()
            if hasattr(config, 'network') and hasattr(config.network, 'remote_server_address'):
                server_address = config.network.remote_server_address
        
        # Initialize
        await init_async(
            server_address=server_address,
            auto_connect=True,
            thread_pool_size=4,
            profiling=False
        )
    
    except Exception as e:
        logger.error(f"Auto-initialization failed: {e}")


def ensure_initialized() -> None:
    """
    Synchronous wrapper that ensures initialization is triggered.

    This is called from:
    - LazyTensor.materialize() - graph execution
    - get_thread_pool() - thread pool access
    - get_coordinator() - coordinator access

    DESIGN NOTE (Senior Engineer):
    - In async code, use await init_async() instead
    - This ensures initialization happens, even in sync contexts
    - For benchmarking: call genie.init() before measurements

    Raises:
        RemoteConnectionRequiredError: if a requested remote connection failed
            and has not been resolved by an explicit init call. Continuing here
            would silently execute the program locally.
    """
    _ensure_async_init()

    if _runtime_state.failed_remote_request is not None:
        raise RemoteConnectionRequiredError(
            "Djinn could not establish the requested remote connection to "
            f"{_runtime_state.failed_remote_request}, so it will not continue "
            "with local execution. Retry djinn.init(server_address=...) once "
            "the worker is reachable, or call djinn.init(auto_connect=False) to "
            "opt into local execution explicitly."
        )


# ============================================================================
# GETTER FUNCTIONS
# ============================================================================

def get_runtime_state() -> DjinnRuntimeState:
    """Get current runtime state."""
    ensure_initialized()
    return _runtime_state


def is_initialized() -> bool:
    """Check if Djinn runtime is initialized."""
    return _runtime_state.initialized


def get_thread_pool() -> ThreadPoolExecutor:
    """Get the global thread pool."""
    ensure_initialized()
    
    if _runtime_state.thread_pool is None:
        raise RuntimeError("Thread pool not initialized")
    
    return _runtime_state.thread_pool


def get_coordinator() -> Optional[Any]:
    """Get the global coordinator (if connected to remote server)."""
    ensure_initialized()
    return _runtime_state.coordinator


def get_initialization_time_ms() -> Optional[float]:
    """Get the initialization time in milliseconds (if it has completed)."""
    if _runtime_state.init_start_time and _runtime_state.init_end_time:
        return (_runtime_state.init_end_time - _runtime_state.init_start_time) * 1000
    return None


# ============================================================================
# SHUTDOWN & CLEANUP
# ============================================================================

async def shutdown() -> None:
    """Gracefully shutdown Djinn runtime."""
    global _auto_init_task

    logger.info("Shutting down Djinn runtime...")

    current_task = asyncio.current_task()
    with _runtime_state.initialization_lock:
        initialization_task = _runtime_state.initialization_task
        _runtime_state.initialization_task = None
    tasks_to_cancel = [
        task
        for task in (initialization_task, _auto_init_task)
        if task is not None and task is not current_task and not task.done()
    ]
    current_loop = asyncio.get_running_loop()
    local_tasks = []
    for task in tasks_to_cancel:
        if task.get_loop() is current_loop:
            task.cancel()
            local_tasks.append(task)
        elif task.get_loop().is_running():
            task.get_loop().call_soon_threadsafe(task.cancel)
        else:
            task.cancel()
    if local_tasks:
        await asyncio.gather(*local_tasks, return_exceptions=True)
    _auto_init_task = None
    
    await _cleanup_runtime_resources("runtime shutdown")

    try:
        from .blocking_async_bridge import shutdown_coroutine_bridge

        if not shutdown_coroutine_bridge():
            logger.warning("Model-invocation async bridge did not stop cleanly")
    except Exception as e:
        logger.warning("Error stopping model-invocation async bridge: %s", e)

    if _runtime_state.intercept_huggingface:
        try:
            from ...frontend.core.model_loader_interceptor import (
                uninstall_model_loader_hooks,
            )

            uninstall_model_loader_hooks()
        except Exception as e:
            logger.warning(f"Error removing Hugging Face loader hooks: {e}")

    with _runtime_state.initialization_lock:
        _runtime_state.initialized = False
        _runtime_state.server_address = None
        _runtime_state.gpu_capabilities = None
        _runtime_state.config = None
        _runtime_state.event_loop = None
        _runtime_state.intercept_huggingface = False
        _runtime_state.auto_connect = False
        _runtime_state.thread_pool_size = None
        _runtime_state.profiling = False
        _runtime_state.connection_status = "uninitialized"
        _runtime_state.initialization_event = None
        _runtime_state.initialization_error = None
        _runtime_state.init_start_time = None
        _runtime_state.init_end_time = None
    logger.info("✓ Djinn runtime shutdown complete")
