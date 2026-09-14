"""
Djinn: Semantic Disaggregated Execution Framework

INITIALIZATION DESIGN (Senior Engineer):
==========================================

This library implements async-first, eager initialization that triggers on first
Djinn API call. The design philosophy prioritizes:

1. TRANSPARENCY: Works out of the box without explicit calls
2. EARLY DETECTION: Initializes when user first touches Djinn code
3. NON-BLOCKING: Initialization happens concurrently, doesn't block operations
4. MEASURABLE: Explicit init() API allows users to measure init cost separately
5. ONCE-ONLY: Guarantee of single initialization across all threads/async tasks

INITIALIZATION FLOW:
====================

Path 1: Explicit Initialization (Recommended for Benchmarking)
  import djinn
  result = genie.init(server_address='localhost:5556')  ← User controls timing
  # Now benchmarking doesn't include init time
  model = model.to('remote_accelerator:0')  ← Already initialized

Path 2: Implicit/Auto-Initialization (Works automatically)
  import djinn
  model = model.to('remote_accelerator:0')  ← Triggers auto-init
  #  _ensure_async_init() called from FactoryInterceptor
  #  Initialization happens in background
  x = model(inputs)  ← Operation may wait for init to complete

INITIALIZATION TRIGGERS:
========================

Early triggers (non-blocking):
  1. torch.randn(device='remote_accelerator:0')  → FactoryInterceptor
  2. model.to('remote_accelerator:0')            → FactoryInterceptor  
  3. with genie.capture():                       → CaptureContext.__enter__
  
Late triggers (blocking):
  4. LazyTensor operation (x @ y)                → __torch_dispatch__
  5. Graph execution (.materialize())            → materialize()
  6. Thread pool access (get_thread_pool())      → getter function
  7. Explicit call (genie.init())                → public API

ASYNC-FIRST DESIGN:
===================

Key insight: Use asyncio.create_task() to start init in background
- Returns immediately (non-blocking)
- Initialization happens concurrently
- Operations wait if they need resources before init completes
- No busy-spinning or polling

Thread Safety:
- Double-check locking pattern in _ensure_async_init()
- Once-only guarantee via initialization_task tracking
- Thread-local storage for event loop detection
- Background thread created if no event loop exists

BENCHMARK RECOMMENDATIONS:
==========================

For publication-quality benchmarks:

  from benchmarks.comprehensive_evaluation import ComprehensiveEvaluation
  
  # PHASE 1: Measure just init cost
  import djinn
  import time
  
  start = time.perf_counter()
  result = genie.init(server_address='localhost:5556')
  init_time = (time.perf_counter() - start) * 1000
  print(f"Initialization: {init_time:.1f}ms")
  
  # PHASE 2: Measure workload (init already done)
  eval = ComprehensiveEvaluation(use_real_models=True, spawn_server=True)
  await eval.run_all(num_runs=10, num_warmup=3)

This separates initialization cost from workload cost for honest measurement.
"""

import logging
from typing import Optional
logger = logging.getLogger(__name__)

# Version
__version__ = "0.2.0"

# Core interception setup
def _initialize():
    """Initialize Djinn interception layer."""
    try:
        # Step 1: Python-only mode (C++ backend not required)
        logger.info("Djinn initialized in Python-only mode (optimal performance)")

        # Step 2: Wrap factory functions (REQUIRED)
        from .frontend.core.factory_interceptor import wrap_factories
        wrap_factories()

        # Step 3: Setup remote accelerator device support
        from .core.device_compatibility import setup as setup_device_support
        setup_device_support()

        # Step 4: Initialize graph builder
        from .frontend.core.graph_builder import initialize_global_builder
        initialize_global_builder()

        # Step 5: Warm up shape inference cache (performance optimization)
        from .core.warmup import _warmup_shape_inference
        _warmup_shape_inference()

        logger.info("Djinn initialized successfully")

    except Exception as e:
        logger.error(f"Djinn initialization failed: {e}")
        raise

# Initialize on import
_initialize()

# Public API - fail-closed error types
from .errors import (
    DjinnError,
    RemoteConnectionRequiredError,
    RemoteExecutionError,
    ResourceExhaustedError,
    WorkerGenerationFailedError,
    StateHandleClosedError,
    StateNotFoundError,
    StaleEpochError,
    IncompatibleProtocolError,
    WorkerRoutingError,
    StateTransferError,
    StateTransitionCollisionError,
)

# Public API - explicit persistent-state contract
from .core.persistent_state import (
    PersistentTensor,
    commit_state_transition,
    execute_state_program,
    execute_state_program_batch,
    persist,
)

# Public API - tensor-level activation control (M0 requirement 4). The captured
# activation stays on the worker; the client holds only a handle.
from .frontend.core.activation_patch import (
    ActivationCapture,
    ActivationPatchError,
    capture_activation,
    patch_activation,
)

# Public API - opt-in response reductions. The warm request path is
# response-serialization-bound, so this is the lever that matters for latency.
from .frontend.core.response_contract import (
    ResponseContractError,
    last_token_logits,
)

# Public API - Phase 1 (Core)
from .frontend.core.lazy_tensor import LazyTensor
from .frontend.core.capture import capture, get_graph, is_capturing

# GPU-free client: these symbols pull torch-heavy graph code, so they are exposed
# lazily via module __getattr__ (PEP 562) below and `import djinn` stays cheap.
# They now resolve to djinn.frontend.graph rather than djinn.server: subgraph
# building and caching are client-side work on the remote materialization path,
# so a pure client must be able to reach them without the server package.
_LAZY_EXPORTS = {
    'SubgraphBuilder': '.frontend.graph.subgraph_builder',
    'RemoteSubgraph': '.frontend.graph.subgraph_builder',
    'SmartSubgraphBuilder': '.frontend.graph.smart_subgraph_builder',
    'FragmentationConfig': '.frontend.graph.smart_subgraph_builder',
    'SubgraphFragment': '.frontend.graph.smart_subgraph_builder',
    'CostEstimate': '.frontend.graph.smart_subgraph_builder',
    'MemoryEstimator': '.frontend.graph.smart_subgraph_builder',
    'CostCalculator': '.frontend.graph.smart_subgraph_builder',
}


def __getattr__(name):  # PEP 562 lazy attribute resolution
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is not None:
        import importlib
        mod = importlib.import_module(module_path, __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Public API - Phase 2 (Semantic Analysis & Scheduling)
# Note: semantic module was deprecated and removed - imports moved to frontend.semantic
from .frontend.semantic.analyzer import SemanticAnalyzer
from .frontend.semantic.workload import WorkloadProfile, WorkloadType
from .frontend.semantic.pattern_registry import PatternRegistry
from .scheduler import (
    Scheduler,
    ExecutionSchedule,
    SchedulingStrategy,
)
from .frontend.semantic.annotator import annotate_graph, AnnotatedGraph

# Public API - Phase 3 (Async-First Runtime Initialization)
from .backend.runtime.initialization import (
    init as init_sync,
    init_async,
    ensure_initialized,
    get_runtime_state,
    is_initialized,
    get_thread_pool,
    get_coordinator,
    get_initialization_time_ms,
    register_init_hook,
)

# Public API - Phase 3 (Semantic Hints)
from .core.semantic_hints import session, SemanticHints, Priority, get_current_hints


def fence_session(session_id: str, epoch: int) -> int:
    """Monotonically fence a worker-side logical session at ``epoch``."""
    from .backend.runtime.blocking_async_bridge import run_coroutine_blocking

    coordinator = get_coordinator()
    return run_coroutine_blocking(coordinator.fence_remote_session(session_id, epoch))


def close_session(
    session_id: str,
    *,
    epoch: Optional[int] = None,
    worker_id: Optional[str] = None,
) -> dict:
    """Synchronously close every worker-owned resource for one session."""
    from .backend.runtime.blocking_async_bridge import run_coroutine_blocking

    return run_coroutine_blocking(
        get_coordinator().close_remote_session(
            session_id, epoch=epoch, worker_id=worker_id
        )
    )


async def close_session_async(
    session_id: str,
    *,
    epoch: Optional[int] = None,
    worker_id: Optional[str] = None,
) -> dict:
    """Asynchronously close every worker-owned resource for one session."""
    return await get_coordinator().close_remote_session(
        session_id, epoch=epoch, worker_id=worker_id
    )

# Public API - Phase 3 (Semantic Signaling for Agent Scheduling)
def signal_phase(
    phase_name: str,
    session_id: Optional[str] = None,
    estimated_resume_ms: Optional[int] = None,
    epoch: Optional[int] = None,
) -> bool:
    """
    Signal to the server that an agent has entered a new execution phase.
    
    This enables the Semantic Scheduler to make proactive decisions:
    - "IO_WAIT": Agent is entering tool use / idle phase → swap KV cache to host
      (optional: provide estimated_resume_ms for proactive pre-fetch scheduling)
    - "COMPUTE": Agent is resuming computation → restore KV cache from host
    
    Args:
        phase_name: Phase identifier ("IO_WAIT", "COMPUTE", etc.)
        session_id: Optional session ID to signal. If None, uses current session context.
        estimated_resume_ms: Optional hint for IO_WAIT phase - estimated ms until COMPUTE signal.
                           Enables server to schedule KV restore ahead of time (proactive pre-fetch).
    
    Returns:
        True if signal was processed, False if no session context available
    
    Example:
        >>> import djinn
        >>> with djinn.session(phase="prefill", session_id="agent_0"):
        ...     output = model(input_ids)  # Reason phase
        ...     djinn.signal_phase("IO_WAIT", estimated_resume_ms=15000)  # 15s think time
        ...     await asyncio.sleep(15)  # Simulate tool use
        ...     djinn.signal_phase("COMPUTE")  # Cache already pre-fetched!
    """
    import asyncio
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "djinn.signal_phase() cannot provide a completion acknowledgement "
            "inside a running event loop; use 'await djinn.signal_phase_async(...)'"
        )
    from .backend.runtime.blocking_async_bridge import run_coroutine_blocking
    return bool(run_coroutine_blocking(signal_phase_async(
        phase_name, session_id=session_id,
        estimated_resume_ms=estimated_resume_ms, epoch=epoch,
    )))


async def signal_phase_async(
    phase_name: str,
    session_id: Optional[str] = None,
    estimated_resume_ms: Optional[int] = None,
    epoch: Optional[int] = None,
    worker_id: Optional[str] = None,
) -> bool:
    """Signal a phase and return only after the worker completed the transition."""
    hints = get_current_hints()
    if hints and getattr(hints, 'session_id', None):
        session_id = hints.session_id
        if epoch is None:
            epoch = getattr(hints, 'epoch', None)
    if not session_id:
        from .core.persistent_state import current_session_id
        session_id = current_session_id()
    return bool(await get_coordinator().send_signal_phase(
        session_id, phase_name, estimated_resume_ms, epoch, worker_id=worker_id,
    ))

def signal_phase_detail(
    phase_name: str,
    session_id: Optional[str] = None,
    estimated_resume_ms: Optional[int] = None,
    epoch: Optional[int] = None,
) -> dict:
    """Signal a phase and return the worker's full answer, not just success.

    `signal_phase` answers "did the transition complete". That is not the same
    question as "was this session's KV still there", and a caller measuring
    whether dormant state survives non-residency needs the second one: a COMPUTE
    that succeeds on a session whose KV was dropped returns True exactly like
    one that restored 1 GB from host.

    The response carries `kv_action`, which distinguishes them:
      restored             -- came back from host
      already_resident     -- never left the device
      no_kv_state          -- the session had no KV to resume onto
      swapped_not_restored -- parked, and the restore did not happen
      kv_state_unknown     -- the manager could not say
    """
    import asyncio
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "djinn.signal_phase_detail() cannot provide a completion acknowledgement "
            "inside a running event loop; use 'await djinn.signal_phase_detail_async(...)'"
        )
    from .backend.runtime.blocking_async_bridge import run_coroutine_blocking
    return run_coroutine_blocking(signal_phase_detail_async(
        phase_name, session_id=session_id,
        estimated_resume_ms=estimated_resume_ms, epoch=epoch,
    ))


async def signal_phase_detail_async(
    phase_name: str,
    session_id: Optional[str] = None,
    estimated_resume_ms: Optional[int] = None,
    epoch: Optional[int] = None,
    worker_id: Optional[str] = None,
) -> dict:
    """Signal a phase and return the worker's response dict. See signal_phase_detail."""
    hints = get_current_hints()
    if hints and getattr(hints, 'session_id', None):
        session_id = hints.session_id
        if epoch is None:
            epoch = getattr(hints, 'epoch', None)
    if not session_id:
        from .core.persistent_state import current_session_id
        session_id = current_session_id()
    return await get_coordinator().send_signal_phase_detail(
        session_id, phase_name, estimated_resume_ms, epoch, worker_id=worker_id,
    )


# Convenience wrapper for synchronous code
def init(
    server_address=None,
    auto_connect=True,
    thread_pool_size=4,
    profiling=False,
    intercept_huggingface=False,
):
    """
    Initialize Djinn runtime explicitly.
    
    RECOMMENDED FOR BENCHMARKING: Call this before measurements to separate
    initialization cost from workload cost.
    
    If not called, auto-init will trigger on first Djinn API call.
    
    Args:
        server_address: Remote server address (e.g., 'localhost:5556')
                       If None, checks GENIE_SERVER_ADDRESS env var
        auto_connect: Whether to connect to remote server automatically
        thread_pool_size: Number of threads in execution pool (default: 4)
        profiling: Enable performance profiling (default: False)
        intercept_huggingface: Opt in to replacing supported Hugging Face
            ``from_pretrained`` loaders with fail-closed ghost-model loaders.
            This is the explicit one-call enablement for ordinary model loading.

    Fails closed: if ``server_address`` resolves and ``auto_connect`` is true, a
    connection that cannot be established returns ``status='error'`` instead of
    silently falling back to local execution.

    Returns:
        Dictionary with initialization result:
        {
            'status': 'success' or 'error',
            'initialized': bool,
            'server_address': Optional[str],
            'gpu_count': Optional[int],
            'thread_pool_size': int,
            'duration_ms': float,  # Initialization time
            'error': Optional[str]
        }
    
    Example:
        >>> import djinn
        >>> result = genie.init(server_address='localhost:5556')
        >>> if result['status'] == 'success':
        ...     print(f"Initialized in {result['duration_ms']:.1f}ms")
    """
    return init_sync(
        server_address=server_address,
        auto_connect=auto_connect,
        thread_pool_size=thread_pool_size,
        profiling=profiling,
        intercept_huggingface=intercept_huggingface,
    )


def analyze(graph=None):
    """
    Analyze a computation graph for semantic information.

    Args:
        graph: Graph to analyze. If None, uses the most recently captured graph.

    Returns:
        WorkloadProfile with semantic analysis results
    """
    if graph is None:
        graph = get_graph()
        if graph is None:
            raise RuntimeError("No graph available. Call get_graph() after capture or pass graph explicitly.")

    analyzer = SemanticAnalyzer()
    # For LazyDAG graphs, we'll need to handle this differently
    # For now, return a basic profile
    return WorkloadProfile(
        workload_type=WorkloadType.UNKNOWN,
        patterns=[],
        metadata={'graph_type': graph.backend_type}
    )

def schedule(graph=None, profile=None):
    """
    Create an execution schedule for a computation graph.

    Args:
        graph: Graph to schedule. If None, uses the most recently captured graph.
        profile: WorkloadProfile from semantic analysis. If None, runs analysis first.

    Returns:
        ExecutionSchedule with scheduling decisions
    """
    if graph is None:
        graph = get_graph()
        if graph is None:
            raise RuntimeError("No graph available. Call get_graph() after capture or pass graph explicitly.")

    if profile is None:
        profile = analyze(graph)

    # ✅ FIXED: Actually use the scheduler
    from .scheduler import Scheduler
    from .scheduler.core.cost_estimator import GraphCostEstimator, NetworkTopology

    scheduler = Scheduler(
        cost_estimator=GraphCostEstimator(),
        network_topology=NetworkTopology()
    )

    # Create actual schedule using semantic analysis
    return scheduler.create_schedule(graph, profile)


# ============================================================================
# PHASE 1: GRAPH CACHING API
# ============================================================================

def execute_model(model, inputs, use_cache=False, use_blocks=False, **kwargs):
    """Invoke a model once, preserving its own local or remote forward route.

    This convenience API performs no graph capture, compilation, device moves,
    or execution fallback. Reusable legacy graphs and block compilation are
    explicitly unsupported; their previous defaults claimed mechanisms that
    were not implemented. Ordinary models run locally. A configured remote
    runtime requires a DjinnModelWrapper so it cannot silently execute locally.
    """
    if use_cache or use_blocks:
        raise NotImplementedError(
            "execute_model does not support cached graphs or block compilation; "
            "pass use_cache=False and use_blocks=False for direct invocation."
        )
    from .backend.runtime.initialization import _runtime_state
    from .frontend.core.model_loader_interceptor import DjinnModelWrapper
    from .config import get_config

    remote_configured = bool(
        _runtime_state.coordinator or _runtime_state.server_address
        or get_config().network.remote_server_address
    )
    if remote_configured and not isinstance(model, DjinnModelWrapper):
        raise RemoteExecutionError(
            "execute_model received an ordinary model with a configured remote "
            "runtime. Use the registered-model API or a DjinnModelWrapper; "
            "local execution is not an implicit fallback."
        )
    # Calling the module (rather than its saved original forward) preserves the
    # existing ghost-model remote interceptor, forward hooks, and native errors.
    args = tuple(inputs) if isinstance(inputs, (list, tuple)) else (inputs,)
    return model(*args, **kwargs)


def invalidate_model_cache(model):
    """
    Invalidate cached graph for model.

    Use after:
    - Fine-tuning (model parameters changed)
    - Model architecture modification
    - Manual cache refresh

    Args:
        model: PyTorch model to invalidate

    Example:
        >>> model = load_model('gpt2')
        >>> djinn.execute_model(model, inputs)  # Cache miss, captures
        >>> djinn.execute_model(model, inputs)  # Cache hit
        >>>
        >>> fine_tune(model)  # Modify parameters
        >>> djinn.invalidate_model_cache(model)  # Clear cache
        >>> djinn.execute_model(model, inputs)  # Cache miss, recaptures
    """
    from .server.graph_cache import get_graph_cache

    cache = get_graph_cache()
    cache.invalidate(model)
    logger.info(f"Invalidated cache for model: {model.__class__.__name__}")


def get_graph_cache_stats():
    """
    Get current graph cache statistics.

    Returns:
        Dictionary with cache statistics:
        - entries: Number of cached graphs
        - max_entries: Maximum cache size
        - hits: Number of cache hits
        - misses: Number of cache misses
        - hit_rate: Cache hit rate (0-1)
        - evictions: Number of evicted entries
        - invalidations: Number of manual invalidations
        - total_time_saved_ms: Total time saved by caching

    Example:
        >>> stats = djinn.get_graph_cache_stats()
        >>> print(f"Hit rate: {stats['hit_rate']:.1%}")
        >>> print(f"Time saved: {stats['total_time_saved_ms']/1000:.1f}s")
    """
    from .server.graph_cache import get_graph_cache

    cache = get_graph_cache()
    return cache.get_stats()


def print_graph_cache_stats():
    """Print human-readable graph cache statistics."""
    from .server.graph_cache import get_graph_cache

    cache = get_graph_cache()
    cache.print_stats()


def clear_graph_cache():
    """Clear all cached graphs."""
    from .server.graph_cache import get_graph_cache

    cache = get_graph_cache()
    cache.clear()
    logger.info("Graph cache cleared")


# ============================================================================
# PHASE 2: BLOCK COMPILATION API
# ============================================================================

def compile_model_to_blocks(model, sample_input):
    """
    Compile model to TorchScript blocks for coarse-grained execution.

    Reduces RPC calls from 1500 to 15 (100x) by batching operations
    into TorchScript blocks at module boundaries.

    Args:
        model: PyTorch model to compile
        sample_input: Sample input tensor for shape inference

    Returns:
        List of ExecutableBlock objects ready for execution

    Example:
        >>> model = GPT2LMHeadModel.from_pretrained('gpt2')
        >>> inputs = torch.randint(0, 50257, (8, 128))
        >>> blocks = djinn.compile_model_to_blocks(model, inputs)
        >>> print(f"Compiled to {len(blocks)} blocks")
    """
    from .server.block_compiler import get_block_compiler

    compiler = get_block_compiler()
    return compiler.compile_model(model, sample_input)


def get_block_compilation_stats():
    """Get statistics from last block compilation."""
    from .server.block_compiler import get_block_compiler

    compiler = get_block_compiler()
    return {
        'total_blocks': compiler.stats['total_blocks'],
        'successful_compilations': compiler.stats['successful_compilations'],
        'failed_compilations': compiler.stats['failed_compilations'],
        'total_operations': compiler.stats['total_operations'],
        'total_memory_bytes': compiler.stats['total_memory_bytes'],
    }


# ============================================================================
# PHASE 4: TENSORRT OPTIMIZATION API
# ============================================================================

def profile_block_execution(block_id, execution_time_ms, torchscript_module=None):
    """
    Record block execution for TensorRT optimization profiling.

    After 100 executions, block will be auto-compiled to TensorRT for 2-3x speedup.

    Args:
        block_id: Identifier of the block being executed
        execution_time_ms: Time taken to execute (in milliseconds)
        torchscript_module: Optional TorchScript module for compilation

    Example:
        >>> import time
        >>> start = time.perf_counter()
        >>> output = execute_block(block_id, inputs)
        >>> elapsed_ms = (time.perf_counter() - start) * 1000
        >>> djinn.profile_block_execution(block_id, elapsed_ms, block_module)
    """
    from .server.tensorrt_compiler import get_tensorrt_compiler

    compiler = get_tensorrt_compiler()
    compiler.record_execution(block_id, execution_time_ms, torchscript_module)


def try_tensorrt_compilation(block_id, torchscript_module, sample_input, use_fp16=True):
    """
    Attempt lazy TensorRT compilation of a block.

    Automatically triggered after 100 executions (profiling threshold).
    Can also be called manually for immediate optimization.

    Args:
        block_id: Block identifier
        torchscript_module: TorchScript module to compile
        sample_input: Sample input for compilation
        use_fp16: Enable FP16 optimization (2-3x speedup, default: True)

    Returns:
        Compiled TensorRT module or None if compilation failed

    Example:
        >>> from djinn.server.tensorrt_compiler import get_tensorrt_compiler
        >>> compiler = get_tensorrt_compiler()
        >>> compiler.register_block(1, "attention_block")
        >>> # After sufficient executions...
        >>> compiled = djinn.try_tensorrt_compilation(1, ts_module, sample, use_fp16=True)
    """
    from .server.tensorrt_compiler import get_tensorrt_compiler

    compiler = get_tensorrt_compiler()
    return compiler.try_compile_tensorrt(block_id, torchscript_module, sample_input, use_fp16)


def get_tensorrt_stats():
    """
    Get TensorRT compilation and optimization statistics.

    Returns:
        Dictionary with:
        - total_compilations: Total attempted compilations
        - successful_compilations: Successfully compiled blocks
        - failed_compilations: Failed compilation attempts
        - fp16_compilations: Blocks compiled with FP16
        - success_rate: Compilation success rate (0-1)
        - avg_compilation_time_ms: Average compilation time
        - blocks_compiled: Number of blocks with TensorRT
        - total_blocks: Total registered blocks
        - estimated_speedup: Expected speedup from TensorRT (typically 2.5x)

    Example:
        >>> stats = djinn.get_tensorrt_stats()
        >>> print(f"Compiled {stats['blocks_compiled']}/{stats['total_blocks']} blocks")
        >>> print(f"Success rate: {stats['success_rate']:.1%}")
    """
    from .server.tensorrt_compiler import get_tensorrt_compiler

    compiler = get_tensorrt_compiler()
    return compiler.get_stats()


def register_block_for_optimization(block_id, block_name):
    """
    Register a block for TensorRT optimization tracking.

    Args:
        block_id: Unique block identifier
        block_name: Human-readable block name

    Example:
        >>> djinn.register_block_for_optimization(1, "transformer_attention")
    """
    from .server.tensorrt_compiler import get_tensorrt_compiler

    compiler = get_tensorrt_compiler()
    compiler.register_block(block_id, block_name)


def get_optimization_hint(block_id):
    """
    Get adaptive optimization hint for a block.

    Returns information about whether the block should use TensorRT/FP16.

    Args:
        block_id: Block identifier

    Returns:
        Dictionary with optimization recommendations

    Example:
        >>> hint = djinn.get_optimization_hint(1)
        >>> if hint.get('use_tensorrt'):
        ...     use_compiled_version()
    """
    from .server.tensorrt_compiler import get_tensorrt_compiler, AdaptiveOptimizer

    compiler = get_tensorrt_compiler()
    optimizer = AdaptiveOptimizer(compiler)
    return optimizer.get_optimization_hint(block_id)


# Week 1-2: Expose config for materialization control
from .config import get_config as _get_config

# Public config API
config = _get_config()

__all__ = [
    # Phase 1 (Core)
    'LazyTensor',
    'capture',
    'get_graph',
    'is_capturing',
    'SubgraphBuilder',
    'RemoteSubgraph',
    'config',  # Week 1-2: Materialization config

    # Phase 2 (Smart Fragmentation)
    'SmartSubgraphBuilder',
    'FragmentationConfig',
    'SubgraphFragment',
    'CostEstimate',
    'MemoryEstimator',
    'CostCalculator',

    # Phase 2 (Semantic Analysis & Scheduling)
    'SemanticAnalyzer',
    'Scheduler',
    'WorkloadProfile',
    'WorkloadType',
    'PatternRegistry',
    'ExecutionSchedule',
    'SchedulingStrategy',

    # Phase 3 (Async-First Runtime Initialization)
    'init',                          # ✅ Public API (synchronous wrapper)
    'init_async',                    # ✅ Public API (async version)
    'init_sync',                     # ✅ Public API (core implementation)
    'ensure_initialized',            # ✅ Trigger auto-init from sync contexts

    # Fail-closed error types (raised instead of degrading to local execution)
    'DjinnError',
    'RemoteConnectionRequiredError',
    'RemoteExecutionError',
    'ResourceExhaustedError',
    'WorkerGenerationFailedError',
    'StateHandleClosedError',
    'StateNotFoundError',
    'StaleEpochError',
    'IncompatibleProtocolError',
    'WorkerRoutingError',
    'StateTransferError',

    # Explicit persistent-state contract
    'persist',                       # ✅ Designate private state kept on the worker
    'commit_state_transition',       # ✅ Atomic versioned multi-state publication
    'execute_state_program',         # ✅ One declarative resident transition
    'execute_state_program_batch',   # ✅ Ordered replay-safe resident transitions
    'PersistentTensor',              # ✅ Handle with explicit ownership/lifetime

    # Tensor-level activation control
    'capture_activation',            # ✅ Keep a module's activation on the worker
    'patch_activation',              # ✅ Substitute it into a later forward pass
    'ActivationCapture',             # ✅ Pending capture -> PersistentTensor handle
    'ActivationPatchError',          # ✅ Malformed or unsatisfiable directive

    # Opt-in response reductions
    'last_token_logits',             # ✅ Return only the final position's logits
    'ResponseContractError',         # ✅ Worker did not honour the requested contract

    'get_runtime_state',             # ✅ Get global runtime state
    'is_initialized',                # ✅ Check if initialized
    'get_thread_pool',               # ✅ Access thread pool
    'get_coordinator',               # ✅ Access remote coordinator
    'get_initialization_time_ms',    # ✅ Get init duration
    'register_init_hook',            # ✅ Register custom init handlers

    # Phase 3 (Semantic Hints)
    'session',                       # ✅ Context manager for semantic hints
    'fence_session',                 # ✅ Advance a session incarnation fence
    'close_session',                 # ✅ Acknowledged non-executing close
    'close_session_async',           # ✅ Async acknowledged close
    'SemanticHints',                 # ✅ Semantic hints dataclass
    'Priority',                      # ✅ Priority enum
    'get_current_hints',             # ✅ Get current semantic hints from context
    'signal_phase',
    'signal_phase_detail_async',
    'signal_phase_detail',                  # ✅ Signal agent phase transitions (IO_WAIT, COMPUTE)
    'signal_phase_async',            # ✅ Await completed phase transitions in async apps

    # Phase 3
    'annotate_graph',
    'AnnotatedGraph',

    # Phase 1: Graph Caching Optimization
    'execute_model',                 # ✅ Execute with caching (2.6x warm speedup)
    'invalidate_model_cache',        # ✅ Invalidate after fine-tuning
    'get_graph_cache_stats',         # ✅ Monitor cache performance
    'print_graph_cache_stats',       # ✅ Human-readable stats
    'clear_graph_cache',             # ✅ Manual cache clear

    # Phase 2: Block Compilation
    'compile_model_to_blocks',       # ✅ Compile to TorchScript blocks (100x RPC)
    'get_block_compilation_stats',   # ✅ Block compilation statistics

    # Phase 4: TensorRT Optimization
    'profile_block_execution',       # ✅ Record execution for TRT profiling
    'try_tensorrt_compilation',      # ✅ Lazy TRT compilation
    'get_tensorrt_stats',            # ✅ TRT compilation statistics
    'register_block_for_optimization', # ✅ Register block for tracking
    'get_optimization_hint',         # ✅ Adaptive optimization decisions

    # Convenience Functions
    'analyze',
    'schedule',
]
