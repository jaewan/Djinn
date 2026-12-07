"""
Djinn Server Main Entry Point

Starts the Djinn server for remote model execution.
"""

import asyncio
import argparse
import logging
import sys

def configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.WARNING)
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logging.getLogger('asyncio').setLevel(level)
    logging.getLogger('asyncio').propagate = False

logger = logging.getLogger(__name__)


def disable_worker_factory_interception() -> bool:
    """Restore torch's factory functions in a worker process.

    `import djinn` in compatibility mode wraps torch tensor factories for
    client-side lazy capture. A worker never captures: no server route enters
    a capture context or creates `remote_accelerator` tensors, and the wrapper's
    server-executor branch is only activated by the client-side dispatcher for
    in-process materialization. In a worker the wrapper therefore always passes
    through, but still costs a Python call per tensor creation inside every
    forward (~0.8 ms/request measured on GPT-2/OPT-125M). Device registration
    and the Module.to patch are kept. DJINN_WORKER_FACTORY_INTERCEPTION=1 keeps
    the wrapper. Returns True when factories were restored.
    """
    import os
    if os.environ.get('DJINN_WORKER_FACTORY_INTERCEPTION') == '1':
        return False
    from djinn.frontend.core.factory_interceptor import get_factory_interceptor
    interceptor = get_factory_interceptor()
    if not interceptor._wrapped:
        return False
    restored = len(interceptor._original_functions)
    interceptor.unwrap()
    logger.info("Worker restored %d torch factory functions (no client-side capture in a worker)",
                restored)
    return True


async def main():
    import os
    parser = argparse.ArgumentParser(description='Djinn Server')
    parser.add_argument('--port', type=int, default=5556, help='Server port')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host')
    from djinn.core.deployment_profile import LAUNCH_PROFILES, configure_launch_profile
    parser.add_argument('--profile', choices=LAUNCH_PROFILES,
                        default=os.environ.get('DJINN_DEPLOYMENT_PROFILE', 'compatibility'),
                        help='Enforced route contract; compatibility preserves historical dispatch')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
    parser.add_argument('--log-level', default='warning', help='Server logging level')
    parser.add_argument('--registration-dtype', default=None,
                        help='dtype the worker materialises registered models in, e.g. float16. '
                             'Under HuggingFace interception the client sends a weightless ghost '
                             'and cannot pass torch_dtype, so the worker decides; leaving this '
                             'unset means the checkpoint dtype is used, which can differ from what '
                             'a comparison arm was configured with.')
    parser.add_argument('--registration-attention', default=None,
                        help="attention implementation for registered models, e.g. 'eager'. Same "
                             'reason: the intercepted client cannot pass attn_implementation.')
    parser.add_argument('--max-concurrent', type=int, default=64, 
                        help='Max concurrent requests (default: 64 for high-concurrency experiments)')
    parser.add_argument('--max-vram-gb', type=float, default=80.0,
                        help='Max VRAM per tenant in GB (default: 80 for A100-80GB)')
    parser.add_argument('--worker-child', action='store_true', help=argparse.SUPPRESS)
    
    # Ring buffer flags
    parser.add_argument('--ring-buffer', action='store_true', 
                        help='Enable ring buffer mode for oversized models')
    parser.add_argument('--ring-buffer-gb', type=float, default=48.0,
                        help='Ring buffer capacity in GB (default: 48)')
    parser.add_argument('--ring-buffer-workers', type=int, default=1,
                        help='Number of prefetch workers (default: 1)')
    
    # Phase 3: Semantic Scheduler flags
    parser.add_argument('--enable-semantic-scheduler', action='store_true',
                        help='Enable semantic idle detection and KV swapping (Phase 3)')
    parser.add_argument('--idle-threshold-seconds', type=float, default=1.0,
                        help='Mark session idle after this duration (default: 1.0s)')
    parser.add_argument('--host-swap-pool-gb', type=float, default=32.0,
                        help='Host swap pool size in GB (default: 32)')
    parser.add_argument('--no-lifo-on-overload', action='store_false', dest='lifo_on_overload',
                        help='Disable LIFO scheduling during overload (default: enabled)')
    
    # Experiment 3: Breakpoint debugging flags
    parser.add_argument('--enable-breakpoints', action='store_true',
                        help='Enable breakpoint debugging (Experiment 3: white-box debugging)')
    parser.add_argument('--checkpoint-pool-gb', type=float, default=64.0,
                        help='Activation checkpoint pool size in GB (default: 64)')
    
    args = parser.parse_args()
    configure_launch_profile(args.profile)
    configure_logging(args.log_level)

    # The public process owns no CUDA context. It supervises a private worker
    # generation on a loopback port and can replace that generation after an
    # injected exit or poisoned-context failure. The flag is private and exists
    # only to prevent recursive supervision in the child.
    if not args.worker_child:
        from .worker_supervisor import run_supervisor
        profile_path = os.environ.get('DJINN_RESIDENT_PROFILE_PATH')
        if profile_path:
            from .resident_profile import Observer
            Observer(profile_path + '.supervisor.json').install_supervisor()

        await run_supervisor(
            host=args.host,
            port=args.port,
            child_arguments=sys.argv[1:],
        )
        return
    
    logger.info(f"🚀 Starting Djinn Server v2.3")
    logger.info(f"   Host: {args.host}")
    logger.info(f"   Port: {args.port}")
    logger.info(f"   GPU:  {args.gpu}")
    logger.info(f"   Max concurrent requests: {args.max_concurrent}")
    logger.info(f"   Max VRAM per tenant: {args.max_vram_gb} GB")
    
    # Set CUDA_VISIBLE_DEVICES to ensure server uses correct GPU
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    logger.info(f"   CUDA_VISIBLE_DEVICES: {args.gpu}")

    disable_worker_factory_interception()

    # Explicit evaluation ceiling, installed only in the GPU child before VMU/model allocation.
    evaluation_budget = None
    if (os.environ.get('DJINN_EVAL_ALLOCATOR_BUDGET_GIB') is not None
            or os.environ.get('DJINN_EVAL_ALLOCATOR_BUDGET_PATH') is not None):
        from .allocator_budget import install_from_environment
        evaluation_budget = install_from_environment(worker_child=True)

    # The pre-pinned KV host slab is pinned when its pool is built (model-v1
    # default: min(1 GiB, pool); see host_swap_pool_v2.prepin_request). Build the
    # pool now so the first park does not pay for pinning.
    from .host_swap_pool_v2 import get_swap_pool, prepin_request
    pool_gb = (args.host_swap_pool_gb if args.enable_semantic_scheduler else
               float(os.environ.get("DJINN_KV_HOST_POOL_GB", args.host_swap_pool_gb)))
    prepin_bytes, prepin_explicit = prepin_request(int(pool_gb * 1024**3))
    if prepin_bytes > 0:
        prepin_pool = get_swap_pool(pool_size_gb=(args.host_swap_pool_gb
                                                  if args.enable_semantic_scheduler else None))
        if prepin_pool._slab is None:
            if prepin_explicit:
                raise RuntimeError(f"KV_HOST_PREPIN_UNAVAILABLE: {prepin_pool.slab_error}")
            logger.warning("   KV host slab unavailable (%s); parks use per-tensor pinned memory",
                           prepin_pool.slab_error)
        else:
            logger.info("   KV host slab: %.0f MiB pre-pinned", prepin_pool._slab.capacity / 1024**2)

    # Ring buffer configuration
    if args.ring_buffer:
        logger.info(f"   Ring Buffer: ENABLED")
        logger.info(f"   Ring Buffer capacity: {args.ring_buffer_gb} GB")
        logger.info(f"   Ring Buffer workers: {args.ring_buffer_workers}")
    else:
        logger.info(f"   Ring Buffer: DISABLED")
    
    # Phase 3: Semantic Scheduler configuration
    if args.enable_semantic_scheduler:
        logger.info(f"   Semantic Scheduler: ENABLED")
        logger.info(f"   Idle threshold: {args.idle_threshold_seconds}s")
        logger.info(f"   Host swap pool: {args.host_swap_pool_gb} GB")
        logger.info(f"   LIFO on overload: {args.lifo_on_overload}")
    else:
        logger.info(f"   Semantic Scheduler: DISABLED")
    
    # Experiment 3: Breakpoint debugging configuration
    if args.enable_breakpoints:
        logger.info(f"   Breakpoint Debugging: ENABLED")
        logger.info(f"   Checkpoint pool: {args.checkpoint_pool_gb} GB")
    else:
        logger.info(f"   Breakpoint Debugging: DISABLED")
    
    # Initialize server components
    # Bind the worker's capability policy BEFORE the server accepts work. Strict
    # mode has to be enforced where execution happens: a client context manager is
    # a local convenience that a client can simply not enter, so it cannot be what
    # a paper claim rests on. A misconfigured or mismatched manifest refuses
    # startup rather than silently enforcing a different policy.
    from djinn.frontend.core.execution_mode import bind_worker_policy

    _capability_policy = bind_worker_policy()
    if _capability_policy is not None:
        logger.info(
            "Capability policy bound: %s", _capability_policy.describe()
        )
    else:
        logger.info("Capability policy: broad mode, no manifest configured")

    from .server import DjinnServer, ServerConfig
    if evaluation_budget is not None:
        evaluation_budget.install_resource_report(DjinnServer)
    import os
    
    # Set environment variables to control server configuration
    os.environ['GENIE_QOS_MAX_CONCURRENCY'] = str(args.max_concurrent)
    
    # Set ring buffer environment variables
    if args.ring_buffer:
        os.environ['GENIE_VMU_RING_BUFFER'] = '1'
        os.environ['GENIE_VMU_RING_BUFFER_GB'] = str(args.ring_buffer_gb)
        os.environ['GENIE_VMU_RING_BUFFER_WORKERS'] = str(args.ring_buffer_workers)
    
    # Phase 3: Initialize semantic scheduler components
    print(f"DEBUG: enable_semantic_scheduler = {args.enable_semantic_scheduler}")
    if args.enable_semantic_scheduler:
        from .semantic_idle_detector import get_activity_tracker
        from .host_swap_pool_v2 import get_swap_pool
        from .multi_tenant.kv_session_manager import get_kv_session_manager
        
        # Initialize activity tracker
        activity_tracker = get_activity_tracker(
            idle_threshold_seconds=args.idle_threshold_seconds,
            enabled=True
        )
        
        # Initialize host swap pool
        swap_pool = get_swap_pool(pool_size_gb=args.host_swap_pool_gb)
        
        # **CRITICAL**: Wire semantic scheduler components together
        # Register KV manager callbacks for idle/resume events
        kv_manager = get_kv_session_manager()
        # Session-ID-only callbacks cannot name an exact incarnation: the idle
        # wrapper refuses lease-bound sessions and resume is left on demand.
        activity_tracker.register_idle_callback(kv_manager.idle_park_callback)
        activity_tracker.register_resume_callback(kv_manager.resume_restore_callback)
        
        # Start activity tracker (pass current event loop for async callbacks)
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None
        activity_tracker.start(event_loop=loop)
        
        logger.info(f"   ✅ SemanticActivityTracker started (idle_threshold={args.idle_threshold_seconds}s)")
        logger.info(f"   ✅ HostSwapPool initialized ({args.host_swap_pool_gb} GB)")
        logger.info(f"   ✅ Callbacks wired: idle→typed park (unbound sessions only), resume→on-demand")
    
    # Experiment 3: Initialize breakpoint debugging components
    if args.enable_breakpoints:
        try:
            logger.info("Initializing breakpoint debugging components...")
            from .activation_checkpointer import get_activation_checkpointer
            logger.info("✓ Imported get_activation_checkpointer")
            from .breakpoint_manager import get_breakpoint_manager
            logger.info("✓ Imported get_breakpoint_manager")
            from .breakpoint_executor import get_breakpoint_executor
            logger.info("✓ Imported get_breakpoint_executor")
            
            # Initialize checkpointer
            logger.info(f"Initializing ActivationCheckpointer (pool_size_gb={args.checkpoint_pool_gb})...")
            checkpointer = get_activation_checkpointer(pool_size_gb=args.checkpoint_pool_gb)
            logger.info(f"✓ ActivationCheckpointer initialized")
            
            # Initialize breakpoint manager
            logger.info("Initializing BreakpointManager...")
            manager = get_breakpoint_manager()
            logger.info("✓ BreakpointManager initialized")
            
            # Initialize executor
            logger.info("Initializing BreakpointExecutor...")
            executor = get_breakpoint_executor()
            executor.activation_checkpointer = checkpointer
            executor.breakpoint_manager = manager
            logger.info("✓ BreakpointExecutor initialized")
            
            logger.info(f"   ✅ ActivationCheckpointer initialized ({args.checkpoint_pool_gb} GB)")
            logger.info(f"   ✅ BreakpointManager initialized")
            logger.info(f"   ✅ BreakpointExecutor initialized")
        except Exception as e:
            logger.error(f"❌ Failed to initialize breakpoint components: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise
    
    config = ServerConfig(
        node_id='djinn-server',
        control_port=args.port + 1,
        data_port=args.port,
        gpu_indices=[args.gpu],
        registration_dtype=args.registration_dtype,
        registration_attention_implementation=args.registration_attention,
    )
    
    # Evaluation-only observer: no instrumentation on the ordinary request path.
    profile_path = os.environ.get('DJINN_RESIDENT_PROFILE_PATH')
    if profile_path:
        from .resident_profile import Observer
        Observer(profile_path).install()

    server = DjinnServer(config)
    
    # Configure tenant limits with CLI parameters
    from .tenant_resource_policy import TenantLimits
    server.tenant_resource_policy.configure_tenant('default', TenantLimits(
        max_vram_gb=args.max_vram_gb,
        max_concurrent_requests=args.max_concurrent,
        priority=1,
    ))
    
    # Start server
    success = await server.start()
    if not success:
        logger.error("❌ Failed to start server")
        sys.exit(1)
    
    logger.info(f"✅ Server running on {args.host}:{args.port}")
    logger.info("   Press Ctrl+C to stop")
    
    # Keep running
    try:
        while True:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        logger.info("\n🛑 Shutting down...")
        # Graceful shutdown: close server connections
        if server:
            await server.shutdown()
            logger.info("✅ Server connections closed")
    except Exception as e:
        logger.error(f"Server startup failed: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    logger.info("✅ Server stopped")


if __name__ == "__main__":
    asyncio.run(main())
