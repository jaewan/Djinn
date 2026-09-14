"""
Agent Phase Handler: Handles IO_WAIT and COMPUTE phases for reasoning agents.

This is the current Djinn phase handler, extracted into a pluggable interface.
It implements the semantic scheduler logic for agent workflows:
- IO_WAIT: Agent entering tool execution → park private state on the worker host
- COMPUTE: Agent resuming computation → restore private state to the device

Known KV state still uses ``KVSessionManager`` as a specialization.  Explicit
``djinn.persist`` state is moved synchronously in a worker thread so an
acknowledged phase response describes completed placement rather than a task
that was merely scheduled.
"""

import asyncio
import logging
from typing import Dict, Any, List
import time

from djinn.interfaces import PhaseHandler

logger = logging.getLogger(__name__)


def _handle_task_exception(task: asyncio.Task, task_name: str) -> None:
    """Log exceptions from fire-and-forget tasks."""
    try:
        exc = task.exception()
        if exc is not None:
            logger.error(f"Background task '{task_name}' failed: {exc}", exc_info=exc)
    except (asyncio.CancelledError, asyncio.InvalidStateError):
        pass


class AgentPhaseHandler(PhaseHandler):
    """
    Phase handler for reasoning agent workloads (ReAct, CoT, etc.).
    
    Handles two phases:
    - IO_WAIT: Long-latency I/O (tool execution, DB queries)
    - COMPUTE: GPU computation (generation, reasoning)
    
    Implements the semantic scheduler policy:
    1. On IO_WAIT: Immediately evict KV cache, schedule proactive prefetch
    2. On COMPUTE: Restore KV cache and prepare for inference
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize agent phase handler.
        
        Args:
            config: Configuration dict with:
                - prefetch_margin_ms: safety margin for prefetch timing (default: 100ms - balanced)
                - max_swapped_sessions: max concurrent swapped sessions
        """
        self.config = config or {}
        # Balanced margin: 100ms (reduced from 150ms for faster prefetch)
        # Gives restore operation enough time without being too aggressive
        self.prefetch_margin_ms = self.config.get('prefetch_margin_ms', 100)
        logger.info(f"AgentPhaseHandler initialized (prefetch_margin_ms={self.prefetch_margin_ms})")
    
    async def on_phase_signal(
        self,
        session_id: str,
        phase: str,
        hints: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Handle phase signal for agent."""
        phase = phase.upper()
        
        if phase == 'IO_WAIT':
            return await self._handle_io_wait(session_id, hints)
        elif phase == 'COMPUTE':
            return await self._handle_compute(session_id, hints)
        else:
            return {
                'status': 'error',
                'message': f'Unknown phase: {phase}',
                'phase': phase,
                'session_id': session_id[:12]
            }
    
    def supported_phases(self) -> List[str]:
        """Return supported phases."""
        return ['IO_WAIT', 'COMPUTE']
    
    async def _handle_io_wait(
        self,
        session_id: str,
        hints: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Handle IO_WAIT phase: agent entering I/O-bound operation.
        
        Strategy:
        1. Schedule the existing specialized KV eviction path.
        2. Park explicitly persisted state and await completed placement.
        3. If estimated_resume_ms is provided, schedule KV prefetch.
        
        This enables parking lot solution: GPU freed during tool execution,
        pre-fetches before agent resumes.
        """
        try:
            from djinn.server.multi_tenant.kv_session_manager import get_kv_session_manager
            from djinn.server.memory_metrics import get_metrics
            from djinn.server.persistent_state_store import get_persistent_state_store

            store = get_persistent_state_store()
            if not await asyncio.to_thread(store.renew_session_lease, session_id):
                return {
                    'status': 'error',
                    'phase': 'IO_WAIT',
                    'session_id': session_id[:12],
                    'action': 'lease_expired',
                    'message': 'session lease is missing or expired',
                }
            
            # Record signal
            metrics = get_metrics()
            metrics.record_semantic_signal('IO_WAIT')
            
            # Complete KV eviction before acknowledging IO_WAIT.  A fence or
            # cross-worker move immediately following the acknowledgement must
            # never race a fire-and-forget placement transition.
            kv_manager = get_kv_session_manager()
            kv_action = "no_kv_state"
            if kv_manager:
                evicted_bytes = await kv_manager.evict_kv_to_host(session_id)
                logger.info(f"IO_WAIT signal: completed eviction for {session_id[:12]}")
                kv_action = "evicted" if evicted_bytes else "no_resident_kv"
                
                # If client provided estimated resume time, schedule proactive prefetch
                estimated_resume_ms = hints.get('estimated_resume_ms')
                if estimated_resume_ms and estimated_resume_ms > 0:
                    restore_delay_ms = max(0, estimated_resume_ms - self.prefetch_margin_ms)
                    prefetch_task = asyncio.create_task(
                        self._schedule_prefetch(session_id, restore_delay_ms, kv_manager)
                    )
                    prefetch_task.add_done_callback(lambda t: _handle_task_exception(t, f"prefetch:{session_id[:12]}"))
                    logger.debug(f"Prefetch scheduled for {session_id[:12]}: "
                               f"delay={restore_delay_ms}ms (estimated_resume={estimated_resume_ms}ms)")

            persistent_result = await asyncio.to_thread(
                store.park_session,
                session_id,
            )
            if persistent_result["failed_states"]:
                return {
                    'status': 'error',
                    'phase': 'IO_WAIT',
                    'session_id': session_id[:12],
                    'action': 'park_failed',
                    'kv_action': kv_action,
                    'persistent_state': persistent_result,
                    'message': 'one or more persistent states could not be parked',
                }

            action = (
                'parked'
                if persistent_result["moved_states"]
                else kv_action
            )
            
            return {
                'status': 'ok',
                'phase': 'IO_WAIT',
                'session_id': session_id[:12],
                'action': action,
                'kv_action': kv_action,
                'persistent_state': persistent_result,
            }
        
        except Exception as e:
            logger.error(f"Error handling IO_WAIT for {session_id}: {e}", exc_info=True)
            return {
                'status': 'error',
                'phase': 'IO_WAIT',
                'session_id': session_id[:12],
                'message': str(e)
            }
    
    async def _handle_compute(
        self,
        session_id: str,
        hints: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Handle COMPUTE phase: agent resuming GPU computation.
        
        Strategy:
        1. Restore explicitly persisted state and await completed placement.
        2. Check whether specialized KV prefetch is already in progress.
        3. Otherwise schedule the existing KV restore path.
        
        This ensures KV is ready for the next generation step.
        """
        try:
            from djinn.server.multi_tenant.kv_session_manager import get_kv_session_manager
            from djinn.server.memory_metrics import get_metrics
            from djinn.server.persistent_state_store import get_persistent_state_store

            store = get_persistent_state_store()
            if not await asyncio.to_thread(store.renew_session_lease, session_id):
                return {
                    'status': 'error',
                    'phase': 'COMPUTE',
                    'session_id': session_id[:12],
                    'action': 'lease_expired',
                    'message': 'session lease is missing or expired',
                }
            
            # Record signal
            metrics = get_metrics()
            metrics.record_semantic_signal('COMPUTE')
            
            # Persistent tensors allocate HBM just like KV restore.  Take the
            # same process-wide GPU guard and reserve the exact parked bytes
            # before the first allocation so a refusal is effect-free.
            from djinn.server.gpu_reservation import (
                GpuReservationRejected,
                get_gpu_reservation_controller,
            )
            from djinn.server.gpu_serialization import gpu_execution_guard

            try:
                async with gpu_execution_guard():
                    parked_bytes = await asyncio.to_thread(
                        store.get_parked_size_bytes,
                        session_id,
                    )
                    controller = get_gpu_reservation_controller()
                    with controller.reservation(
                        phase="persistent_restore",
                        required_bytes=parked_bytes,
                    ):
                        persistent_result = await asyncio.to_thread(
                            store.restore_session,
                            session_id,
                        )
            except GpuReservationRejected as restore_exc:
                response = restore_exc.response()
                response.update({
                    'phase': 'COMPUTE',
                    'session_id': session_id[:12],
                    'action': 'persistent_restore_rejected',
                })
                return response
            if persistent_result["failed_states"]:
                return {
                    'status': 'error',
                    'phase': 'COMPUTE',
                    'session_id': session_id[:12],
                    'action': 'restore_failed',
                    'persistent_state': persistent_result,
                    'message': 'one or more persistent states could not be restored',
                }

            kv_manager = get_kv_session_manager()
            kv_action = "no_kv_state"
            if kv_manager:
                # restore_kv_from_host is serialized by the manager. If a
                # proactive prefetch is in flight, this awaits that transition
                # and then observes an already-resident cache; otherwise it
                # performs the restore itself.
                try:
                    restored_bytes = await kv_manager.restore_kv_from_host(session_id)
                except Exception as restore_exc:
                    from djinn.server.gpu_reservation import GpuReservationRejected

                    if isinstance(restore_exc, GpuReservationRejected):
                        response = restore_exc.response()
                        response.update({
                            'phase': 'COMPUTE',
                            'session_id': session_id[:12],
                            'action': 'restore_rejected',
                        })
                        return response
                    return {
                        'status': 'error',
                        'code': 'KV_RESTORE_FAILED',
                        'reason': 'kv_restore_failed',
                        'phase': 'COMPUTE',
                        'session_id': session_id[:12],
                        'action': 'restore_failed',
                        'message': str(restore_exc),
                    }
                logger.info(f"COMPUTE signal: completed restore for {session_id[:12]}")
                if restored_bytes:
                    kv_action = "restored"
                else:
                    # Not "already_resident_or_empty": that names two opposite
                    # outcomes -- KV still on the device, which is a reuse, and
                    # no KV at all, which means the session lost its state. A
                    # caller deciding whether a turn reused state cannot act on
                    # the ambiguous label, and defaulting it either way turns a
                    # lost session into evidence, or a real reuse into a miss.
                    kv_action = {"resident": "already_resident",
                                 "absent": "no_kv_state",
                                 "swapped": "swapped_not_restored"}.get(
                        kv_manager.session_residency(session_id), "kv_state_unknown")

            action = (
                'restored'
                if persistent_result["moved_states"]
                else kv_action
            )
            
            return {
                'status': 'ok',
                'phase': 'COMPUTE',
                'session_id': session_id[:12],
                'action': action,
                'kv_action': kv_action,
                'persistent_state': persistent_result,
            }
        
        except Exception as e:
            logger.error(f"Error handling COMPUTE for {session_id}: {e}", exc_info=True)
            return {
                'status': 'error',
                'code': 'REMOTE_EXECUTION_ERROR',
                'phase': 'COMPUTE',
                'session_id': session_id[:12],
                'message': str(e)
            }
    
    async def _schedule_prefetch(
        self,
        session_id: str,
        delay_ms: int,
        kv_manager: Any
    ) -> None:
        """Schedule proactive KV restore ahead of expected compute resumption."""
        try:
            # Mark prefetch as in progress
            await kv_manager.set_prefetch_in_progress(session_id, True)
            
            # Wait for the specified delay
            await asyncio.sleep(delay_ms / 1000.0)
            
            # Perform restoration
            start_time = time.perf_counter()
            await kv_manager.restore_kv_from_host(session_id)
            latency_ms = (time.perf_counter() - start_time) * 1000
            
            logger.debug(f"✅ Prefetch completed: {session_id[:12]} (scheduled {delay_ms}ms ahead) "
                        f"restore_latency={latency_ms:.1f}ms")
            
            # Record metrics
            from djinn.server.memory_metrics import get_metrics
            metrics = get_metrics()
            metrics.record_semantic_prefetch(latency_ms)
            
            # Clear the prefetch_in_progress flag
            await kv_manager.set_prefetch_in_progress(session_id, False)
        
        except Exception as e:
            logger.error(f"Scheduled prefetch error for {session_id[:12]}: {e}", exc_info=True)
            # Ensure flag is cleared even on error
            try:
                await kv_manager.set_prefetch_in_progress(session_id, False)
            except Exception:
                pass
