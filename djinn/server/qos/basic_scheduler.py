from __future__ import annotations

import asyncio
import contextvars
import logging
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Deque, Dict, Optional


logger = logging.getLogger(__name__)


class QoSClass(str, Enum):
    """Supported QoS classes ordered from highest to lowest priority."""

    REALTIME = "realtime"
    INTERACTIVE = "interactive"
    BATCH = "batch"

    @classmethod
    def from_string(cls, value: Optional[str]) -> Optional["QoSClass"]:
        if value is None:
            return None
        normalized = str(value).strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        return None


@dataclass
class ScheduledWork:
    """Container for queued execution work."""

    coro_factory: Callable[[], Awaitable[Any]]
    future: asyncio.Future
    metadata: Dict[str, Any] = field(default_factory=dict)
    enqueued_at: float = field(default_factory=time.monotonic)
    completion_safe: bool = False
    completion: Optional[asyncio.Future] = None
    task: Optional[asyncio.Task] = None
    started: bool = False
    execution_finished: bool = False
    cancel_requested: bool = False
    context: Optional[contextvars.Context] = None


class BasicQosScheduler:
    """
    Minimal QoS-aware scheduler.

    Provides priority ordering, soft per-class shares and a hard total
    concurrency bound. With opt-in aging, aged work wins at the next slot.
    
    Optional overload LIFO applies only before the aging threshold. Aging
    bounds overtaking at dispatch opportunities; it is not a wall-clock latency
    guarantee and cannot preempt a running model call.
    """

    def __init__(
        self,
        max_concurrency: int,
        class_shares: Optional[Dict[str, float]] = None,
        escalation_delay_ms: float = 800.0,
        overload_threshold_multiplier: float = 0.5,
        use_lifo_on_overload: bool = True,
        aging_enabled: Optional[bool] = None,
    ):
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")

        self.aging_enabled = (os.environ.get('DJINN_QOS_AGING_V1', '0') == '1'
                              if aging_enabled is None else bool(aging_enabled))
        self._max_concurrency = max_concurrency
        self._queues: Dict[QoSClass, Deque[ScheduledWork]] = {
            qos: deque() for qos in QoSClass
        }
        self._inflight_total = 0
        self._inflight_per_class: Dict[QoSClass, int] = {qos: 0 for qos in QoSClass}
        self._lock = asyncio.Lock()
        
        # Phase 3: LIFO parameters
        self.overload_threshold_multiplier = overload_threshold_multiplier
        self.use_lifo_on_overload = use_lifo_on_overload
        self._was_overloaded = False  # Track overload state transitions
        self.stats = {
            "lifo_switches": 0,
            "fifo_scheduled": 0,
            "lifo_scheduled": 0,
        }

        self._class_limits = self._compute_class_limits(max_concurrency, class_shares)
        self._escalation_delay_ms = max(0.0, float(escalation_delay_ms))
        logger.info(
            "BasicQoSScheduler initialized: total_slots=%d, limits=%s, "
            "overload_threshold=%d, lifo_enabled=%s",
            self._max_concurrency,
            {cls.value: limit for cls, limit in self._class_limits.items()},
            int(max_concurrency * overload_threshold_multiplier),
            use_lifo_on_overload,
        )

    @staticmethod
    def _compute_class_limits(
        max_concurrency: int, class_shares: Optional[Dict[str, float]]
    ) -> Dict[QoSClass, int]:
        """
        Convert share dictionary into concrete concurrency limits per QoS class.
        """
        if not class_shares:
            class_shares = {
                QoSClass.REALTIME.value: 0.3,
                QoSClass.INTERACTIVE.value: 0.5,
                QoSClass.BATCH.value: 0.2,
            }

        normalized: Dict[QoSClass, float] = {}
        for qos in QoSClass:
            normalized[qos] = max(
                0.0, float(class_shares.get(qos.value, 0.0))
            )

        total_weight = sum(normalized.values()) or 1.0
        limits: Dict[QoSClass, int] = {}
        assigned = 0
        for qos in QoSClass:
            weight = normalized[qos]
            limit = int(math.floor((weight / total_weight) * max_concurrency))
            limits[qos] = limit
            assigned += limit

        # Ensure at least one slot across classes by distributing the remainder
        idx = 0
        qos_order = list(QoSClass)
        while assigned < max_concurrency:
            qos = qos_order[idx % len(qos_order)]
            limits[qos] += 1
            assigned += 1
            idx += 1

        # Guarantee at least one realtime slot for latency-sensitive work
        if limits[QoSClass.REALTIME] == 0:
            limits[QoSClass.REALTIME] = 1

        return limits

    async def run(
        self,
        qos_class: QoSClass,
        coro_factory: Callable[[], Awaitable[Any]],
        metadata: Optional[Dict[str, Any]] = None,
        *, completion_safe: bool = False,
    ) -> Any:
        """
        Submit work for execution under the specified QoS class.
        
        Opt-in aging applies the same queue discipline to decode and other work.
        """
        metadata = metadata or {}
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        work = ScheduledWork(coro_factory=coro_factory, future=future, metadata=metadata,
            completion_safe=completion_safe,
            completion=loop.create_future() if completion_safe else None,
            context=contextvars.copy_context() if completion_safe else None)

        async with self._lock:
            # The legacy decode fast path is retained unless aging is enabled.
            # Both policies respect total-slot accounting.
            if (not self.aging_enabled and metadata.get('execution_phase') == 'decode'
                    and self._inflight_total < self._max_concurrency):
                self._inflight_total += 1
                self._inflight_per_class[qos_class] += 1
                self._start_work(qos_class, work)
            else:
                self._queues[qos_class].append(work)
                await self._maybe_dispatch_locked()

        if completion_safe:
            return await self._await_owned_work(qos_class, work)
        return await future

    def _start_work(self, qos_class, work):
        coroutine = self._execute_work(qos_class, work)
        if work.context is None:
            work.task = asyncio.create_task(coroutine)
        else:
            # Queued work may be dispatched by a previous request's finalizer.
            # Its execution must retain the submitting request's ContextVars.
            work.task = work.context.run(asyncio.create_task, coroutine)

    async def _cancel_owned_work(self, qos_class, work):
        """Remove queued work or cancel the started body exactly once."""
        async with self._lock:
            work.cancel_requested = True
            if work.task is None:
                self._queues[qos_class].remove(work)
                work.future.cancel()
                work.completion.set_result(None)
            elif work.started and not work.execution_finished:
                work.task.cancel()
            # A dispatched task that has not run must enter its finally block
            # to release the already charged QoS slot. It observes the flag at
            # entry; cancelling Task before its first instruction skips finally.

    async def _await_owned_work(self, qos_class, work):
        """Join the actual work and QoS cleanup, not only its response Future."""
        cancellation = None
        cancellation_task = None
        while not work.completion.done():
            try:
                await asyncio.shield(work.completion)
            except asyncio.CancelledError as exc:
                cancellation = exc
                if cancellation_task is None:
                    cancellation_task = asyncio.create_task(self._cancel_owned_work(qos_class, work))
        if cancellation_task is not None:
            while not cancellation_task.done():
                try:
                    await asyncio.shield(cancellation_task)
                except asyncio.CancelledError as exc:
                    cancellation = exc
            cancellation_task.result()
        error = None
        try:
            result = work.future.result()
        except BaseException as exc:
            error = exc
        # Completion is signaled after the slot finalizer, with no later await.
        # Also surface an unexpected finalizer failure rather than accepting an
        # already published successful response while QoS cleanup failed.
        if work.task is not None:
            work.task.result()
        if cancellation is not None:
            raise cancellation from error
        if error is not None:
            raise error
        return result

    async def _maybe_dispatch_locked(self) -> None:
        while self._inflight_total < self._max_concurrency:
            next_class = self._pick_next_class_locked()
            if not next_class:
                break

            queue = self._queues[next_class]
            if not queue:
                break  # Safety check: queue became empty between calls

            # Phase 3: Check for overload and use LIFO if needed
            is_overload = self._check_overload()
            
            # Aging takes precedence over locality. LIFO may reorder only
            # work that has not exhausted its bounded queue preference window.
            aged = (self.aging_enabled and
                    (time.monotonic() - queue[0].enqueued_at) * 1000.0 >= self._escalation_delay_ms)
            legacy_decode = (not self.aging_enabled and
                             queue[-1].metadata.get('execution_phase') == 'decode')
            if legacy_decode or (not aged and is_overload and self.use_lifo_on_overload):
                work = queue.pop()
                self.stats["lifo_scheduled"] += 1
            else:
                work = queue.popleft()
                self.stats["fifo_scheduled"] += 1

            self._inflight_total += 1
            self._inflight_per_class[next_class] += 1
            self._start_work(next_class, work)

    def _check_overload(self) -> bool:
        """
        Check if system is in overload state (Phase 3).
        
        Overload = total queued requests > overload_threshold_multiplier * max_concurrency
        
        Returns:
            True if overload detected, False otherwise
        """
        total_queued = sum(len(q) for q in self._queues.values())
        threshold = int(self._max_concurrency * self.overload_threshold_multiplier)
        
        is_overload = total_queued > threshold
        
        # Only increment counter on state transitions (not every check)
        if is_overload and not self._was_overloaded:
            self.stats["lifo_switches"] += 1
            logger.info(
                f"Scheduler entered overload state (queued={total_queued} > threshold={threshold}). "
                f"Switching to LIFO."
            )
        elif not is_overload and self._was_overloaded:
            logger.info(f"Scheduler exited overload state. Switching back to FIFO.")
        
        self._was_overloaded = is_overload
        return is_overload
    
    def _pick_next_class_locked(self) -> Optional[QoSClass]:
        now = time.monotonic()
        
        # At each available-slot boundary, oldest aged work wins globally.
        # This bounds overtaking, not execution time: running work is not
        # preempted. Class limits remain soft work-conserving shares.
        heads = [(queue[0].enqueued_at, qos) for qos, queue in self._queues.items()
                 if queue]
        if self.aging_enabled and heads:
            oldest, qos = min(heads, key=lambda item: item[0])
            if (now - oldest) * 1000.0 >= self._escalation_delay_ms:
                return qos

        if not self.aging_enabled:
            for qos in QoSClass:
                queue = self._queues[qos]
                for work in queue:
                    if work.metadata.get('execution_phase') == 'decode':
                        queue.remove(work)
                        queue.appendleft(work)
                        return qos

        # Fall back to existing priority logic
        for qos in QoSClass:
            queue = self._queues[qos]
            if not queue:
                continue
            work = queue[0]
            wait_ms = (now - work.enqueued_at) * 1000.0
            if self._inflight_per_class[qos] < self._class_limits[qos]:
                return qos
            if (
                wait_ms >= self._escalation_delay_ms
                and self._inflight_total < self._max_concurrency
            ):
                logger.debug(
                    "QoS[%s] escalation triggered after %.1fms wait",
                    qos.value,
                    wait_ms,
                )
                return qos
        # If all classes hit their per-class limits but we still have capacity,
        # relax per-class limit and schedule highest priority waiting request.
        if self._inflight_total < self._max_concurrency:
            for qos in QoSClass:
                if self._queues[qos]:
                    return qos
        return None

    async def _execute_work(self, qos_class: QoSClass, work: ScheduledWork) -> None:
        execution_start = None
        queue_latency_ms = 0.0
        work.started = True
        try:
            if work.cancel_requested or work.future.cancelled():
                raise asyncio.CancelledError()
            queue_latency_ms = (time.monotonic() - work.enqueued_at) * 1000.0
            logger.debug(
                "QoS[%s] starting request_id=%s queue_latency=%.1fms",
                qos_class.value,
                work.metadata.get('request_id'),
                queue_latency_ms,
            )
            # PHASE 1.5 FIX: Store queue latency in request dict if available
            request_ref = work.metadata.get('_request_ref')
            if request_ref is not None:
                request_ref['_scheduler_queue_latency_ms'] = queue_latency_ms
                request_ref['_queue_latency_ms'] = queue_latency_ms
            # Also store in metadata for logging
            work.metadata['_queue_latency_ms'] = queue_latency_ms
            execution_start = time.monotonic()
            result = await work.coro_factory()
            # PHASE 1.5 FIX: Ensure queue latency is in result metrics if it's a dict
            if isinstance(result, dict) and 'metrics' in result:
                metrics = result['metrics']
                metrics['scheduler_queue_latency_ms'] = queue_latency_ms
                # Dispatch precedes GPU admission. These waits are disjoint;
                # replacing the latter with the former hid seconds of queueing.
                metrics['queue_latency_ms'] = (
                    queue_latency_ms + metrics.get('gpu_guard_queue_latency_ms', 0.0)
                )
            if not work.future.cancelled():
                work.future.set_result(result)
        except asyncio.CancelledError as exc:
            if not work.completion_safe:
                raise
            if not work.future.done():
                work.future.set_exception(exc)
        except Exception as exc:
            if not work.future.cancelled():
                work.future.set_exception(exc)
        finally:
            work.execution_finished = True
            total_latency_ms = (time.monotonic() - work.enqueued_at) * 1000.0
            execution_time_ms = (time.monotonic() - execution_start) * 1000.0 if execution_start else 0.0
            logger.info(
                "QoS[%s] completed request_id=%s total_latency=%.1fms "
                "(queue=%.1fms, execution=%.1fms)",
                qos_class.value,
                work.metadata.get('request_id'),
                total_latency_ms,
                queue_latency_ms,
                execution_time_ms,
            )
            try:
                async with self._lock:
                    self._inflight_total = max(0, self._inflight_total - 1)
                    self._inflight_per_class[qos_class] = max(
                        0, self._inflight_per_class[qos_class] - 1
                    )
                    await self._maybe_dispatch_locked()
            finally:
                if work.completion is not None and not work.completion.done():
                    work.completion.set_result(None)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get scheduler statistics (Phase 3)."""
        return {
            **self.stats,
            "inflight_total": self._inflight_total,
            "inflight_per_class": dict(self._inflight_per_class),
            "queued_per_class": {qos.value: len(q) for qos, q in self._queues.items()},
            "max_concurrency": self._max_concurrency,
        }
