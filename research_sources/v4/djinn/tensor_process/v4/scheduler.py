"""Worker-local fair ready queue; it never holds its lock while executing."""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
import threading
from typing import Any, Callable
from .contract import ProgramPlan

class SchedulerError(RuntimeError): pass

@dataclass
class ReadyRequest:
    process_id: str
    plan: ProgramPlan
    execute: Callable[[], Any]

class ReadyQueueExecutor:
    """FIFO per process plus deficit round robin across processes."""
    def __init__(self, *, streams: int = 4) -> None:
        if type(streams) is not int or streams < 1: raise ValueError("streams must be positive")
        self.streams = streams
        self._queues: dict[tuple[str, str, str, str, str], dict[str, deque[ReadyRequest]]] = defaultdict(lambda: defaultdict(deque))
        self._order: dict[tuple[str, str, str, str, str], deque[str]] = defaultdict(deque)
        self._inflight: set[str] = set()
        self._lock = threading.RLock()

    def enqueue(self, request: ReadyRequest) -> None:
        if not callable(request.execute): raise SchedulerError("ready request needs an execution callback")
        key = request.plan.scheduler_key
        with self._lock:
            queue = self._queues[key][request.process_id]
            if not queue: self._order[key].append(request.process_id)
            queue.append(request)

    def pop(self, key: tuple[str, str, str, str, str]) -> ReadyRequest | None:
        with self._lock:
            order = self._order[key]
            for _ in range(len(order)):
                process_id = order.popleft()
                queue = self._queues[key][process_id]
                if not queue: continue
                # serialise one process without a global compute-duration lock.
                if process_id in self._inflight:
                    order.append(process_id)
                    continue
                request = queue.popleft()
                if queue: order.append(process_id)
                self._inflight.add(process_id)
                return request
            return None

    def run_one(self, key: tuple[str, str, str, str, str]) -> Any | None:
        request = self.pop(key)
        if request is None: return None
        try:
            return request.execute()
        finally:
            with self._lock: self._inflight.remove(request.process_id)

    def pending(self, key: tuple[str, str, str, str, str]) -> int:
        with self._lock: return sum(len(queue) for queue in self._queues[key].values())
