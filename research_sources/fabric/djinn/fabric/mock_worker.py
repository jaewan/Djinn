"""Deterministic worker adapter and CPU-only reference mock."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any, Dict, List, Optional, Protocol, Tuple

from .resource_report import WorkerResourceReport


class WorkerFenceError(RuntimeError):
    """A worker rejected authority from a non-current epoch."""


class WorkerAdapter(Protocol):
    """Boundary a future, reviewed runtime adapter must implement."""

    worker_id: str

    def fence(self, session_id: str, epoch: int) -> None:
        ...

    def register(self, session_id: str, epoch: int, model_manifest_digest: str) -> None:
        ...

    def execute(self, session_id: str, epoch: int, execution_id: str, value: Any) -> None:
        ...

    def complete(self, session_id: str, epoch: int, execution_id: str) -> Any:
        ...

    def cancel(self, session_id: str, epoch: int, execution_id: str) -> None:
        ...

    def park(self, session_id: str, epoch: int) -> None:
        ...

    def restore(self, session_id: str, epoch: int) -> None:
        ...

    def close(self, session_id: str, epoch: int) -> None:
        ...

    def resource_report(self) -> WorkerResourceReport:
        ...


class MockWorker:
    """A deterministic worker that records externally visible effects.

    It performs no GPU work.  ``execute`` queues an effect and ``complete`` deterministically
    materializes ``{"worker_id": ..., "value": ...}``.  Every operation checks the latest
    coordinator fence before changing worker state.
    """

    def __init__(self, worker_id: str):
        self.worker_id = worker_id
        self.epochs: Dict[str, int] = {}
        self.pending: Dict[Tuple[str, str], Tuple[int, Any]] = {}
        self.effects: Counter = Counter()
        self.events: List[Dict[str, Any]] = []
        self._resource_report: Optional[WorkerResourceReport] = None

    def install_resource_report(self, report: WorkerResourceReport) -> None:
        """Install the latest deterministic sample exposed through the adapter boundary."""

        if not isinstance(report, WorkerResourceReport):
            raise TypeError("report must be a WorkerResourceReport")
        if report.worker_id != self.worker_id:
            raise ValueError("resource report worker ID does not match mock worker")
        self._resource_report = report

    def resource_report(self) -> WorkerResourceReport:
        if self._resource_report is None:
            raise RuntimeError("mock worker has no installed resource report")
        return self._resource_report

    def _require_epoch(self, session_id: str, epoch: int) -> None:
        current = self.epochs.get(session_id)
        if current != epoch:
            raise WorkerFenceError(
                "worker %s rejects %s epoch %s; current epoch is %s"
                % (self.worker_id, session_id, epoch, current)
            )

    def _record(self, event: str, session_id: str, epoch: int, **fields: Any) -> None:
        self.effects[event] += 1
        entry = {"event": event, "session_id": session_id, "epoch": epoch}
        entry.update(fields)
        self.events.append(entry)

    def fence(self, session_id: str, epoch: int) -> None:
        current = self.epochs.get(session_id, 0)
        if epoch < current:
            raise WorkerFenceError(
                "worker %s cannot lower %s from epoch %s to %s"
                % (self.worker_id, session_id, current, epoch)
            )
        if epoch > current:
            self.epochs[session_id] = epoch
            self._record("fence", session_id, epoch)

    def register(self, session_id: str, epoch: int, model_manifest_digest: str) -> None:
        self._require_epoch(session_id, epoch)
        self._record("register", session_id, epoch, model_manifest_digest=model_manifest_digest)

    def execute(self, session_id: str, epoch: int, execution_id: str, value: Any) -> None:
        self._require_epoch(session_id, epoch)
        key = (session_id, execution_id)
        if key in self.pending:
            raise RuntimeError("execution already pending: %s" % execution_id)
        self.pending[key] = (epoch, deepcopy(value))
        self._record("execute", session_id, epoch, execution_id=execution_id)

    def complete(self, session_id: str, epoch: int, execution_id: str) -> Any:
        self._require_epoch(session_id, epoch)
        key = (session_id, execution_id)
        pending_epoch, value = self.pending[key]
        if pending_epoch != epoch:
            raise WorkerFenceError("pending execution belongs to a stale epoch")
        self.pending.pop(key)
        self._record("complete", session_id, epoch, execution_id=execution_id)
        return {"worker_id": self.worker_id, "value": deepcopy(value)}

    def cancel(self, session_id: str, epoch: int, execution_id: str) -> None:
        self._require_epoch(session_id, epoch)
        key = (session_id, execution_id)
        pending_epoch, _ = self.pending[key]
        if pending_epoch != epoch:
            raise WorkerFenceError("pending execution belongs to a stale epoch")
        self.pending.pop(key)
        self._record("cancel", session_id, epoch, execution_id=execution_id)

    def park(self, session_id: str, epoch: int) -> None:
        self._require_epoch(session_id, epoch)
        self._record("park", session_id, epoch)

    def restore(self, session_id: str, epoch: int) -> None:
        self._require_epoch(session_id, epoch)
        self._record("restore", session_id, epoch)

    def close(self, session_id: str, epoch: int) -> None:
        self._require_epoch(session_id, epoch)
        for key in [key for key in self.pending if key[0] == session_id]:
            self.pending.pop(key)
        self._record("close", session_id, epoch)
