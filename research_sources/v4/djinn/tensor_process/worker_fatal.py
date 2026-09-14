"""Supervisor-visible terminal state for an unsafe receiver worker epoch."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import threading


class WorkerFatalError(RuntimeError):
    pass


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class WorkerDeathNotice:
    worker_epoch: str
    incident_id: str
    reason: str
    domain_digest: str
    retained_logical_bytes: int
    retained_records: int
    notice_digest: str


@dataclass(frozen=True)
class WorkerExitReconciliation:
    dead_worker_epoch: str
    replacement_worker_epoch: str
    incident_id: str
    notice_digest: str


class WorkerEpochFatalController:
    """Trip once, refuse recovery in-process, reconcile only after process exit.

    This object intentionally never releases quarantined CUDA storage. The OS
    and CUDA driver reclaim that storage when the worker process exits; an
    external supervisor then confirms a distinct replacement epoch.
    """

    def __init__(self, *, worker_epoch: str) -> None:
        if type(worker_epoch) is not str or not worker_epoch:
            raise WorkerFatalError("worker epoch is required")
        self.worker_epoch = worker_epoch
        self._lock = threading.RLock()
        self._state = "LIVE"
        self._notice: WorkerDeathNotice | None = None
        self._reconciliation: WorkerExitReconciliation | None = None

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def assert_live(self) -> None:
        with self._lock:
            if self._state != "LIVE":
                raise WorkerFatalError(
                    f"worker epoch is not executable: {self._state}"
                )

    def trip(
        self, *, reason: str, domain_digest: str,
        retained_logical_bytes: int, retained_records: int,
    ) -> WorkerDeathNotice:
        if type(reason) is not str or not reason:
            raise WorkerFatalError("worker-fatal reason is required")
        if type(domain_digest) is not str or len(domain_digest) != 64:
            raise WorkerFatalError("worker-fatal domain digest is invalid")
        if (
            type(retained_logical_bytes) is not int
            or retained_logical_bytes < 0
            or type(retained_records) is not int or retained_records <= 0
        ):
            raise WorkerFatalError("worker-fatal retained inventory is invalid")
        with self._lock:
            if self._notice is not None:
                return self._notice
            body = {
                "worker_epoch": self.worker_epoch,
                "reason": reason,
                "domain_digest": domain_digest,
                "retained_logical_bytes": retained_logical_bytes,
                "retained_records": retained_records,
            }
            incident_id = _digest({"incident": body})
            notice = WorkerDeathNotice(
                worker_epoch=self.worker_epoch,
                incident_id=incident_id,
                reason=reason,
                domain_digest=domain_digest,
                retained_logical_bytes=retained_logical_bytes,
                retained_records=retained_records,
                notice_digest=_digest({"notice": body, "incident_id": incident_id}),
            )
            self._notice = notice
            self._state = "FATAL_EXIT_REQUIRED"
            return notice

    def death_notice(self) -> WorkerDeathNotice:
        with self._lock:
            if self._notice is None:
                raise WorkerFatalError("live worker has no death notice")
            return self._notice

    def error_payload(self) -> dict[str, object]:
        """Return the typed wire-safe signal consumed by WorkerSupervisor."""

        notice = self.death_notice()
        return {
            "status": "error",
            "code": "WORKER_FATAL_EXIT_REQUIRED",
            "reason": notice.reason,
            "worker_process_epoch": notice.worker_epoch,
            "incident_id": notice.incident_id,
            "notice_digest": notice.notice_digest,
            "retained_logical_bytes": notice.retained_logical_bytes,
            "retained_records": notice.retained_records,
        }

    def confirm_process_exit(
        self, *, dead_worker_epoch: str, replacement_worker_epoch: str,
    ) -> WorkerExitReconciliation:
        with self._lock:
            if self._state == "RECONCILED":
                assert self._reconciliation is not None
                if (
                    dead_worker_epoch != self.worker_epoch
                    or replacement_worker_epoch
                    != self._reconciliation.replacement_worker_epoch
                ):
                    raise WorkerFatalError("worker reconciliation identity changed")
                return self._reconciliation
            if self._state != "FATAL_EXIT_REQUIRED" or self._notice is None:
                raise WorkerFatalError("worker epoch is not awaiting process exit")
            if dead_worker_epoch != self.worker_epoch:
                raise WorkerFatalError("supervisor confirmed another worker epoch")
            if (
                type(replacement_worker_epoch) is not str
                or not replacement_worker_epoch
                or replacement_worker_epoch == self.worker_epoch
            ):
                raise WorkerFatalError("replacement worker epoch must be distinct")
            reconciliation = WorkerExitReconciliation(
                dead_worker_epoch=self.worker_epoch,
                replacement_worker_epoch=replacement_worker_epoch,
                incident_id=self._notice.incident_id,
                notice_digest=self._notice.notice_digest,
            )
            self._reconciliation = reconciliation
            self._state = "RECONCILED"
            return reconciliation

    def inventory(self) -> dict[str, object]:
        with self._lock:
            return {
                "worker_epoch": self.worker_epoch,
                "state": self._state,
                "notice": self._notice,
                "reconciliation": self._reconciliation,
            }


__all__ = [
    "WorkerDeathNotice", "WorkerEpochFatalController", "WorkerExitReconciliation",
    "WorkerFatalError",
]
