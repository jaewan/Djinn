"""Validated coordinator-local worker admission limits for protocol v1."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkerAdmissionPolicy:
    """Bound active and waiting executions independently for every worker.

    Queue timeouts are relative client budgets.  The coordinator converts them to
    its monotonic clock exactly once when it accepts an execution.
    """

    max_active_executions_per_worker: int = 1024
    max_queued_executions_per_worker: int = 1024
    default_queue_timeout_ms: int = 30_000
    max_queue_timeout_ms: int = 300_000

    def __post_init__(self) -> None:
        self._require_positive(
            "max_active_executions_per_worker",
            self.max_active_executions_per_worker,
        )
        self._require_nonnegative(
            "max_queued_executions_per_worker",
            self.max_queued_executions_per_worker,
        )
        self._require_nonnegative(
            "default_queue_timeout_ms", self.default_queue_timeout_ms
        )
        self._require_positive("max_queue_timeout_ms", self.max_queue_timeout_ms)
        if self.default_queue_timeout_ms > self.max_queue_timeout_ms:
            raise ValueError(
                "default_queue_timeout_ms cannot exceed max_queue_timeout_ms"
            )

    @staticmethod
    def _require_positive(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("%s must be a positive integer" % name)

    @staticmethod
    def _require_nonnegative(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("%s must be a nonnegative integer" % name)
