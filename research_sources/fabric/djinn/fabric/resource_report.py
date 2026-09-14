"""Validated, bounded worker resource reports for CPU/mock placement inputs."""

from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

from .model_manifest import ModelManifestRegistry


RESOURCE_REPORT_SCHEMA = "djinn.worker_resource_report.v1"
MAX_RESOURCE_VALUE = (1 << 63) - 1
MAX_RESOURCE_IDENTIFIER_BYTES = 256

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")


class ResourceReportValidationError(ValueError):
    """A resource report violates the bounded v1 accounting contract."""


class StaleResourceReportError(RuntimeError):
    """A report is older than the retained worker epoch/generation."""


class ResourceReportConflictError(RuntimeError):
    """One worker epoch/generation names two different reports."""


@dataclass(frozen=True)
class MemoryAccounting:
    """One exact, disjoint partition of a physical or configured memory pool."""

    total_bytes: int
    free_bytes: int
    reserved_bytes: int
    allocated_bytes: int
    reclaimable_bytes: int
    in_flight_bytes: int
    external_bytes: int

    def __post_init__(self) -> None:
        values = (
            self.total_bytes,
            self.free_bytes,
            self.reserved_bytes,
            self.allocated_bytes,
            self.reclaimable_bytes,
            self.in_flight_bytes,
            self.external_bytes,
        )
        for name, value in zip(
            (
                "total_bytes",
                "free_bytes",
                "reserved_bytes",
                "allocated_bytes",
                "reclaimable_bytes",
                "in_flight_bytes",
                "external_bytes",
            ),
            values,
        ):
            _require_counter(value, name)
        accounted = sum(values[1:])
        if accounted != self.total_bytes:
            raise ResourceReportValidationError(
                "memory accounting must satisfy total = free + reserved + allocated + "
                "reclaimable + in_flight + external"
            )


@dataclass(frozen=True)
class QueueAccounting:
    active_executions: int
    queued_executions: int
    max_active_executions: int
    max_queued_executions: int
    active_transfers: int

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            _require_counter(value, name)
        if self.active_executions > self.max_active_executions:
            raise ResourceReportValidationError(
                "active executions exceed the reported worker limit"
            )
        if self.queued_executions > self.max_queued_executions:
            raise ResourceReportValidationError(
                "queued executions exceed the reported worker limit"
            )


@dataclass(frozen=True)
class ResidentModel:
    manifest_digest: str
    hbm_bytes: int
    hbm_reclaimable_bytes: int = 0
    pinned_host_bytes: int = 0
    pinned_host_reclaimable_bytes: int = 0

    def __post_init__(self) -> None:
        _require_digest(self.manifest_digest, "manifest_digest")
        _validate_inventory_bytes(self)
        if self.hbm_bytes + self.pinned_host_bytes == 0:
            raise ResourceReportValidationError(
                "resident model must occupy HBM or pinned-host bytes"
            )


@dataclass(frozen=True)
class PrivateState:
    session_id: str
    state_id: str
    session_epoch: int
    hbm_bytes: int
    hbm_reclaimable_bytes: int = 0
    pinned_host_bytes: int = 0
    pinned_host_reclaimable_bytes: int = 0
    reconstructible: bool = False

    def __post_init__(self) -> None:
        _require_identifier(self.session_id, "session_id")
        _require_identifier(self.state_id, "state_id")
        _require_positive(self.session_epoch, "session_epoch")
        _validate_inventory_bytes(self)
        if self.hbm_bytes + self.pinned_host_bytes == 0:
            raise ResourceReportValidationError(
                "private state must occupy HBM or pinned-host bytes"
            )
        if not isinstance(self.reconstructible, bool):
            raise ResourceReportValidationError("reconstructible must be a boolean")


@dataclass(frozen=True)
class WorkerResourceReport:
    """One immutable worker sample; ordering is canonicalized for deterministic equality."""

    worker_id: str
    worker_epoch: int
    generation: int
    hbm: MemoryAccounting
    pinned_host: MemoryAccounting
    queues: QueueAccounting
    resident_models: Tuple[ResidentModel, ...] = ()
    private_states: Tuple[PrivateState, ...] = ()
    schema: str = RESOURCE_REPORT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != RESOURCE_REPORT_SCHEMA:
            raise ResourceReportValidationError("unsupported resource report schema")
        _require_identifier(self.worker_id, "worker_id")
        _require_positive(self.worker_epoch, "worker_epoch")
        _require_positive(self.generation, "generation")
        if not isinstance(self.hbm, MemoryAccounting):
            raise ResourceReportValidationError("hbm must be MemoryAccounting")
        if not isinstance(self.pinned_host, MemoryAccounting):
            raise ResourceReportValidationError("pinned_host must be MemoryAccounting")
        if not isinstance(self.queues, QueueAccounting):
            raise ResourceReportValidationError("queues must be QueueAccounting")
        if not isinstance(self.resident_models, tuple):
            raise ResourceReportValidationError("resident_models must be an immutable tuple")
        if not isinstance(self.private_states, tuple):
            raise ResourceReportValidationError("private_states must be an immutable tuple")
        if not all(isinstance(item, ResidentModel) for item in self.resident_models):
            raise ResourceReportValidationError("every resident model must be a ResidentModel")
        if not all(isinstance(item, PrivateState) for item in self.private_states):
            raise ResourceReportValidationError("every private state must be a PrivateState")

        model_digests = [item.manifest_digest for item in self.resident_models]
        if len(model_digests) != len(set(model_digests)):
            raise ResourceReportValidationError("resident model digests must be unique")
        state_keys = [(item.session_id, item.state_id) for item in self.private_states]
        if len(state_keys) != len(set(state_keys)):
            raise ResourceReportValidationError(
                "private state session/state keys must be unique"
            )

        object.__setattr__(
            self,
            "resident_models",
            tuple(sorted(self.resident_models, key=lambda item: item.manifest_digest)),
        )
        object.__setattr__(
            self,
            "private_states",
            tuple(
                sorted(
                    self.private_states,
                    key=lambda item: (item.session_id, item.state_id),
                )
            ),
        )
        self._validate_inventory_attribution()

    def _validate_inventory_attribution(self) -> None:
        inventory = self.resident_models + self.private_states
        hbm_reclaimable = sum(item.hbm_reclaimable_bytes for item in inventory)
        hbm_allocated = sum(
            item.hbm_bytes - item.hbm_reclaimable_bytes for item in inventory
        )
        host_reclaimable = sum(
            item.pinned_host_reclaimable_bytes for item in inventory
        )
        host_allocated = sum(
            item.pinned_host_bytes - item.pinned_host_reclaimable_bytes
            for item in inventory
        )
        if hbm_reclaimable > self.hbm.reclaimable_bytes:
            raise ResourceReportValidationError(
                "inventory reclaimable HBM exceeds worker reclaimable HBM"
            )
        if hbm_allocated > self.hbm.allocated_bytes:
            raise ResourceReportValidationError(
                "inventory nonreclaimable HBM exceeds worker allocated HBM"
            )
        if host_reclaimable > self.pinned_host.reclaimable_bytes:
            raise ResourceReportValidationError(
                "inventory reclaimable pinned-host bytes exceed worker accounting"
            )
        if host_allocated > self.pinned_host.allocated_bytes:
            raise ResourceReportValidationError(
                "inventory nonreclaimable pinned-host bytes exceed worker accounting"
            )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "worker_id": self.worker_id,
            "worker_epoch": self.worker_epoch,
            "generation": self.generation,
            "hbm": asdict(self.hbm),
            "pinned_host": asdict(self.pinned_host),
            "queues": asdict(self.queues),
            "resident_models": [asdict(item) for item in self.resident_models],
            "private_states": [asdict(item) for item in self.private_states],
        }


@dataclass(frozen=True)
class ResourceReportPolicy:
    max_workers: int = 1024
    max_resident_models_per_worker: int = 4096
    max_private_states_per_worker: int = 4096
    max_inventory_items_total: int = 65536
    max_report_age_seconds: float = 5.0

    def __post_init__(self) -> None:
        _require_positive(self.max_workers, "max_workers")
        _require_counter(
            self.max_resident_models_per_worker,
            "max_resident_models_per_worker",
        )
        _require_counter(
            self.max_private_states_per_worker,
            "max_private_states_per_worker",
        )
        _require_counter(
            self.max_inventory_items_total,
            "max_inventory_items_total",
        )
        if (
            isinstance(self.max_report_age_seconds, bool)
            or not isinstance(self.max_report_age_seconds, (int, float))
            or not math.isfinite(self.max_report_age_seconds)
            or self.max_report_age_seconds <= 0
        ):
            raise ValueError("max_report_age_seconds must be positive and finite")


@dataclass(frozen=True)
class ResourceReportPublication:
    worker_id: str
    worker_epoch: int
    generation: int
    replayed: bool


@dataclass(frozen=True)
class _RetainedReport:
    report: WorkerResourceReport
    received_at: float


class WorkerResourceRegistry:
    """Linearizable latest-report registry with bounded freshness and replay semantics."""

    def __init__(
        self,
        worker_ids: Iterable[str],
        *,
        manifest_registry: Optional[ModelManifestRegistry] = None,
        policy: Optional[ResourceReportPolicy] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        workers = tuple(worker_ids)
        self.policy = policy if policy is not None else ResourceReportPolicy()
        if not isinstance(self.policy, ResourceReportPolicy):
            raise TypeError("policy must be a ResourceReportPolicy")
        if not workers:
            raise ValueError("at least one worker ID is required")
        if len(workers) > self.policy.max_workers:
            raise ValueError("worker count exceeds resource report policy")
        for worker_id in workers:
            _require_identifier(worker_id, "worker_id")
        if len(workers) != len(set(workers)):
            raise ValueError("worker IDs must be unique")
        self.worker_ids = tuple(sorted(workers))
        self._worker_id_set = frozenset(self.worker_ids)
        self.manifest_registry = (
            manifest_registry
            if manifest_registry is not None
            else ModelManifestRegistry()
        )
        if not isinstance(self.manifest_registry, ModelManifestRegistry):
            raise TypeError("manifest_registry must be a ModelManifestRegistry")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.clock = clock
        self._lock = threading.RLock()
        self._reports: Dict[str, _RetainedReport] = {}
        self._inventory_items = 0
        self._totals: Counter = Counter()

    def publish(self, report: WorkerResourceReport) -> ResourceReportPublication:
        if not isinstance(report, WorkerResourceReport):
            raise TypeError("report must be a WorkerResourceReport")
        if report.worker_id not in self._worker_id_set:
            raise ResourceReportValidationError("resource report is from an unknown worker")
        if len(report.resident_models) > self.policy.max_resident_models_per_worker:
            raise ResourceReportValidationError(
                "resident model inventory exceeds report policy"
            )
        if len(report.private_states) > self.policy.max_private_states_per_worker:
            raise ResourceReportValidationError(
                "private state inventory exceeds report policy"
            )
        for model in report.resident_models:
            if not self.manifest_registry.contains_verified(model.manifest_digest):
                raise ResourceReportValidationError(
                    "resident model manifest is not content-verified"
                )
        now = self._read_clock()
        with self._lock:
            prior = self._reports.get(report.worker_id)
            if prior is not None:
                order = (report.worker_epoch, report.generation)
                prior_order = (
                    prior.report.worker_epoch,
                    prior.report.generation,
                )
                if order < prior_order:
                    self._totals["stale_rejections"] += 1
                    raise StaleResourceReportError(
                        "resource report epoch/generation is stale"
                    )
                if order == prior_order:
                    if report != prior.report:
                        self._totals["conflict_rejections"] += 1
                        raise ResourceReportConflictError(
                            "resource report epoch/generation conflicts with retained content"
                        )
                    self._totals["publication_replays"] += 1
                    return ResourceReportPublication(
                        report.worker_id,
                        report.worker_epoch,
                        report.generation,
                        replayed=True,
                    )
            prior_items = 0
            if prior is not None:
                prior_items = len(prior.report.resident_models) + len(
                    prior.report.private_states
                )
            report_items = len(report.resident_models) + len(report.private_states)
            next_inventory_items = self._inventory_items - prior_items + report_items
            if next_inventory_items > self.policy.max_inventory_items_total:
                self._totals["inventory_capacity_rejections"] += 1
                raise ResourceReportValidationError(
                    "global retained resource inventory exceeds report policy"
                )
            self._reports[report.worker_id] = _RetainedReport(report, now)
            self._inventory_items = next_inventory_items
            self._totals["reports_accepted"] += 1
            return ResourceReportPublication(
                report.worker_id,
                report.worker_epoch,
                report.generation,
                replayed=False,
            )

    def placement_snapshot(self) -> Dict[str, Any]:
        """Return only fresh reports; stale capacity is never placement-visible."""

        now = self._read_clock()
        with self._lock:
            workers: Dict[str, Any] = {}
            stale_workers = []
            for worker_id in self.worker_ids:
                retained = self._reports.get(worker_id)
                if retained is None:
                    continue
                fresh_until = retained.received_at + self.policy.max_report_age_seconds
                if now >= fresh_until:
                    stale_workers.append(worker_id)
                    continue
                workers[worker_id] = {
                    "received_at": retained.received_at,
                    "fresh_until": fresh_until,
                    "report": retained.report.as_dict(),
                }
            return {
                "schema": RESOURCE_REPORT_SCHEMA,
                "observed_at": now,
                "known_worker_ids": list(self.worker_ids),
                "workers": workers,
                "missing_worker_ids": [
                    worker_id
                    for worker_id in self.worker_ids
                    if worker_id not in self._reports
                ],
                "stale_worker_ids": stale_workers,
                "retained_inventory_items": self._inventory_items,
                "limits": asdict(self.policy),
                "totals": dict(sorted(self._totals.items())),
            }

    def _read_clock(self) -> float:
        now = self.clock()
        if (
            isinstance(now, bool)
            or not isinstance(now, (int, float))
            or not math.isfinite(now)
            or now < 0
        ):
            raise RuntimeError("resource report clock must return finite nonnegative time")
        return float(now)


def _validate_inventory_bytes(item: Any) -> None:
    for name in (
        "hbm_bytes",
        "hbm_reclaimable_bytes",
        "pinned_host_bytes",
        "pinned_host_reclaimable_bytes",
    ):
        _require_counter(getattr(item, name), name)
    if item.hbm_reclaimable_bytes > item.hbm_bytes:
        raise ResourceReportValidationError(
            "item reclaimable HBM cannot exceed its HBM bytes"
        )
    if item.pinned_host_reclaimable_bytes > item.pinned_host_bytes:
        raise ResourceReportValidationError(
            "item reclaimable pinned-host bytes cannot exceed its pinned-host bytes"
        )


def _require_identifier(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ResourceReportValidationError("%s must be a nonempty string" % name)
    try:
        size = len(value.encode("utf-8", errors="strict"))
    except UnicodeEncodeError as exc:
        raise ResourceReportValidationError("%s is invalid UTF-8: %s" % (name, exc))
    if size > MAX_RESOURCE_IDENTIFIER_BYTES:
        raise ResourceReportValidationError("%s exceeds identifier byte limit" % name)
    if not _IDENTIFIER.fullmatch(value):
        raise ResourceReportValidationError(
            "%s contains unsupported identifier characters" % name
        )


def _require_digest(value: Any, name: str) -> None:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ResourceReportValidationError(
            "%s must be a lowercase SHA-256 digest" % name
        )


def _require_counter(value: Any, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > MAX_RESOURCE_VALUE
    ):
        raise ResourceReportValidationError(
            "%s must be an integer in [0, %d]" % (name, MAX_RESOURCE_VALUE)
        )


def _require_positive(value: Any, name: str) -> None:
    _require_counter(value, name)
    if value == 0:
        raise ResourceReportValidationError("%s must be positive" % name)
