"""Reproducible synthetic workloads and factorial placement phase diagrams.

The values produced here are units in the offline placement model.  They are deliberately
unconnected to wall-clock or GPU measurements.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass, replace
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .placement import (
    MAX_TRACE_EVENTS,
    OfflinePlacementEvaluator,
    OracleLimitError,
    PlacementInfeasibleError,
    PlacementPolicy,
    PlacementRequest,
    PlacementTrace,
    PlacementValidationError,
    PolicyEvaluation,
    WorkerPlacementProfile,
)
from .resource_report import (
    RESOURCE_REPORT_SCHEMA,
    MemoryAccounting,
    PrivateState,
    QueueAccounting,
    ResidentModel,
    WorkerResourceReport,
)


PHASE_DIAGRAM_SCHEMA = "djinn.placement_phase_diagram.v1"
MAX_PHASE_POINTS = 10000

_BASELINE_POLICIES = tuple(
    policy for policy in PlacementPolicy if policy != PlacementPolicy.OFFLINE_ORACLE
)
_COST_FIELDS = (
    "queue_delay_ms",
    "model_transfer_ms",
    "state_transfer_ms",
    "recompute_ms",
    "execution_ms",
    "slo_penalty_ms",
    "fairness_penalty_ms",
    "latency_ms",
    "total_cost_ms",
)


class ModelResidency(str, Enum):
    AFFINITY_WORKER = "affinity_worker"
    OTHER_WORKER = "other_worker"
    NONE = "none"


class StateLocation(str, Enum):
    AFFINITY_HBM = "affinity_hbm"
    AFFINITY_HOST = "affinity_host"
    OTHER_HBM = "other_hbm"
    OTHER_HOST = "other_host"
    LOST = "lost"


class PhaseEvaluationStatus(str, Enum):
    COMPLETED = "completed"
    INFEASIBLE = "infeasible"
    ORACLE_LIMIT = "oracle_limit"


@dataclass(frozen=True)
class ReconstructionSetting:
    reconstructible: bool
    recompute_cost_ms: float

    def __post_init__(self) -> None:
        if not isinstance(self.reconstructible, bool):
            raise PlacementValidationError("reconstructible must be a boolean")
        _nonnegative_float(self.recompute_cost_ms, "recompute_cost_ms")
        if not self.reconstructible and self.recompute_cost_ms != 0:
            raise PlacementValidationError(
                "nonreconstructible state must have zero recompute cost"
            )

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PhasePoint:
    model_bytes: int
    model_residency: ModelResidency
    state_bytes: int
    state_location: StateLocation
    affinity_queue_depth: int
    bandwidth_bytes_per_ms: float
    reconstruction: ReconstructionSetting
    arrival_spacing_ms: float
    latency_slo_ms: float

    def __post_init__(self) -> None:
        _positive_int(self.model_bytes, "model_bytes")
        if not isinstance(self.model_residency, ModelResidency):
            raise PlacementValidationError("model_residency must be ModelResidency")
        _positive_int(self.state_bytes, "state_bytes")
        if not isinstance(self.state_location, StateLocation):
            raise PlacementValidationError("state_location must be StateLocation")
        _nonnegative_int(self.affinity_queue_depth, "affinity_queue_depth")
        _positive_float(self.bandwidth_bytes_per_ms, "bandwidth_bytes_per_ms")
        if not isinstance(self.reconstruction, ReconstructionSetting):
            raise PlacementValidationError(
                "reconstruction must be ReconstructionSetting"
            )
        _nonnegative_float(self.arrival_spacing_ms, "arrival_spacing_ms")
        _positive_float(self.latency_slo_ms, "latency_slo_ms")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "model_bytes": self.model_bytes,
            "model_residency": self.model_residency.value,
            "state_bytes": self.state_bytes,
            "state_location": self.state_location.value,
            "affinity_queue_depth": self.affinity_queue_depth,
            "bandwidth_bytes_per_ms": self.bandwidth_bytes_per_ms,
            "reconstruction": self.reconstruction.as_dict(),
            "arrival_spacing_ms": self.arrival_spacing_ms,
            "latency_slo_ms": self.latency_slo_ms,
        }


@dataclass(frozen=True)
class FactorialPhaseGrid:
    model_bytes: Tuple[int, ...]
    model_residencies: Tuple[ModelResidency, ...]
    state_bytes: Tuple[int, ...]
    state_locations: Tuple[StateLocation, ...]
    affinity_queue_depths: Tuple[int, ...]
    bandwidth_bytes_per_ms: Tuple[float, ...]
    reconstructions: Tuple[ReconstructionSetting, ...]
    arrival_spacing_ms: Tuple[float, ...]
    latency_slo_ms: Tuple[float, ...]
    max_points: int = MAX_PHASE_POINTS

    def __post_init__(self) -> None:
        _axis(self.model_bytes, "model_bytes", _positive_int)
        _axis_type(self.model_residencies, "model_residencies", ModelResidency)
        _axis(self.state_bytes, "state_bytes", _positive_int)
        _axis_type(self.state_locations, "state_locations", StateLocation)
        _axis(self.affinity_queue_depths, "affinity_queue_depths", _nonnegative_int)
        _axis(self.bandwidth_bytes_per_ms, "bandwidth_bytes_per_ms", _positive_float)
        _axis_type(self.reconstructions, "reconstructions", ReconstructionSetting)
        _axis(self.arrival_spacing_ms, "arrival_spacing_ms", _nonnegative_float)
        _axis(self.latency_slo_ms, "latency_slo_ms", _positive_float)
        _positive_int(self.max_points, "max_points")
        if self.max_points > MAX_PHASE_POINTS:
            raise PlacementValidationError(
                "max_points exceeds the implementation safety bound"
            )
        if self.point_count > self.max_points:
            raise PlacementValidationError(
                "factorial grid has %d points, exceeding max_points=%d"
                % (self.point_count, self.max_points)
            )

    @property
    def point_count(self) -> int:
        result = 1
        for values in self._axes():
            result *= len(values)
        return result

    def points(self) -> Iterable[PhasePoint]:
        for values in itertools.product(*self._axes()):
            yield PhasePoint(*values)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "model_bytes": list(self.model_bytes),
            "model_residencies": [value.value for value in self.model_residencies],
            "state_bytes": list(self.state_bytes),
            "state_locations": [value.value for value in self.state_locations],
            "affinity_queue_depths": list(self.affinity_queue_depths),
            "bandwidth_bytes_per_ms": list(self.bandwidth_bytes_per_ms),
            "reconstructions": [value.as_dict() for value in self.reconstructions],
            "arrival_spacing_ms": list(self.arrival_spacing_ms),
            "latency_slo_ms": list(self.latency_slo_ms),
            "max_points": self.max_points,
            "point_count": self.point_count,
        }

    def _axes(self) -> Tuple[Tuple[Any, ...], ...]:
        return (
            self.model_bytes,
            self.model_residencies,
            self.state_bytes,
            self.state_locations,
            self.affinity_queue_depths,
            self.bandwidth_bytes_per_ms,
            self.reconstructions,
            self.arrival_spacing_ms,
            self.latency_slo_ms,
        )


@dataclass(frozen=True)
class SyntheticWorkloadConfig:
    seed: int
    event_count: int = 3
    arrival_jitter_ms: float = 0.0
    base_execution_ms: float = 10.0
    slo_penalty_multiplier: float = 2.0
    queue_service_ms: float = 10.0
    hbm_capacity_bytes: int = 4096
    host_capacity_bytes: int = 8192
    runtime_abi: str = "synthetic-runtime-v1"

    def __post_init__(self) -> None:
        _nonnegative_int(self.seed, "seed")
        _positive_int(self.event_count, "event_count")
        if self.event_count > 8 or self.event_count > MAX_TRACE_EVENTS:
            raise PlacementValidationError(
                "synthetic event_count exceeds the exact-oracle bound of 8"
            )
        _nonnegative_float(self.arrival_jitter_ms, "arrival_jitter_ms")
        _positive_float(self.base_execution_ms, "base_execution_ms")
        _nonnegative_float(self.slo_penalty_multiplier, "slo_penalty_multiplier")
        _nonnegative_float(self.queue_service_ms, "queue_service_ms")
        _positive_int(self.hbm_capacity_bytes, "hbm_capacity_bytes")
        _positive_int(self.host_capacity_bytes, "host_capacity_bytes")
        if not isinstance(self.runtime_abi, str) or not self.runtime_abi:
            raise PlacementValidationError("runtime_abi must be a nonempty string")

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SyntheticPlacementCase:
    point: PhasePoint
    trace: PlacementTrace
    placement_snapshot: Mapping[str, Any]
    profiles: Tuple[WorkerPlacementProfile, ...]
    random_policy_seed: int


@dataclass(frozen=True)
class CostTermTotals:
    queue_delay_ms: float
    model_transfer_ms: float
    state_transfer_ms: float
    recompute_ms: float
    execution_ms: float
    slo_penalty_ms: float
    fairness_penalty_ms: float
    latency_ms: float
    total_cost_ms: float

    @classmethod
    def from_evaluation(cls, evaluation: PolicyEvaluation) -> "CostTermTotals":
        totals = {
            field: sum(getattr(decision.cost, field) for decision in evaluation.decisions)
            for field in _COST_FIELDS
        }
        return cls(**totals)

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class PhasePolicyOutcome:
    policy: PlacementPolicy
    status: PhaseEvaluationStatus
    total_cost_ms: Optional[float]
    oracle_regret_ms: Optional[float]
    cost_terms: Optional[CostTermTotals]
    worker_sequence: Tuple[str, ...]
    state_actions: Tuple[str, ...]
    oracle_nodes: Optional[int]
    error_type: Optional[str]

    @classmethod
    def completed(cls, evaluation: PolicyEvaluation) -> "PhasePolicyOutcome":
        return cls(
            evaluation.policy,
            PhaseEvaluationStatus.COMPLETED,
            evaluation.total_cost_ms,
            None,
            CostTermTotals.from_evaluation(evaluation),
            tuple(decision.worker_id for decision in evaluation.decisions),
            tuple(decision.state_action.value for decision in evaluation.decisions),
            evaluation.oracle_nodes,
            None,
        )

    @classmethod
    def failed(
        cls,
        policy: PlacementPolicy,
        status: PhaseEvaluationStatus,
        error: Exception,
    ) -> "PhasePolicyOutcome":
        return cls(policy, status, None, None, None, (), (), None, type(error).__name__)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "policy": self.policy.value,
            "status": self.status.value,
            "total_cost_ms": self.total_cost_ms,
            "oracle_regret_ms": self.oracle_regret_ms,
            "cost_terms": None if self.cost_terms is None else self.cost_terms.as_dict(),
            "worker_sequence": list(self.worker_sequence),
            "state_actions": list(self.state_actions),
            "oracle_nodes": self.oracle_nodes,
            "error_type": self.error_type,
        }


@dataclass(frozen=True)
class PhaseDiagramRow:
    point_index: int
    point: PhasePoint
    trace: PlacementTrace
    random_policy_seed: int
    baselines: Tuple[PhasePolicyOutcome, ...]
    oracle: PhasePolicyOutcome
    baseline_winners: Tuple[str, ...]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "point_index": self.point_index,
            "point": self.point.as_dict(),
            "trace": self.trace.as_dict(),
            "random_policy_seed": self.random_policy_seed,
            "baselines": {
                item.policy.value: item.as_dict() for item in self.baselines
            },
            "oracle": self.oracle.as_dict(),
            "baseline_winners": list(self.baseline_winners),
        }


@dataclass(frozen=True)
class PhaseDiagramResult:
    grid: FactorialPhaseGrid
    workload: SyntheticWorkloadConfig
    rows: Tuple[PhaseDiagramRow, ...]
    schema: str = PHASE_DIAGRAM_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != PHASE_DIAGRAM_SCHEMA:
            raise PlacementValidationError("unsupported phase diagram schema")
        if len(self.rows) != self.grid.point_count:
            raise PlacementValidationError("phase diagram omitted requested grid points")
        if tuple(row.point_index for row in self.rows) != tuple(range(len(self.rows))):
            raise PlacementValidationError("phase diagram row indices are incomplete")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "claim_scope": "CPU/offline synthetic model units; no measured performance claim",
            "grid": self.grid.as_dict(),
            "workload": self.workload.as_dict(),
            "summary": self.summary(),
            "rows": [row.as_dict() for row in self.rows],
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.as_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")

    def summary(self) -> Dict[str, Any]:
        wins = {policy.value: 0 for policy in _BASELINE_POLICIES}
        unique_wins = {policy.value: 0 for policy in _BASELINE_POLICIES}
        infeasible = {policy.value: 0 for policy in _BASELINE_POLICIES}
        regret_sum = {policy.value: 0.0 for policy in _BASELINE_POLICIES}
        regret_count = {policy.value: 0 for policy in _BASELINE_POLICIES}
        regret_max: Dict[str, Optional[float]] = {
            policy.value: None for policy in _BASELINE_POLICIES
        }
        oracle_statuses = {status.value: 0 for status in PhaseEvaluationStatus}
        ties = 0
        for row in self.rows:
            oracle_statuses[row.oracle.status.value] += 1
            if len(row.baseline_winners) > 1:
                ties += 1
            for winner in row.baseline_winners:
                wins[winner] += 1
            if len(row.baseline_winners) == 1:
                unique_wins[row.baseline_winners[0]] += 1
            for outcome in row.baselines:
                name = outcome.policy.value
                if outcome.status == PhaseEvaluationStatus.INFEASIBLE:
                    infeasible[name] += 1
                if outcome.oracle_regret_ms is not None:
                    regret_sum[name] += outcome.oracle_regret_ms
                    regret_count[name] += 1
                    prior = regret_max[name]
                    regret_max[name] = (
                        outcome.oracle_regret_ms
                        if prior is None
                        else max(prior, outcome.oracle_regret_ms)
                    )
        mean_regret = {
            name: (regret_sum[name] / regret_count[name] if regret_count[name] else None)
            for name in regret_sum
        }
        return {
            "requested_points": self.grid.point_count,
            "emitted_rows": len(self.rows),
            "oracle_completed_rows": oracle_statuses[PhaseEvaluationStatus.COMPLETED.value],
            "oracle_infeasible_rows": oracle_statuses[PhaseEvaluationStatus.INFEASIBLE.value],
            "oracle_limit_rows": oracle_statuses[PhaseEvaluationStatus.ORACLE_LIMIT.value],
            "oracle_incomplete_rows": len(self.rows)
            - oracle_statuses[PhaseEvaluationStatus.COMPLETED.value],
            "tie_rows": ties,
            "wins_including_ties": wins,
            "unique_wins": unique_wins,
            "infeasible_rows": infeasible,
            "mean_oracle_regret_ms": mean_regret,
            "max_oracle_regret_ms": regret_max,
        }


class SyntheticWorkloadGenerator:
    """Build a two-worker placement case without consulting the real runtime."""

    def __init__(self, manifest_digest: str, config: SyntheticWorkloadConfig):
        # PlacementRequest provides the authoritative digest validation.
        if not isinstance(manifest_digest, str):
            raise PlacementValidationError("manifest_digest must be a string")
        if not isinstance(config, SyntheticWorkloadConfig):
            raise TypeError("config must be SyntheticWorkloadConfig")
        self.manifest_digest = manifest_digest
        self.config = config

    def generate(self, point: PhasePoint, point_index: int) -> SyntheticPlacementCase:
        if not isinstance(point, PhasePoint):
            raise TypeError("point must be PhasePoint")
        _nonnegative_int(point_index, "point_index")
        hbm_occupancy = {"worker-a": 0, "worker-b": 0}
        model_worker = {
            ModelResidency.AFFINITY_WORKER: "worker-a",
            ModelResidency.OTHER_WORKER: "worker-b",
            ModelResidency.NONE: None,
        }[point.model_residency]
        if model_worker is not None:
            hbm_occupancy[model_worker] += point.model_bytes
        state_hbm_worker = {
            StateLocation.AFFINITY_HBM: "worker-a",
            StateLocation.OTHER_HBM: "worker-b",
        }.get(point.state_location)
        if state_hbm_worker is not None:
            hbm_occupancy[state_hbm_worker] += point.state_bytes
        if max(hbm_occupancy.values()) > self.config.hbm_capacity_bytes:
            raise PlacementValidationError(
                "synthetic HBM capacity cannot represent this initial inventory"
            )
        if (
            point.state_location in (StateLocation.AFFINITY_HOST, StateLocation.OTHER_HOST)
            and point.state_bytes > self.config.host_capacity_bytes
        ):
            raise PlacementValidationError(
                "synthetic host capacity cannot represent this initial inventory"
            )

        point_bytes = json.dumps(
            point.as_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        config_bytes = json.dumps(
            self.config.as_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        seed_material = config_bytes + b"\0" + point_bytes
        case_digest = hashlib.sha256(seed_material).digest()
        trace_token = hashlib.sha256(seed_material).hexdigest()[:16]
        arrivals = [0.0]
        for event_index in range(1, self.config.event_count):
            jitter = self.config.arrival_jitter_ms * _unit_interval(
                case_digest, event_index
            )
            arrivals.append(arrivals[-1] + point.arrival_spacing_ms + jitter)
        events = tuple(
            PlacementRequest(
                request_id="phase-%d-%d-%s" % (point_index, event_index, trace_token),
                session_id="synthetic-session",
                session_epoch=1,
                manifest_digest=self.manifest_digest,
                arrival_time_ms=arrival,
                model_bytes=point.model_bytes,
                state_id="synthetic-state",
                state_bytes=point.state_bytes,
                state_reconstructible=point.reconstruction.reconstructible,
                recompute_cost_ms=point.reconstruction.recompute_cost_ms,
                base_execution_ms=self.config.base_execution_ms,
                latency_slo_ms=point.latency_slo_ms,
                slo_penalty_multiplier=self.config.slo_penalty_multiplier,
                required_runtime_abi=self.config.runtime_abi,
            )
            for event_index, arrival in enumerate(arrivals)
        )
        trace = PlacementTrace("phase-%d-%s" % (point_index, trace_token), events)
        profiles = tuple(
            WorkerPlacementProfile(
                worker_id,
                self.config.runtime_abi,
                (),
                compute_rate=1.0,
                queue_service_ms=self.config.queue_service_ms,
                host_to_hbm_bytes_per_ms=point.bandwidth_bytes_per_ms,
                model_fetch_bytes_per_ms=point.bandwidth_bytes_per_ms,
                state_transfer_bytes_per_ms=point.bandwidth_bytes_per_ms,
            )
            for worker_id in ("worker-a", "worker-b")
        )
        reports = self._reports(point)
        fresh_until = max(60.0, (arrivals[-1] + 1000.0) / 1000.0)
        snapshot = {
            "schema": RESOURCE_REPORT_SCHEMA,
            "observed_at": 0.0,
            "known_worker_ids": ["worker-a", "worker-b"],
            "workers": {
                report.worker_id: {
                    "received_at": 0.0,
                    "fresh_until": fresh_until,
                    "report": report.as_dict(),
                }
                for report in reports
            },
            "missing_worker_ids": [],
            "stale_worker_ids": [],
            "retained_inventory_items": sum(
                len(report.resident_models) + len(report.private_states)
                for report in reports
            ),
            "limits": {},
            "totals": {},
        }
        random_policy_seed = int.from_bytes(case_digest[:8], "big")
        return SyntheticPlacementCase(point, trace, snapshot, profiles, random_policy_seed)

    def _reports(self, point: PhasePoint) -> Tuple[WorkerResourceReport, ...]:
        result = []
        model_worker = {
            ModelResidency.AFFINITY_WORKER: "worker-a",
            ModelResidency.OTHER_WORKER: "worker-b",
            ModelResidency.NONE: None,
        }[point.model_residency]
        state_worker = {
            StateLocation.AFFINITY_HBM: ("worker-a", True),
            StateLocation.AFFINITY_HOST: ("worker-a", False),
            StateLocation.OTHER_HBM: ("worker-b", True),
            StateLocation.OTHER_HOST: ("worker-b", False),
            StateLocation.LOST: (None, False),
        }[point.state_location]
        for worker_id in ("worker-a", "worker-b"):
            models: Tuple[ResidentModel, ...] = ()
            states: Tuple[PrivateState, ...] = ()
            hbm_allocated = 0
            host_allocated = 0
            if model_worker == worker_id:
                models = (ResidentModel(self.manifest_digest, hbm_bytes=point.model_bytes),)
                hbm_allocated += point.model_bytes
            if state_worker[0] == worker_id:
                hbm_bytes = point.state_bytes if state_worker[1] else 0
                host_bytes = 0 if state_worker[1] else point.state_bytes
                states = (
                    PrivateState(
                        "synthetic-session",
                        "synthetic-state",
                        1,
                        hbm_bytes=hbm_bytes,
                        pinned_host_bytes=host_bytes,
                        reconstructible=point.reconstruction.reconstructible,
                    ),
                )
                hbm_allocated += hbm_bytes
                host_allocated += host_bytes
            result.append(
                WorkerResourceReport(
                    worker_id,
                    1,
                    1,
                    hbm=_memory(self.config.hbm_capacity_bytes, hbm_allocated),
                    pinned_host=_memory(self.config.host_capacity_bytes, host_allocated),
                    queues=QueueAccounting(
                        0,
                        point.affinity_queue_depth if worker_id == "worker-a" else 0,
                        1,
                        max(1, point.affinity_queue_depth),
                        0,
                    ),
                    resident_models=models,
                    private_states=states,
                )
            )
        return tuple(result)


class FactorialPhaseDiagramEvaluator:
    """Evaluate every requested point and retain successes, ties, and failures."""

    def __init__(self, manifest_digest: str, workload: SyntheticWorkloadConfig):
        self.generator = SyntheticWorkloadGenerator(manifest_digest, workload)
        self.workload = workload

    def evaluate(self, grid: FactorialPhaseGrid) -> PhaseDiagramResult:
        if not isinstance(grid, FactorialPhaseGrid):
            raise TypeError("grid must be FactorialPhaseGrid")
        rows: List[PhaseDiagramRow] = []
        for point_index, point in enumerate(grid.points()):
            case = self.generator.generate(point, point_index)
            evaluator = OfflinePlacementEvaluator(
                case.placement_snapshot, case.profiles
            )
            baselines = []
            for policy in _BASELINE_POLICIES:
                try:
                    evaluation = evaluator.evaluate(
                        case.trace, policy, random_seed=case.random_policy_seed
                    )
                    baselines.append(PhasePolicyOutcome.completed(evaluation))
                except PlacementInfeasibleError as exc:
                    baselines.append(
                        PhasePolicyOutcome.failed(
                            policy, PhaseEvaluationStatus.INFEASIBLE, exc
                        )
                    )
            try:
                oracle = PhasePolicyOutcome.completed(evaluator.evaluate_oracle(case.trace))
            except PlacementInfeasibleError as exc:
                oracle = PhasePolicyOutcome.failed(
                    PlacementPolicy.OFFLINE_ORACLE,
                    PhaseEvaluationStatus.INFEASIBLE,
                    exc,
                )
            except OracleLimitError as exc:
                oracle = PhasePolicyOutcome.failed(
                    PlacementPolicy.OFFLINE_ORACLE,
                    PhaseEvaluationStatus.ORACLE_LIMIT,
                    exc,
                )

            if oracle.status == PhaseEvaluationStatus.COMPLETED:
                assert oracle.total_cost_ms is not None
                with_regret = []
                for outcome in baselines:
                    if outcome.status != PhaseEvaluationStatus.COMPLETED:
                        with_regret.append(outcome)
                        continue
                    assert outcome.total_cost_ms is not None
                    regret = outcome.total_cost_ms - oracle.total_cost_ms
                    if regret < -1e-9:
                        raise RuntimeError("exact oracle lost to a feasible baseline")
                    with_regret.append(
                        replace(outcome, oracle_regret_ms=max(0.0, regret))
                    )
                baselines = with_regret
            completed = [
                item for item in baselines
                if item.status == PhaseEvaluationStatus.COMPLETED
            ]
            winners: Tuple[str, ...] = ()
            if completed:
                best = min(
                    item.total_cost_ms for item in completed
                    if item.total_cost_ms is not None
                )
                winners = tuple(
                    item.policy.value for item in completed
                    if item.total_cost_ms is not None
                    and math.isclose(item.total_cost_ms, best, rel_tol=1e-12, abs_tol=1e-12)
                )
            rows.append(
                PhaseDiagramRow(
                    point_index,
                    point,
                    case.trace,
                    case.random_policy_seed,
                    tuple(baselines),
                    oracle,
                    winners,
                )
            )
        return PhaseDiagramResult(grid, self.workload, tuple(rows))


def _memory(total: int, allocated: int) -> MemoryAccounting:
    if allocated > total:
        raise PlacementValidationError("synthetic inventory exceeds configured memory")
    return MemoryAccounting(total, total - allocated, 0, allocated, 0, 0, 0)


def _unit_interval(seed_digest: bytes, index: int) -> float:
    digest = hashlib.sha256(seed_digest + index.to_bytes(8, "big")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _axis(values: Tuple[Any, ...], name: str, validator: Any) -> None:
    if not isinstance(values, tuple) or not values:
        raise PlacementValidationError("%s must be a nonempty immutable tuple" % name)
    for value in values:
        validator(value, name)
    if len(values) != len(set(values)):
        raise PlacementValidationError("%s values must be unique" % name)


def _axis_type(values: Tuple[Any, ...], name: str, expected: Any) -> None:
    if not isinstance(values, tuple) or not values:
        raise PlacementValidationError("%s must be a nonempty immutable tuple" % name)
    if not all(isinstance(value, expected) for value in values):
        raise PlacementValidationError("%s has an invalid value type" % name)
    if len(values) != len(set(values)):
        raise PlacementValidationError("%s values must be unique" % name)


def _nonnegative_int(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PlacementValidationError("%s must be a nonnegative integer" % name)


def _positive_int(value: Any, name: str) -> None:
    _nonnegative_int(value, name)
    if value == 0:
        raise PlacementValidationError("%s must be positive" % name)


def _nonnegative_float(value: Any, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise PlacementValidationError("%s must be finite and nonnegative" % name)


def _positive_float(value: Any, name: str) -> None:
    _nonnegative_float(value, name)
    if value == 0:
        raise PlacementValidationError("%s must be positive" % name)
