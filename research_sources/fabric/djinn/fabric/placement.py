"""Deterministic CPU/offline placement baselines and exact small-trace oracle."""

from __future__ import annotations

import copy
import math
import random
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, cast

from .resource_report import (
    MAX_RESOURCE_VALUE,
    RESOURCE_REPORT_SCHEMA,
)


PLACEMENT_TRACE_SCHEMA = "djinn.placement_trace.v1"
MAX_PLACEMENT_IDENTIFIER_BYTES = 256
MAX_TRACE_EVENTS = 10000

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")


class PlacementValidationError(ValueError):
    """Placement inputs violate the bounded offline v1 contract."""


class PlacementInfeasibleError(RuntimeError):
    """No fresh, compatible worker has sufficient safe capacity."""


class OracleLimitError(RuntimeError):
    """The exact oracle would exceed its explicit small-trace bound."""


class PlacementPolicy(str, Enum):
    RANDOM = "random"
    LEAST_LOAD = "least_load"
    MODEL_AFFINE = "model_affine"
    STICKY_SESSION = "sticky_session"
    MOVE_STATE_ON_DEMAND = "move_state_on_demand"
    LEGAL_RECOMPUTE = "legal_recompute"
    OFFLINE_ORACLE = "offline_oracle"


class StateAction(str, Enum):
    STATELESS = "stateless"
    REUSE = "reuse"
    RESTORE_LOCAL = "restore_local"
    MOVE = "move"
    RECOMPUTE = "recompute"


@dataclass(frozen=True)
class PlacementRequest:
    request_id: str
    session_id: str
    session_epoch: int
    manifest_digest: str
    arrival_time_ms: float
    model_bytes: int
    state_id: Optional[str]
    state_bytes: int
    state_reconstructible: bool
    recompute_cost_ms: float
    base_execution_ms: float
    latency_slo_ms: float
    slo_penalty_multiplier: float
    required_runtime_abi: str
    required_features: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.request_id, "request_id")
        _require_identifier(self.session_id, "session_id")
        _require_positive_counter(self.session_epoch, "session_epoch")
        _require_digest(self.manifest_digest, "manifest_digest")
        _require_nonnegative_float(self.arrival_time_ms, "arrival_time_ms")
        _require_positive_counter(self.model_bytes, "model_bytes")
        _require_counter(self.state_bytes, "state_bytes")
        if not isinstance(self.state_reconstructible, bool):
            raise PlacementValidationError("state_reconstructible must be a boolean")
        _require_nonnegative_float(self.recompute_cost_ms, "recompute_cost_ms")
        _require_positive_float(self.base_execution_ms, "base_execution_ms")
        _require_positive_float(self.latency_slo_ms, "latency_slo_ms")
        _require_nonnegative_float(
            self.slo_penalty_multiplier, "slo_penalty_multiplier"
        )
        _require_identifier(self.required_runtime_abi, "required_runtime_abi")
        if not isinstance(self.required_features, tuple):
            raise PlacementValidationError("required_features must be an immutable tuple")
        for feature in self.required_features:
            _require_identifier(feature, "required_feature")
        if len(self.required_features) != len(set(self.required_features)):
            raise PlacementValidationError("required_features must be unique")
        object.__setattr__(self, "required_features", tuple(sorted(self.required_features)))

        if self.state_bytes == 0:
            if self.state_id is not None:
                raise PlacementValidationError("stateless request must not carry state_id")
            if self.state_reconstructible or self.recompute_cost_ms != 0:
                raise PlacementValidationError(
                    "stateless request cannot declare reconstruction"
                )
        else:
            if self.state_id is None:
                raise PlacementValidationError("stateful request requires state_id")
            _require_identifier(self.state_id, "state_id")
            if not self.state_reconstructible and self.recompute_cost_ms != 0:
                raise PlacementValidationError(
                    "nonreconstructible state must have zero recompute cost"
                )

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlacementTrace:
    trace_id: str
    events: Tuple[PlacementRequest, ...]
    schema: str = PLACEMENT_TRACE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != PLACEMENT_TRACE_SCHEMA:
            raise PlacementValidationError("unsupported placement trace schema")
        _require_identifier(self.trace_id, "trace_id")
        if not isinstance(self.events, tuple):
            raise PlacementValidationError("trace events must be an immutable tuple")
        if not self.events or len(self.events) > MAX_TRACE_EVENTS:
            raise PlacementValidationError(
                "trace event count must be in [1, %d]" % MAX_TRACE_EVENTS
            )
        if not all(isinstance(event, PlacementRequest) for event in self.events):
            raise PlacementValidationError(
                "every trace event must be a PlacementRequest"
            )
        request_ids = [event.request_id for event in self.events]
        if len(request_ids) != len(set(request_ids)):
            raise PlacementValidationError("trace request IDs must be unique")
        arrivals = [event.arrival_time_ms for event in self.events]
        if arrivals != sorted(arrivals):
            raise PlacementValidationError("trace arrivals must be nondecreasing")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "trace_id": self.trace_id,
            "events": [event.as_dict() for event in self.events],
        }


@dataclass(frozen=True)
class WorkerPlacementProfile:
    worker_id: str
    runtime_abi: str
    features: Tuple[str, ...]
    compute_rate: float
    queue_service_ms: float
    host_to_hbm_bytes_per_ms: float
    model_fetch_bytes_per_ms: float
    state_transfer_bytes_per_ms: float
    fairness_penalty_ms: float = 0.0

    def __post_init__(self) -> None:
        _require_identifier(self.worker_id, "worker_id")
        _require_identifier(self.runtime_abi, "runtime_abi")
        if not isinstance(self.features, tuple):
            raise PlacementValidationError("features must be an immutable tuple")
        for feature in self.features:
            _require_identifier(feature, "feature")
        if len(self.features) != len(set(self.features)):
            raise PlacementValidationError("worker features must be unique")
        object.__setattr__(self, "features", tuple(sorted(self.features)))
        _require_positive_float(self.compute_rate, "compute_rate")
        _require_nonnegative_float(self.queue_service_ms, "queue_service_ms")
        _require_positive_float(
            self.host_to_hbm_bytes_per_ms, "host_to_hbm_bytes_per_ms"
        )
        _require_positive_float(
            self.model_fetch_bytes_per_ms, "model_fetch_bytes_per_ms"
        )
        _require_positive_float(
            self.state_transfer_bytes_per_ms, "state_transfer_bytes_per_ms"
        )
        _require_nonnegative_float(self.fairness_penalty_ms, "fairness_penalty_ms")


@dataclass(frozen=True)
class CostBreakdown:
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
    def build(
        cls,
        *,
        queue_delay_ms: float,
        model_transfer_ms: float,
        state_transfer_ms: float,
        recompute_ms: float,
        execution_ms: float,
        latency_slo_ms: float,
        slo_penalty_multiplier: float,
        fairness_penalty_ms: float,
    ) -> "CostBreakdown":
        latency = (
            queue_delay_ms
            + model_transfer_ms
            + state_transfer_ms
            + recompute_ms
            + execution_ms
        )
        slo_penalty = max(0.0, latency - latency_slo_ms) * slo_penalty_multiplier
        total = latency + slo_penalty + fairness_penalty_ms
        return cls(
            queue_delay_ms,
            model_transfer_ms,
            state_transfer_ms,
            recompute_ms,
            execution_ms,
            slo_penalty,
            fairness_penalty_ms,
            latency,
            total,
        )

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            _require_nonnegative_float(value, name)
        latency = (
            self.queue_delay_ms
            + self.model_transfer_ms
            + self.state_transfer_ms
            + self.recompute_ms
            + self.execution_ms
        )
        total = latency + self.slo_penalty_ms + self.fairness_penalty_ms
        if not math.isclose(self.latency_ms, latency, rel_tol=1e-12, abs_tol=1e-12):
            raise PlacementValidationError("latency cost decomposition is inconsistent")
        if not math.isclose(self.total_cost_ms, total, rel_tol=1e-12, abs_tol=1e-12):
            raise PlacementValidationError("total cost decomposition is inconsistent")


@dataclass(frozen=True)
class PlacementDecision:
    request_id: str
    worker_id: str
    state_action: StateAction
    source_worker_id: Optional[str]
    additional_hbm_bytes: int
    cost: CostBreakdown

    def __post_init__(self) -> None:
        _require_identifier(self.request_id, "request_id")
        _require_identifier(self.worker_id, "worker_id")
        if not isinstance(self.state_action, StateAction):
            raise PlacementValidationError("state_action must be a StateAction")
        if self.source_worker_id is not None:
            _require_identifier(self.source_worker_id, "source_worker_id")
        _require_counter(self.additional_hbm_bytes, "additional_hbm_bytes")
        if not isinstance(self.cost, CostBreakdown):
            raise PlacementValidationError("cost must be a CostBreakdown")

    def as_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["state_action"] = self.state_action.value
        return result


@dataclass(frozen=True)
class PolicyEvaluation:
    policy: PlacementPolicy
    trace_id: str
    decisions: Tuple[PlacementDecision, ...]
    total_cost_ms: float
    oracle_nodes: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.policy, PlacementPolicy):
            raise PlacementValidationError("policy must be a PlacementPolicy")
        _require_identifier(self.trace_id, "trace_id")
        if not isinstance(self.decisions, tuple) or not all(
            isinstance(decision, PlacementDecision) for decision in self.decisions
        ):
            raise PlacementValidationError(
                "decisions must be an immutable PlacementDecision tuple"
            )
        _require_nonnegative_float(self.total_cost_ms, "total_cost_ms")
        if self.oracle_nodes is not None:
            _require_positive_counter(self.oracle_nodes, "oracle_nodes")
        total = sum(decision.cost.total_cost_ms for decision in self.decisions)
        if not math.isclose(self.total_cost_ms, total, rel_tol=1e-12, abs_tol=1e-12):
            raise PlacementValidationError("policy total does not match decisions")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "policy": self.policy.value,
            "trace_id": self.trace_id,
            "total_cost_ms": self.total_cost_ms,
            "oracle_nodes": self.oracle_nodes,
            "decisions": [decision.as_dict() for decision in self.decisions],
        }


@dataclass
class _ModelInventory:
    hbm_bytes: int
    pinned_host_bytes: int


@dataclass
class _StateInventory:
    session_epoch: int
    hbm_bytes: int
    pinned_host_bytes: int
    reconstructible: bool


@dataclass
class _SimWorker:
    free_hbm_bytes: int
    availability_ms: float
    fresh_for_ms: float
    models: Dict[str, _ModelInventory]
    states: Dict[Tuple[str, str], _StateInventory]


@dataclass
class _SimulationState:
    workers: Dict[str, _SimWorker]

    def clone(self) -> "_SimulationState":
        return copy.deepcopy(self)

    def signature(self) -> Tuple[Any, ...]:
        result = []
        for worker_id, worker in sorted(self.workers.items()):
            result.append(
                (
                    worker_id,
                    worker.free_hbm_bytes,
                    worker.availability_ms.hex(),
                    tuple(
                        (digest, item.hbm_bytes, item.pinned_host_bytes)
                        for digest, item in sorted(worker.models.items())
                    ),
                    tuple(
                        (
                            key,
                            item.session_epoch,
                            item.hbm_bytes,
                            item.pinned_host_bytes,
                            item.reconstructible,
                        )
                        for key, item in sorted(worker.states.items())
                    ),
                )
            )
        return tuple(result)


@dataclass(frozen=True)
class _Candidate:
    decision: PlacementDecision


class OfflinePlacementEvaluator:
    """Shared feasibility/cost simulator for baselines and an exact small oracle."""

    def __init__(
        self,
        placement_snapshot: Mapping[str, Any],
        profiles: Iterable[WorkerPlacementProfile],
        *,
        max_oracle_events: int = 8,
        max_oracle_workers: int = 4,
        max_oracle_nodes: int = 1000000,
    ):
        profile_list = tuple(profiles)
        if not profile_list:
            raise PlacementValidationError("at least one worker profile is required")
        if not all(isinstance(profile, WorkerPlacementProfile) for profile in profile_list):
            raise PlacementValidationError(
                "every worker profile must be a WorkerPlacementProfile"
            )
        self.profiles = {profile.worker_id: profile for profile in profile_list}
        if len(self.profiles) != len(profile_list):
            raise PlacementValidationError("worker profile IDs must be unique")
        _require_positive_counter(max_oracle_events, "max_oracle_events")
        _require_positive_counter(max_oracle_workers, "max_oracle_workers")
        _require_positive_counter(max_oracle_nodes, "max_oracle_nodes")
        self.max_oracle_events = max_oracle_events
        self.max_oracle_workers = max_oracle_workers
        self.max_oracle_nodes = max_oracle_nodes
        self._initial_state = self._state_from_snapshot(placement_snapshot)
        if not self._initial_state.workers:
            raise PlacementValidationError("placement snapshot has no fresh workers")

    def evaluate(
        self,
        trace: PlacementTrace,
        policy: PlacementPolicy,
        *,
        random_seed: int = 0,
    ) -> PolicyEvaluation:
        if not isinstance(trace, PlacementTrace):
            raise TypeError("trace must be a PlacementTrace")
        if not isinstance(policy, PlacementPolicy):
            raise TypeError("policy must be a PlacementPolicy")
        if policy == PlacementPolicy.OFFLINE_ORACLE:
            return self.evaluate_oracle(trace)
        if isinstance(random_seed, bool) or not isinstance(random_seed, int):
            raise PlacementValidationError("random_seed must be an integer")
        rng = random.Random(random_seed)
        state = self._initial_state.clone()
        decisions: List[PlacementDecision] = []
        for request in trace.events:
            allow_recompute = policy == PlacementPolicy.LEGAL_RECOMPUTE
            candidates = self._candidates(request, state, allow_recompute)
            if not candidates:
                raise PlacementInfeasibleError(
                    "no feasible placement for request %s under %s"
                    % (request.request_id, policy.value)
                )
            chosen = self._choose(policy, request, candidates, state, rng)
            self._commit(request, chosen.decision, state)
            decisions.append(chosen.decision)
        total = sum(decision.cost.total_cost_ms for decision in decisions)
        return PolicyEvaluation(policy, trace.trace_id, tuple(decisions), total)

    def evaluate_all_baselines(
        self, trace: PlacementTrace, *, random_seed: int = 0
    ) -> Dict[str, PolicyEvaluation]:
        result = {}
        for policy in PlacementPolicy:
            if policy == PlacementPolicy.OFFLINE_ORACLE:
                continue
            result[policy.value] = self.evaluate(
                trace, policy, random_seed=random_seed
            )
        return result

    def evaluate_oracle(self, trace: PlacementTrace) -> PolicyEvaluation:
        if len(trace.events) > self.max_oracle_events:
            raise OracleLimitError("trace exceeds exact oracle event bound")
        if len(self._initial_state.workers) > self.max_oracle_workers:
            raise OracleLimitError("worker count exceeds exact oracle bound")
        nodes = 0
        memo: Dict[Tuple[int, Tuple[Any, ...]], Optional[Tuple[float, Tuple[PlacementDecision, ...]]]] = {}

        def search(
            index: int, state: _SimulationState
        ) -> Optional[Tuple[float, Tuple[PlacementDecision, ...]]]:
            nonlocal nodes
            if index == len(trace.events):
                return (0.0, ())
            key = (index, state.signature())
            if key in memo:
                return memo[key]
            nodes += 1
            if nodes > self.max_oracle_nodes:
                raise OracleLimitError("exact oracle node bound exceeded")
            request = trace.events[index]
            candidates = self._candidates(request, state, allow_recompute=True)
            best: Optional[Tuple[float, Tuple[PlacementDecision, ...]]] = None
            for candidate in candidates:
                next_state = state.clone()
                self._commit(request, candidate.decision, next_state)
                suffix = search(index + 1, next_state)
                if suffix is None:
                    continue
                total = candidate.decision.cost.total_cost_ms + suffix[0]
                decisions = (candidate.decision,) + suffix[1]
                if best is None or _oracle_key(total, decisions) < _oracle_key(
                    best[0], best[1]
                ):
                    best = (total, decisions)
            memo[key] = best
            return best

        result = search(0, self._initial_state.clone())
        if result is None:
            raise PlacementInfeasibleError("trace has no feasible oracle placement")
        return PolicyEvaluation(
            PlacementPolicy.OFFLINE_ORACLE,
            trace.trace_id,
            result[1],
            result[0],
            oracle_nodes=nodes,
        )

    def _choose(
        self,
        policy: PlacementPolicy,
        request: PlacementRequest,
        candidates: List[_Candidate],
        state: _SimulationState,
        rng: random.Random,
    ) -> _Candidate:
        ordered = sorted(
            candidates,
            key=lambda item: (
                item.decision.worker_id,
                item.decision.state_action.value,
            ),
        )
        if policy == PlacementPolicy.RANDOM:
            return ordered[rng.randrange(len(ordered))]
        if policy in (
            PlacementPolicy.LEAST_LOAD,
            PlacementPolicy.MOVE_STATE_ON_DEMAND,
        ):
            return min(
                ordered,
                key=lambda item: (
                    item.decision.cost.queue_delay_ms,
                    item.decision.cost.total_cost_ms,
                    item.decision.worker_id,
                ),
            )
        if policy == PlacementPolicy.MODEL_AFFINE:
            return min(
                ordered,
                key=lambda item: (
                    item.decision.cost.model_transfer_ms,
                    item.decision.cost.queue_delay_ms,
                    item.decision.cost.total_cost_ms,
                    item.decision.worker_id,
                ),
            )
        if policy == PlacementPolicy.STICKY_SESSION:
            source = self._state_source(request, state)
            return min(
                ordered,
                key=lambda item: (
                    0 if source is not None and item.decision.worker_id == source else 1,
                    item.decision.cost.total_cost_ms,
                    item.decision.worker_id,
                ),
            )
        if policy == PlacementPolicy.LEGAL_RECOMPUTE:
            return min(
                ordered,
                key=lambda item: (
                    item.decision.cost.total_cost_ms,
                    item.decision.worker_id,
                    item.decision.state_action.value,
                ),
            )
        raise PlacementValidationError("unsupported baseline policy")

    def _candidates(
        self,
        request: PlacementRequest,
        state: _SimulationState,
        allow_recompute: bool,
    ) -> List[_Candidate]:
        candidates: List[_Candidate] = []
        source = self._state_source(request, state)
        for worker_id in sorted(state.workers):
            worker = state.workers[worker_id]
            profile = self.profiles[worker_id]
            if request.arrival_time_ms >= worker.fresh_for_ms:
                continue
            if profile.runtime_abi != request.required_runtime_abi:
                continue
            if not set(request.required_features).issubset(profile.features):
                continue
            actions: List[StateAction]
            if request.state_bytes == 0:
                actions = [StateAction.STATELESS]
            else:
                key = (request.session_id, request.state_id or "")
                target_state = worker.states.get(key)
                if (
                    target_state is not None
                    and target_state.session_epoch == request.session_epoch
                    and target_state.hbm_bytes >= request.state_bytes
                ):
                    actions = [StateAction.REUSE]
                elif source == worker_id:
                    actions = [StateAction.RESTORE_LOCAL]
                elif source is not None:
                    actions = [StateAction.MOVE]
                else:
                    actions = []
                if allow_recompute and request.state_reconstructible:
                    actions.append(StateAction.RECOMPUTE)
            for action in actions:
                candidate = self._candidate(
                    request, worker_id, source, action, state
                )
                if candidate is not None:
                    candidates.append(candidate)
        return candidates

    def _candidate(
        self,
        request: PlacementRequest,
        worker_id: str,
        source_worker_id: Optional[str],
        action: StateAction,
        state: _SimulationState,
    ) -> Optional[_Candidate]:
        worker = state.workers[worker_id]
        profile = self.profiles[worker_id]
        model = worker.models.get(request.manifest_digest)
        model_hbm = 0 if model is None else min(model.hbm_bytes, request.model_bytes)
        model_host = 0 if model is None else model.pinned_host_bytes
        missing_model = request.model_bytes - model_hbm
        local_model = min(missing_model, model_host)
        remote_model = missing_model - local_model
        model_transfer = (
            local_model / profile.host_to_hbm_bytes_per_ms
            + remote_model / profile.model_fetch_bytes_per_ms
        )

        missing_state = 0
        state_transfer = 0.0
        recompute = 0.0
        key = (request.session_id, request.state_id or "")
        target_state = worker.states.get(key)
        target_hbm = 0
        target_host = 0
        if target_state is not None and target_state.session_epoch == request.session_epoch:
            target_hbm = min(target_state.hbm_bytes, request.state_bytes)
            target_host = target_state.pinned_host_bytes
        if action == StateAction.RESTORE_LOCAL:
            missing_state = request.state_bytes - target_hbm
            if target_hbm + target_host < request.state_bytes:
                return None
            state_transfer = missing_state / profile.host_to_hbm_bytes_per_ms
        elif action == StateAction.MOVE:
            missing_state = request.state_bytes
            state_transfer = request.state_bytes / profile.state_transfer_bytes_per_ms
        elif action == StateAction.RECOMPUTE:
            missing_state = request.state_bytes - target_hbm
            recompute = request.recompute_cost_ms
        elif action in (StateAction.REUSE, StateAction.STATELESS):
            missing_state = 0
        else:
            raise PlacementValidationError("unsupported state action")

        additional_hbm = missing_model + missing_state
        if additional_hbm > worker.free_hbm_bytes:
            return None
        queue_delay = max(0.0, worker.availability_ms - request.arrival_time_ms)
        execution = request.base_execution_ms / profile.compute_rate
        cost = CostBreakdown.build(
            queue_delay_ms=queue_delay,
            model_transfer_ms=model_transfer,
            state_transfer_ms=state_transfer,
            recompute_ms=recompute,
            execution_ms=execution,
            latency_slo_ms=request.latency_slo_ms,
            slo_penalty_multiplier=request.slo_penalty_multiplier,
            fairness_penalty_ms=profile.fairness_penalty_ms,
        )
        decision = PlacementDecision(
            request.request_id,
            worker_id,
            action,
            source_worker_id,
            additional_hbm,
            cost,
        )
        return _Candidate(decision)

    def _commit(
        self,
        request: PlacementRequest,
        decision: PlacementDecision,
        state: _SimulationState,
    ) -> None:
        target = state.workers[decision.worker_id]
        if decision.additional_hbm_bytes > target.free_hbm_bytes:
            raise RuntimeError("placement commit exceeds safe free HBM")
        target.free_hbm_bytes -= decision.additional_hbm_bytes
        model = target.models.get(request.manifest_digest)
        model_host = 0 if model is None else model.pinned_host_bytes
        target.models[request.manifest_digest] = _ModelInventory(
            request.model_bytes, model_host
        )

        if request.state_bytes:
            key = (request.session_id, request.state_id or "")
            target_prior = target.states.get(key)
            for worker_id, worker in state.workers.items():
                prior = worker.states.get(key)
                if prior is None:
                    continue
                if worker_id != decision.worker_id:
                    worker.free_hbm_bytes += prior.hbm_bytes
                    worker.states.pop(key)
            target.states[key] = _StateInventory(
                request.session_epoch,
                request.state_bytes,
                0 if target_prior is None else target_prior.pinned_host_bytes,
                request.state_reconstructible,
            )
        target.availability_ms = request.arrival_time_ms + decision.cost.latency_ms

    def _state_source(
        self, request: PlacementRequest, state: _SimulationState
    ) -> Optional[str]:
        if request.state_bytes == 0:
            return None
        key = (request.session_id, request.state_id or "")
        sources = []
        for worker_id, worker in state.workers.items():
            item = worker.states.get(key)
            if item is None or item.session_epoch != request.session_epoch:
                continue
            if item.hbm_bytes + item.pinned_host_bytes < request.state_bytes:
                continue
            sources.append(worker_id)
        if len(sources) > 1:
            raise PlacementValidationError(
                "private state is visible at the current epoch on multiple workers"
            )
        return sources[0] if sources else None

    def _state_from_snapshot(
        self, snapshot: Mapping[str, Any]
    ) -> _SimulationState:
        if not isinstance(snapshot, Mapping):
            raise PlacementValidationError("placement snapshot must be a mapping")
        if snapshot.get("schema") != RESOURCE_REPORT_SCHEMA:
            raise PlacementValidationError("placement snapshot schema is unsupported")
        observed_at = _mapping_float(snapshot, "observed_at")
        workers_obj = snapshot.get("workers")
        if not isinstance(workers_obj, Mapping):
            raise PlacementValidationError("placement snapshot workers must be a mapping")
        workers: Dict[str, _SimWorker] = {}
        for worker_id, entry_obj in workers_obj.items():
            _require_identifier(worker_id, "worker_id")
            if worker_id not in self.profiles:
                raise PlacementValidationError(
                    "fresh worker has no placement profile: %s" % worker_id
                )
            if not isinstance(entry_obj, Mapping):
                raise PlacementValidationError("worker snapshot entry must be a mapping")
            fresh_until = _mapping_float(entry_obj, "fresh_until")
            fresh_for_ms = (fresh_until - observed_at) * 1000.0
            if fresh_for_ms <= 0:
                raise PlacementValidationError("snapshot contains an expired worker")
            report_obj = entry_obj.get("report")
            if not isinstance(report_obj, Mapping):
                raise PlacementValidationError("worker report must be a mapping")
            if report_obj.get("schema") != RESOURCE_REPORT_SCHEMA:
                raise PlacementValidationError("worker report schema is unsupported")
            if report_obj.get("worker_id") != worker_id:
                raise PlacementValidationError("worker report ID contradicts snapshot key")
            hbm_obj = report_obj.get("hbm")
            queues_obj = report_obj.get("queues")
            if not isinstance(hbm_obj, Mapping) or not isinstance(queues_obj, Mapping):
                raise PlacementValidationError("worker memory/queue report is malformed")
            free_hbm = _mapping_counter(hbm_obj, "free_bytes")
            active = _mapping_counter(queues_obj, "active_executions")
            queued = _mapping_counter(queues_obj, "queued_executions")
            profile = self.profiles[worker_id]
            models: Dict[str, _ModelInventory] = {}
            for item in _mapping_list(report_obj, "resident_models"):
                digest = item.get("manifest_digest")
                _require_digest(digest, "manifest_digest")
                typed_digest = cast(str, digest)
                if typed_digest in models:
                    raise PlacementValidationError(
                        "worker snapshot contains duplicate model inventory"
                    )
                models[typed_digest] = _ModelInventory(
                    _mapping_counter(item, "hbm_bytes"),
                    _mapping_counter(item, "pinned_host_bytes"),
                )
            states: Dict[Tuple[str, str], _StateInventory] = {}
            for item in _mapping_list(report_obj, "private_states"):
                session_id = item.get("session_id")
                state_id = item.get("state_id")
                _require_identifier(session_id, "session_id")
                _require_identifier(state_id, "state_id")
                reconstructible = item.get("reconstructible")
                if not isinstance(reconstructible, bool):
                    raise PlacementValidationError("reconstructible must be a boolean")
                state_key = (cast(str, session_id), cast(str, state_id))
                if state_key in states:
                    raise PlacementValidationError(
                        "worker snapshot contains duplicate private state inventory"
                    )
                states[state_key] = _StateInventory(
                    _mapping_positive_counter(item, "session_epoch"),
                    _mapping_counter(item, "hbm_bytes"),
                    _mapping_counter(item, "pinned_host_bytes"),
                    reconstructible,
                )
            workers[worker_id] = _SimWorker(
                free_hbm,
                (active + queued) * profile.queue_service_ms,
                fresh_for_ms,
                models,
                states,
            )
        return _SimulationState(workers)


def _oracle_key(
    total: float, decisions: Tuple[PlacementDecision, ...]
) -> Tuple[Any, ...]:
    return (
        total,
        tuple(
            (decision.worker_id, decision.state_action.value)
            for decision in decisions
        ),
    )


def _mapping_list(root: Mapping[str, Any], key: str) -> List[Mapping[str, Any]]:
    value = root.get(key)
    if not isinstance(value, list) or not all(isinstance(item, Mapping) for item in value):
        raise PlacementValidationError("%s must be a list of mappings" % key)
    return value


def _mapping_float(root: Mapping[str, Any], key: str) -> float:
    value = root.get(key)
    _require_nonnegative_float(value, key)
    return float(cast(float, value))


def _mapping_counter(root: Mapping[str, Any], key: str) -> int:
    value = root.get(key)
    _require_counter(value, key)
    return cast(int, value)


def _mapping_positive_counter(root: Mapping[str, Any], key: str) -> int:
    value = root.get(key)
    _require_positive_counter(value, key)
    return cast(int, value)


def _require_identifier(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value or not _IDENTIFIER.fullmatch(value):
        raise PlacementValidationError("%s is not a supported identifier" % name)
    if len(value.encode("ascii")) > MAX_PLACEMENT_IDENTIFIER_BYTES:
        raise PlacementValidationError("%s exceeds identifier byte limit" % name)


def _require_digest(value: Any, name: str) -> None:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise PlacementValidationError("%s must be a lowercase SHA-256 digest" % name)


def _require_counter(value: Any, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > MAX_RESOURCE_VALUE
    ):
        raise PlacementValidationError(
            "%s must be an integer in [0, %d]" % (name, MAX_RESOURCE_VALUE)
        )


def _require_positive_counter(value: Any, name: str) -> None:
    _require_counter(value, name)
    if value == 0:
        raise PlacementValidationError("%s must be positive" % name)


def _require_nonnegative_float(value: Any, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise PlacementValidationError("%s must be finite and nonnegative" % name)


def _require_positive_float(value: Any, name: str) -> None:
    _require_nonnegative_float(value, name)
    if value == 0:
        raise PlacementValidationError("%s must be positive" % name)
