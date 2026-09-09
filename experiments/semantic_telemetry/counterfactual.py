"""Pure counterfactual controller for the corrected semantic gate S.

This module is deliberately not a scheduler.  It holds one explicit policy fixed
and asks whether adding storage/effect/guard evidence changes that policy's
decision.  Missing natural evidence is represented as missing; it is never
coerced to zero, false, or "irrelevant".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import re
from typing import FrozenSet, Optional


class Action(str, Enum):
    RETAIN = "RETAIN"
    LOAD = "LOAD"
    EVICT = "EVICT"
    PREFETCH = "PREFETCH"
    REFUSE_UNKNOWN = "REFUSE_UNKNOWN"


class ComparisonStatus(str, Enum):
    MATCHED_EXPLICIT = "MATCHED_EXPLICIT"
    DIFFERENTIAL_OBSERVED = "DIFFERENTIAL_OBSERVED"
    INDETERMINATE_MISSING_NATURAL_LINK = "INDETERMINATE_MISSING_NATURAL_LINK"


class SemanticField(str, Enum):
    STORAGE_TOPOLOGY = "storage_topology"
    EFFECT_VERSION = "effect_version"
    GUARD_VALIDITY = "guard_validity"


@dataclass(frozen=True)
class ComponentIdentity:
    """Content-complete identity; a display name is never an identity key."""

    name: str
    content_digest: Optional[str]
    version: Optional[str]
    runtime_digest: Optional[str]
    configuration_digest: Optional[str]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("component name must be a nonempty string")
        for label, value in (
            ("content_digest", self.content_digest),
            ("version", self.version),
            ("runtime_digest", self.runtime_digest),
            ("configuration_digest", self.configuration_digest),
        ):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{label} must be a nonempty string or None")
        for label in ("content_digest", "runtime_digest", "configuration_digest"):
            value = getattr(self, label)
            if value is None:
                continue
            digest = value.removeprefix("sha256:")
            if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"{label} must be a SHA-256 digest")
            object.__setattr__(self, label, digest)

    @property
    def complete(self) -> bool:
        return bool(
            self.content_digest
            and self.version
            and self.runtime_digest
            and self.configuration_digest
        )

    @property
    def content_key(self) -> Optional[tuple[str, str, str, str]]:
        if not self.complete:
            return None
        return (  # type: ignore[return-value]
            self.content_digest,
            self.version,
            self.runtime_digest,
            self.configuration_digest,
        )


@dataclass(frozen=True)
class ExplicitTelemetry:
    """Information available to a competent explicit component controller."""

    measured_unique_bytes: int
    measured_load_latency_ms: float
    active_uses: int
    queue_depth: int

    def __post_init__(self) -> None:
        if type(self.measured_unique_bytes) is not int or self.measured_unique_bytes < 0:
            raise ValueError("measured_unique_bytes must be nonnegative")
        if type(self.measured_load_latency_ms) not in (int, float):
            raise ValueError("measured_load_latency_ms must be numeric")
        if self.measured_load_latency_ms < 0:
            raise ValueError("measured_load_latency_ms must be nonnegative")
        if not math.isfinite(self.measured_load_latency_ms):
            raise ValueError("measured_load_latency_ms must be finite")
        if type(self.active_uses) is not int or type(self.queue_depth) is not int:
            raise ValueError("active_uses and queue_depth must be integers")
        if self.active_uses < 0 or self.queue_depth < 0:
            raise ValueError("active_uses and queue_depth must be nonnegative")


@dataclass(frozen=True)
class DecisionInput:
    requested: ComponentIdentity
    resident: Optional[ComponentIdentity]
    telemetry: ExplicitTelemetry


@dataclass(frozen=True)
class ControllerPolicy:
    memory_budget_bytes: int
    used_memory_bytes: int
    prefetch_queue_depth: int = 1
    prefetch_load_latency_ms: float = 1.0

    def __post_init__(self) -> None:
        if type(self.memory_budget_bytes) is not int or type(self.used_memory_bytes) is not int:
            raise ValueError("memory values must be integers")
        if self.memory_budget_bytes < 0 or self.used_memory_bytes < 0:
            raise ValueError("memory values must be nonnegative")
        if self.used_memory_bytes > self.memory_budget_bytes:
            raise ValueError("used memory cannot exceed the policy budget")
        if type(self.prefetch_queue_depth) is not int:
            raise ValueError("prefetch_queue_depth must be an integer")
        if type(self.prefetch_load_latency_ms) not in (int, float):
            raise ValueError("prefetch_load_latency_ms must be numeric")
        if self.prefetch_queue_depth < 0 or self.prefetch_load_latency_ms < 0:
            raise ValueError("prefetch thresholds must be nonnegative")
        if not math.isfinite(self.prefetch_load_latency_ms):
            raise ValueError("prefetch_load_latency_ms must be finite")

    @property
    def free_bytes(self) -> int:
        return self.memory_budget_bytes - self.used_memory_bytes


@dataclass(frozen=True)
class StorageTopologyEvidence:
    """Observed incremental allocation after cross-component storage sharing."""

    incremental_unique_bytes: int
    natural_physical_link: bool

    def __post_init__(self) -> None:
        if type(self.incremental_unique_bytes) is not int or self.incremental_unique_bytes < 0:
            raise ValueError("incremental_unique_bytes must be nonnegative")
        if type(self.natural_physical_link) is not bool:
            raise ValueError("natural_physical_link must be boolean")


@dataclass(frozen=True)
class ValidityEvidence:
    """Identity-complete effect or guard comparison from one authority."""

    evidence_kind: SemanticField
    expected_identity_digest: str
    observed_identity_digest: str
    natural_physical_link: bool

    def __post_init__(self) -> None:
        if type(self.evidence_kind) is not SemanticField or self.evidence_kind not in {
            SemanticField.EFFECT_VERSION,
            SemanticField.GUARD_VALIDITY,
        }:
            raise ValueError("validity evidence kind must be effect or guard")
        if type(self.natural_physical_link) is not bool:
            raise ValueError("natural link must be boolean")
        for label in ("expected_identity_digest", "observed_identity_digest"):
            value = getattr(self, label)
            if not isinstance(value, str):
                raise ValueError(f"{label} must be a SHA-256 digest")
            digest = value.removeprefix("sha256:")
            if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"{label} must be a SHA-256 digest")
            object.__setattr__(self, label, digest)

    @property
    def current(self) -> bool:
        return self.expected_identity_digest == self.observed_identity_digest


@dataclass(frozen=True)
class SemanticEvidence:
    """Exhaustive semantic disposition tied to one sealed observation.

    A caller cannot obtain a semantic result by merely omitting a field.  Every
    field is observed, explicitly unknown, or source-groundedly irrelevant.
    """

    observation_digest: str
    natural_link_observed: bool
    topology: Optional[StorageTopologyEvidence] = None
    effect: Optional[ValidityEvidence] = None
    guard: Optional[ValidityEvidence] = None
    unknown_fields: FrozenSet[SemanticField] = field(default_factory=frozenset)
    observed_irrelevant: FrozenSet[SemanticField] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not isinstance(self.observation_digest, str) or not self.observation_digest:
            raise ValueError("semantic evidence must reference a sealed observation digest")
        if type(self.natural_link_observed) is not bool:
            raise ValueError("natural_link_observed must be boolean")
        if type(self.unknown_fields) is not frozenset or type(
            self.observed_irrelevant
        ) is not frozenset:
            raise ValueError("semantic dispositions must be immutable frozensets")
        if any(type(item) is not SemanticField for item in self.unknown_fields):
            raise ValueError("unknown_fields contains an invalid semantic field")
        if any(type(item) is not SemanticField for item in self.observed_irrelevant):
            raise ValueError("observed_irrelevant contains an invalid semantic field")
        observed = {
            semantic_field
            for semantic_field, value in (
                (SemanticField.STORAGE_TOPOLOGY, self.topology),
                (SemanticField.EFFECT_VERSION, self.effect),
                (SemanticField.GUARD_VALIDITY, self.guard),
            )
            if value is not None
        }
        if observed & self.unknown_fields or observed & self.observed_irrelevant:
            raise ValueError("a semantic field cannot have two dispositions")
        if self.unknown_fields & self.observed_irrelevant:
            raise ValueError("unknown and observed-irrelevant fields must be disjoint")
        if observed | set(self.unknown_fields) | set(self.observed_irrelevant) != set(SemanticField):
            raise ValueError("every semantic field needs an observed, unknown, or irrelevant disposition")


@dataclass(frozen=True)
class Decision:
    action: Action
    required_bytes: Optional[int]
    reason: str


@dataclass(frozen=True)
class CounterfactualResult:
    status: ComparisonStatus
    explicit: Decision
    semantic: Decision
    changed_fields: tuple[SemanticField, ...]
    reason: str
    observation_digest: Optional[str]


def _same_content(left: Optional[ComponentIdentity], right: ComponentIdentity) -> bool:
    return left is not None and left.content_key == right.content_key


def _semantic_link_problem(evidence: Optional[SemanticEvidence]) -> tuple[SemanticField, ...]:
    if evidence is None:
        return ()
    missing = set(evidence.unknown_fields)
    if not evidence.natural_link_observed:
        missing.update(SemanticField)
    if evidence.topology is not None and not evidence.topology.natural_physical_link:
        missing.add(SemanticField.STORAGE_TOPOLOGY)
    if evidence.effect is not None and not evidence.effect.natural_physical_link:
        missing.add(SemanticField.EFFECT_VERSION)
    if evidence.guard is not None and not evidence.guard.natural_physical_link:
        missing.add(SemanticField.GUARD_VALIDITY)
    return tuple(sorted(missing, key=lambda item: item.value))


def _decide_unsealed(
    request: DecisionInput,
    policy: ControllerPolicy,
    semantic: Optional[SemanticEvidence] = None,
) -> Decision:
    """Apply one deterministic policy to explicit or semantic-on evidence.

    Semantic facts lacking a natural physical link are intentionally ignored here;
    :func:`compare_counterfactual` labels the comparison indeterminate.  This keeps
    a synthetic stale bit from manufacturing a scheduler decision.
    """

    if not request.requested.complete:
        return Decision(Action.REFUSE_UNKNOWN, None, "incomplete content/version identity")
    if request.resident is not None and not request.resident.complete:
        return Decision(Action.REFUSE_UNKNOWN, None, "resident has incomplete identity")
    if semantic is not None and semantic.unknown_fields:
        fields = ",".join(sorted(item.value for item in semantic.unknown_fields))
        return Decision(
            Action.REFUSE_UNKNOWN,
            None,
            f"required semantic evidence is unknown: {fields}",
        )
    if semantic is not None and _semantic_link_problem(semantic):
        return Decision(
            Action.REFUSE_UNKNOWN,
            None,
            "semantic evidence lacks a sealed natural physical link",
        )

    linked_effect_stale = (
        semantic is not None
        and semantic.natural_link_observed
        and semantic.effect is not None
        and semantic.effect.natural_physical_link
        and not semantic.effect.current
    )
    linked_guard_stale = (
        semantic is not None
        and semantic.natural_link_observed
        and semantic.guard is not None
        and semantic.guard.natural_physical_link
        and not semantic.guard.current
    )
    resident_valid = _same_content(request.resident, request.requested)
    if resident_valid and not linked_effect_stale and not linked_guard_stale:
        return Decision(Action.RETAIN, 0, "content-complete resident artifact is valid")

    required = request.telemetry.measured_unique_bytes
    if (
        semantic is not None
        and semantic.natural_link_observed
        and semantic.topology is not None
        and semantic.topology.natural_physical_link
    ):
        required = semantic.topology.incremental_unique_bytes

    # Active use prevents eviction of a resident artifact, but a stale artifact
    # still needs a replacement load.  The action describes the requested
    # component; victim selection remains outside this experiment.
    if required > policy.free_bytes:
        return Decision(Action.EVICT, required, "admission requires freeing memory")

    high_value_prefetch = (
        request.telemetry.queue_depth >= policy.prefetch_queue_depth
        and request.telemetry.measured_load_latency_ms >= policy.prefetch_load_latency_ms
        and request.telemetry.active_uses == 0
    )
    if high_value_prefetch:
        return Decision(Action.PREFETCH, required, "queued demand and load cost justify prefetch")
    return Decision(Action.LOAD, required, "requested content is absent or invalid")


def _compare_counterfactual_unsealed(
    request: DecisionInput,
    policy: ControllerPolicy,
    semantic: Optional[SemanticEvidence] = None,
) -> CounterfactualResult:
    """Compare semantic-on and explicit decisions under the identical policy."""

    explicit = _decide_unsealed(request, policy, None)
    if semantic is None:
        return CounterfactualResult(
            ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK,
            explicit,
            Decision(Action.REFUSE_UNKNOWN, None, "semantic evidence is absent"),
            tuple(sorted(SemanticField, key=lambda item: item.value)),
            "semantic evidence is absent",
            None,
        )
    semantic_decision = _decide_unsealed(request, policy, semantic)
    missing_links = _semantic_link_problem(semantic)
    if missing_links:
        return CounterfactualResult(
            ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK,
            explicit,
            semantic_decision,
            missing_links,
            "semantic evidence is missing an observed natural physical link",
            semantic.observation_digest if semantic is not None else None,
        )

    if explicit.action is semantic_decision.action:
        return CounterfactualResult(
            ComparisonStatus.MATCHED_EXPLICIT,
            explicit,
            semantic_decision,
            (),
            "the additional linked semantics do not change the fixed policy decision",
            semantic.observation_digest if semantic is not None else None,
        )

    # Name only fields that independently reproduce the differential.  Merely
    # being present in a record is not evidence that a field changed the action.
    changed: list[SemanticField] = []
    if semantic is not None:
        candidates = (
            (SemanticField.STORAGE_TOPOLOGY, "topology"),
            (SemanticField.EFFECT_VERSION, "effect"),
            (SemanticField.GUARD_VALIDITY, "guard"),
        )
        for semantic_field, attribute in candidates:
            value = getattr(semantic, attribute)
            if value is None:
                continue
            isolated = SemanticEvidence(
                observation_digest=semantic.observation_digest,
                natural_link_observed=semantic.natural_link_observed,
                **{attribute: value},
                observed_irrelevant=frozenset(set(SemanticField) - {semantic_field}),
            )
            if _decide_unsealed(request, policy, isolated).action is not explicit.action:
                changed.append(semantic_field)
    return CounterfactualResult(
        ComparisonStatus.DIFFERENTIAL_OBSERVED,
        explicit,
        semantic_decision,
        tuple(changed),
        "linked semantic evidence changes the fixed policy decision",
        semantic.observation_digest if semantic is not None else None,
    )


def decide(
    request: DecisionInput,
    policy: ControllerPolicy,
    semantic: Optional[SemanticEvidence] = None,
) -> Decision:
    """Public explicit decision API; semantic decisions require a sealed ledger."""

    if semantic is not None:
        raise ValueError("semantic decisions require compare_sealed_counterfactual")
    return _decide_unsealed(request, policy, None)


def compare_counterfactual(
    request: DecisionInput,
    policy: ControllerPolicy,
    semantic: Optional[SemanticEvidence] = None,
) -> CounterfactualResult:
    """Public API that refuses caller-asserted semantic provenance."""

    if semantic is not None:
        raise ValueError("semantic comparisons require compare_sealed_counterfactual")
    return _compare_counterfactual_unsealed(request, policy, None)
