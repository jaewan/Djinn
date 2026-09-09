"""Bind pure counterfactual inputs to a sealed semantic observation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from .core import EvidenceState, ObservationLedger, SemanticFieldRecord
from .counterfactual import (
    Action,
    ControllerPolicy,
    CounterfactualResult,
    DecisionInput,
    SemanticEvidence,
    SemanticField,
    StorageTopologyEvidence,
    ValidityEvidence,
    _compare_counterfactual_unsealed,
)


def _digest_payload(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def decision_input_digest(request: DecisionInput) -> str:
    def identity(value):
        if value is None:
            return None
        return {
            "name": value.name,
            "content_digest": value.content_digest,
            "version": value.version,
            "runtime_digest": value.runtime_digest,
            "configuration_digest": value.configuration_digest,
        }

    return _digest_payload(
        {
            "requested": identity(request.requested),
            "resident": identity(request.resident),
            "telemetry": {
                "measured_unique_bytes": request.telemetry.measured_unique_bytes,
                "measured_load_latency_ms": request.telemetry.measured_load_latency_ms,
                "active_uses": request.telemetry.active_uses,
                "queue_depth": request.telemetry.queue_depth,
            },
        }
    )


def controller_policy_digest(policy: ControllerPolicy) -> str:
    return _digest_payload(
        {
            "memory_budget_bytes": policy.memory_budget_bytes,
            "used_memory_bytes": policy.used_memory_bytes,
            "prefetch_queue_depth": policy.prefetch_queue_depth,
            "prefetch_load_latency_ms": policy.prefetch_load_latency_ms,
        }
    )


def evidence_value_digest(value: StorageTopologyEvidence | ValidityEvidence) -> str:
    if isinstance(value, StorageTopologyEvidence):
        payload = {"incremental_unique_bytes": value.incremental_unique_bytes}
    elif isinstance(value, ValidityEvidence):
        payload = {
            "evidence_kind": value.evidence_kind.value,
            "expected_identity_digest": value.expected_identity_digest,
            "observed_identity_digest": value.observed_identity_digest,
        }
    else:  # pragma: no cover - the type boundary is enforced by callers/tests
        raise TypeError("unsupported semantic evidence value")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _check_field(
    record: SemanticFieldRecord,
    field: SemanticField,
    value: StorageTopologyEvidence | ValidityEvidence | None,
    semantic: SemanticEvidence,
) -> None:
    if record.state is EvidenceState.UNKNOWN:
        if field not in semantic.unknown_fields or value is not None:
            raise ValueError(f"{field.value} disposition disagrees with sealed observation")
        return
    if record.state is EvidenceState.IRRELEVANT:
        if field not in semantic.observed_irrelevant or value is not None:
            raise ValueError(f"{field.value} disposition disagrees with sealed observation")
        return
    if value is None:
        raise ValueError(f"{field.value} value is not bound by the sealed digest")
    if field is not SemanticField.STORAGE_TOPOLOGY:
        if isinstance(value, ValidityEvidence) and value.evidence_kind is not field:
            raise ValueError(f"{field.value} evidence has the wrong identity kind")
        if evidence_value_digest(value) != record.evidence_digest:
            raise ValueError(f"{field.value} value is not bound by the sealed digest")
    if value.natural_physical_link != record.natural_physical_link:
        raise ValueError(f"{field.value} natural-link claim disagrees with sealed evidence")


def compare_sealed_counterfactual(
    ledger: ObservationLedger,
    observation_digest: str,
    request: DecisionInput,
    policy: ControllerPolicy,
    semantic: SemanticEvidence,
) -> CounterfactualResult:
    observation = ledger.resolve(observation_digest)
    if semantic.observation_digest != observation_digest:
        raise ValueError("semantic evidence references a different observation")
    request_digest = decision_input_digest(request)
    if observation.request_digest != request_digest:
        raise ValueError("sealed observation does not bind this decision input")
    if observation.action_outcome.policy_digest != controller_policy_digest(policy):
        raise ValueError("sealed observation does not bind this controller policy")
    if request.requested.content_digest != observation.artifact.component_digest:
        raise ValueError("requested component differs from the sealed artifact")
    if request.requested.version != observation.artifact.generation:
        raise ValueError("requested generation differs from the sealed artifact")
    if request.requested.runtime_digest != observation.artifact.runtime_digest:
        raise ValueError("requested runtime differs from the sealed artifact")
    if request.requested.configuration_digest != observation.artifact.configuration_digest:
        raise ValueError("requested configuration differs from the sealed artifact")
    if request.telemetry.measured_unique_bytes != observation.unique_storage_bytes:
        raise ValueError("explicit byte telemetry differs from sealed unique storage bytes")
    expected_latency_ns = int(round(request.telemetry.measured_load_latency_ms * 1_000_000))
    if observation.action_outcome.load_latency_ns != expected_latency_ns:
        raise ValueError("explicit load latency differs from the sealed action interval")
    _check_field(
        observation.topology,
        SemanticField.STORAGE_TOPOLOGY,
        semantic.topology,
        semantic,
    )
    if semantic.topology is not None:
        if semantic.topology.incremental_unique_bytes != observation.unique_storage_bytes:
            raise ValueError("topology byte evidence differs from sealed storage graph")
    _check_field(
        observation.effects,
        SemanticField.EFFECT_VERSION,
        semantic.effect,
        semantic,
    )
    _check_field(
        observation.guard,
        SemanticField.GUARD_VALIDITY,
        semantic.guard,
        semantic,
    )
    bound = replace(
        semantic,
        natural_link_observed=ledger.natural_link_observed(observation_digest),
    )
    result = _compare_counterfactual_unsealed(request, policy, bound)
    if observation.action_outcome.action != result.semantic.action.value:
        raise ValueError("recorded physical action differs from semantic decision")
    delta = observation.after.allocated_bytes - observation.before.allocated_bytes
    if observation.action_outcome.outcome == "REFUSED" and delta != 0:
        raise ValueError("refused action has a nonzero physical delta")
    if result.semantic.action is Action.REFUSE_UNKNOWN:
        if observation.action_outcome.outcome != "REFUSED":
            raise ValueError("REFUSE_UNKNOWN must record a refused outcome")
    if observation.action_outcome.outcome == "SUCCESS":
        if result.semantic.action in {Action.RETAIN, Action.REFUSE_UNKNOWN} and delta != 0:
            raise ValueError("no-allocation action has a nonzero physical delta")
        if result.semantic.action in {Action.LOAD, Action.PREFETCH} and delta < 0:
            raise ValueError("load/prefetch has a negative physical delta")
        if (
            result.semantic.action in {Action.LOAD, Action.PREFETCH}
            and result.semantic.required_bytes
            and delta == 0
        ):
            raise ValueError("positive-byte load/prefetch has no physical allocation")
        if result.semantic.action is Action.EVICT and delta > 0:
            raise ValueError("eviction has a positive physical delta")
    return result
