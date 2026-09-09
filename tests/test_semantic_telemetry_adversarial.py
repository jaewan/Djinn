"""Adversarial invariants for the semantic-telemetry evidence instrument.

These tests intentionally exercise public contracts rather than implementation
helpers.  A failing test is an identity/provenance finding: do not weaken the
oracle merely to make a synthetic demonstration pass.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from experiments.semantic_telemetry.counterfactual import (
    Action,
    ComparisonStatus,
    ComponentIdentity,
    ControllerPolicy,
    DecisionInput,
    ExplicitTelemetry,
    SemanticEvidence,
    SemanticField,
    StorageTopologyEvidence,
    compare_counterfactual,
    _compare_counterfactual_unsealed,
)


def _request(*, requested_digest: str = "a" * 64, resident_digest: str = "a" * 64):
    return DecisionInput(
        requested=ComponentIdentity(
            "model", requested_digest, "generation-7", "c" * 64, "d" * 64
        ),
        resident=ComponentIdentity(
            "model", resident_digest, "generation-7", "c" * 64, "d" * 64
        ),
        telemetry=ExplicitTelemetry(
            measured_unique_bytes=4096,
            measured_load_latency_ms=25.0,
            active_uses=0,
            queue_depth=0,
        ),
    )


def _policy() -> ControllerPolicy:
    return ControllerPolicy(memory_budget_bytes=8192, used_memory_bytes=0)


def test_component_key_covers_content_not_display_name() -> None:
    """Same human-readable component name must not alias different bytes."""

    result = compare_counterfactual(
        _request(requested_digest="a" * 64, resident_digest="b" * 64), _policy()
    )
    assert result.explicit.action is Action.LOAD
    assert result.semantic.action is Action.REFUSE_UNKNOWN
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK


@pytest.mark.parametrize(
    "missing",
    [SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY],
)
def test_unknown_validity_is_indeterminate_and_cannot_authorize_retain(missing) -> None:
    """Unknown effect/guard state must fail closed, never become implicit True."""

    result = _compare_counterfactual_unsealed(
        _request(),
        _policy(),
        SemanticEvidence(
            observation_digest="observation-1",
            natural_link_observed=True,
            unknown_fields=frozenset({missing}),
            observed_irrelevant=frozenset(set(SemanticField) - {missing}),
        ),
    )
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK
    assert missing in result.changed_fields
    assert result.semantic.action is Action.REFUSE_UNKNOWN


def test_unlinked_topology_cannot_manufacture_a_differential() -> None:
    evidence = SemanticEvidence(
        observation_digest="observation-1",
        natural_link_observed=False,
        topology=StorageTopologyEvidence(
            incremental_unique_bytes=1,
            natural_physical_link=False,
        ),
        observed_irrelevant=frozenset(
            {SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY}
        ),
    )
    result = _compare_counterfactual_unsealed(
        _request(requested_digest="a" * 64, resident_digest="b" * 64),
        ControllerPolicy(memory_budget_bytes=1024, used_memory_bytes=1024),
        evidence,
    )
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK
    assert SemanticField.STORAGE_TOPOLOGY in result.changed_fields
    assert result.semantic.action is Action.REFUSE_UNKNOWN


def test_counterfactual_does_not_mutate_its_inputs() -> None:
    request = _request(requested_digest="a" * 64, resident_digest="b" * 64)
    evidence = SemanticEvidence(
        observation_digest="observation-1",
        natural_link_observed=True,
        topology=StorageTopologyEvidence(1024, natural_physical_link=True),
        observed_irrelevant=frozenset(
            {SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY}
        ),
    )
    before = repr((request, evidence))
    first = _compare_counterfactual_unsealed(request, _policy(), evidence)
    second = _compare_counterfactual_unsealed(request, _policy(), evidence)
    assert repr((request, evidence)) == before
    assert first == second
    with pytest.raises(FrozenInstanceError):
        request.telemetry.queue_depth = 999  # type: ignore[misc]


def test_fabricated_natural_evidence_cannot_use_the_public_api() -> None:
    evidence = SemanticEvidence(
        observation_digest="fabricated",
        natural_link_observed=True,
        topology=StorageTopologyEvidence(1, True),
        observed_irrelevant=frozenset(
            {SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY}
        ),
    )
    with pytest.raises(ValueError, match="sealed"):
        compare_counterfactual(_request(), _policy(), evidence)
