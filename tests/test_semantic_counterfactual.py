from __future__ import annotations

from dataclasses import replace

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
    ValidityEvidence,
    compare_counterfactual,
    _compare_counterfactual_unsealed,
    decide,
)


def _identity(digest: str | None = "a" * 64, version: str | None = "7"):
    return ComponentIdentity("display-name", digest, version, "b" * 64, "c" * 64)


def _request(*, resident=None, size=120, active=0, queue=0, latency=10.0):
    return DecisionInput(
        requested=_identity(),
        resident=resident,
        telemetry=ExplicitTelemetry(size, latency, active, queue),
    )


def _policy(*, free=100):
    return ControllerPolicy(
        memory_budget_bytes=1_000,
        used_memory_bytes=1_000 - free,
        prefetch_queue_depth=2,
        prefetch_load_latency_ms=5.0,
    )


def _semantic(**kwargs):
    observed = {
        SemanticField.STORAGE_TOPOLOGY: "topology",
        SemanticField.EFFECT_VERSION: "effect",
        SemanticField.GUARD_VALIDITY: "guard",
    }
    present = {field for field, name in observed.items() if kwargs.get(name) is not None}
    return SemanticEvidence(
        observation_digest="sha256:sealed-observation",
        natural_link_observed=kwargs.pop("natural_link_observed", True),
        observed_irrelevant=frozenset(set(SemanticField) - present),
        **kwargs,
    )


def test_content_complete_identity_matches_explicit_retain():
    result = compare_counterfactual(_request(resident=_identity()), _policy())
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK
    assert result.explicit.action is Action.RETAIN
    assert result.semantic.action is Action.REFUSE_UNKNOWN


def test_name_only_identity_is_refused_not_treated_as_a_cache_key():
    request = replace(_request(), requested=_identity(None, None))
    result = compare_counterfactual(request, _policy())
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK
    assert result.explicit.action is Action.REFUSE_UNKNOWN
    assert result.explicit.required_bytes is None


def test_same_name_different_content_loads_instead_of_false_hit():
    resident = ComponentIdentity("display-name", "b" * 64, "6", "b" * 64, "c" * 64)
    request = _request(resident=resident, size=20)
    assert decide(request, _policy()).action is Action.LOAD


def test_natural_tied_storage_can_change_admission_action():
    semantic = _semantic(
        topology=StorageTopologyEvidence(
            incremental_unique_bytes=60,
            natural_physical_link=True,
        )
    )
    result = _compare_counterfactual_unsealed(_request(), _policy(), semantic)
    assert result.status is ComparisonStatus.DIFFERENTIAL_OBSERVED
    assert result.explicit.action is Action.EVICT
    assert result.semantic.action is Action.LOAD
    assert result.semantic.required_bytes == 60
    assert result.changed_fields == (SemanticField.STORAGE_TOPOLOGY,)


def test_topology_without_a_natural_link_is_indeterminate_not_zero():
    semantic = _semantic(
        topology=StorageTopologyEvidence(
            incremental_unique_bytes=60,
            natural_physical_link=False,
        ),
        natural_link_observed=False,
    )
    result = _compare_counterfactual_unsealed(_request(), _policy(), semantic)
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK
    assert result.explicit.action is Action.EVICT
    assert result.semantic.action is Action.REFUSE_UNKNOWN


def test_unknown_topology_is_explicitly_indeterminate():
    semantic = SemanticEvidence(
        observation_digest="sha256:sealed-observation",
        natural_link_observed=False,
        unknown_fields=frozenset({SemanticField.STORAGE_TOPOLOGY}),
        observed_irrelevant=frozenset(
            {SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY}
        ),
    )
    result = _compare_counterfactual_unsealed(_request(), _policy(), semantic)
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK
    assert result.changed_fields == tuple(
        sorted(SemanticField, key=lambda item: item.value)
    )
    assert result.semantic.action is Action.REFUSE_UNKNOWN


@pytest.mark.parametrize("field", ["effect", "guard"])
def test_stale_validity_changes_action_only_with_natural_physical_link(field):
    request = _request(resident=_identity(), size=20)
    kind = (
        SemanticField.EFFECT_VERSION
        if field == "effect"
        else SemanticField.GUARD_VALIDITY
    )
    linked = _semantic(**{field: ValidityEvidence(kind, "1" * 64, "2" * 64, True)})
    result = _compare_counterfactual_unsealed(request, _policy(), linked)
    assert result.status is ComparisonStatus.DIFFERENTIAL_OBSERVED
    assert result.explicit.action is Action.RETAIN
    assert result.semantic.action is Action.LOAD

    unlinked = _semantic(
        **{field: ValidityEvidence(kind, "1" * 64, "2" * 64, False)},
        natural_link_observed=False,
    )
    result = _compare_counterfactual_unsealed(request, _policy(), unlinked)
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK
    assert result.explicit.action is Action.RETAIN
    assert result.semantic.action is Action.REFUSE_UNKNOWN


def test_linked_current_validity_matches_explicit():
    semantic = _semantic(
        effect=ValidityEvidence(
            SemanticField.EFFECT_VERSION, "1" * 64, "1" * 64, True
        ),
        guard=ValidityEvidence(
            SemanticField.GUARD_VALIDITY, "2" * 64, "2" * 64, True
        ),
    )
    result = _compare_counterfactual_unsealed(_request(resident=_identity()), _policy(), semantic)
    assert result.status is ComparisonStatus.MATCHED_EXPLICIT
    assert result.explicit == result.semantic


def test_identical_inputs_are_deterministic_and_not_mutated():
    request = _request(size=20, queue=3, latency=12.0)
    policy = _policy()
    first = _compare_counterfactual_unsealed(request, policy, _semantic())
    second = _compare_counterfactual_unsealed(request, policy, _semantic())
    assert first == second
    assert first.explicit.action is Action.PREFETCH
    assert request.telemetry.measured_unique_bytes == 20
    assert policy.free_bytes == 100


def test_same_action_with_different_bytes_is_not_a_physical_differential():
    result = _compare_counterfactual_unsealed(
        _request(size=20),
        _policy(free=100),
        _semantic(topology=StorageTopologyEvidence(10, True)),
    )
    assert result.explicit.action is result.semantic.action is Action.LOAD
    assert result.status is ComparisonStatus.MATCHED_EXPLICIT


def test_negative_measurements_are_rejected_instead_of_normalized():
    with pytest.raises(ValueError):
        ExplicitTelemetry(-1, 1.0, 0, 0)
    with pytest.raises(ValueError):
        StorageTopologyEvidence(-1, True)
    with pytest.raises(ValueError):
        ExplicitTelemetry(1, float("nan"), 0, 0)


def test_semantic_field_omission_is_rejected_not_treated_as_irrelevant():
    with pytest.raises(ValueError, match="every semantic field"):
        SemanticEvidence(
            observation_digest="sha256:sealed-observation",
            natural_link_observed=True,
        )
    with pytest.raises(ValueError, match="immutable frozensets"):
        SemanticEvidence(
            observation_digest="synthetic",
            natural_link_observed=False,
            unknown_fields=set(SemanticField),  # type: ignore[arg-type]
        )


def test_digest_prefix_is_canonicalized_for_component_identity():
    bare = _identity("a" * 64)
    prefixed = _identity("sha256:" + "a" * 64)
    assert bare == prefixed
    assert bare.content_key == prefixed.content_key


def test_validity_evidence_rejects_stringly_typed_kind():
    with pytest.raises(ValueError, match="kind"):
        ValidityEvidence(  # type: ignore[arg-type]
            "effect_version", "1" * 64, "1" * 64, True
        )


def test_semantic_differential_references_exact_sealed_observation():
    semantic = _semantic(
        topology=StorageTopologyEvidence(60, True),
    )
    result = _compare_counterfactual_unsealed(_request(), _policy(), semantic)
    assert result.status is ComparisonStatus.DIFFERENTIAL_OBSERVED
    assert result.observation_digest == "sha256:sealed-observation"


def test_field_level_link_cannot_bypass_missing_observation_level_link():
    semantic = _semantic(
        topology=StorageTopologyEvidence(60, True),
        natural_link_observed=False,
    )
    result = _compare_counterfactual_unsealed(_request(), _policy(), semantic)
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK
    assert result.explicit.action is Action.EVICT
    assert result.semantic.action is Action.REFUSE_UNKNOWN


def test_public_api_rejects_caller_asserted_semantic_provenance():
    with pytest.raises(ValueError, match="sealed"):
        compare_counterfactual(
            _request(),
            _policy(),
            _semantic(topology=StorageTopologyEvidence(60, True)),
        )
