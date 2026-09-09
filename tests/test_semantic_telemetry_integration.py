from dataclasses import replace

import pytest

from experiments.semantic_telemetry.core import EvidenceState, ObservationLedger, PhysicalSample
from experiments.semantic_telemetry.counterfactual import (
    Action, ComparisonStatus, ComponentIdentity, ControllerPolicy, DecisionInput, ExplicitTelemetry,
    SemanticEvidence, SemanticField, StorageTopologyEvidence,
)
from experiments.semantic_telemetry.integration import (
    compare_sealed_counterfactual, controller_policy_digest, decision_input_digest,
)
from tests.test_semantic_telemetry_core import (
    _attestation_verifier, _field, _observation, _reattest,
)


def _request():
    return DecisionInput(
        ComponentIdentity("model", "a" * 64, "g1", "b" * 64, "c" * 64), None,
        ExplicitTelemetry(4096, 10.0, 0, 0),
    )


def _policy():
    return ControllerPolicy(8192, 0)


def _ledger():
    return ObservationLedger(_attestation_verifier)


def _bound_observation(*, action="REFUSE_UNKNOWN", allocated_after=100):
    request = _request()
    policy = _policy()
    original = _observation()
    return _reattest(replace(
        original,
        request_digest=decision_input_digest(request),
        action_outcome=replace(
            original.action_outcome,
            action=action,
            outcome="REFUSED" if action == "REFUSE_UNKNOWN" else "SUCCESS",
            decision_input_digest=decision_input_digest(request),
            policy_digest=controller_policy_digest(policy),
        ),
        after=PhysicalSample(
            original.event_id, 10_000_030, allocated_after, 400, 1000
        ),
    ))


def test_ledger_derives_link_and_binds_semantic_value():
    topology = StorageTopologyEvidence(4096, True)
    observation = _bound_observation()
    ledger = _ledger()
    digest = ledger.seal(observation)
    semantic = SemanticEvidence(
        observation_digest=digest,
        natural_link_observed=False,
        topology=topology,
        unknown_fields=frozenset(
            {SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY}
        ),
    )
    result = compare_sealed_counterfactual(ledger, digest, _request(), _policy(), semantic)
    assert result.observation_digest == digest


def test_unsealed_or_rebound_digest_is_rejected():
    ledger = _ledger()
    digest = ledger.seal(_bound_observation())
    semantic = SemanticEvidence(
        observation_digest="forged",
        natural_link_observed=True,
        unknown_fields=frozenset(set(SemanticField)),
    )
    with pytest.raises(ValueError, match="different observation"):
        compare_sealed_counterfactual(ledger, digest, _request(), _policy(), semantic)
    with pytest.raises(KeyError):
        compare_sealed_counterfactual(ledger, "absent", _request(), _policy(), semantic)


def test_post_hoc_value_or_link_cannot_reuse_sealed_digest():
    observation = _bound_observation()
    ledger = _ledger()
    digest = ledger.seal(observation)
    changed = SemanticEvidence(
        observation_digest=digest,
        natural_link_observed=True,
        topology=StorageTopologyEvidence(1, True),
        unknown_fields=frozenset(
            {SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY}
        ),
    )
    with pytest.raises(ValueError, match="topology byte evidence"):
        compare_sealed_counterfactual(ledger, digest, _request(), _policy(), changed)


def test_sealed_unknown_cannot_be_recast_as_observed():
    observation = _reattest(replace(
        _bound_observation(), topology=_field(EvidenceState.UNKNOWN)
    ))
    ledger = _ledger()
    digest = ledger.seal(observation)
    semantic = SemanticEvidence(
        observation_digest=digest,
        natural_link_observed=True,
        topology=StorageTopologyEvidence(1, True),
        observed_irrelevant=frozenset(
            {SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY}
        ),
    )
    with pytest.raises(ValueError, match="disposition"):
        compare_sealed_counterfactual(ledger, digest, _request(), _policy(), semantic)


def test_observation_cannot_be_reused_for_an_unrelated_request_or_policy():
    ledger = _ledger()
    observation = _bound_observation()
    digest = ledger.seal(observation)
    semantic = SemanticEvidence(
        observation_digest=digest,
        natural_link_observed=True,
        topology=StorageTopologyEvidence(4096, True),
        unknown_fields=frozenset(
            {SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY}
        ),
    )
    other_request = replace(
        _request(),
        requested=ComponentIdentity("model", "b" * 64, "g1", "b" * 64, "c" * 64),
    )
    with pytest.raises(ValueError, match="decision input"):
        compare_sealed_counterfactual(
            ledger, digest, other_request, _policy(), semantic
        )
    with pytest.raises(ValueError, match="controller policy"):
        compare_sealed_counterfactual(
            ledger, digest, _request(), ControllerPolicy(8192, 1), semantic
        )


def test_synthetic_irrelevance_cannot_close_the_natural_evidence_gate():
    observation = replace(
        _bound_observation(),
        provenance_kind="synthetic",
        source="synthetic-fixture",
        source_attestation_digest=None,
        topology=_field(EvidenceState.IRRELEVANT),
        effects=_field(EvidenceState.IRRELEVANT),
        guard=_field(EvidenceState.IRRELEVANT),
    )
    ledger = ObservationLedger()
    digest = ledger.seal(observation)
    semantic = SemanticEvidence(
        observation_digest=digest,
        natural_link_observed=True,
        observed_irrelevant=frozenset(SemanticField),
    )
    result = compare_sealed_counterfactual(
        ledger, digest, _request(), _policy(), semantic
    )
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK
    assert result.semantic.action is Action.REFUSE_UNKNOWN
