from __future__ import annotations

from dataclasses import replace
import hashlib
import hmac

import pytest
import torch

from experiments.semantic_telemetry.core import (
    ArtifactIdentity,
    EvidenceState,
    ObservationLedger,
    SemanticFieldRecord,
)
from experiments.semantic_telemetry.counterfactual import (
    Action,
    ComponentIdentity,
    ControllerPolicy,
    DecisionInput,
    ExplicitTelemetry,
    SemanticEvidence,
    SemanticField,
    StorageTopologyEvidence,
    ValidityEvidence,
)
from experiments.semantic_telemetry.integration import compare_sealed_counterfactual
from experiments.semantic_telemetry.operator_recorder import (
    OperatorObservationRecorder,
    PhysicalReading,
    attach_detached_attestation,
    make_envelope_verifier,
    make_hmac_signer,
    make_hmac_verifier,
    make_validity_field,
)


def _irrelevant(authority: str, digest: str) -> SemanticFieldRecord:
    return SemanticFieldRecord(
        EvidenceState.IRRELEVANT,
        authority,
        evidence_digest=digest,
        reason="operator-established invariant for this action",
    )


def test_operator_owned_record_round_trips_through_sealed_comparison():
    secret = b"operator-owned-test-secret-material" * 2
    readings = iter(
        [PhysicalReading(100, 200, 1000), PhysicalReading(116, 216, 1000)]
    )
    times = iter([10, 20, 10_000_020, 10_000_030])
    policy = ControllerPolicy(1000, 0)
    request = DecisionInput(
        ComponentIdentity("component", "a" * 64, "g1", "b" * 64, "c" * 64),
        None,
        ExplicitTelemetry(16, 10.0, 0, 0),
    )
    recorder = OperatorObservationRecorder(
        run_id="operator-run",
        source="operator-boundary",
        provenance_kind="natural_operator",
        artifact=ArtifactIdentity("a" * 64, "g1", "b" * 64, "c" * 64),
        policy=policy,
        sampler=lambda: next(readings),
        monotonic_ns=lambda: next(times),
        signer=make_hmac_signer(secret),
    )
    base = torch.arange(4, dtype=torch.float32)
    observation = recorder.record(
        event_id="event-1",
        request=request,
        named_tensors={"base": base, "view": base.view(2, 2)},
        effects=_irrelevant("operator-effect-audit", "d" * 64),
        guard=_irrelevant("operator-guard-audit", "e" * 64),
        action="LOAD",
        perform_action=lambda: "SUCCESS",
    )
    assert observation.unique_storage_bytes == 16
    ledger = ObservationLedger(
        make_hmac_verifier(secret, expected_source="operator-boundary")
    )
    digest = ledger.seal(observation)
    semantic = SemanticEvidence(
        observation_digest=digest,
        natural_link_observed=False,
        topology=StorageTopologyEvidence(16, True),
        observed_irrelevant=frozenset(
            {SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY}
        ),
    )
    result = compare_sealed_counterfactual(
        ledger, digest, request, policy, semantic
    )
    assert result.semantic.action is Action.LOAD

    copied_attestation = replace(observation, source="forged-boundary")
    forged = ObservationLedger(
        make_hmac_verifier(secret, expected_source="operator-boundary")
    )
    try:
        forged.seal(copied_attestation)
    except ValueError as error:
        assert "attestation" in str(error)
    else:  # pragma: no cover - explicit planted failure
        raise AssertionError("copied attestation unexpectedly verified")


def test_short_or_nonbyte_attestation_secrets_are_rejected():
    for invalid in (b"short", "not-bytes"):
        try:
            make_hmac_signer(invalid)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("invalid attestation secret was accepted")


def test_validity_helper_binds_expected_and_observed_identities():
    evidence = ValidityEvidence(
        SemanticField.EFFECT_VERSION, "1" * 64, "2" * 64, True
    )
    record = make_validity_field(evidence, authority="operator-effect-authority")
    assert record.state is EvidenceState.OBSERVED
    changed = ValidityEvidence(
        SemanticField.EFFECT_VERSION, "1" * 64, "3" * 64, True
    )
    assert make_validity_field(
        changed, authority="operator-effect-authority"
    ).evidence_digest != record.evidence_digest


def test_detached_envelope_binds_external_signature_and_observation():
    secret = b"external-verifier-test-secret" * 2
    verifier_id = hashlib.sha256(b"operator-public-verifier").hexdigest()
    unsigned = replace(_make_observation_for_envelope(), source_attestation_digest=None)

    def signer(message: bytes) -> bytes:
        return hmac.new(secret, message, hashlib.sha256).digest()

    signed, envelope = attach_detached_attestation(
        unsigned,
        signer=signer,
        signature_algorithm="test-hmac-sha256",
        verifier_identity_digest=verifier_id,
    )

    def verify(message: bytes, signature: bytes) -> bool:
        return hmac.compare_digest(signer(message), signature)

    ledger = ObservationLedger(
        make_envelope_verifier(
            envelope,
            expected_source="operator-boundary",
            expected_signature_algorithm="test-hmac-sha256",
            expected_verifier_identity_digest=verifier_id,
            verify_signature=verify,
        )
    )
    assert ledger.seal(signed) == signed.identity_digest
    assert "test-secret" not in envelope.canonical_json()

    changed_signature = (
        ("00" if not envelope.signature_hex.startswith("00") else "01")
        + envelope.signature_hex[2:]
    )
    variants = (
        replace(envelope, signature_algorithm="other-algorithm"),
        replace(envelope, verifier_identity_digest="9" * 64),
        replace(envelope, source="other-source"),
        replace(envelope, signature_hex=changed_signature),
    )
    for variant in variants:
        verifier = make_envelope_verifier(
            variant,
            expected_source="operator-boundary",
            expected_signature_algorithm="test-hmac-sha256",
            expected_verifier_identity_digest=verifier_id,
            verify_signature=verify,
        )
        assert verifier(signed) is False

    with pytest.raises(ValueError, match="signature_hex"):
        replace(envelope, signature_hex="not-hex")

    mutated = replace(signed, artifact=replace(signed.artifact, generation="g2"))
    try:
        ledger.seal(mutated)
    except ValueError as error:
        assert "attestation" in str(error)
    else:  # pragma: no cover
        raise AssertionError("mutated signed observation was accepted")


def _make_observation_for_envelope():
    secret = b"operator-owned-test-secret-material" * 2
    readings = iter(
        [PhysicalReading(100, 200, 1000), PhysicalReading(116, 216, 1000)]
    )
    times = iter([10, 20, 10_000_020, 10_000_030])
    policy = ControllerPolicy(1000, 0)
    request = DecisionInput(
        ComponentIdentity("component", "a" * 64, "g1", "b" * 64, "c" * 64),
        None,
        ExplicitTelemetry(16, 10.0, 0, 0),
    )
    recorder = OperatorObservationRecorder(
        run_id="operator-run",
        source="operator-boundary",
        provenance_kind="natural_operator",
        artifact=ArtifactIdentity("a" * 64, "g1", "b" * 64, "c" * 64),
        policy=policy,
        sampler=lambda: next(readings),
        monotonic_ns=lambda: next(times),
        signer=make_hmac_signer(secret),
    )
    base = torch.arange(4, dtype=torch.float32)
    return recorder.record(
        event_id="event-envelope",
        request=request,
        named_tensors={"base": base, "view": base.view(2, 2)},
        effects=_irrelevant("operator-effect-audit", "d" * 64),
        guard=_irrelevant("operator-guard-audit", "e" * 64),
        action="LOAD",
        perform_action=lambda: "SUCCESS",
    )
