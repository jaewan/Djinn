"""Minimal imperative shell for operator-owned semantic observations.

The operator injects the physical sampler, monotonic clock and detached signer.
No private key, global sampler or scheduler policy lives in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import hmac
import json
import re
from typing import Callable, Mapping

from .core import (
    ActionOutcome,
    ArtifactIdentity,
    EvidenceState,
    PhysicalSample,
    SemanticFieldRecord,
    SemanticObservation,
    capture_storage_graph,
    topology_digest,
)
from .counterfactual import (
    ControllerPolicy,
    DecisionInput,
    SemanticField,
    ValidityEvidence,
)
from .integration import (
    controller_policy_digest,
    decision_input_digest,
    evidence_value_digest,
)


@dataclass(frozen=True)
class PhysicalReading:
    allocated_bytes: int
    reserved_bytes: int
    device_total_bytes: int


@dataclass(frozen=True)
class DetachedAttestationEnvelope:
    """Portable signature envelope; it contains no secret or tensor value."""

    source: str
    signature_algorithm: str
    verifier_identity_digest: str
    signature_hex: str
    attestation_payload_digest: str
    observation_digest: str
    observation_json: str
    schema: str = "djinn-semantic-detached-attestation/v1"

    def __post_init__(self) -> None:
        for label in ("source", "signature_algorithm", "observation_json"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a nonempty string")
        for label in (
            "verifier_identity_digest",
            "attestation_payload_digest",
            "observation_digest",
        ):
            value = getattr(self, label)
            if not isinstance(value, str):
                raise ValueError(f"{label} must be a SHA-256 digest")
            digest = value.removeprefix("sha256:")
            if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"{label} must be a SHA-256 digest")
            object.__setattr__(self, label, digest)
        if not isinstance(self.signature_hex, str) or re.fullmatch(
            r"(?:[0-9a-f]{2})+", self.signature_hex
        ) is None:
            raise ValueError("signature_hex must be nonempty lowercase hexadecimal")
        expected_observation = hashlib.sha256(
            self.observation_json.encode("utf-8")
        ).hexdigest()
        if self.observation_digest != expected_observation:
            raise ValueError("observation digest does not bind observation_json")

    def canonical_json(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True, separators=(",", ":"))


def make_validity_field(
    evidence: ValidityEvidence, *, authority: str
) -> SemanticFieldRecord:
    """Bind exact expected/observed effect or guard identities to one record."""

    if evidence.evidence_kind not in {
        SemanticField.EFFECT_VERSION,
        SemanticField.GUARD_VALIDITY,
    }:
        raise ValueError("validity evidence kind must be effect or guard")
    return SemanticFieldRecord(
        EvidenceState.OBSERVED,
        authority,
        evidence_digest=evidence_value_digest(evidence),
        natural_physical_link=evidence.natural_physical_link,
    )


def attach_detached_attestation(
    observation: SemanticObservation,
    *,
    signer: Callable[[bytes], bytes],
    signature_algorithm: str,
    verifier_identity_digest: str,
) -> tuple[SemanticObservation, DetachedAttestationEnvelope]:
    """Sign the attestation payload and return the bound record plus envelope."""

    if observation.source_attestation_digest is not None:
        raise ValueError("observation is already attested")
    signature = signer(bytes.fromhex(observation.attestation_payload_digest))
    if not isinstance(signature, bytes) or not signature:
        raise ValueError("signer must return nonempty signature bytes")
    signed = replace(
        observation,
        source_attestation_digest=hashlib.sha256(signature).hexdigest(),
    )
    envelope = DetachedAttestationEnvelope(
        source=signed.source,
        signature_algorithm=signature_algorithm,
        verifier_identity_digest=verifier_identity_digest,
        signature_hex=signature.hex(),
        attestation_payload_digest=signed.attestation_payload_digest,
        observation_digest=signed.identity_digest,
        observation_json=signed.canonical_json(),
    )
    return signed, envelope


def make_envelope_verifier(
    envelope: DetachedAttestationEnvelope,
    *,
    expected_source: str,
    expected_signature_algorithm: str,
    expected_verifier_identity_digest: str,
    verify_signature: Callable[[bytes, bytes], bool],
) -> Callable[[SemanticObservation], bool]:
    """Build a ledger verifier backed by operator-selected signature machinery."""

    expected_verifier = expected_verifier_identity_digest.removeprefix("sha256:")

    def verify(observation: SemanticObservation) -> bool:
        signature = bytes.fromhex(envelope.signature_hex)
        return (
            observation.source == expected_source == envelope.source
            and envelope.signature_algorithm == expected_signature_algorithm
            and envelope.verifier_identity_digest == expected_verifier
            and observation.canonical_json() == envelope.observation_json
            and observation.identity_digest == envelope.observation_digest
            and observation.attestation_payload_digest
            == envelope.attestation_payload_digest
            and observation.source_attestation_digest
            == hashlib.sha256(signature).hexdigest()
            and bool(
                verify_signature(
                    bytes.fromhex(envelope.attestation_payload_digest), signature
                )
            )
        )

    return verify


def make_hmac_signer(secret: bytes) -> Callable[[str], str]:
    """Return a detached SHA-256 signer; the operator retains ``secret``."""

    if not isinstance(secret, bytes) or len(secret) < 32:
        raise ValueError("attestation secret must contain at least 32 bytes")

    def sign(payload_digest: str) -> str:
        return hmac.new(secret, payload_digest.encode("ascii"), hashlib.sha256).hexdigest()

    return sign


def make_hmac_verifier(
    secret: bytes, *, expected_source: str
) -> Callable[[SemanticObservation], bool]:
    signer = make_hmac_signer(secret)

    def verify(observation: SemanticObservation) -> bool:
        if observation.source != expected_source or observation.source_attestation_digest is None:
            return False
        expected = signer(observation.attestation_payload_digest)
        return hmac.compare_digest(expected, observation.source_attestation_digest)

    return verify


class OperatorObservationRecorder:
    """Capture one naturally occurring action with injected operator authority."""

    def __init__(
        self,
        *,
        run_id: str,
        source: str,
        provenance_kind: str,
        artifact: ArtifactIdentity,
        policy: ControllerPolicy,
        sampler: Callable[[], PhysicalReading],
        monotonic_ns: Callable[[], int],
        signer: Callable[[str], str],
    ) -> None:
        self._run_id = run_id
        self._source = source
        if provenance_kind not in {"natural_operator", "synthetic"}:
            raise ValueError("operator recorder provenance must be natural_operator or synthetic")
        self._provenance_kind = provenance_kind
        self._artifact = artifact
        self._policy = policy
        self._sampler = sampler
        self._clock = monotonic_ns
        self._signer = signer

    def record(
        self,
        *,
        event_id: str,
        request: DecisionInput,
        named_tensors: Mapping[str, object],
        effects: SemanticFieldRecord,
        guard: SemanticFieldRecord,
        action: str,
        perform_action: Callable[[], str],
        storage_versions: dict[str, int] | None = None,
    ) -> SemanticObservation:
        storages, views = capture_storage_graph(
            named_tensors, versions=storage_versions
        )
        topology = SemanticFieldRecord(
            EvidenceState.OBSERVED,
            "ContinuationBundle/runtime-storage",
            evidence_digest=topology_digest(storages, views),
            natural_physical_link=True,
        )
        before_reading = self._sampler()
        before_at = self._clock()
        action_at = self._clock()
        outcome = perform_action()
        outcome_at = self._clock()
        after_reading = self._sampler()
        after_at = self._clock()
        before = PhysicalSample(event_id, before_at, **before_reading.__dict__)
        after = PhysicalSample(event_id, after_at, **after_reading.__dict__)
        observation = SemanticObservation(
            run_id=self._run_id,
            event_id=event_id,
            request_digest=decision_input_digest(request),
            artifact=self._artifact,
            source=self._source,
            source_attestation_digest=None,
            provenance_kind=self._provenance_kind,
            storages=storages,
            views=views,
            topology=topology,
            effects=effects,
            guard=guard,
            before=before,
            action_outcome=ActionOutcome(
                event_id=event_id,
                decision_input_digest=decision_input_digest(request),
                policy_digest=controller_policy_digest(self._policy),
                action=action,
                action_at_ns=action_at,
                outcome=outcome,
                outcome_at_ns=outcome_at,
                load_latency_ns=outcome_at - action_at,
            ),
            after=after,
        )
        attestation = self._signer(observation.attestation_payload_digest)
        return replace(observation, source_attestation_digest=attestation)
