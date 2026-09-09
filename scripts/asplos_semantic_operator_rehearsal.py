#!/usr/bin/env python3
"""One-command synthetic rehearsal of the external observation handoff.

The output is permanently labeled synthetic and cannot close semantic gate S.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import hmac
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from experiments.semantic_telemetry.core import (
    ArtifactIdentity,
    EvidenceState,
    ObservationLedger,
    SemanticFieldRecord,
)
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
)
from experiments.semantic_telemetry.integration import compare_sealed_counterfactual
from experiments.semantic_telemetry.operator_recorder import (
    OperatorObservationRecorder,
    PhysicalReading,
    attach_detached_attestation,
    make_envelope_verifier,
    make_hmac_signer,
)


def run_rehearsal() -> dict[str, object]:
    local_secret = b"synthetic-rehearsal-secret-never-operator-evidence" * 2
    verifier_id = hashlib.sha256(b"synthetic-rehearsal-verifier").hexdigest()
    policy = ControllerPolicy(1024, 0)
    request = DecisionInput(
        ComponentIdentity("fixture", "a" * 64, "g1", "b" * 64, "c" * 64),
        None,
        ExplicitTelemetry(16, 10.0, 0, 0),
    )
    readings = iter(
        [PhysicalReading(100, 200, 1024), PhysicalReading(100, 200, 1024)]
    )
    times = iter([10, 20, 10_000_020, 10_000_030])
    irrelevant = lambda digest: SemanticFieldRecord(
        EvidenceState.IRRELEVANT,
        "synthetic-fixture",
        evidence_digest=digest,
        reason="synthetic rehearsal disposition",
    )
    base = torch.arange(4, dtype=torch.float32)
    recorder = OperatorObservationRecorder(
        run_id="synthetic-rehearsal",
        source="synthetic-fixture",
        provenance_kind="synthetic",
        artifact=ArtifactIdentity("a" * 64, "g1", "b" * 64, "c" * 64),
        policy=policy,
        sampler=lambda: next(readings),
        monotonic_ns=lambda: next(times),
        signer=make_hmac_signer(local_secret),
    )
    initially_signed = recorder.record(
        event_id="synthetic-event",
        request=request,
        named_tensors={"base": base, "view": base.view(2, 2)},
        effects=irrelevant("d" * 64),
        guard=irrelevant("e" * 64),
        action="REFUSE_UNKNOWN",
        perform_action=lambda: "REFUSED",
    )
    unsigned = replace(initially_signed, source_attestation_digest=None)

    def sign(message: bytes) -> bytes:
        return hmac.new(local_secret, message, hashlib.sha256).digest()

    signed, envelope = attach_detached_attestation(
        unsigned,
        signer=sign,
        signature_algorithm="synthetic-hmac-sha256",
        verifier_identity_digest=verifier_id,
    )
    ledger = ObservationLedger(
        make_envelope_verifier(
            envelope,
            expected_source="synthetic-fixture",
            expected_signature_algorithm="synthetic-hmac-sha256",
            expected_verifier_identity_digest=verifier_id,
            verify_signature=lambda message, signature: hmac.compare_digest(
                sign(message), signature
            ),
        )
    )
    digest = ledger.seal(signed)
    semantic = SemanticEvidence(
        observation_digest=digest,
        natural_link_observed=True,
        topology=StorageTopologyEvidence(16, True),
        observed_irrelevant=frozenset(
            {SemanticField.EFFECT_VERSION, SemanticField.GUARD_VALIDITY}
        ),
    )
    result = compare_sealed_counterfactual(ledger, digest, request, policy, semantic)
    assert result.status is ComparisonStatus.INDETERMINATE_MISSING_NATURAL_LINK
    assert result.semantic.action is Action.REFUSE_UNKNOWN
    return {
        "schema": "djinn-semantic-operator-rehearsal/v1",
        "evidence_class": "synthetic_development_only",
        "closes_semantic_gate": False,
        "observation_digest": digest,
        "attestation_payload_digest": envelope.attestation_payload_digest,
        "verifier_identity_digest": envelope.verifier_identity_digest,
        "signature_algorithm": envelope.signature_algorithm,
        "comparison_status": result.status.value,
        "semantic_action": result.semantic.action.value,
        "unique_storage_bytes": signed.unique_storage_bytes,
        "view_count": len(signed.views),
        "pointer_or_tensor_value_exported": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(run_rehearsal(), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
