import hashlib
from pathlib import Path
import subprocess

import pytest

from state_census.audit import (
    AuditManifest,
    ClassifierDecisionRecord,
    ClassifierEvidence,
    ComparisonPolicy,
    FROZEN_CLASSIFIER_COMMIT,
    FROZEN_DECISION_POINTS,
    FROZEN_SOURCES,
    PredictedSegment,
    RawDecision,
    TargetMatchStatus,
    WiringStatus,
    automatic_lifecycle_classifier_is_wired,
    normalize_storage_decisions,
    verify_frozen_sources,
)


def _raw(decision_id, prediction, *, status=TargetMatchStatus.MATCHED_STORAGE):
    mappings = {
        PredictedSegment.DATA: (
            "srg_tensor_lifecycle",
            "persistent",
            ClassifierEvidence.DIRECT_DORMANT_HEURISTIC,
        ),
        PredictedSegment.STACK: (
            "srg_tensor_lifecycle",
            "ephemeral",
            ClassifierEvidence.DIRECT_DORMANT_HEURISTIC,
        ),
        PredictedSegment.TEXT: (
            "model_text_registration",
            "text",
            ClassifierEvidence.WIRED_SHARE_ACTION,
        ),
    }
    point, label, evidence = mappings[prediction]
    return RawDecision(
        decision_id=decision_id,
        decision_point=point,
        raw_label=label,
        prediction=prediction,
        classifier_evidence=evidence,
        storage_id="storage-1",
        target_status=status,
    )


def test_frozen_inventory_does_not_invent_one_lifecycle_classifier() -> None:
    assert FROZEN_CLASSIFIER_COMMIT.startswith("940acbc")
    assert not automatic_lifecycle_classifier_is_wired()
    by_name = {point.name: point for point in FROZEN_DECISION_POINTS}
    assert by_name["operation_execution"].wiring is WiringStatus.WIRED_NON_LIFECYCLE
    assert by_name["srg_tensor_lifecycle"].wiring is WiringStatus.DORMANT
    assert by_name["model_text_registration"].wiring is WiringStatus.WIRED_SHARE_ACTION
    assert by_name["model_identity_key"].wiring is WiringStatus.WIRED_IDENTITY_INPUT


def test_frozen_source_digests_match_live_probe_imports() -> None:
    assert verify_frozen_sources(Path(__file__).resolve().parents[2]) == ()


def test_frozen_source_digests_are_derived_from_attributed_git_commit() -> None:
    root = Path(__file__).resolve().parents[2]
    for source in FROZEN_SOURCES:
        payload = subprocess.run(
            ["git", "show", "{}:{}".format(FROZEN_CLASSIFIER_COMMIT, source.path)],
            cwd=root,
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        assert hashlib.sha256(payload).hexdigest() == source.sha256


def test_consistent_alias_predictions_preserve_prediction() -> None:
    normalized = normalize_storage_decisions(
        [_raw("decision-1", PredictedSegment.DATA), _raw("decision-2", PredictedSegment.DATA)]
    )
    assert normalized.prediction is PredictedSegment.DATA
    assert normalized.target_status is TargetMatchStatus.MATCHED_STORAGE


def test_conflicting_alias_predictions_preserve_most_unsafe_action() -> None:
    normalized = normalize_storage_decisions(
        [_raw("decision-1", PredictedSegment.DATA), _raw("decision-2", PredictedSegment.STACK)]
    )
    assert normalized.prediction is PredictedSegment.STACK
    assert normalized.target_status is TargetMatchStatus.ALIAS_CONFLICT


@pytest.mark.parametrize(
    "status", (TargetMatchStatus.UNMATCHED, TargetMatchStatus.UNSUPPORTED)
)
def test_unmatched_or_unsupported_decision_preserves_observed_action(status) -> None:
    normalized = normalize_storage_decisions(
        [_raw("decision-1", PredictedSegment.STACK, status=status)]
    )
    assert normalized.prediction is PredictedSegment.STACK
    assert normalized.target_status is status
    assert normalized.classifier_evidence is ClassifierEvidence.DIRECT_DORMANT_HEURISTIC


def test_unrelated_operation_label_cannot_be_translated_to_lifecycle() -> None:
    with pytest.raises(ValueError, match="outside the frozen lifecycle inventory"):
        RawDecision(
            decision_id="bad",
            decision_point="operation_execution",
            raw_label="compute_operation",
            prediction=PredictedSegment.STACK,
            classifier_evidence=ClassifierEvidence.DIRECT_DORMANT_HEURISTIC,
            storage_id="storage-1",
            target_status=TargetMatchStatus.MATCHED_STORAGE,
        )


def test_classifier_records_reject_nonfrozen_commit_attribution() -> None:
    with pytest.raises(ValueError, match="frozen commit"):
        ClassifierDecisionRecord(
            application_id="app",
            lineage_id="lineage",
            run_id="run",
            boundary_id="boundary",
            decision=_raw("decision-1", PredictedSegment.TEXT),
            audit_manifest_digest="1" * 64,
            classifier_commit="0" * 40,
        )


def test_audit_manifest_rejects_nonfrozen_commit_attribution() -> None:
    with pytest.raises(ValueError, match="frozen classifier commit"):
        AuditManifest(
            manifest_id="manifest",
            application_id="app",
            lineage_id="lineage",
            adapter_version="adapter-v1",
            classifier_commit="0" * 40,
            selection_manifest_digest="1" * 64,
            application_source_commit="2" * 40,
            source_tree_digest="3" * 64,
            environment_lock_digest="4" * 64,
            asset_manifest_digest="5" * 64,
            adapter_digest="6" * 64,
            boundary_ids=("boundary",),
            run_ids=("run",),
            suffix_ids=("suffix",),
            seeds=(7,),
            suffix_manifest_digest="7" * 64,
            oracle_policy_digest=ComparisonPolicy().canonical_sha256,
            comparison_policy=ComparisonPolicy(),
            scope_contract_digest="8" * 64,
            share_schedule_digest="9" * 64,
            mutation_intervals=(("before", "boundary"),),
            share_group_contracts=(),
        )


def test_authorized_deviations_keep_audit_provenance_and_still_gate_drift() -> None:
    """A post-audit change must be recorded, not hidden by rewriting provenance.

    FROZEN_SOURCES stays pinned to FROZEN_CLASSIFIER_COMMIT (checked against git
    above). An authorized deviation records the reviewed replacement bytes, so
    the probe gate keeps refusing any further unreviewed edit to that file.
    """
    from state_census.audit.inventory import (
        AUTHORIZED_DEVIATIONS,
        deviation_for,
        verify_frozen_sources,
    )

    frozen_by_path = {source.path: source.sha256 for source in FROZEN_SOURCES}

    for deviation in AUTHORIZED_DEVIATIONS:
        # The deviation must describe a path the audit actually froze...
        assert deviation.path in frozen_by_path, deviation.path
        # ...and agree with the audit digest, so provenance is not contradicted.
        assert deviation.audit_sha256 == frozen_by_path[deviation.path]
        # A deviation that changed nothing would be noise.
        assert deviation.current_sha256 != deviation.audit_sha256
        assert deviation.reason.strip(), deviation.path
        assert deviation_for(deviation.path) is deviation

    root = Path(__file__).resolve().parents[2]
    # The live tree matches either the audit bytes or a reviewed deviation.
    assert verify_frozen_sources(root) == ()

    # And an unreviewed edit to a deviating file is still caught: flipping the
    # recorded bytes must make the gate report that path.
    import dataclasses

    import state_census.audit.inventory as inventory

    tampered = tuple(
        dataclasses.replace(item, current_sha256="0" * 64)
        for item in AUTHORIZED_DEVIATIONS
    )
    original = inventory.AUTHORIZED_DEVIATIONS
    inventory.AUTHORIZED_DEVIATIONS = tampered
    try:
        still_gated = verify_frozen_sources(root)
    finally:
        inventory.AUTHORIZED_DEVIATIONS = original
    assert sorted(still_gated) == sorted(item.path for item in original), still_gated
