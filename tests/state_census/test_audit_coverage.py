import pytest

from state_census.audit import (
    ClassifierDecisionRecord,
    ClassifierEvidence,
    PredictedSegment,
    RawDecision,
    TargetMatchStatus,
    summarize_decision_coverage,
)


def _record(decision_id, status, nbytes):
    return ClassifierDecisionRecord(
        application_id="app",
        lineage_id="lineage",
        run_id="run",
        boundary_id="boundary",
        audit_manifest_digest="0" * 64,
        decision=RawDecision(
            decision_id=decision_id,
            decision_point="srg_tensor_lifecycle",
            raw_label="ephemeral",
            prediction=PredictedSegment.STACK,
            classifier_evidence=ClassifierEvidence.DIRECT_DORMANT_HEURISTIC,
            storage_id=None if status is TargetMatchStatus.UNMATCHED else decision_id,
            target_status=status,
            target_nbytes_upper_bound=nbytes,
        ),
    )


def test_unrepresentable_unsafe_targets_remain_in_coverage_denominators() -> None:
    summary = summarize_decision_coverage(
        [
            _record("matched", TargetMatchStatus.MATCHED_STORAGE, 100),
            _record("unmatched", TargetMatchStatus.UNMATCHED, 60),
            _record("unsupported", TargetMatchStatus.UNSUPPORTED, None),
        ]
    )

    assert summary.total_raw_decisions == 3
    assert summary.unsafe_unresolved_decisions == 2
    assert summary.unsafe_unresolved_bytes_upper_bound == 60
    assert summary.raw_target_bytes_upper_bound == 160
    assert summary.unknown_extent_decisions == 1
    assert summary.audit_manifest_digests == ("0" * 64,)


def test_coverage_rejects_mixed_manifests_within_one_boundary() -> None:
    first = _record("first", TargetMatchStatus.MATCHED_STORAGE, 10)
    second = ClassifierDecisionRecord(
        **{
            **_record("second", TargetMatchStatus.MATCHED_STORAGE, 10).__dict__,
            "audit_manifest_digest": "1" * 64,
        }
    )
    with pytest.raises(ValueError, match="cannot mix audit manifest"):
        summarize_decision_coverage([first, second])
