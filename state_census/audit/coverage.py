"""Raw classifier-target coverage, including decisions with no storage row."""

from dataclasses import dataclass
from typing import Iterable, Tuple

from .decisions import TargetMatchStatus
from .protocol import ClassifierDecisionRecord
from .records import PredictedSegment


@dataclass(frozen=True)
class DecisionCoverageSummary:
    """Decision counts and non-deduplicated target-byte upper bounds."""

    total_raw_decisions: int
    matched_decisions: int
    unmatched_decisions: int
    unsupported_decisions: int
    alias_conflict_decisions: int
    unsafe_unresolved_decisions: int
    known_target_decisions: int
    raw_target_bytes_upper_bound: int
    unsafe_unresolved_bytes_upper_bound: int
    unknown_extent_decisions: int
    audit_manifest_digests: Tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            type(self.audit_manifest_digests) is not tuple
            or tuple(sorted(set(self.audit_manifest_digests)))
            != self.audit_manifest_digests
            or any(
                type(digest) is not str
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                for digest in self.audit_manifest_digests
            )
        ):
            raise ValueError(
                "audit_manifest_digests must be sorted unique SHA-256 values"
            )


def summarize_decision_coverage(
    records: Iterable[ClassifierDecisionRecord],
) -> DecisionCoverageSummary:
    """Account for raw targets that cannot become unique-storage cases.

    Byte values are explicitly upper bounds because aliasing cannot be removed
    until a raw target has been matched to physical storage.
    """

    materialized = tuple(records)
    keys = [
        (
            record.application_id,
            record.lineage_id,
            record.run_id,
            record.boundary_id,
            record.decision.decision_id,
        )
        for record in materialized
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate raw classifier decision in one boundary")
    digests_by_context = {}
    for record in materialized:
        context = (
            record.application_id,
            record.lineage_id,
            record.run_id,
            record.boundary_id,
        )
        digests_by_context.setdefault(context, set()).add(
            record.audit_manifest_digest
        )
    if any(len(digests) != 1 for digests in digests_by_context.values()):
        raise ValueError("one boundary cannot mix audit manifest digests")
    unresolved = {
        TargetMatchStatus.UNMATCHED,
        TargetMatchStatus.UNSUPPORTED,
        TargetMatchStatus.ALIAS_CONFLICT,
    }
    unsafe = {PredictedSegment.STACK, PredictedSegment.TEXT}
    unsafe_unresolved = [
        record
        for record in materialized
        if record.decision.target_status in unresolved
        and record.decision.prediction in unsafe
    ]
    known = [
        record
        for record in materialized
        if record.decision.target_nbytes_upper_bound is not None
    ]
    return DecisionCoverageSummary(
        total_raw_decisions=len(materialized),
        matched_decisions=sum(
            record.decision.target_status is TargetMatchStatus.MATCHED_STORAGE
            for record in materialized
        ),
        unmatched_decisions=sum(
            record.decision.target_status is TargetMatchStatus.UNMATCHED
            for record in materialized
        ),
        unsupported_decisions=sum(
            record.decision.target_status is TargetMatchStatus.UNSUPPORTED
            for record in materialized
        ),
        alias_conflict_decisions=sum(
            record.decision.target_status is TargetMatchStatus.ALIAS_CONFLICT
            for record in materialized
        ),
        unsafe_unresolved_decisions=len(unsafe_unresolved),
        known_target_decisions=len(known),
        raw_target_bytes_upper_bound=sum(
            record.decision.target_nbytes_upper_bound for record in known
        ),
        unsafe_unresolved_bytes_upper_bound=sum(
            record.decision.target_nbytes_upper_bound or 0
            for record in unsafe_unresolved
        ),
        unknown_extent_decisions=sum(
            record.decision.target_nbytes_upper_bound is None
            for record in materialized
        ),
        audit_manifest_digests=tuple(
            sorted({record.audit_manifest_digest for record in materialized})
        ),
    )
