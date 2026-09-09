"""Normalize actual allocator actions without translating unrelated op labels."""

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional, Tuple

from .records import ClassifierEvidence, PredictedSegment


_CANONICAL_DECISIONS = {
    ("srg_tensor_lifecycle", "persistent"): (
        PredictedSegment.DATA,
        ClassifierEvidence.DIRECT_DORMANT_HEURISTIC,
    ),
    ("srg_tensor_lifecycle", "ephemeral"): (
        PredictedSegment.STACK,
        ClassifierEvidence.DIRECT_DORMANT_HEURISTIC,
    ),
    ("model_text_registration", "text"): (
        PredictedSegment.TEXT,
        ClassifierEvidence.WIRED_SHARE_ACTION,
    ),
    ("explicit_encoder_state", "data"): (
        PredictedSegment.DATA,
        ClassifierEvidence.WIRED_EXPLICIT_PLACEMENT,
    ),
    ("automatic_lifecycle_classifier", "not_wired"): (
        PredictedSegment.UNKNOWN_RETAINED,
        ClassifierEvidence.NOT_WIRED,
    ),
}


class TargetMatchStatus(str, Enum):
    MATCHED_STORAGE = "matched_storage"
    UNMATCHED = "unmatched"
    UNSUPPORTED = "unsupported"
    ALIAS_CONFLICT = "alias_conflict"


@dataclass(frozen=True)
class RawDecision:
    decision_id: str
    decision_point: str
    raw_label: str
    prediction: PredictedSegment
    classifier_evidence: ClassifierEvidence
    storage_id: Optional[str]
    target_status: TargetMatchStatus
    target_nbytes_upper_bound: Optional[int] = None

    def __post_init__(self) -> None:
        for name in ("decision_id", "decision_point", "raw_label"):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError("{} must be a non-empty string".format(name))
        if self.storage_id is not None and (type(self.storage_id) is not str or not self.storage_id):
            raise ValueError("storage_id must be non-empty when present")
        if type(self.prediction) is not PredictedSegment:
            raise ValueError("prediction must be a PredictedSegment")
        if type(self.classifier_evidence) is not ClassifierEvidence:
            raise ValueError("classifier_evidence must be a ClassifierEvidence")
        if type(self.target_status) is not TargetMatchStatus:
            raise ValueError("target_status must be a TargetMatchStatus")
        if self.target_status is TargetMatchStatus.MATCHED_STORAGE and self.storage_id is None:
            raise ValueError("a matched decision requires storage_id")
        if self.target_nbytes_upper_bound is not None and (
            type(self.target_nbytes_upper_bound) is not int
            or self.target_nbytes_upper_bound < 0
        ):
            raise ValueError("target_nbytes_upper_bound must be non-negative when known")
        expected = _CANONICAL_DECISIONS.get((self.decision_point, self.raw_label))
        if expected is None:
            raise ValueError("decision point/raw label is outside the frozen lifecycle inventory")
        if (self.prediction, self.classifier_evidence) != expected:
            raise ValueError("decision mapping does not match the frozen lifecycle inventory")


@dataclass(frozen=True)
class NormalizedDecision:
    storage_id: Optional[str]
    prediction: PredictedSegment
    classifier_evidence: ClassifierEvidence
    target_status: TargetMatchStatus
    source_decision_ids: Tuple[str, ...]
    reason: str


def normalize_storage_decisions(decisions: Iterable[RawDecision]) -> NormalizedDecision:
    """Merge decisions for aliases of one physical storage conservatively."""

    materialized = tuple(decisions)
    if not materialized:
        raise ValueError("at least one raw decision is required")
    storage_ids = {item.storage_id for item in materialized if item.storage_id is not None}
    if len(storage_ids) > 1:
        raise ValueError("raw decisions reference multiple physical storages")
    source_ids = tuple(sorted(item.decision_id for item in materialized))
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("decision IDs must be unique")

    statuses = {item.target_status for item in materialized}
    predictions = {item.prediction for item in materialized}
    evidence = {item.classifier_evidence for item in materialized}

    def preserve_most_unsafe(status: TargetMatchStatus, reason: str) -> NormalizedDecision:
        prediction = next(
            candidate
            for candidate in (
                PredictedSegment.STACK,
                PredictedSegment.TEXT,
                PredictedSegment.DATA,
                PredictedSegment.UNKNOWN_RETAINED,
            )
            if candidate in predictions
        )
        classifier_evidence = (
            next(iter(evidence)) if len(evidence) == 1 else ClassifierEvidence.UNKNOWN
        )
        return NormalizedDecision(
            storage_id=next(iter(storage_ids), None),
            prediction=prediction,
            classifier_evidence=classifier_evidence,
            target_status=status,
            source_decision_ids=source_ids,
            reason=reason,
        )

    if statuses != {TargetMatchStatus.MATCHED_STORAGE}:
        status = (
            TargetMatchStatus.UNSUPPORTED
            if TargetMatchStatus.UNSUPPORTED in statuses
            else TargetMatchStatus.ALIAS_CONFLICT
            if TargetMatchStatus.ALIAS_CONFLICT in statuses
            else TargetMatchStatus.UNMATCHED
        )
        return preserve_most_unsafe(
            status,
            "observed action preserved despite unmatched, unsupported, or conflicting target",
        )
    if len(predictions) != 1:
        return preserve_most_unsafe(
            TargetMatchStatus.ALIAS_CONFLICT,
            "most unsafe observed action preserved for conflicting aliases",
        )
    if len(evidence) != 1:
        return preserve_most_unsafe(
            TargetMatchStatus.ALIAS_CONFLICT,
            "observed action preserved despite inconsistent classifier evidence",
        )
    return NormalizedDecision(
        storage_id=next(iter(storage_ids)),
        prediction=next(iter(predictions)),
        classifier_evidence=next(iter(evidence)),
        target_status=TargetMatchStatus.MATCHED_STORAGE,
        source_decision_ids=source_ids,
        reason="consistent matched prediction",
    )
