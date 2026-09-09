"""Immutable records for classifier soundness accounting."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class LivenessLabel(str, Enum):
    """Whether storage is needed over the frozen replay suffix."""

    REQUIRED = "required_on_frozen_suffix"
    REMOVABLE = "removable_on_frozen_suffix"
    UNKNOWN = "unknown"


class LivenessEvidence(str, Enum):
    """Evidence supporting one storage's liveness label."""

    INDIVIDUAL_DIFFERENTIAL_REPLAY = "individual_differential_replay"
    UNKNOWN = "unknown"


class ShareabilityLabel(str, Enum):
    """Validity of sharing at the scope used by the predicted Text action."""

    VALIDATED_FOR_PREDICTED_SCOPE = "validated_for_predicted_scope"
    NONSHAREABLE_OR_SCOPE_INVALID = "nonshareable_or_scope_invalid"
    UNKNOWN = "unknown"


class ShareabilityEvidence(str, Enum):
    """Evidence supporting one storage's shareability label."""

    SHARE_REPLAY_SCOPE_AND_IMMUTABILITY_VALIDATED = (
        "share_replay_scope_and_immutability_validated"
    )
    SHARE_REPLAY_DIVERGED = "share_replay_diverged"
    OBSERVED_MUTATION = "observed_mutation"
    SCOPE_INVALID = "scope_invalid"
    OBSERVED_MUTATION_AND_SCOPE_INVALID = "observed_mutation_and_scope_invalid"
    UNKNOWN = "unknown"


class MutationLabel(str, Enum):
    """Observed content mutation over the frozen boundary interval."""

    CHANGED = "changed"
    UNCHANGED_OBSERVED = "unchanged_observed"
    UNKNOWN = "unknown"


class MutationEvidence(str, Enum):
    """Granularity of mutation evidence."""

    FULL_STORAGE_COMPARISON = "full_storage_comparison"
    CHUNK_COMPARISON = "chunk_comparison"
    UNKNOWN = "unknown"


class PredictedSegment(str, Enum):
    """Effective storage disposition under Djinn's frozen policy."""

    TEXT = "text_share"
    DATA = "data_private_retain"
    STACK = "stack_drop"
    UNKNOWN_RETAINED = "unknown_retain"


class ClassifierEvidence(str, Enum):
    """How a prediction was obtained from the frozen tree."""

    WIRED_AUTOMATIC_LIFECYCLE_ACTION = "wired_automatic_lifecycle_action"
    WIRED_SHARE_ACTION = "wired_share_action"
    WIRED_EXPLICIT_PLACEMENT = "wired_explicit_placement"
    DIRECT_DORMANT_HEURISTIC = "direct_dormant_heuristic"
    NOT_WIRED = "not_wired"
    UNKNOWN = "unknown"


class ReplayVerdict(str, Enum):
    """Differential outcome after an intervention and suffix replay."""

    EQUIVALENT = "equivalent"
    DIFFERENT = "different"
    EXECUTION_ERROR = "execution_error"
    INCONCLUSIVE = "inconclusive"


class AuditDecision(str, Enum):
    """Claim-level outcome of a bounded soundness audit."""

    STOP_AND_FIX = "stop_and_fix"
    REMOVE_OR_NARROW_NOT_WIRED = "remove_or_narrow_not_wired"
    INCONCLUSIVE = "inconclusive"
    NO_OBSERVED_SOUNDNESS_ERROR = "no_observed_soundness_error"


@dataclass(frozen=True)
class StorageAuditCase:
    """One boundary observation for one unique storage, never one tensor view."""

    application_id: str
    lineage_id: str
    run_id: str
    boundary_id: str
    storage_id: str
    nbytes: int
    liveness: LivenessLabel
    liveness_evidence: LivenessEvidence
    shareability: ShareabilityLabel
    shareability_evidence: ShareabilityEvidence
    mutation: MutationLabel
    mutation_evidence: MutationEvidence
    prediction: PredictedSegment
    classifier_evidence: ClassifierEvidence
    classifier_target_matched: bool
    supported_transition: bool
    audit_manifest_digest: str
    share_group_id: Optional[str] = None
    share_group_storage_ids: Tuple[str, ...] = ()
    changed_bytes_upper_bound: Optional[int] = None
    root_paths: Tuple[str, ...] = ()
    source_decision_ids: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("application_id", "lineage_id", "run_id", "boundary_id", "storage_id"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError("{} must be a non-empty string".format(name))
        if type(self.nbytes) is not int or self.nbytes < 0:
            raise ValueError("nbytes must be a non-negative integer")
        if self.changed_bytes_upper_bound is not None and (
            type(self.changed_bytes_upper_bound) is not int
            or self.changed_bytes_upper_bound < 0
            or self.changed_bytes_upper_bound > self.nbytes
        ):
            raise ValueError("changed_bytes_upper_bound must be within the storage extent")
        for name, enum_type in (
            ("liveness", LivenessLabel),
            ("liveness_evidence", LivenessEvidence),
            ("shareability", ShareabilityLabel),
            ("shareability_evidence", ShareabilityEvidence),
            ("mutation", MutationLabel),
            ("mutation_evidence", MutationEvidence),
            ("prediction", PredictedSegment),
            ("classifier_evidence", ClassifierEvidence),
        ):
            if type(getattr(self, name)) is not enum_type:
                raise ValueError("{} must be a {}".format(name, enum_type.__name__))
        if type(self.supported_transition) is not bool:
            raise ValueError("supported_transition must be a boolean")
        if type(self.classifier_target_matched) is not bool:
            raise ValueError("classifier_target_matched must be a boolean")
        if (
            type(self.audit_manifest_digest) is not str
            or len(self.audit_manifest_digest) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.audit_manifest_digest
            )
        ):
            raise ValueError("audit_manifest_digest must be a lowercase SHA-256 digest")
        if self.share_group_id is not None and (
            type(self.share_group_id) is not str or not self.share_group_id
        ):
            raise ValueError("share_group_id must be non-empty when present")
        if (
            type(self.share_group_storage_ids) is not tuple
            or tuple(sorted(set(self.share_group_storage_ids)))
            != self.share_group_storage_ids
            or any(
                type(storage_id) is not str or not storage_id
                for storage_id in self.share_group_storage_ids
            )
        ):
            raise ValueError("share_group_storage_ids must be a sorted unique string tuple")
        if self.share_group_storage_ids and self.storage_id not in self.share_group_storage_ids:
            raise ValueError("the case storage must belong to its share action group")
        if (self.share_group_id is None) != (not self.share_group_storage_ids):
            raise ValueError("share group ID and membership must be present together")
        if type(self.root_paths) is not tuple or any(type(path) is not str or not path for path in self.root_paths):
            raise ValueError("root_paths must be a tuple of non-empty strings")
        if len(set(self.root_paths)) != len(self.root_paths):
            raise ValueError("root_paths must not contain duplicates")
        if (
            type(self.source_decision_ids) is not tuple
            or tuple(sorted(set(self.source_decision_ids))) != self.source_decision_ids
            or any(
                type(decision_id) is not str or not decision_id
                for decision_id in self.source_decision_ids
            )
        ):
            raise ValueError("source_decision_ids must be a sorted unique string tuple")

        if (self.liveness is LivenessLabel.UNKNOWN) != (
            self.liveness_evidence is LivenessEvidence.UNKNOWN
        ):
            raise ValueError("liveness and liveness evidence must be known together")
        if (self.shareability is ShareabilityLabel.UNKNOWN) != (
            self.shareability_evidence is ShareabilityEvidence.UNKNOWN
        ):
            raise ValueError("shareability and shareability evidence must be known together")
        valid_shareability_evidence = {
            ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE: {
                ShareabilityEvidence.SHARE_REPLAY_SCOPE_AND_IMMUTABILITY_VALIDATED,
            },
            ShareabilityLabel.NONSHAREABLE_OR_SCOPE_INVALID: {
                ShareabilityEvidence.SHARE_REPLAY_DIVERGED,
                ShareabilityEvidence.OBSERVED_MUTATION,
                ShareabilityEvidence.SCOPE_INVALID,
                ShareabilityEvidence.OBSERVED_MUTATION_AND_SCOPE_INVALID,
            },
            ShareabilityLabel.UNKNOWN: {ShareabilityEvidence.UNKNOWN},
        }
        if self.shareability_evidence not in valid_shareability_evidence[self.shareability]:
            raise ValueError("shareability evidence is incompatible with its label")
        if (self.mutation is MutationLabel.UNKNOWN) != (
            self.mutation_evidence is MutationEvidence.UNKNOWN
        ):
            raise ValueError("mutation and mutation evidence must be known together")
        if self.mutation is MutationLabel.CHANGED and self.changed_bytes_upper_bound is None:
            raise ValueError("changed mutation requires changed_bytes_upper_bound")
        if self.mutation is not MutationLabel.CHANGED and self.changed_bytes_upper_bound is not None:
            raise ValueError("changed_bytes_upper_bound is valid only for changed mutation")
        if (
            self.shareability is ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE
            and self.mutation is MutationLabel.CHANGED
        ):
            raise ValueError("changed storage cannot be validated shareable")
        if (
            self.classifier_evidence is ClassifierEvidence.NOT_WIRED
            and self.prediction is not PredictedSegment.UNKNOWN_RETAINED
        ):
            raise ValueError("an absent classifier must be recorded as unknown-retained")
        valid_predictions = {
            ClassifierEvidence.WIRED_AUTOMATIC_LIFECYCLE_ACTION: {
                PredictedSegment.TEXT,
                PredictedSegment.DATA,
                PredictedSegment.STACK,
            },
            ClassifierEvidence.WIRED_SHARE_ACTION: {PredictedSegment.TEXT},
            ClassifierEvidence.WIRED_EXPLICIT_PLACEMENT: {PredictedSegment.DATA},
            ClassifierEvidence.DIRECT_DORMANT_HEURISTIC: {
                PredictedSegment.DATA,
                PredictedSegment.STACK,
            },
            ClassifierEvidence.NOT_WIRED: {PredictedSegment.UNKNOWN_RETAINED},
            ClassifierEvidence.UNKNOWN: {PredictedSegment.UNKNOWN_RETAINED},
        }
        if self.prediction not in valid_predictions[self.classifier_evidence]:
            raise ValueError("prediction is incompatible with classifier evidence")
        if (
            self.prediction is PredictedSegment.TEXT
            and self.classifier_evidence is ClassifierEvidence.WIRED_SHARE_ACTION
            and self.shareability is ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE
            and self.share_group_id is None
        ):
            raise ValueError("validated Text sharing requires complete group provenance")


@dataclass(frozen=True)
class JointDropTrial:
    """Aggregate replay result for one complete predicted-drop trial matrix."""

    application_id: str
    lineage_id: str
    run_id: str
    boundary_id: str
    storage_ids: Tuple[str, ...]
    verdict: ReplayVerdict
    supported_transition: bool
    complete_matrix: bool
    evidence_trial_ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("application_id", "lineage_id", "run_id", "boundary_id"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError("{} must be a non-empty string".format(name))
        if not self.storage_ids or any(type(item) is not str or not item for item in self.storage_ids):
            raise ValueError("storage_ids must contain non-empty strings")
        if len(set(self.storage_ids)) != len(self.storage_ids):
            raise ValueError("storage_ids must not contain duplicates")
        if type(self.verdict) is not ReplayVerdict:
            raise ValueError("verdict must be a ReplayVerdict")
        if type(self.supported_transition) is not bool:
            raise ValueError("supported_transition must be a boolean")
        if type(self.complete_matrix) is not bool:
            raise ValueError("complete_matrix must be a boolean")
        if (
            type(self.evidence_trial_ids) is not tuple
            or any(type(item) is not str or not item for item in self.evidence_trial_ids)
            or len(set(self.evidence_trial_ids)) != len(self.evidence_trial_ids)
        ):
            raise ValueError("evidence_trial_ids must be a duplicate-free tuple")
        if self.complete_matrix and not self.evidence_trial_ids:
            raise ValueError("a complete matrix requires raw trial IDs")
        if not self.complete_matrix and self.verdict is not ReplayVerdict.INCONCLUSIVE:
            raise ValueError("an incomplete matrix must be inconclusive")


@dataclass(frozen=True)
class ErrorMetric:
    """Object- and unique-storage-byte-weighted error count."""

    error_objects: int
    eligible_objects: int
    error_bytes: int
    eligible_bytes: int

    def __post_init__(self) -> None:
        for name in ("error_objects", "eligible_objects", "error_bytes", "eligible_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError("{} must be a non-negative integer".format(name))
        if self.error_objects > self.eligible_objects or self.error_bytes > self.eligible_bytes:
            raise ValueError("errors cannot exceed the eligible denominator")

    @property
    def object_rate(self) -> Optional[float]:
        if self.eligible_objects == 0:
            return None
        return self.error_objects / self.eligible_objects

    @property
    def byte_rate(self) -> Optional[float]:
        if self.eligible_bytes == 0:
            return None
        return self.error_bytes / self.eligible_bytes


@dataclass(frozen=True)
class ConfusionSummary:
    """Bounded soundness result; it is not a population estimate."""

    fdrop: ErrorMetric
    ftext: ErrorMetric
    fkeep: ErrorMetric
    fail_closed_violations: ErrorMetric
    joint_drop_failures: ErrorMetric
    total_cases: int
    supported_cases: int
    unknown_liveness_cases: int
    unknown_shareability_cases: int
    classifier_not_wired_cases: int
    dormant_classifier_cases: int
    wired_drop_actions: int
    wired_share_actions: int
    missing_joint_drop_boundaries: int
    boundary_universe_complete: bool
    missing_boundary_inventories: int
    unsafe_unresolved_actions: int
    automatic_lifecycle_decision: AuditDecision
    text_sharing_decision: AuditDecision
    decision: AuditDecision
    decision_reasons: Tuple[str, ...]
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
