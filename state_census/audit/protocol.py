"""Raw evidence contracts for workload adapters and differential replay."""

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple

from .decisions import RawDecision
from .inventory import FROZEN_CLASSIFIER_COMMIT
from .replay import ComparisonPolicy
from .records import ReplayVerdict


def _require_sha256(name: str, value: str) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("{} must be a lowercase SHA-256 digest".format(name))


class InterventionKind(str, Enum):
    CONTROL = "control"
    INDIVIDUAL_DROP = "individual_drop"
    JOINT_DROP = "joint_drop"
    SHARE = "share"


class FailureOrigin(str, Enum):
    NONE = "none"
    TARGET_ACCESS = "target_access"
    APPLICATION_SEMANTIC = "application_semantic"
    INFRASTRUCTURE = "infrastructure"
    MEASUREMENT = "measurement"


class ShareScope(str, Enum):
    """The only scope a bounded two-party replay can directly validate."""

    EXACT_TESTED_PAIR_SAME_IDENTITY_KEY = "exact_tested_pair_same_identity_key"


@dataclass(frozen=True)
class ClassifierDecisionRecord:
    application_id: str
    lineage_id: str
    run_id: str
    boundary_id: str
    decision: RawDecision
    audit_manifest_digest: str
    classifier_commit: str = FROZEN_CLASSIFIER_COMMIT

    def __post_init__(self) -> None:
        for name in (
            "application_id",
            "lineage_id",
            "run_id",
            "boundary_id",
            "audit_manifest_digest",
            "classifier_commit",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError("{} must be a non-empty string".format(name))
        if type(self.decision) is not RawDecision:
            raise ValueError("decision must be a RawDecision")
        if self.classifier_commit != FROZEN_CLASSIFIER_COMMIT:
            raise ValueError("classifier decision is not bound to the frozen commit")
        _require_sha256("audit_manifest_digest", self.audit_manifest_digest)


@dataclass(frozen=True)
class MutationRecord:
    application_id: str
    lineage_id: str
    run_id: str
    boundary_before: str
    boundary_after: str
    storage_id: str
    storage_bytes: int
    chunk_bytes: int
    chunk_count: int
    changed_chunk_indices: Tuple[int, ...]
    comparison_valid: bool
    evidence: str
    audit_manifest_digest: str

    def __post_init__(self) -> None:
        for name in (
            "application_id",
            "lineage_id",
            "run_id",
            "boundary_before",
            "boundary_after",
            "storage_id",
            "evidence",
            "audit_manifest_digest",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError("{} must be a non-empty string".format(name))
        for name in ("storage_bytes", "chunk_bytes", "chunk_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError("{} must be a non-negative integer".format(name))
        if self.chunk_bytes == 0:
            raise ValueError("chunk_bytes must be positive")
        if type(self.comparison_valid) is not bool:
            raise ValueError("comparison_valid must be a boolean")
        if type(self.changed_chunk_indices) is not tuple:
            raise ValueError("changed_chunk_indices must be a tuple")
        if tuple(sorted(set(self.changed_chunk_indices))) != self.changed_chunk_indices:
            raise ValueError("changed chunk indices must be sorted and unique")
        if any(type(index) is not int or index < 0 or index >= self.chunk_count for index in self.changed_chunk_indices):
            raise ValueError("changed chunk index outside chunk_count")
        expected_chunks = (self.storage_bytes + self.chunk_bytes - 1) // self.chunk_bytes
        if self.chunk_count != expected_chunks:
            raise ValueError("chunk_count does not match storage extent")
        if not self.comparison_valid and self.changed_chunk_indices:
            raise ValueError("invalid comparisons cannot report changed chunks")
        _require_sha256("audit_manifest_digest", self.audit_manifest_digest)

    @property
    def dirty_transfer_upper_bytes(self) -> int:
        return min(self.storage_bytes, len(self.changed_chunk_indices) * self.chunk_bytes)


@dataclass(frozen=True)
class ReplayTrialRecord:
    application_id: str
    lineage_id: str
    run_id: str
    boundary_id: str
    trial_id: str
    intervention: InterventionKind
    storage_ids: Tuple[str, ...]
    suffix_id: str
    suffix_manifest_digest: str
    oracle_policy_digest: str
    comparison_policy: ComparisonPolicy
    seed: int
    repeat_index: int
    native_reference_validated: bool
    intervention_verified: bool
    verdict: ReplayVerdict
    audit_manifest_digest: str
    failure_origin: FailureOrigin = FailureOrigin.NONE
    divergence_components: Tuple[str, ...] = ()
    peer_application_id: Optional[str] = None
    peer_lineage_id: Optional[str] = None
    peer_run_id: Optional[str] = None
    identity_key_digest: Optional[str] = None
    interleaving_schedule_digest: Optional[str] = None
    peer_native_reference_validated: Optional[bool] = None
    peer_intervention_verified: Optional[bool] = None
    peer_verdict: Optional[ReplayVerdict] = None
    peer_failure_origin: Optional[FailureOrigin] = None
    peer_divergence_components: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "application_id",
            "lineage_id",
            "run_id",
            "boundary_id",
            "trial_id",
            "suffix_id",
            "suffix_manifest_digest",
            "oracle_policy_digest",
            "audit_manifest_digest",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError("{} must be a non-empty string".format(name))
        if type(self.intervention) is not InterventionKind:
            raise ValueError("intervention must be an InterventionKind")
        if type(self.verdict) is not ReplayVerdict:
            raise ValueError("verdict must be a ReplayVerdict")
        if type(self.failure_origin) is not FailureOrigin:
            raise ValueError("failure_origin must be a FailureOrigin")
        if type(self.comparison_policy) is not ComparisonPolicy:
            raise ValueError("comparison_policy must be a ComparisonPolicy")
        if self.oracle_policy_digest != self.comparison_policy.canonical_sha256:
            raise ValueError("oracle_policy_digest must bind comparison_policy")
        _require_sha256("suffix_manifest_digest", self.suffix_manifest_digest)
        _require_sha256("oracle_policy_digest", self.oracle_policy_digest)
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if type(self.repeat_index) is not int or self.repeat_index < 0:
            raise ValueError("repeat_index must be non-negative")
        if type(self.native_reference_validated) is not bool:
            raise ValueError("native_reference_validated must be a boolean")
        if type(self.intervention_verified) is not bool:
            raise ValueError("intervention_verified must be a boolean")
        if type(self.storage_ids) is not tuple or len(set(self.storage_ids)) != len(self.storage_ids):
            raise ValueError("storage_ids must be a duplicate-free tuple")
        if self.intervention is not InterventionKind.CONTROL and not self.storage_ids:
            raise ValueError("an intervention must name at least one storage")
        if (
            not self.intervention_verified or not self.native_reference_validated
        ) and self.verdict is not ReplayVerdict.INCONCLUSIVE:
            raise ValueError("an unverified reference or intervention must be inconclusive")
        if self.verdict is ReplayVerdict.EXECUTION_ERROR:
            if self.failure_origin is FailureOrigin.NONE:
                raise ValueError("execution errors require a classified failure origin")
        elif self.verdict is not ReplayVerdict.INCONCLUSIVE and self.failure_origin is not FailureOrigin.NONE:
            raise ValueError("non-error conclusive trials cannot carry a failure origin")
        if type(self.divergence_components) is not tuple or any(
            type(component) is not str or not component for component in self.divergence_components
        ):
            raise ValueError("divergence_components must contain non-empty strings")
        share_fields = (
            self.peer_application_id,
            self.peer_lineage_id,
            self.peer_run_id,
            self.identity_key_digest,
            self.interleaving_schedule_digest,
        )
        if self.intervention is InterventionKind.SHARE:
            if any(type(value) is not str or not value for value in share_fields):
                raise ValueError("share trials require peer, identity-key, and schedule evidence")
            _require_sha256("identity_key_digest", self.identity_key_digest)
            _require_sha256(
                "interleaving_schedule_digest", self.interleaving_schedule_digest
            )
            if (
                type(self.peer_native_reference_validated) is not bool
                or type(self.peer_intervention_verified) is not bool
                or type(self.peer_verdict) is not ReplayVerdict
                or type(self.peer_failure_origin) is not FailureOrigin
            ):
                raise ValueError("share trials require a complete peer replay result")
            if (
                not self.peer_native_reference_validated
                or not self.peer_intervention_verified
            ) and self.peer_verdict is not ReplayVerdict.INCONCLUSIVE:
                raise ValueError("an unverified peer result must be inconclusive")
            if self.peer_verdict is ReplayVerdict.EXECUTION_ERROR:
                if self.peer_failure_origin is FailureOrigin.NONE:
                    raise ValueError("peer execution errors require a failure origin")
            elif (
                self.peer_verdict is not ReplayVerdict.INCONCLUSIVE
                and self.peer_failure_origin is not FailureOrigin.NONE
            ):
                raise ValueError("a conclusive non-error peer cannot carry a failure origin")
        elif any(value is not None for value in share_fields) or any(
            value is not None
            for value in (
                self.peer_native_reference_validated,
                self.peer_intervention_verified,
                self.peer_verdict,
                self.peer_failure_origin,
            )
        ) or self.peer_divergence_components:
            raise ValueError("peer sharing evidence is valid only for share trials")
        if type(self.peer_divergence_components) is not tuple or any(
            type(component) is not str or not component
            for component in self.peer_divergence_components
        ):
            raise ValueError("peer_divergence_components must contain non-empty strings")
        _require_sha256("audit_manifest_digest", self.audit_manifest_digest)


@dataclass(frozen=True)
class ShareGroupContract:
    """Frozen identity/scope contract for one atomic runtime share action."""

    group_id: str
    owner_run_id: str
    boundary_id: str
    storage_ids: Tuple[str, ...]
    predicted_scope: ShareScope
    owner_identity_key_digest: str
    peer_application_id: str
    peer_lineage_id: str
    peer_run_id: str
    peer_identity_key_digest: str

    def __post_init__(self) -> None:
        for name in (
            "group_id",
            "owner_run_id",
            "boundary_id",
            "owner_identity_key_digest",
            "peer_application_id",
            "peer_lineage_id",
            "peer_run_id",
            "peer_identity_key_digest",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError("{} must be a non-empty string".format(name))
        if type(self.predicted_scope) is not ShareScope:
            raise ValueError("predicted_scope must be the exact tested-pair scope")
        _require_sha256(
            "owner_identity_key_digest", self.owner_identity_key_digest
        )
        _require_sha256(
            "peer_identity_key_digest", self.peer_identity_key_digest
        )
        if (
            type(self.storage_ids) is not tuple
            or not self.storage_ids
            or any(type(item) is not str or not item for item in self.storage_ids)
            or tuple(sorted(set(self.storage_ids))) != self.storage_ids
        ):
            raise ValueError("storage_ids must be a non-empty sorted unique tuple")


@dataclass(frozen=True)
class AuditManifest:
    manifest_id: str
    application_id: str
    lineage_id: str
    adapter_version: str
    classifier_commit: str
    selection_manifest_digest: str
    application_source_commit: str
    source_tree_digest: str
    environment_lock_digest: str
    asset_manifest_digest: str
    adapter_digest: str
    boundary_ids: Tuple[str, ...]
    run_ids: Tuple[str, ...]
    suffix_ids: Tuple[str, ...]
    seeds: Tuple[int, ...]
    suffix_manifest_digest: str
    oracle_policy_digest: str
    comparison_policy: ComparisonPolicy
    scope_contract_digest: str
    share_schedule_digest: str
    mutation_intervals: Tuple[Tuple[str, str], ...]
    share_group_contracts: Tuple[ShareGroupContract, ...]
    repeats: int = 1
    mutation_chunk_bytes: int = 64 * 1024

    def __post_init__(self) -> None:
        for name in (
            "manifest_id",
            "application_id",
            "lineage_id",
            "adapter_version",
            "classifier_commit",
            "selection_manifest_digest",
            "application_source_commit",
            "source_tree_digest",
            "environment_lock_digest",
            "asset_manifest_digest",
            "adapter_digest",
            "suffix_manifest_digest",
            "oracle_policy_digest",
            "scope_contract_digest",
            "share_schedule_digest",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError("{} must be a non-empty string".format(name))
        if self.classifier_commit != FROZEN_CLASSIFIER_COMMIT:
            raise ValueError("audit manifest is not bound to the frozen classifier commit")
        if type(self.comparison_policy) is not ComparisonPolicy:
            raise ValueError("comparison_policy must be a ComparisonPolicy")
        if self.oracle_policy_digest != self.comparison_policy.canonical_sha256:
            raise ValueError("oracle_policy_digest must bind comparison_policy")
        if len(self.application_source_commit) != 40 or any(
            character not in "0123456789abcdef"
            for character in self.application_source_commit
        ):
            raise ValueError("application_source_commit must be full lowercase 40-hex")
        for name in (
            "selection_manifest_digest",
            "source_tree_digest",
            "environment_lock_digest",
            "asset_manifest_digest",
            "adapter_digest",
            "suffix_manifest_digest",
            "oracle_policy_digest",
            "scope_contract_digest",
            "share_schedule_digest",
        ):
            value = getattr(self, name)
            if len(value) != 64 or any(
                character not in "0123456789abcdef" for character in value
            ):
                raise ValueError("{} must be a lowercase SHA-256 digest".format(name))
        for name in ("boundary_ids", "run_ids", "suffix_ids", "seeds"):
            value = getattr(self, name)
            if type(value) is not tuple or not value or len(set(value)) != len(value):
                raise ValueError("{} must be a non-empty duplicate-free tuple".format(name))
        if any(
            type(item) is not str or not item
            for item in self.boundary_ids + self.run_ids + self.suffix_ids
        ):
            raise ValueError("boundary_ids, run_ids, and suffix_ids require non-empty strings")
        if any(type(seed) is not int for seed in self.seeds):
            raise ValueError("seeds must contain integers")
        if (
            type(self.mutation_intervals) is not tuple
            or not self.mutation_intervals
            or len(set(self.mutation_intervals)) != len(self.mutation_intervals)
            or any(
                type(pair) is not tuple
                or len(pair) != 2
                or any(type(item) is not str or not item for item in pair)
                for pair in self.mutation_intervals
            )
        ):
            raise ValueError("mutation_intervals must contain unique boundary pairs")
        expected_afters = self.boundary_ids
        observed_afters = tuple(after for _, after in self.mutation_intervals)
        if observed_afters != expected_afters or any(
            self.mutation_intervals[index][0] != self.boundary_ids[index - 1]
            for index in range(1, len(self.boundary_ids))
        ):
            raise ValueError(
                "mutation_intervals must cover the ordered run through every frozen boundary"
            )
        if self.mutation_intervals[0][0] in self.boundary_ids:
            raise ValueError("the initial mutation interval must start before the frozen run")
        if type(self.share_group_contracts) is not tuple or any(
            type(contract) is not ShareGroupContract
            for contract in self.share_group_contracts
        ):
            raise ValueError("share_group_contracts must contain ShareGroupContract records")
        group_ids = tuple(contract.group_id for contract in self.share_group_contracts)
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("share group IDs must be unique")
        if any(
            contract.owner_run_id not in self.run_ids
            or contract.boundary_id not in self.boundary_ids
            for contract in self.share_group_contracts
        ):
            raise ValueError("share group contract is outside the frozen run/boundary universe")
        groups_by_boundary = {}
        for contract in self.share_group_contracts:
            key = (contract.owner_run_id, contract.boundary_id)
            existing = groups_by_boundary.setdefault(key, set())
            if existing.intersection(contract.storage_ids):
                raise ValueError("share group contracts overlap within one boundary")
            existing.update(contract.storage_ids)
        if type(self.repeats) is not int or self.repeats <= 0:
            raise ValueError("repeats must be a positive integer")
        if type(self.mutation_chunk_bytes) is not int or self.mutation_chunk_bytes <= 0:
            raise ValueError("mutation_chunk_bytes must be a positive integer")

    @property
    def canonical_sha256(self) -> str:
        payload = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ScopeValidationRecord:
    application_id: str
    lineage_id: str
    run_id: str
    boundary_id: str
    storage_id: str
    share_group_id: str
    predicted_scope: ShareScope
    scope_contract_digest: str
    identity_key_digest: str
    peer_application_id: str
    peer_lineage_id: str
    peer_run_id: str
    evidence: str
    peer_identity_key_digest: str
    share_group_storage_ids: Tuple[str, ...]
    audit_manifest_digest: str

    def __post_init__(self) -> None:
        for name in (
            "application_id",
            "lineage_id",
            "run_id",
            "boundary_id",
            "storage_id",
            "share_group_id",
            "scope_contract_digest",
            "identity_key_digest",
            "peer_application_id",
            "peer_lineage_id",
            "peer_run_id",
            "peer_identity_key_digest",
            "evidence",
            "audit_manifest_digest",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError("{} must be a non-empty string".format(name))
        if type(self.predicted_scope) is not ShareScope:
            raise ValueError("predicted_scope must be the exact tested-pair scope")
        _require_sha256("scope_contract_digest", self.scope_contract_digest)
        _require_sha256("identity_key_digest", self.identity_key_digest)
        _require_sha256(
            "peer_identity_key_digest", self.peer_identity_key_digest
        )
        if (
            type(self.share_group_storage_ids) is not tuple
            or not self.share_group_storage_ids
            or tuple(sorted(set(self.share_group_storage_ids)))
            != self.share_group_storage_ids
            or any(type(item) is not str or not item for item in self.share_group_storage_ids)
        ):
            raise ValueError("share_group_storage_ids must be a non-empty sorted unique tuple")
        _require_sha256("audit_manifest_digest", self.audit_manifest_digest)

    @property
    def valid(self) -> bool:
        return self.identity_key_digest == self.peer_identity_key_digest


@dataclass(frozen=True)
class InventoryShareGroup:
    group_id: str
    storage_ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.group_id) is not str or not self.group_id:
            raise ValueError("group_id must be a non-empty string")
        if (
            type(self.storage_ids) is not tuple
            or not self.storage_ids
            or any(type(item) is not str or not item for item in self.storage_ids)
            or tuple(sorted(set(self.storage_ids))) != self.storage_ids
        ):
            raise ValueError("storage_ids must be a non-empty sorted unique tuple")


@dataclass(frozen=True)
class BoundaryInventory:
    """Frozen universe of collector storages and runtime decisions at a boundary."""

    application_id: str
    lineage_id: str
    run_id: str
    boundary_id: str
    rooted_storage_ids: Tuple[str, ...]
    raw_decision_ids: Tuple[str, ...]
    audit_manifest_digest: str
    share_action_groups: Tuple[InventoryShareGroup, ...] = ()

    def __post_init__(self) -> None:
        for name in ("application_id", "lineage_id", "run_id", "boundary_id"):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError("{} must be a non-empty string".format(name))
        for name in ("rooted_storage_ids", "raw_decision_ids"):
            value = getattr(self, name)
            if type(value) is not tuple or len(set(value)) != len(value) or any(
                type(item) is not str or not item for item in value
            ):
                raise ValueError("{} must be a duplicate-free string tuple".format(name))
        _require_sha256("audit_manifest_digest", self.audit_manifest_digest)
        flattened = []
        for group in self.share_action_groups:
            if type(group) is not InventoryShareGroup:
                raise ValueError("share_action_groups must contain InventoryShareGroup records")
            flattened.extend(group.storage_ids)
        group_ids = tuple(group.group_id for group in self.share_action_groups)
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("inventory share group IDs must be unique")
        if len(set(flattened)) != len(flattened):
            raise ValueError("one storage cannot belong to multiple share action groups")
        if not set(flattened).issubset(self.rooted_storage_ids):
            raise ValueError("share action groups must reference rooted storages")


class ClassifierAdapter(Protocol):
    def decisions(self, past_only_context: Any) -> Sequence[RawDecision]:
        ...


class ReplayAdapter(Protocol):
    def roots(self) -> Mapping[str, object]:
        ...

    def checkpoint(self) -> object:
        ...

    def intervene(self, checkpoint: object, storage_ids: Sequence[str], action: InterventionKind) -> object:
        ...

    def intervene_share(
        self,
        owner_checkpoint: object,
        peer_checkpoint: object,
        storage_ids: Sequence[str],
        identity_key_digest: str,
        interleaving_schedule_digest: str,
    ) -> Tuple[object, object]:
        ...

    def replay(self, checkpoint: object, suffix_id: str) -> object:
        ...

    def compare(
        self,
        native: object,
        checkpoint_control: object,
        intervention: object,
    ) -> ReplayVerdict:
        ...

    def compare_share(
        self,
        owner_native: object,
        owner_checkpoint_control: object,
        owner_shared: object,
        peer_native: object,
        peer_checkpoint_control: object,
        peer_shared: object,
    ) -> Tuple[ReplayVerdict, ReplayVerdict]:
        ...
