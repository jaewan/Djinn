"""Conservative joins and label derivation from frozen raw audit evidence."""

from typing import Iterable, Optional, Sequence, Tuple

from .decisions import NormalizedDecision, TargetMatchStatus, normalize_storage_decisions
from .protocol import (
    AuditManifest,
    ClassifierDecisionRecord,
    FailureOrigin,
    InterventionKind,
    MutationRecord,
    ReplayTrialRecord,
    ScopeValidationRecord,
)
from .records import (
    JointDropTrial,
    LivenessEvidence,
    LivenessLabel,
    MutationEvidence,
    MutationLabel,
    ReplayVerdict,
    ShareabilityEvidence,
    ShareabilityLabel,
    StorageAuditCase,
)


TrialCell = Tuple[str, int, int]
ContextKey = Tuple[str, str, str, str]


def _expected_cells(manifest: AuditManifest) -> set:
    return {
        (suffix_id, seed, repeat_index)
        for suffix_id in manifest.suffix_ids
        for seed in manifest.seeds
        for repeat_index in range(manifest.repeats)
    }


def _validate_trial_matrix(
    trials: Sequence[ReplayTrialRecord],
    *,
    manifest: AuditManifest,
    context: ContextKey,
    intervention: InterventionKind,
    storage_ids: Tuple[str, ...],
    identity_key_digest: Optional[str] = None,
) -> Tuple[bool, Tuple[ReplayTrialRecord, ...]]:
    if context[:2] != (manifest.application_id, manifest.lineage_id):
        raise ValueError("trial context does not match the manifest lineage")
    if context[2] not in manifest.run_ids:
        raise ValueError("trial run is outside the frozen manifest")
    if context[3] not in manifest.boundary_ids:
        raise ValueError("trial boundary is outside the frozen manifest")
    seen = set()
    materialized = tuple(trials)
    for trial in materialized:
        trial_context = (
            trial.application_id,
            trial.lineage_id,
            trial.run_id,
            trial.boundary_id,
        )
        if trial_context != context:
            raise ValueError("replay trial context does not match the storage case")
        if trial.intervention is not intervention:
            raise ValueError("replay trial has the wrong intervention kind")
        if trial.storage_ids != storage_ids:
            raise ValueError("replay trial storage set does not match the intervention")
        if intervention is InterventionKind.SHARE and (
            trial.identity_key_digest != identity_key_digest
        ):
            raise ValueError("share trial uses a different identity key")
        if intervention is InterventionKind.SHARE and (
            trial.interleaving_schedule_digest != manifest.share_schedule_digest
        ):
            raise ValueError("share trial uses a different interleaving schedule")
        if trial.suffix_manifest_digest != manifest.suffix_manifest_digest:
            raise ValueError("replay trial uses a different suffix manifest")
        if trial.oracle_policy_digest != manifest.oracle_policy_digest:
            raise ValueError("replay trial uses a different oracle policy")
        if trial.comparison_policy != manifest.comparison_policy:
            raise ValueError("replay trial uses different comparison policy content")
        if trial.audit_manifest_digest != manifest.canonical_sha256:
            raise ValueError("replay trial uses a different audit manifest")
        cell = (trial.suffix_id, trial.seed, trial.repeat_index)
        if cell in seen:
            raise ValueError("duplicate replay trial matrix cell")
        seen.add(cell)
    expected = _expected_cells(manifest)
    if not seen.issubset(expected):
        raise ValueError("replay trial is outside the frozen suffix/seed/repeat matrix")
    complete = seen == expected and all(
        trial.native_reference_validated
        and trial.intervention_verified
        and trial.verdict is not ReplayVerdict.INCONCLUSIVE
        and not (
            trial.verdict is ReplayVerdict.EXECUTION_ERROR
            and trial.failure_origin
            in (FailureOrigin.INFRASTRUCTURE, FailureOrigin.MEASUREMENT)
        )
        and (
            intervention is not InterventionKind.SHARE
            or (
                trial.peer_native_reference_validated
                and trial.peer_intervention_verified
                and trial.peer_verdict is not ReplayVerdict.INCONCLUSIVE
                and not (
                    trial.peer_verdict is ReplayVerdict.EXECUTION_ERROR
                    and trial.peer_failure_origin
                    in (FailureOrigin.INFRASTRUCTURE, FailureOrigin.MEASUREMENT)
                )
            )
        )
        for trial in materialized
    )
    return complete, materialized


def _aggregate_verdict(trials: Sequence[ReplayTrialRecord]) -> ReplayVerdict:
    verdicts = {trial.verdict for trial in trials}
    verdicts.update(
        trial.peer_verdict
        for trial in trials
        if trial.intervention is InterventionKind.SHARE
    )
    if ReplayVerdict.EXECUTION_ERROR in verdicts:
        return ReplayVerdict.EXECUTION_ERROR
    if ReplayVerdict.DIFFERENT in verdicts:
        return ReplayVerdict.DIFFERENT
    if verdicts == {ReplayVerdict.EQUIVALENT}:
        return ReplayVerdict.EQUIVALENT
    return ReplayVerdict.INCONCLUSIVE


def derive_liveness(
    storage_id: str,
    trials: Sequence[ReplayTrialRecord],
    *,
    manifest: AuditManifest,
    context: ContextKey,
) -> Tuple[LivenessLabel, LivenessEvidence]:
    """Derive liveness only from the complete frozen individual-drop matrix."""

    complete, materialized = _validate_trial_matrix(
        trials,
        manifest=manifest,
        context=context,
        intervention=InterventionKind.INDIVIDUAL_DROP,
        storage_ids=(storage_id,),
    )
    if not complete:
        return LivenessLabel.UNKNOWN, LivenessEvidence.UNKNOWN
    verdict = _aggregate_verdict(materialized)
    if verdict is ReplayVerdict.EQUIVALENT:
        return LivenessLabel.REMOVABLE, LivenessEvidence.INDIVIDUAL_DIFFERENTIAL_REPLAY
    return LivenessLabel.REQUIRED, LivenessEvidence.INDIVIDUAL_DIFFERENTIAL_REPLAY


def derive_mutation(
    records: Sequence[MutationRecord],
    *,
    manifest: AuditManifest,
    context: ContextKey,
    storage_id: str,
    nbytes: int,
) -> Tuple[MutationLabel, MutationEvidence, Optional[int]]:
    """Derive run-wide mutation from every frozen storage interval."""

    materialized = tuple(records)
    application_id, lineage_id, run_id, _ = context
    seen = set()
    for record in materialized:
        if (
            record.application_id,
            record.lineage_id,
            record.run_id,
            record.storage_id,
        ) != (application_id, lineage_id, run_id, storage_id):
            raise ValueError("mutation record context does not match the storage case")
        if record.storage_bytes != nbytes:
            raise ValueError("mutation storage extent does not match the storage case")
        if record.chunk_bytes != manifest.mutation_chunk_bytes:
            raise ValueError("mutation chunk policy does not match the manifest")
        if record.audit_manifest_digest != manifest.canonical_sha256:
            raise ValueError("mutation record uses a different audit manifest")
        interval = (record.boundary_before, record.boundary_after)
        if interval in seen:
            raise ValueError("duplicate mutation interval for one storage")
        seen.add(interval)
    if seen != set(manifest.mutation_intervals) or not all(
        record.comparison_valid for record in materialized
    ):
        return MutationLabel.UNKNOWN, MutationEvidence.UNKNOWN, None
    changed_indices = {
        index
        for record in materialized
        for index in record.changed_chunk_indices
    }
    if changed_indices:
        return (
            MutationLabel.CHANGED,
            MutationEvidence.FULL_STORAGE_COMPARISON,
            min(nbytes, len(changed_indices) * manifest.mutation_chunk_bytes),
        )
    return MutationLabel.UNCHANGED_OBSERVED, MutationEvidence.FULL_STORAGE_COMPARISON, None


def derive_shareability(
    storage_id: str,
    *,
    mutation: MutationLabel,
    scope: Optional[ScopeValidationRecord],
    share_trials: Sequence[ReplayTrialRecord],
    manifest: AuditManifest,
    context: ContextKey,
) -> Tuple[ShareabilityLabel, ShareabilityEvidence]:
    """Derive sharing safety at the exact frozen identity/scope contract."""

    complete, materialized = _validate_trial_matrix(
        share_trials,
        manifest=manifest,
        context=context,
        intervention=InterventionKind.SHARE,
        storage_ids=(
            (storage_id,)
            if scope is None
            else scope.share_group_storage_ids
        ),
        identity_key_digest=(None if scope is None else scope.identity_key_digest),
    )
    if scope is not None:
        contracts = {
            contract.group_id: contract
            for contract in manifest.share_group_contracts
        }
        contract = contracts.get(scope.share_group_id)
        if contract is None:
            raise ValueError("scope evidence references an unfrozen share group")
        if (
            contract.owner_run_id,
            contract.boundary_id,
            contract.storage_ids,
            contract.predicted_scope,
            contract.owner_identity_key_digest,
            contract.peer_application_id,
            contract.peer_lineage_id,
            contract.peer_run_id,
            contract.peer_identity_key_digest,
        ) != (
            scope.run_id,
            scope.boundary_id,
            scope.share_group_storage_ids,
            scope.predicted_scope,
            scope.identity_key_digest,
            scope.peer_application_id,
            scope.peer_lineage_id,
            scope.peer_run_id,
            scope.peer_identity_key_digest,
        ):
            raise ValueError("scope evidence does not match its frozen share group contract")
        if storage_id not in scope.share_group_storage_ids:
            raise ValueError("storage is outside the frozen share action group")
        if scope.scope_contract_digest != manifest.scope_contract_digest:
            raise ValueError("scope evidence uses a different frozen contract")
        if scope.audit_manifest_digest != manifest.canonical_sha256:
            raise ValueError("scope evidence uses a different audit manifest")
        for trial in materialized:
            if (
                trial.peer_application_id,
                trial.peer_lineage_id,
                trial.peer_run_id,
            ) != (
                scope.peer_application_id,
                scope.peer_lineage_id,
                scope.peer_run_id,
            ):
                raise ValueError("share trial peer is outside the validated scope")
    scope_valid = None if scope is None else scope.valid
    if mutation is MutationLabel.CHANGED and scope_valid is False:
        return (
            ShareabilityLabel.NONSHAREABLE_OR_SCOPE_INVALID,
            ShareabilityEvidence.OBSERVED_MUTATION_AND_SCOPE_INVALID,
        )
    if mutation is MutationLabel.CHANGED:
        return (
            ShareabilityLabel.NONSHAREABLE_OR_SCOPE_INVALID,
            ShareabilityEvidence.OBSERVED_MUTATION,
        )
    if scope_valid is False:
        return (
            ShareabilityLabel.NONSHAREABLE_OR_SCOPE_INVALID,
            ShareabilityEvidence.SCOPE_INVALID,
        )
    if not complete:
        return ShareabilityLabel.UNKNOWN, ShareabilityEvidence.UNKNOWN
    verdict = _aggregate_verdict(materialized)
    if verdict in (ReplayVerdict.DIFFERENT, ReplayVerdict.EXECUTION_ERROR):
        return (
            ShareabilityLabel.NONSHAREABLE_OR_SCOPE_INVALID,
            ShareabilityEvidence.SHARE_REPLAY_DIVERGED,
        )
    if mutation is MutationLabel.UNCHANGED_OBSERVED and scope_valid is True:
        return (
            ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE,
            ShareabilityEvidence.SHARE_REPLAY_SCOPE_AND_IMMUTABILITY_VALIDATED,
        )
    return ShareabilityLabel.UNKNOWN, ShareabilityEvidence.UNKNOWN


def _normalize_classifier_records(
    records: Sequence[ClassifierDecisionRecord],
    *,
    manifest: AuditManifest,
    context: ContextKey,
) -> NormalizedDecision:
    materialized = tuple(records)
    if not materialized:
        raise ValueError("at least one classifier decision record is required")
    for record in materialized:
        record_context = (
            record.application_id,
            record.lineage_id,
            record.run_id,
            record.boundary_id,
        )
        if record_context != context:
            raise ValueError("classifier decision context does not match the storage case")
        if record.classifier_commit != manifest.classifier_commit:
            raise ValueError("classifier decision uses a different frozen commit")
        if record.audit_manifest_digest != manifest.canonical_sha256:
            raise ValueError("classifier decision uses a different audit manifest")
    return normalize_storage_decisions(record.decision for record in materialized)


def _validate_optional_records(
    *,
    context: ContextKey,
    storage_id: str,
    scope: Optional[ScopeValidationRecord],
) -> None:
    application_id, lineage_id, run_id, boundary_id = context
    if scope is not None and (
        scope.application_id,
        scope.lineage_id,
        scope.run_id,
        scope.boundary_id,
        scope.storage_id,
    ) != (application_id, lineage_id, run_id, boundary_id, storage_id):
        raise ValueError("scope validation context does not match the storage case")


def build_storage_audit_case(
    *,
    manifest: AuditManifest,
    run_id: str,
    boundary_id: str,
    storage_id: str,
    nbytes: int,
    root_paths: Tuple[str, ...],
    decision_records: Sequence[ClassifierDecisionRecord],
    supported_transition: bool,
    individual_drop_trials: Sequence[ReplayTrialRecord] = (),
    mutation_records: Sequence[MutationRecord] = (),
    scope_record: Optional[ScopeValidationRecord] = None,
    share_trials: Sequence[ReplayTrialRecord] = (),
) -> StorageAuditCase:
    """Build one row only after a complete provenance-preserving evidence join."""

    if boundary_id not in manifest.boundary_ids:
        raise ValueError("boundary is outside the frozen manifest")
    if run_id not in manifest.run_ids:
        raise ValueError("run is outside the frozen manifest")
    context = (manifest.application_id, manifest.lineage_id, run_id, boundary_id)
    decision = _normalize_classifier_records(
        decision_records,
        manifest=manifest,
        context=context,
    )
    if decision.target_status is TargetMatchStatus.MATCHED_STORAGE:
        if decision.storage_id != storage_id:
            raise ValueError("normalized decision does not match storage_id")
    elif decision.storage_id not in (None, storage_id):
        raise ValueError("unmatched decision references another storage")
    _validate_optional_records(
        context=context,
        storage_id=storage_id,
        scope=scope_record,
    )

    liveness, liveness_evidence = derive_liveness(
        storage_id,
        individual_drop_trials,
        manifest=manifest,
        context=context,
    )
    mutation, mutation_evidence, changed_upper = derive_mutation(
        mutation_records,
        manifest=manifest,
        context=context,
        storage_id=storage_id,
        nbytes=nbytes,
    )
    shareability, shareability_evidence = derive_shareability(
        storage_id,
        mutation=mutation,
        scope=scope_record,
        share_trials=share_trials,
        manifest=manifest,
        context=context,
    )
    return StorageAuditCase(
        application_id=manifest.application_id,
        lineage_id=manifest.lineage_id,
        run_id=run_id,
        boundary_id=boundary_id,
        storage_id=storage_id,
        nbytes=nbytes,
        liveness=liveness,
        liveness_evidence=liveness_evidence,
        shareability=shareability,
        shareability_evidence=shareability_evidence,
        mutation=mutation,
        mutation_evidence=mutation_evidence,
        prediction=decision.prediction,
        classifier_evidence=decision.classifier_evidence,
        classifier_target_matched=(
            decision.target_status is TargetMatchStatus.MATCHED_STORAGE
        ),
        supported_transition=supported_transition,
        audit_manifest_digest=manifest.canonical_sha256,
        share_group_id=(None if scope_record is None else scope_record.share_group_id),
        share_group_storage_ids=(
            () if scope_record is None else scope_record.share_group_storage_ids
        ),
        changed_bytes_upper_bound=changed_upper,
        root_paths=root_paths,
        source_decision_ids=decision.source_decision_ids,
    )


def derive_joint_drop_trial(
    *,
    manifest: AuditManifest,
    run_id: str,
    boundary_id: str,
    storage_ids: Iterable[str],
    trials: Sequence[ReplayTrialRecord],
    supported_transition: bool,
) -> JointDropTrial:
    """Reduce raw joint trials only when the frozen matrix is complete."""

    normalized_ids = tuple(sorted(set(storage_ids)))
    if not normalized_ids:
        raise ValueError("joint drop requires at least one storage")
    context = (manifest.application_id, manifest.lineage_id, run_id, boundary_id)
    complete, materialized = _validate_trial_matrix(
        trials,
        manifest=manifest,
        context=context,
        intervention=InterventionKind.JOINT_DROP,
        storage_ids=normalized_ids,
    )
    return JointDropTrial(
        application_id=manifest.application_id,
        lineage_id=manifest.lineage_id,
        run_id=run_id,
        boundary_id=boundary_id,
        storage_ids=normalized_ids,
        verdict=_aggregate_verdict(materialized) if complete else ReplayVerdict.INCONCLUSIVE,
        supported_transition=supported_transition,
        complete_matrix=complete,
        evidence_trial_ids=tuple(trial.trial_id for trial in materialized),
    )
