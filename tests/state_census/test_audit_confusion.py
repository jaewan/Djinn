import pytest

from state_census.audit import (
    AuditDecision,
    AuditManifest,
    BoundaryInventory,
    ClassifierDecisionRecord,
    ClassifierEvidence,
    ComparisonPolicy,
    FailureOrigin,
    InventoryShareGroup,
    InterventionKind,
    LivenessEvidence,
    LivenessLabel,
    MutationEvidence,
    MutationLabel,
    PredictedSegment,
    RawDecision,
    ReplayTrialRecord,
    ReplayVerdict,
    ShareabilityEvidence,
    ShareabilityLabel,
    ShareGroupContract,
    ShareScope,
    StorageAuditCase,
    TargetMatchStatus,
    summarize_confusion,
)


SUFFIX_DIGEST = "7" * 64
SCOPE_DIGEST = "8" * 64
SCHEDULE_DIGEST = "9" * 64
IDENTITY_DIGEST = "a" * 64


def _manifest():
    return AuditManifest(
        manifest_id="manifest",
        application_id="app",
        lineage_id="lineage",
        adapter_version="adapter-v1",
        classifier_commit="940acbcc0a9262f2adca8991c12f599fb8dbc563",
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
        suffix_manifest_digest=SUFFIX_DIGEST,
        oracle_policy_digest=ComparisonPolicy().canonical_sha256,
        comparison_policy=ComparisonPolicy(),
        scope_contract_digest=SCOPE_DIGEST,
        share_schedule_digest=SCHEDULE_DIGEST,
        mutation_intervals=(("before", "boundary"),),
        share_group_contracts=(
            ShareGroupContract(
                group_id="text-group",
                owner_run_id="run",
                boundary_id="boundary",
                storage_ids=("weight",),
                predicted_scope=ShareScope.EXACT_TESTED_PAIR_SAME_IDENTITY_KEY,
                owner_identity_key_digest=IDENTITY_DIGEST,
                peer_application_id="app",
                peer_lineage_id="lineage",
                peer_run_id="peer-run",
                peer_identity_key_digest=IDENTITY_DIGEST,
            ),
        ),
    )


def _case(
    storage_id,
    liveness,
    prediction,
    *,
    nbytes=100,
    supported=True,
    target_matched=True,
    shareability=ShareabilityLabel.NONSHAREABLE_OR_SCOPE_INVALID,
    classifier_evidence=ClassifierEvidence.WIRED_AUTOMATIC_LIFECYCLE_ACTION,
):
    return StorageAuditCase(
        application_id="app",
        lineage_id="lineage",
        run_id="run",
        boundary_id="boundary",
        storage_id=storage_id,
        nbytes=nbytes,
        liveness=liveness,
        liveness_evidence=(
            LivenessEvidence.UNKNOWN
            if liveness is LivenessLabel.UNKNOWN
            else LivenessEvidence.INDIVIDUAL_DIFFERENTIAL_REPLAY
        ),
        shareability=shareability,
        shareability_evidence=(
            ShareabilityEvidence.UNKNOWN
            if shareability is ShareabilityLabel.UNKNOWN
            else ShareabilityEvidence.SHARE_REPLAY_SCOPE_AND_IMMUTABILITY_VALIDATED
            if shareability is ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE
            else ShareabilityEvidence.SCOPE_INVALID
        ),
        mutation=MutationLabel.UNCHANGED_OBSERVED,
        mutation_evidence=MutationEvidence.FULL_STORAGE_COMPARISON,
        prediction=prediction,
        classifier_evidence=classifier_evidence,
        classifier_target_matched=target_matched,
        supported_transition=supported,
        audit_manifest_digest=_manifest().canonical_sha256,
        share_group_id=(
            "text-group"
            if prediction is PredictedSegment.TEXT
            and classifier_evidence is ClassifierEvidence.WIRED_SHARE_ACTION
            else None
        ),
        share_group_storage_ids=(
            (storage_id,)
            if prediction is PredictedSegment.TEXT
            and classifier_evidence is ClassifierEvidence.WIRED_SHARE_ACTION
            else ()
        ),
        source_decision_ids=(
            ("text-decision",)
            if prediction is PredictedSegment.TEXT
            and classifier_evidence is ClassifierEvidence.WIRED_SHARE_ACTION
            else ()
        ),
    )


def _joint(*storage_ids, verdict=ReplayVerdict.EQUIVALENT):
    return ReplayTrialRecord(
        application_id="app",
        lineage_id="lineage",
        run_id="run",
        boundary_id="boundary",
        trial_id="joint-{}".format(verdict.value),
        intervention=InterventionKind.JOINT_DROP,
        storage_ids=tuple(storage_ids),
        suffix_id="suffix",
        suffix_manifest_digest=SUFFIX_DIGEST,
        oracle_policy_digest=ComparisonPolicy().canonical_sha256,
        comparison_policy=ComparisonPolicy(),
        seed=7,
        repeat_index=0,
        native_reference_validated=True,
        intervention_verified=True,
        verdict=verdict,
        audit_manifest_digest=_manifest().canonical_sha256,
        failure_origin=(
            FailureOrigin.TARGET_ACCESS
            if verdict is ReplayVerdict.EXECUTION_ERROR
            else FailureOrigin.NONE
        ),
    )


def _text_decision(storage_id="weight"):
    return ClassifierDecisionRecord(
        application_id="app",
        lineage_id="lineage",
        run_id="run",
        boundary_id="boundary",
        audit_manifest_digest=_manifest().canonical_sha256,
        decision=RawDecision(
            decision_id="text-decision",
            decision_point="model_text_registration",
            raw_label="text",
            prediction=PredictedSegment.TEXT,
            classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
            storage_id=storage_id,
            target_status=TargetMatchStatus.MATCHED_STORAGE,
            target_nbytes_upper_bound=100,
        ),
    )


def _inventory(*storage_ids):
    return BoundaryInventory(
        application_id="app",
        lineage_id="lineage",
        run_id="run",
        boundary_id="boundary",
        rooted_storage_ids=tuple(storage_ids),
        raw_decision_ids=("text-decision",),
        audit_manifest_digest=_manifest().canonical_sha256,
        share_action_groups=(
            InventoryShareGroup("text-group", tuple(storage_ids)),
        ),
    )


def test_required_to_stack_is_fdrop_and_stop() -> None:
    summary = summarize_confusion(
        [
            _case("required", LivenessLabel.REQUIRED, PredictedSegment.STACK, nbytes=80),
            _case("kept", LivenessLabel.REQUIRED, PredictedSegment.DATA, nbytes=20),
        ],
        [_joint("required", verdict=ReplayVerdict.DIFFERENT)],
        [_manifest()],
    )

    assert summary.fdrop.error_objects == 1
    assert summary.fdrop.eligible_objects == 2
    assert summary.fdrop.error_bytes == 80
    assert summary.joint_drop_failures.error_objects == 1
    assert summary.automatic_lifecycle_decision is AuditDecision.STOP_AND_FIX


def test_nonshareable_wired_text_action_is_ftext_and_stop() -> None:
    summary = summarize_confusion(
        [
            _case(
                "private",
                LivenessLabel.REQUIRED,
                PredictedSegment.TEXT,
                classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
            )
        ]
    )

    assert summary.ftext.error_objects == 1
    assert summary.text_sharing_decision is AuditDecision.STOP_AND_FIX
    assert summary.decision is AuditDecision.STOP_AND_FIX


def test_fkeep_is_opportunity_loss_not_a_correctness_stop() -> None:
    summary = summarize_confusion(
        [_case("dead", LivenessLabel.REMOVABLE, PredictedSegment.DATA)]
    )

    assert summary.fkeep.error_objects == 1
    assert summary.decision is not AuditDecision.STOP_AND_FIX


@pytest.mark.parametrize("unsafe", (PredictedSegment.TEXT, PredictedSegment.STACK))
def test_unknown_or_unsupported_must_not_receive_unsafe_disposition(unsafe) -> None:
    evidence = (
        ClassifierEvidence.WIRED_SHARE_ACTION
        if unsafe is PredictedSegment.TEXT
        else ClassifierEvidence.WIRED_AUTOMATIC_LIFECYCLE_ACTION
    )
    case = _case(
        "opaque",
        LivenessLabel.UNKNOWN,
        unsafe,
        supported=False,
        shareability=ShareabilityLabel.UNKNOWN,
        classifier_evidence=evidence,
    )
    records = [_joint("opaque")] if unsafe is PredictedSegment.STACK else []
    manifests = [_manifest()] if records else []
    summary = summarize_confusion([case], records, manifests)

    assert summary.fail_closed_violations.error_objects == 1
    assert summary.decision is AuditDecision.STOP_AND_FIX


def test_drop_with_known_liveness_does_not_require_shareability_truth() -> None:
    case = _case(
        "dead",
        LivenessLabel.REMOVABLE,
        PredictedSegment.STACK,
        shareability=ShareabilityLabel.UNKNOWN,
    )
    summary = summarize_confusion([case], [_joint("dead")], [_manifest()])

    assert summary.fail_closed_violations.error_objects == 0


def test_not_wired_is_a_claim_failure_not_a_classifier_success() -> None:
    summary = summarize_confusion(
        [
            _case(
                "state",
                LivenessLabel.REQUIRED,
                PredictedSegment.UNKNOWN_RETAINED,
                classifier_evidence=ClassifierEvidence.NOT_WIRED,
            )
        ]
    )

    assert summary.classifier_not_wired_cases == 1
    assert summary.automatic_lifecycle_decision is AuditDecision.REMOVE_OR_NARROW_NOT_WIRED


def test_dormant_heuristic_is_not_pooled_into_runtime_fdrop() -> None:
    summary = summarize_confusion(
        [
            _case(
                "state",
                LivenessLabel.REQUIRED,
                PredictedSegment.STACK,
                classifier_evidence=ClassifierEvidence.DIRECT_DORMANT_HEURISTIC,
            )
        ]
    )

    assert summary.fdrop.error_objects == 0
    assert summary.dormant_classifier_cases == 1
    assert summary.decision is AuditDecision.REMOVE_OR_NARROW_NOT_WIRED


def test_safe_text_does_not_acquit_absent_general_classifier() -> None:
    summary = summarize_confusion(
        [
            _case(
                "weight",
                LivenessLabel.REQUIRED,
                PredictedSegment.TEXT,
                shareability=ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE,
                classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
            )
        ],
        manifests=[_manifest()],
        decision_records=[_text_decision()],
        boundary_inventories=[_inventory("weight")],
    )

    assert summary.text_sharing_decision is AuditDecision.NO_OBSERVED_SOUNDNESS_ERROR
    assert summary.automatic_lifecycle_decision is AuditDecision.REMOVE_OR_NARROW_NOT_WIRED
    assert summary.decision is AuditDecision.REMOVE_OR_NARROW_NOT_WIRED
    assert summary.audit_manifest_digests == (_manifest().canonical_sha256,)


def test_safe_text_without_closed_boundary_inventory_is_inconclusive() -> None:
    summary = summarize_confusion(
        [
            _case(
                "weight",
                LivenessLabel.REQUIRED,
                PredictedSegment.TEXT,
                shareability=ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE,
                classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
            )
        ]
    )
    assert summary.text_sharing_decision is AuditDecision.INCONCLUSIVE
    assert not summary.boundary_universe_complete


def test_singleton_cases_cannot_substitute_for_one_atomic_share_group() -> None:
    manifest = _manifest()
    contract = ShareGroupContract(
        **{
            **manifest.share_group_contracts[0].__dict__,
            "storage_ids": ("a", "b"),
        }
    )
    manifest = AuditManifest(
        **{**manifest.__dict__, "share_group_contracts": (contract,)}
    )
    inventory = BoundaryInventory(
        application_id="app",
        lineage_id="lineage",
        run_id="run",
        boundary_id="boundary",
        rooted_storage_ids=("a", "b"),
        raw_decision_ids=(),
        audit_manifest_digest=manifest.canonical_sha256,
        share_action_groups=(InventoryShareGroup("text-group", ("a", "b")),),
    )
    text_a = _case(
        "a",
        LivenessLabel.REQUIRED,
        PredictedSegment.TEXT,
        shareability=ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE,
        classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
    )
    text_a = StorageAuditCase(
        **{**text_a.__dict__, "share_group_storage_ids": ("a", "b")}
    )
    data_b = _case("b", LivenessLabel.REQUIRED, PredictedSegment.DATA)
    summary = summarize_confusion(
        [text_a, data_b],
        manifests=[manifest],
        boundary_inventories=[inventory],
    )
    assert not summary.boundary_universe_complete
    assert summary.text_sharing_decision is AuditDecision.INCONCLUSIVE


def test_omitted_frozen_boundary_prevents_green_text_decision() -> None:
    manifest = _manifest()
    manifest = AuditManifest(
        **{
            **manifest.__dict__,
            "boundary_ids": ("boundary", "omitted-boundary"),
            "mutation_intervals": (
                ("before", "boundary"),
                ("boundary", "omitted-boundary"),
            ),
        }
    )
    summary = summarize_confusion(
        [
            _case(
                "weight",
                LivenessLabel.REQUIRED,
                PredictedSegment.TEXT,
                shareability=ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE,
                classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
            )
        ],
        manifests=[manifest],
        decision_records=[_text_decision()],
        boundary_inventories=[_inventory("weight")],
    )
    assert summary.missing_boundary_inventories == 1
    assert summary.text_sharing_decision is AuditDecision.INCONCLUSIVE


def test_unmatched_wired_share_action_cannot_be_omitted_from_storage_rows() -> None:
    raw = RawDecision(
        decision_id="text-decision",
        decision_point="model_text_registration",
        raw_label="text",
        prediction=PredictedSegment.TEXT,
        classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
        storage_id=None,
        target_status=TargetMatchStatus.UNMATCHED,
        target_nbytes_upper_bound=100,
    )
    record = ClassifierDecisionRecord(
        application_id="app",
        lineage_id="lineage",
        run_id="run",
        boundary_id="boundary",
        audit_manifest_digest=_manifest().canonical_sha256,
        decision=raw,
    )
    inventory = BoundaryInventory(
        application_id="app",
        lineage_id="lineage",
        run_id="run",
        boundary_id="boundary",
        rooted_storage_ids=(),
        raw_decision_ids=("text-decision",),
        audit_manifest_digest=_manifest().canonical_sha256,
    )
    summary = summarize_confusion(
        [],
        decision_records=[record],
        boundary_inventories=[inventory],
    )
    assert summary.unsafe_unresolved_actions == 1
    assert summary.text_sharing_decision is AuditDecision.STOP_AND_FIX


def test_lineages_and_runs_do_not_collide() -> None:
    first = _case("storage", LivenessLabel.REQUIRED, PredictedSegment.DATA)
    second = StorageAuditCase(**{**first.__dict__, "lineage_id": "other-lineage"})
    third = StorageAuditCase(**{**first.__dict__, "run_id": "other-run"})
    summary = summarize_confusion([first, second, third])
    assert summary.total_cases == 3


def test_aliases_must_be_reduced_to_one_unique_storage_case() -> None:
    case = _case("shared-storage", LivenessLabel.REQUIRED, PredictedSegment.DATA)
    with pytest.raises(ValueError, match="duplicate storage"):
        summarize_confusion([case, case])


def test_duplicate_raw_decision_id_is_rejected_before_reconciliation() -> None:
    decision = _text_decision()
    with pytest.raises(ValueError, match="duplicate raw classifier decision"):
        summarize_confusion([], decision_records=[decision, decision])


def test_raw_decision_target_must_match_derived_text_case() -> None:
    summary = summarize_confusion(
        [
            _case(
                "weight",
                LivenessLabel.REQUIRED,
                PredictedSegment.TEXT,
                shareability=ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE,
                classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
            )
        ],
        manifests=[_manifest()],
        decision_records=[_text_decision("different-storage")],
        boundary_inventories=[_inventory("weight")],
    )

    assert not summary.boundary_universe_complete
    assert summary.text_sharing_decision is AuditDecision.INCONCLUSIVE


def test_raw_decision_action_must_match_derived_text_case() -> None:
    data_decision = ClassifierDecisionRecord(
        application_id="app",
        lineage_id="lineage",
        run_id="run",
        boundary_id="boundary",
        audit_manifest_digest=_manifest().canonical_sha256,
        decision=RawDecision(
            decision_id="text-decision",
            decision_point="explicit_encoder_state",
            raw_label="data",
            prediction=PredictedSegment.DATA,
            classifier_evidence=ClassifierEvidence.WIRED_EXPLICIT_PLACEMENT,
            storage_id="weight",
            target_status=TargetMatchStatus.MATCHED_STORAGE,
        ),
    )
    summary = summarize_confusion(
        [
            _case(
                "weight",
                LivenessLabel.REQUIRED,
                PredictedSegment.TEXT,
                shareability=ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE,
                classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
            )
        ],
        manifests=[_manifest()],
        decision_records=[data_decision],
        boundary_inventories=[_inventory("weight")],
    )

    assert not summary.boundary_universe_complete
    assert summary.text_sharing_decision is AuditDecision.INCONCLUSIVE


def test_stale_evidence_cannot_be_reduced_under_rebound_manifest() -> None:
    manifest = _manifest()
    rebound = AuditManifest(
        **{**manifest.__dict__, "source_tree_digest": "7" * 64}
    )
    summary = summarize_confusion(
        [
            _case(
                "weight",
                LivenessLabel.REQUIRED,
                PredictedSegment.TEXT,
                shareability=ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE,
                classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
            )
        ],
        manifests=[rebound],
        decision_records=[_text_decision()],
        boundary_inventories=[_inventory("weight")],
    )

    assert rebound.canonical_sha256 != manifest.canonical_sha256
    assert not summary.boundary_universe_complete
    assert summary.text_sharing_decision is AuditDecision.INCONCLUSIVE


def test_derived_case_rejects_incompatible_label_or_action_evidence() -> None:
    case = _case(
        "weight",
        LivenessLabel.REQUIRED,
        PredictedSegment.TEXT,
        shareability=ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE,
        classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
    )
    with pytest.raises(ValueError, match="shareability evidence is incompatible"):
        StorageAuditCase(
            **{
                **case.__dict__,
                "shareability_evidence": ShareabilityEvidence.SCOPE_INVALID,
            }
        )
    with pytest.raises(ValueError, match="prediction is incompatible"):
        StorageAuditCase(
            **{
                **case.__dict__,
                "classifier_evidence": ClassifierEvidence.WIRED_EXPLICIT_PLACEMENT,
            }
        )


def test_joint_drop_requires_complete_raw_trial_matrix() -> None:
    cases = [
        _case("copy-a", LivenessLabel.REMOVABLE, PredictedSegment.STACK),
        _case("copy-b", LivenessLabel.REMOVABLE, PredictedSegment.STACK),
    ]

    missing = summarize_confusion(cases, manifests=[_manifest()])
    assert missing.missing_joint_drop_boundaries == 1

    divergent = summarize_confusion(
        cases,
        [_joint("copy-a", "copy-b", verdict=ReplayVerdict.DIFFERENT)],
        [_manifest()],
    )
    assert divergent.fdrop.error_objects == 0
    assert divergent.joint_drop_failures.error_objects == 1
    assert divergent.decision is AuditDecision.STOP_AND_FIX


def test_joint_record_must_match_complete_predicted_drop_set() -> None:
    cases = [
        _case("drop-a", LivenessLabel.REMOVABLE, PredictedSegment.STACK),
        _case("drop-b", LivenessLabel.REMOVABLE, PredictedSegment.STACK),
    ]
    with pytest.raises(ValueError, match="storage set"):
        summarize_confusion(cases, [_joint("drop-a")], [_manifest()])


def test_inconclusive_joint_record_does_not_close_boundary() -> None:
    summary = summarize_confusion(
        [_case("drop", LivenessLabel.REMOVABLE, PredictedSegment.STACK)],
        [_joint("drop", verdict=ReplayVerdict.INCONCLUSIVE)],
        [_manifest()],
    )

    assert summary.joint_drop_failures.eligible_objects == 0
    assert summary.missing_joint_drop_boundaries == 1
