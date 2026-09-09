import pytest

from state_census.audit import (
    AuditManifest,
    ClassifierDecisionRecord,
    ClassifierEvidence,
    ComparisonPolicy,
    FailureOrigin,
    InterventionKind,
    LivenessLabel,
    MutationRecord,
    PredictedSegment,
    RawDecision,
    ReplayTrialRecord,
    ReplayVerdict,
    ScopeValidationRecord,
    ShareGroupContract,
    ShareScope,
    ShareabilityLabel,
    TargetMatchStatus,
    build_storage_audit_case,
    derive_liveness,
)


SUFFIX_DIGEST = "7" * 64
SCOPE_DIGEST = "8" * 64
SCHEDULE_DIGEST = "9" * 64
IDENTITY_DIGEST = "a" * 64
OTHER_IDENTITY_DIGEST = "b" * 64


def _manifest(*, seeds=(7,), mutation_intervals=(("before", "boundary"),)):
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
        seeds=seeds,
        suffix_manifest_digest=SUFFIX_DIGEST,
        oracle_policy_digest=ComparisonPolicy().canonical_sha256,
        comparison_policy=ComparisonPolicy(),
        scope_contract_digest=SCOPE_DIGEST,
        share_schedule_digest=SCHEDULE_DIGEST,
        mutation_intervals=mutation_intervals,
        share_group_contracts=(
            ShareGroupContract(
                group_id="text-group",
                owner_run_id="run",
                boundary_id="boundary",
                storage_ids=("storage-1",),
                predicted_scope=ShareScope.EXACT_TESTED_PAIR_SAME_IDENTITY_KEY,
                owner_identity_key_digest=IDENTITY_DIGEST,
                peer_application_id="app",
                peer_lineage_id="lineage",
                peer_run_id="peer-run",
                peer_identity_key_digest=IDENTITY_DIGEST,
            ),
        ),
        mutation_chunk_bytes=64,
    )


def _trial(kind, verdict, *, seed=7, verified=True, run_id="run", manifest=None):
    share_fields = (
        {
            "peer_application_id": "app",
            "peer_lineage_id": "lineage",
            "peer_run_id": "peer-run",
            "identity_key_digest": IDENTITY_DIGEST,
            "interleaving_schedule_digest": SCHEDULE_DIGEST,
            "peer_native_reference_validated": verified,
            "peer_intervention_verified": verified,
            "peer_verdict": verdict if verified else ReplayVerdict.INCONCLUSIVE,
            "peer_failure_origin": (
                FailureOrigin.TARGET_ACCESS
                if verdict is ReplayVerdict.EXECUTION_ERROR and verified
                else FailureOrigin.NONE
            ),
        }
        if kind is InterventionKind.SHARE
        else {}
    )
    return ReplayTrialRecord(
        application_id="app",
        lineage_id="lineage",
        run_id=run_id,
        boundary_id="boundary",
        trial_id="trial-{}-{}-{}".format(kind.value, verdict.value, seed),
        intervention=kind,
        storage_ids=("storage-1",),
        suffix_id="suffix",
        suffix_manifest_digest=SUFFIX_DIGEST,
        oracle_policy_digest=ComparisonPolicy().canonical_sha256,
        comparison_policy=ComparisonPolicy(),
        seed=seed,
        repeat_index=0,
        native_reference_validated=verified,
        intervention_verified=verified,
        verdict=verdict if verified else ReplayVerdict.INCONCLUSIVE,
        audit_manifest_digest=(manifest or _manifest()).canonical_sha256,
        failure_origin=(
            FailureOrigin.TARGET_ACCESS
            if verdict is ReplayVerdict.EXECUTION_ERROR and verified
            else FailureOrigin.NONE
        ),
        **share_fields,
    )


def _mutation(*changed, run_id="run", before="before", after="boundary", manifest=None):
    return MutationRecord(
        application_id="app",
        lineage_id="lineage",
        run_id=run_id,
        boundary_before=before,
        boundary_after=after,
        storage_id="storage-1",
        storage_bytes=100,
        chunk_bytes=64,
        chunk_count=2,
        changed_chunk_indices=tuple(changed),
        comparison_valid=True,
        evidence="full_physical_storage_chunk_comparison",
        audit_manifest_digest=(manifest or _manifest()).canonical_sha256,
    )


def _scope(*, valid=True, run_id="run", manifest=None):
    return ScopeValidationRecord(
        application_id="app",
        lineage_id="lineage",
        run_id=run_id,
        boundary_id="boundary",
        storage_id="storage-1",
        share_group_id="text-group",
        predicted_scope=ShareScope.EXACT_TESTED_PAIR_SAME_IDENTITY_KEY,
        scope_contract_digest=SCOPE_DIGEST,
        identity_key_digest=IDENTITY_DIGEST,
        peer_application_id="app",
        peer_lineage_id="lineage",
        peer_run_id="peer-run",
        evidence="two_instance_identity_contract",
        peer_identity_key_digest=(
            IDENTITY_DIGEST if valid else OTHER_IDENTITY_DIGEST
        ),
        share_group_storage_ids=("storage-1",),
        audit_manifest_digest=(manifest or _manifest()).canonical_sha256,
    )


def _decision_records(run_id="run", manifest=None):
    raw = RawDecision(
        decision_id="decision-1",
        decision_point="model_text_registration",
        raw_label="text",
        prediction=PredictedSegment.TEXT,
        classifier_evidence=ClassifierEvidence.WIRED_SHARE_ACTION,
        storage_id="storage-1",
        target_status=TargetMatchStatus.MATCHED_STORAGE,
    )
    return (
        ClassifierDecisionRecord(
            application_id="app",
            lineage_id="lineage",
            run_id=run_id,
            boundary_id="boundary",
            audit_manifest_digest=(manifest or _manifest()).canonical_sha256,
            decision=raw,
        ),
    )


@pytest.mark.parametrize(
    ("verdict", "expected"),
    (
        (ReplayVerdict.EQUIVALENT, LivenessLabel.REMOVABLE),
        (ReplayVerdict.DIFFERENT, LivenessLabel.REQUIRED),
        (ReplayVerdict.EXECUTION_ERROR, LivenessLabel.REQUIRED),
        (ReplayVerdict.INCONCLUSIVE, LivenessLabel.UNKNOWN),
    ),
)
def test_liveness_uses_verified_complete_individual_drop_matrix(verdict, expected) -> None:
    manifest = _manifest()
    label, _ = derive_liveness(
        "storage-1",
        [_trial(InterventionKind.INDIVIDUAL_DROP, verdict)],
        manifest=manifest,
        context=("app", "lineage", "run", "boundary"),
    )
    assert label is expected


def test_missing_frozen_matrix_cell_yields_unknown() -> None:
    manifest = _manifest(seeds=(7, 8))
    label, _ = derive_liveness(
        "storage-1",
        [
            _trial(
                InterventionKind.INDIVIDUAL_DROP,
                ReplayVerdict.EQUIVALENT,
                seed=7,
                manifest=manifest,
            )
        ],
        manifest=manifest,
        context=("app", "lineage", "run", "boundary"),
    )
    assert label is LivenessLabel.UNKNOWN


def test_positive_shareability_requires_scope_mutation_and_two_instance_replay() -> None:
    case = build_storage_audit_case(
        manifest=_manifest(),
        run_id="run",
        boundary_id="boundary",
        storage_id="storage-1",
        nbytes=100,
        root_paths=("model.weight",),
        decision_records=_decision_records(),
        supported_transition=True,
        individual_drop_trials=(
            _trial(InterventionKind.INDIVIDUAL_DROP, ReplayVerdict.DIFFERENT),
        ),
        mutation_records=(_mutation(),),
        scope_record=_scope(),
        share_trials=(_trial(InterventionKind.SHARE, ReplayVerdict.EQUIVALENT),),
    )

    assert case.shareability is ShareabilityLabel.VALIDATED_FOR_PREDICTED_SCOPE
    assert case.changed_bytes_upper_bound is None
    assert case.source_decision_ids == ("decision-1",)


def test_unchanged_bytes_without_share_replay_remain_unknown() -> None:
    case = build_storage_audit_case(
        manifest=_manifest(),
        run_id="run",
        boundary_id="boundary",
        storage_id="storage-1",
        nbytes=100,
        root_paths=("model.weight",),
        decision_records=_decision_records(),
        supported_transition=True,
        mutation_records=(_mutation(),),
        scope_record=_scope(),
    )
    assert case.shareability is ShareabilityLabel.UNKNOWN


def test_incomplete_run_wide_mutation_intervals_cannot_certify_shareability() -> None:
    manifest = _manifest()
    manifest = AuditManifest(
        **{
            **manifest.__dict__,
            "boundary_ids": ("boundary", "later-boundary"),
            "mutation_intervals": (
                ("before", "boundary"),
                ("boundary", "later-boundary"),
            ),
        }
    )
    case = build_storage_audit_case(
        manifest=manifest,
        run_id="run",
        boundary_id="boundary",
        storage_id="storage-1",
        nbytes=100,
        root_paths=("model.weight",),
        decision_records=_decision_records(manifest=manifest),
        supported_transition=True,
        mutation_records=(_mutation(manifest=manifest),),
        scope_record=_scope(manifest=manifest),
        share_trials=(
            _trial(
                InterventionKind.SHARE,
                ReplayVerdict.EQUIVALENT,
                manifest=manifest,
            ),
        ),
    )
    assert case.shareability is ShareabilityLabel.UNKNOWN


def test_sparse_mutation_manifest_is_rejected_before_collection() -> None:
    manifest = _manifest()
    with pytest.raises(ValueError, match="ordered run through every frozen boundary"):
        AuditManifest(
            **{
                **manifest.__dict__,
                "boundary_ids": ("boundary", "later-boundary"),
            }
        )


def test_stale_trial_is_rejected_after_manifest_rebinding() -> None:
    manifest = _manifest()
    rebound = AuditManifest(
        **{**manifest.__dict__, "environment_lock_digest": "7" * 64}
    )
    with pytest.raises(ValueError, match="different audit manifest"):
        derive_liveness(
            "storage-1",
            [_trial(InterventionKind.INDIVIDUAL_DROP, ReplayVerdict.EQUIVALENT)],
            manifest=rebound,
            context=("app", "lineage", "run", "boundary"),
        )


def test_manifest_oracle_digest_binds_comparison_policy_content() -> None:
    manifest = _manifest()
    with pytest.raises(ValueError, match="bind comparison_policy"):
        AuditManifest(
            **{
                **manifest.__dict__,
                "comparison_policy": ComparisonPolicy(
                    float_atol=0.1,
                    tolerant_components=("exported_state", "outputs"),
                ),
            }
        )


def test_scope_contract_cannot_generalize_beyond_the_tested_pair() -> None:
    contract = _manifest().share_group_contracts[0]
    with pytest.raises(ValueError, match="exact tested-pair scope"):
        ShareGroupContract(
            **{**contract.__dict__, "predicted_scope": "all_matching_tenants"}
        )


def test_named_digest_fields_cannot_use_human_labels() -> None:
    manifest = _manifest()
    with pytest.raises(ValueError, match="suffix_manifest_digest.*SHA-256"):
        AuditManifest(
            **{**manifest.__dict__, "suffix_manifest_digest": "suffix-v1"}
        )


def test_share_trial_must_cover_complete_frozen_runtime_group() -> None:
    scope = ScopeValidationRecord(
        **{
            **_scope().__dict__,
            "share_group_storage_ids": ("storage-1", "storage-2"),
        }
    )
    with pytest.raises(ValueError, match="storage set"):
        build_storage_audit_case(
            manifest=_manifest(),
            run_id="run",
            boundary_id="boundary",
            storage_id="storage-1",
            nbytes=100,
            root_paths=("model.weight",),
            decision_records=_decision_records(),
            supported_transition=True,
            mutation_records=(_mutation(),),
            scope_record=scope,
            share_trials=(_trial(InterventionKind.SHARE, ReplayVerdict.EQUIVALENT),),
        )


def test_observed_mutation_overrides_equivalent_share_replay() -> None:
    case = build_storage_audit_case(
        manifest=_manifest(),
        run_id="run",
        boundary_id="boundary",
        storage_id="storage-1",
        nbytes=100,
        root_paths=("state",),
        decision_records=_decision_records(),
        supported_transition=True,
        mutation_records=(_mutation(0),),
        scope_record=_scope(),
        share_trials=(_trial(InterventionKind.SHARE, ReplayVerdict.EQUIVALENT),),
    )

    assert case.shareability is ShareabilityLabel.NONSHAREABLE_OR_SCOPE_INVALID
    assert case.changed_bytes_upper_bound == 64


def test_peer_divergence_makes_two_party_share_nonshareable() -> None:
    base = _trial(InterventionKind.SHARE, ReplayVerdict.EQUIVALENT)
    peer_diverged = ReplayTrialRecord(
        **{
            **base.__dict__,
            "peer_verdict": ReplayVerdict.DIFFERENT,
        }
    )
    case = build_storage_audit_case(
        manifest=_manifest(),
        run_id="run",
        boundary_id="boundary",
        storage_id="storage-1",
        nbytes=100,
        root_paths=("state",),
        decision_records=_decision_records(),
        supported_transition=True,
        mutation_records=(_mutation(),),
        scope_record=_scope(),
        share_trials=(peer_diverged,),
    )
    assert case.shareability is ShareabilityLabel.NONSHAREABLE_OR_SCOPE_INVALID


def test_infrastructure_failure_cannot_establish_required_state() -> None:
    trial = ReplayTrialRecord(
        **{
            **_trial(InterventionKind.INDIVIDUAL_DROP, ReplayVerdict.EXECUTION_ERROR).__dict__,
            "failure_origin": FailureOrigin.INFRASTRUCTURE,
        }
    )
    label, _ = derive_liveness(
        "storage-1",
        [trial],
        manifest=_manifest(),
        context=("app", "lineage", "run", "boundary"),
    )
    assert label is LivenessLabel.UNKNOWN


@pytest.mark.parametrize(
    ("records", "mutation", "match"),
    (
        (_decision_records(run_id="other-run"), _mutation(), "classifier decision context"),
        (_decision_records(), _mutation(run_id="other-run"), "mutation record context"),
    ),
)
def test_builder_rejects_cross_run_evidence(records, mutation, match) -> None:
    with pytest.raises(ValueError, match=match):
        build_storage_audit_case(
            manifest=_manifest(),
            run_id="run",
            boundary_id="boundary",
            storage_id="storage-1",
            nbytes=100,
            root_paths=("state",),
            decision_records=records,
            supported_transition=True,
            mutation_records=(mutation,),
        )
