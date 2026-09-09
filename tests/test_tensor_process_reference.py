"""R1 falsifiers for the executable Tensor Process contract."""

import pytest

from djinn.core.tensor_process import (
    ExecutionIdentity,
    IdentityMismatch,
    InvalidLifecycleTransition,
    LifecycleState,
    ProcessIdentity,
    RequestIdentityCollision,
    ResourceActionKind,
    StorageRecord,
    StorageResidency,
    StorageVersionConflict,
    TensorProcessReferenceModel,
    TensorView,
    UnknownSemanticEvidence,
)


def _process(generation=3):
    return ProcessIdentity("process-a", "session-a", "worker-a", generation, "epoch-a")


def _identity(process=None, **changes):
    values = {
        "process": process or _process(),
        "program_digest": "program-a",
        "artifact_digest": "artifact-a",
        "runtime_digest": "runtime-a",
        "configuration_digest": "config-a",
        "capability_manifest_digest": "manifest-a",
    }
    values.update(changes)
    return ExecutionIdentity(**values)


def _model():
    model = TensorProcessReferenceModel(
        process=_process(), admitted_execution_identities=[_identity()]
    )
    model.add_storage(StorageRecord(
        storage_id="storage-a",
        owner_session="session-a",
        content_digest="value-0",
        nbytes=64,
        views={
            "base": TensorView("base", "storage-a", "torch.float32", (4, 4), (4, 1), 0),
            "transpose": TensorView(
                "transpose", "storage-a", "torch.float32", (4, 4), (1, 4), 0
            ),
        },
    ))
    model.activate()
    return model


def _publish_once(model, *, request_id="request-a", request_digest="request-digest-a"):
    transaction = model.begin(
        transaction_id="tx-a",
        request_id=request_id,
        request_digest=request_digest,
        identity=_identity(),
        expected_versions={"storage-a": 0},
    )
    model.stage(
        transaction_id=transaction.transaction_id,
        storage_id="storage-a",
        content_digest="value-1",
    )
    return model.publish(transaction_id=transaction.transaction_id)


def test_atomic_publication_advances_one_committed_storage_version():
    model = _model()
    receipt = _publish_once(model)
    assert receipt.versions == {"storage-a": 1}
    assert model.storages["storage-a"].content_digest == "value-1"
    assert model.invariant_violations() == ()


def test_ack_loss_replays_receipt_without_second_publication():
    model = _model()
    first = _publish_once(model)
    replay = model.begin(
        transaction_id="ignored-on-replay",
        request_id="request-a",
        request_digest="request-digest-a",
        identity=_identity(),
        expected_versions={"storage-a": 1},
    )
    assert first.replayed is False
    assert replay.replayed is True
    assert replay.versions == {"storage-a": 1}
    assert model.storages["storage-a"].version == 1


def test_request_id_reuse_with_different_content_is_refused():
    model = _model()
    _publish_once(model)
    with pytest.raises(RequestIdentityCollision):
        model.begin(
            transaction_id="tx-b",
            request_id="request-a",
            request_digest="different-content",
            identity=_identity(),
            expected_versions={"storage-a": 1},
        )


@pytest.mark.parametrize(
    "identity",
    [
        _identity(process=_process(generation=2)),
        _identity(program_digest="program-b"),
        _identity(artifact_digest="artifact-b"),
        _identity(runtime_digest="runtime-b"),
        _identity(configuration_digest="config-b"),
        _identity(capability_manifest_digest="manifest-b"),
    ],
)
def test_every_execution_identity_axis_is_load_bearing(identity):
    model = _model()
    with pytest.raises(IdentityMismatch):
        model.begin(
            transaction_id="tx-a",
            request_id="request-a",
            request_digest="request-digest-a",
            identity=identity,
            expected_versions={"storage-a": 0},
        )


def test_unknown_semantics_fail_closed_before_transaction_opens():
    model = _model()
    with pytest.raises(UnknownSemanticEvidence, match="rng_state"):
        model.begin(
            transaction_id="tx-a",
            request_id="request-a",
            request_digest="request-digest-a",
            identity=_identity(),
            expected_versions={"storage-a": 0},
            unknown_fields=["rng_state"],
        )
    assert model.open_transaction is None


def test_stale_storage_version_is_effect_free():
    model = _model()
    with pytest.raises(StorageVersionConflict):
        model.begin(
            transaction_id="tx-a",
            request_id="request-a",
            request_digest="request-digest-a",
            identity=_identity(),
            expected_versions={"storage-a": 1},
        )
    assert model.storages["storage-a"].version == 0


def test_mutable_placement_requires_quiescence_and_all_committed_versions():
    model = _model()
    with pytest.raises(InvalidLifecycleTransition):
        model.authorize_resource_action(
            action=ResourceActionKind.MUTABLE_STORAGE_PLACEMENT,
            identity=_identity(), evidence_digest="evidence-a",
            expected_versions={"storage-a": 0},
        )
    model.quiesce()
    authorization = model.authorize_resource_action(
        action=ResourceActionKind.MUTABLE_STORAGE_PLACEMENT,
        identity=_identity(), evidence_digest="evidence-a",
        expected_versions={"storage-a": 0},
    )
    assert authorization.committed_versions == {"storage-a": 0}
    with pytest.raises(StorageVersionConflict):
        model.authorize_resource_action(
            action=ResourceActionKind.MUTABLE_STORAGE_PLACEMENT,
            identity=_identity(), evidence_digest="evidence-a",
            expected_versions={},
        )


def test_immutable_residency_binds_exact_artifact_but_not_mutable_versions():
    model = _model()
    authorization = model.authorize_resource_action(
        action=ResourceActionKind.IMMUTABLE_ARTIFACT_RESIDENCY,
        identity=_identity(), evidence_digest="profile-a",
    )
    assert authorization.action is ResourceActionKind.IMMUTABLE_ARTIFACT_RESIDENCY
    with pytest.raises(IdentityMismatch):
        model.authorize_resource_action(
            action=ResourceActionKind.IMMUTABLE_ARTIFACT_RESIDENCY,
            identity=_identity(artifact_digest="artifact-b"),
            evidence_digest="profile-a",
        )


def test_park_restore_and_migration_follow_explicit_boundaries():
    model = _model()
    with pytest.raises(InvalidLifecycleTransition):
        model.park()
    model.quiesce()
    model.park()
    assert model.state is LifecycleState.PARKED
    assert model.storages["storage-a"].residency is StorageResidency.HOST
    model.restore()
    assert model.state is LifecycleState.QUIESCENT
    model.prepare_migration()
    assert model.storages["storage-a"].residency is StorageResidency.IN_TRANSFER
    model.commit_migration(target_import_receipt_digest="target-receipt")
    assert model.state is LifecycleState.CLOSED
    assert model.storages["storage-a"].residency is StorageResidency.RELEASED


def test_open_transaction_blocks_quiesce_and_lifecycle_resource_action():
    model = _model()
    model.begin(
        transaction_id="tx-a", request_id="request-a",
        request_digest="request-digest-a", identity=_identity(),
        expected_versions={"storage-a": 0},
    )
    with pytest.raises(InvalidLifecycleTransition):
        model.quiesce()
    model.abort(transaction_id="tx-a")
    model.quiesce()


def test_alias_descriptor_corruption_is_detected_by_snapshot_checker():
    model = _model()
    model.storages["storage-a"].views["transpose"] = TensorView(
        "transpose", "foreign-storage", "torch.float32", (4, 4), (1, 4), 0
    )
    assert model.invariant_violations() == (
        "view transpose points to foreign-storage, expected storage-a",
    )


def test_external_effects_are_explicitly_not_covered_by_receipt():
    model = _model()
    transaction = model.begin(
        transaction_id="tx-a", request_id="request-a",
        request_digest="request-digest-a", identity=_identity(),
        expected_versions={"storage-a": 0},
        external_effects=["database_write"],
    )
    model.stage(
        transaction_id=transaction.transaction_id,
        storage_id="storage-a", content_digest="value-1",
    )
    receipt = model.publish(transaction_id=transaction.transaction_id)
    assert transaction.external_effects == ("database_write",)
    assert receipt.external_effects_covered is False
