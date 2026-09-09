from dataclasses import replace
import hashlib

import pytest

from experiments.semantic_telemetry.core import (
    ActionOutcome, ArtifactIdentity, EvidenceState, LedgerConflict,
    ObservationLedger, PhysicalSample, SemanticFieldRecord,
    SemanticObservation, StorageRecord, ViewRecord,
    topology_digest,
    capture_storage_graph,
)


def _field(state=EvidenceState.OBSERVED):
    if state is EvidenceState.OBSERVED:
        return SemanticFieldRecord(
            state, "torch", evidence_digest="e" * 64, natural_physical_link=True
        )
    if state is EvidenceState.IRRELEVANT:
        return SemanticFieldRecord(
            state, "torch", evidence_digest="b" * 64, reason="source-grounded irrelevance"
        )
    return SemanticFieldRecord(state, "torch", reason="not observed")


def _observation(**changes):
    event = "event-1"
    storages = (StorageRecord("storage:0", 4096, "e" * 64, 2),)
    views = (ViewRecord("weight", "storage:0", "torch.float32", (4, 4), (4, 1), 0),)
    value = SemanticObservation(
        run_id="run-1", event_id=event, request_digest="d" * 64,
        artifact=ArtifactIdentity("a" * 64, "g1", "b" * 64, "c" * 64),
        source="operator-trace", source_attestation_digest=None,
        provenance_kind="natural_operator", storages=storages, views=views,
        topology=replace(_field(), evidence_digest=topology_digest(storages, views)),
        effects=_field(EvidenceState.UNKNOWN),
        guard=_field(EvidenceState.UNKNOWN),
        before=PhysicalSample(event, 10, 100, 200, 1000),
        action_outcome=ActionOutcome(
            event, "d" * 64, "1" * 64, "LOAD", 20, "SUCCESS", 10_000_020, 10_000_000
        ),
        after=PhysicalSample(event, 10_000_030, 300, 400, 1000),
    )
    value = replace(
        value,
        source_attestation_digest=hashlib.sha256(
            ("test-secret:" + value.attestation_payload_digest).encode("utf-8")
        ).hexdigest(),
    )
    changed = replace(value, **changes)
    if changes:
        changed = replace(
            changed,
            source_attestation_digest=hashlib.sha256(
                ("test-secret:" + changed.attestation_payload_digest).encode("utf-8")
            ).hexdigest(),
        )
    return changed


def _attestation_verifier(observation):
    expected = hashlib.sha256(
        ("test-secret:" + observation.attestation_payload_digest).encode("utf-8")
    ).hexdigest()
    return observation.source == "operator-trace" and observation.source_attestation_digest == expected


def _reattest(observation):
    unsigned = replace(observation, source_attestation_digest=None)
    return replace(
        unsigned,
        source_attestation_digest=hashlib.sha256(
            ("test-secret:" + unsigned.attestation_payload_digest).encode("utf-8")
        ).hexdigest(),
    )


def test_alias_views_count_backing_storage_once_and_keep_layout():
    views = (
        ViewRecord("base", "storage:0", "torch.float32", (4, 4), (4, 1), 0),
        ViewRecord("transpose", "storage:0", "torch.float32", (4, 4), (1, 4), 0),
    )
    obs = replace(
        _observation(),
        views=views,
        topology=replace(
            _field(), evidence_digest=topology_digest(_observation().storages, views)
        ),
    )
    assert obs.unique_storage_bytes == 4096
    assert obs.views[1].stride == (1, 4)


def test_duplicate_storage_and_pointer_identity_are_rejected():
    storage = StorageRecord("storage:0", 1, "e" * 64, 0)
    with pytest.raises(ValueError, match="double-count"):
        replace(_observation(), storages=(storage, storage))
    with pytest.raises(ValueError, match="pointer"):
        StorageRecord("0x7ff00", 1, "e" * 64, 0)


def test_unknown_is_explicit_and_observed_requires_digest():
    assert _observation().effects.state is EvidenceState.UNKNOWN
    with pytest.raises(ValueError):
        SemanticFieldRecord(EvidenceState.OBSERVED, "torch")


def test_digest_covers_every_identity_and_action_axis():
    original = _observation()
    variants = [
        replace(
            original,
            request_digest="c" * 64,
            action_outcome=replace(
                original.action_outcome, decision_input_digest="c" * 64
            ),
        ),
        replace(original, artifact=replace(original.artifact, generation="g2")),
        replace(original, action_outcome=replace(original.action_outcome, outcome="FAILED")),
        replace(original, guard=_field(EvidenceState.IRRELEVANT)),
    ]
    assert len({original.identity_digest, *(item.identity_digest for item in variants)}) == 5


def test_canonical_serialization_ignores_tuple_insertion_order():
    original = _observation()
    other = StorageRecord("storage:1", 8, "f" * 64, 0)
    first_storages = (original.storages[0], other)
    second_storages = (other, original.storages[0])
    first = replace(
        original,
        storages=first_storages,
        topology=replace(
            original.topology,
            evidence_digest=topology_digest(first_storages, original.views),
        ),
    )
    second = replace(
        original,
        storages=second_storages,
        topology=replace(
            original.topology,
            evidence_digest=topology_digest(second_storages, original.views),
        ),
    )
    assert first.canonical_json() == second.canonical_json()


def test_temporal_or_event_mismatch_is_rejected():
    with pytest.raises(ValueError, match="monotonic"):
        replace(_observation(), after=PhysicalSample("event-1", 15, 300, 400, 1000))
    with pytest.raises(ValueError, match="bind"):
        replace(_observation(), after=PhysicalSample("other", 10_000_030, 300, 400, 1000))


def test_ledger_is_append_only_and_derives_natural_link():
    ledger = ObservationLedger(_attestation_verifier)
    observation = _observation()
    digest = ledger.seal(observation)
    assert ledger.resolve(digest) == observation
    assert ledger.natural_link_observed(digest) is True
    assert ledger.seal(observation) == digest
    changed = _reattest(replace(
        observation,
        request_digest="c" * 64,
        action_outcome=replace(
            observation.action_outcome, decision_input_digest="c" * 64
        ),
    ))
    with pytest.raises(LedgerConflict):
        ledger.seal(changed)


def test_untrusted_caller_cannot_self_assert_natural_provenance():
    with pytest.raises(ValueError, match="valid detached attestation"):
        ObservationLedger().seal(_observation())


def test_ledger_rehashes_records_on_resolution():
    ledger = ObservationLedger(_attestation_verifier)
    observation = _observation()
    digest = ledger.seal(observation)
    ledger._by_digest[digest] = replace(  # planted internal corruption
        observation, artifact=replace(observation.artifact, generation="g2")
    )
    with pytest.raises(LedgerConflict, match="no longer matches"):
        ledger.resolve(digest)


def test_no_tensor_value_field_exists_in_schema():
    payload = _observation().canonical_json()
    assert "tensor_value" not in payload and "data_ptr" not in payload and "_cdata" not in payload
    with pytest.raises(ValueError):
        StorageRecord("storage:0", 1, "tensor([7]) @ 0xdeadbeef", 0)
    with pytest.raises(ValueError):
        StorageRecord("ptr:140737488355328", 1, "e" * 64, 0)


def test_nonprimitive_measurements_are_rejected():
    with pytest.raises(ValueError, match="integer"):
        StorageRecord("storage:0", True, "e" * 64, 0)
    with pytest.raises(ValueError, match="tuples"):
        ViewRecord("v", "storage:0", "float32", [1], (1,), 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="EvidenceState"):
        SemanticFieldRecord("NOT_A_STATE", "torch", reason="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="boolean"):
        SemanticFieldRecord(
            EvidenceState.OBSERVED,
            "torch",
            evidence_digest="e" * 64,
            natural_physical_link="yes",  # type: ignore[arg-type]
        )


def test_ledger_rejects_shallow_frozen_mutation_and_copied_attestation():
    observation = _observation()
    forged = replace(observation, source="forged-source")
    with pytest.raises(ValueError, match="valid detached attestation"):
        ObservationLedger(_attestation_verifier).seal(forged)

    mutable = list(observation.storages)
    object.__setattr__(observation, "storages", mutable)
    mutable.append(StorageRecord("storage:1", 123, "a" * 64, 0))
    with pytest.raises(ValueError, match="immutable tuple"):
        ObservationLedger(_attestation_verifier).seal(observation)


def test_action_outcome_vocabulary_and_latency_are_bound():
    original = _observation().action_outcome
    with pytest.raises(ValueError, match="interval"):
        replace(original, load_latency_ns=999999)
    with pytest.raises(ValueError, match="vocabulary"):
        replace(original, action="DO_WHATEVER")


def test_capture_derives_alias_partition_without_serializing_pointer():
    torch = pytest.importorskip("torch")
    base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    transpose = base.t()
    storages, views = capture_storage_graph({"base": base, "transpose": transpose})
    assert len(storages) == 1
    assert len({view.storage_id for view in views}) == 1
    assert {view.stride for view in views} == {(4, 1), (1, 4)}
    rendered = repr((storages, views)).lower()
    assert "0x" not in rendered and "data_ptr" not in rendered and "_cdata" not in rendered
