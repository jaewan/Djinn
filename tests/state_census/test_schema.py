import dataclasses
import json

import pytest

from state_census.schema import (
    SCHEMA_VERSION,
    ApplicationRecord,
    BoundaryPhase,
    BoundaryRecord,
    CollectorIssueRecord,
    DeviceCoverageRecord,
    EvidenceLevel,
    ReasonCode,
    RootProvenance,
    RunRecord,
    SchemaDecodeError,
    StorageRecord,
    TerminalStatus,
    ViewRecord,
)


def _records():
    return (
        ApplicationRecord(
            application_id="app-1",
            lineage_id="lineage-1",
            display_name="fixture",
            framework="pytorch",
            framework_version="2.4",
            implementation_locator="fixtures/fixture.py",
            source_evidence=EvidenceLevel.AUTHORITATIVE,
        ),
        RunRecord(
            application_id="app-1",
            run_id="run-1",
            lineage_id="lineage-1",
            terminal_status=TerminalStatus.SUCCESS,
            collector_version="0.1.0",
            reproduction_attempt=0,
            started_at_ns=10,
            ended_at_ns=20,
            status_evidence=EvidenceLevel.OBSERVED,
        ),
        BoundaryRecord(
            application_id="app-1",
            run_id="run-1",
            boundary_id="boundary-1",
            lineage_id="lineage-1",
            sequence_index=0,
            phase=BoundaryPhase.FORWARD,
            phase_evidence=EvidenceLevel.DECLARED,
            captured_at_ns=15,
            total_supported_rooted_storage_bytes=96,
            rooted_storage_evidence=EvidenceLevel.OBSERVED,
            reason_codes=(ReasonCode.ALLOCATOR_DELTA_UNMATCHED,),
        ),
        DeviceCoverageRecord(
            application_id="app-1",
            run_id="run-1",
            boundary_id="boundary-1",
            lineage_id="lineage-1",
            device="cuda:0",
            matched_rooted_storage_bytes=64,
            rooted_storage_evidence=EvidenceLevel.OBSERVED,
            allocator_active_bytes=80,
            allocator_reserved_bytes=128,
            unmatched_allocator_active_bytes=16,
            allocator_evidence=EvidenceLevel.AUTHORITATIVE,
            reason_codes=(ReasonCode.ALLOCATOR_DELTA_UNMATCHED,),
        ),
        StorageRecord(
            application_id="app-1",
            run_id="run-1",
            boundary_id="boundary-1",
            storage_record_id="storage-1",
            lineage_id="lineage-1",
            storage_epoch=0,
            size_bytes=64,
            device="cpu",
            implementation_token="storage_impl:123",
            token_evidence=EvidenceLevel.OBSERVED,
            data_ptr=4096,
            data_ptr_evidence=EvidenceLevel.AUTHORITATIVE,
            identity_evidence=EvidenceLevel.OBSERVED,
            root_paths=("model.weight", "tied.weight"),
            root_provenance=(RootProvenance.MODULE_PARAMETER, RootProvenance.MODULE_PARAMETER),
            matched_to_allocator=None,
            allocator_match_evidence=EvidenceLevel.UNKNOWN,
            content_digest="ab12",
            content_hash_algorithm="sha256",
            content_hash_evidence=EvidenceLevel.OBSERVED,
        ),
        ViewRecord(
            application_id="app-1",
            run_id="run-1",
            boundary_id="boundary-1",
            storage_record_id="storage-1",
            view_id="view-1",
            lineage_id="lineage-1",
            tensor_token="tensor:321",
            tensor_token_evidence=EvidenceLevel.OBSERVED,
            root_path="model.weight",
            root_provenance=RootProvenance.MODULE_PARAMETER,
            storage_offset_elements=0,
            shape=(4, 4),
            stride=(4, 1),
            dtype="torch.float32",
            layout="torch.strided",
            device="cpu",
            requires_grad=True,
            view_evidence=EvidenceLevel.AUTHORITATIVE,
        ),
        CollectorIssueRecord(
            application_id="app-1",
            run_id="run-1",
            boundary_id="boundary-1",
            lineage_id="lineage-1",
            issue_id="issue-1",
            path='roots["opaque"]',
            object_type="fixtures.NativeHandle",
            reason_code=ReasonCode.STORAGE_IDENTITY_UNAVAILABLE,
            evidence=EvidenceLevel.OBSERVED,
            detail="RuntimeError",
        ),
    )


@pytest.mark.parametrize("record", _records())
def test_records_have_deterministic_json_compatible_round_trip(record):
    payload = record.to_dict()
    assert payload["schema_version"] == SCHEMA_VERSION
    assert json.loads(json.dumps(payload)) == payload
    assert type(record).from_dict(payload) == record
    assert type(record).from_json(record.to_json()) == record
    assert record.to_json() == record.to_json()


def test_records_are_frozen():
    record = _records()[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.display_name = "changed"


def test_direct_construction_rejects_untyped_enums_and_mutable_sequences():
    application = _records()[0]
    with pytest.raises(ValueError, match="EvidenceLevel"):
        dataclasses.replace(application, source_evidence="observed")

    storage = _records()[4]
    with pytest.raises(ValueError, match="tuple of strings"):
        dataclasses.replace(storage, root_paths=["model.weight"])


@pytest.mark.parametrize("mutation", ("missing", "extra", "version", "enum"))
def test_from_dict_rejects_schema_drift(mutation):
    payload = _records()[2].to_dict()
    if mutation == "missing":
        del payload["lineage_id"]
    elif mutation == "extra":
        payload["inferred_state"] = True
    elif mutation == "version":
        payload["schema_version"] = "99.0.0"
    else:
        payload["rooted_storage_evidence"] = "probably_observed"

    with pytest.raises(SchemaDecodeError):
        BoundaryRecord.from_dict(payload)


def test_from_dict_rejects_wrong_json_types():
    payload = _records()[5].to_dict()
    payload["shape"] = "4,4"
    with pytest.raises(SchemaDecodeError, match="JSON array"):
        ViewRecord.from_dict(payload)


def test_from_json_rejects_duplicate_fields():
    payload = '{"application_id":"first","application_id":"second"}'
    with pytest.raises(SchemaDecodeError, match="duplicate JSON field"):
        ApplicationRecord.from_json(payload)


def test_device_coverage_is_consistent_and_does_not_infer_missing_allocator_data():
    payload = _records()[3].to_dict()
    payload["unmatched_allocator_active_bytes"] = 15
    with pytest.raises(SchemaDecodeError, match="must equal"):
        DeviceCoverageRecord.from_dict(payload)

    payload = _records()[3].to_dict()
    payload["allocator_active_bytes"] = None
    payload["allocator_reserved_bytes"] = None
    payload["unmatched_allocator_active_bytes"] = None
    payload["allocator_evidence"] = "unknown"
    record = DeviceCoverageRecord.from_dict(payload)
    assert record.allocator_active_bytes is None
    assert record.allocator_evidence is EvidenceLevel.UNKNOWN


def test_storage_requires_explicit_unknown_evidence_for_absent_diagnostics():
    payload = _records()[4].to_dict()
    payload["content_digest"] = None
    payload["content_hash_algorithm"] = None
    payload["content_hash_evidence"] = "observed"
    with pytest.raises(SchemaDecodeError, match="missing content hash"):
        StorageRecord.from_dict(payload)


def test_storage_root_paths_and_provenance_are_aligned():
    payload = _records()[4].to_dict()
    payload["root_provenance"] = ["module_parameter"]
    with pytest.raises(SchemaDecodeError, match="equal length"):
        StorageRecord.from_dict(payload)


def test_run_terminal_status_is_closed():
    payload = _records()[1].to_dict()
    payload["terminal_status"] = "partial_success"
    with pytest.raises(SchemaDecodeError, match="unknown TerminalStatus"):
        RunRecord.from_dict(payload)


def test_collector_issue_reason_is_closed_and_detail_is_bounded():
    payload = _records()[6].to_dict()
    payload["reason_code"] = "best_effort_skip"
    with pytest.raises(SchemaDecodeError, match="unknown ReasonCode"):
        CollectorIssueRecord.from_dict(payload)

    issue = _records()[6]
    with pytest.raises(ValueError, match="512 UTF-8 bytes"):
        dataclasses.replace(issue, detail="x" * 513)
