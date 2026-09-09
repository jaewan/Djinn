import pytest
import torch

from state_census import (
    AllocatorReading,
    BoundaryPhase,
    EvidenceLevel,
    ReasonCode,
    RootProvenance,
    adapt_snapshot,
)
from state_census.collector import EagerStateCollector
from state_census.oracles import fixed_alias_fixture, random_alias_fixture


def _root_name(path: str) -> str:
    prefix = 'roots["'
    assert path.startswith(prefix) and path.endswith('"]')
    return path[len(prefix) : -2]


def test_fixed_oracle_matches_serialized_storage_and_view_graph() -> None:
    fixture = fixed_alias_fixture()
    snapshot = EagerStateCollector("oracle-run", hash_contents=True).capture(
        "boundary-0", fixture.roots
    )
    batch = adapt_snapshot(
        snapshot,
        application_id="oracle-app",
        lineage_id="oracle-lineage",
        phase=BoundaryPhase.APPLICATION,
        phase_evidence=EvidenceLevel.DECLARED,
    )

    assert batch.boundary.total_supported_rooted_storage_bytes == fixture.unique_storage_bytes
    observed_groups = {
        frozenset(_root_name(path) for path in storage.root_paths)
        for storage in batch.storages
    }
    assert observed_groups == {
        frozenset(names) for names in fixture.alias_groups.values()
    }
    by_name = {_root_name(view.root_path): view for view in batch.views}
    for name, spec in fixture.view_specs.items():
        assert by_name[name].storage_offset_elements == spec.storage_offset
        assert by_name[name].shape == spec.shape
        assert by_name[name].stride == spec.stride


@pytest.mark.parametrize("seed", range(100))
def test_seeded_oracle_has_exact_unique_bytes_and_alias_groups(seed: int) -> None:
    fixture = random_alias_fixture(seed)
    snapshot = EagerStateCollector("seed-{}".format(seed)).capture("boundary-0", fixture.roots)
    batch = adapt_snapshot(
        snapshot,
        application_id="seed-app",
        lineage_id="seed-lineage-{}".format(seed),
    )

    assert batch.boundary.total_supported_rooted_storage_bytes == fixture.unique_storage_bytes
    observed_groups = {
        frozenset(_root_name(path) for path in storage.root_paths)
        for storage in batch.storages
    }
    assert observed_groups == {
        frozenset(names) for names in fixture.alias_groups.values()
    }


def test_pointer_diagnostics_are_redacted_by_default() -> None:
    snapshot = EagerStateCollector("privacy-run").capture(
        "boundary-0", {"state": torch.arange(4)}
    )
    batch = adapt_snapshot(snapshot, application_id="app", lineage_id="lineage")

    storage = batch.storages[0]
    view = batch.views[0]
    assert storage.implementation_token is None
    assert storage.data_ptr is None
    assert view.tensor_token is None
    assert ReasonCode.PRIVACY_REDACTION in storage.reason_codes
    assert ReasonCode.PRIVACY_REDACTION in view.reason_codes


def test_allocator_coverage_is_reconciled_per_device() -> None:
    snapshot = EagerStateCollector("coverage-run").capture(
        "boundary-0", {"cpu": torch.arange(4, dtype=torch.int64)}
    )
    batch = adapt_snapshot(
        snapshot,
        application_id="app",
        lineage_id="lineage",
        allocator_readings={
            "cpu": AllocatorReading(active_bytes=64, reserved_bytes=128),
            "cuda:0": AllocatorReading(active_bytes=256, reserved_bytes=512),
        },
    )

    by_device = {record.device: record for record in batch.device_coverage}
    assert by_device["cpu"].matched_rooted_storage_bytes == 32
    assert by_device["cpu"].unmatched_allocator_active_bytes == 32
    assert by_device["cuda:0"].matched_rooted_storage_bytes == 0
    assert by_device["cuda:0"].unmatched_allocator_active_bytes == 256
    assert by_device["cpu"].reason_codes == (ReasonCode.ALLOCATOR_DELTA_UNMATCHED,)


def test_unsupported_and_scope_limitations_become_issue_records() -> None:
    class NativeHandle:
        pass

    snapshot = EagerStateCollector("issue-run").capture(
        "boundary-0", {"nested": {"tensor": torch.ones(1)}, "native": NativeHandle()}
    )
    batch = adapt_snapshot(snapshot, application_id="app", lineage_id="lineage")

    assert batch.views[0].root_provenance is RootProvenance.SUPPORTED_TRAVERSAL
    codes = {issue.reason_code for issue in batch.issues}
    assert ReasonCode.UNSUPPORTED_ROOT_TYPE in codes
    assert ReasonCode.NATIVE_ALLOCATION_UNOBSERVABLE in codes
    assert ReasonCode.BETWEEN_BOUNDARY_IDENTITY_REUSE_UNOBSERVABLE in codes
    assert ReasonCode.BETWEEN_BOUNDARY_MUTATION_UNOBSERVABLE in codes
    assert all(issue.to_json() for issue in batch.issues)
