"""Conversion from eager collector snapshots to the frozen telemetry schema."""

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

from .collector import BoundarySnapshot
from .schema import (
    BoundaryPhase,
    BoundaryRecord,
    CollectorIssueRecord,
    DeviceCoverageRecord,
    EvidenceLevel,
    ReasonCode,
    RootProvenance,
    StorageRecord,
    ViewRecord,
)


@dataclass(frozen=True)
class AllocatorReading:
    """One per-device allocator reading taken at the collector boundary."""

    active_bytes: int
    reserved_bytes: int
    evidence: EvidenceLevel = EvidenceLevel.AUTHORITATIVE

    def __post_init__(self) -> None:
        if type(self.active_bytes) is not int or self.active_bytes < 0:
            raise ValueError("active_bytes must be a non-negative integer")
        if type(self.reserved_bytes) is not int or self.reserved_bytes < 0:
            raise ValueError("reserved_bytes must be a non-negative integer")
        if self.reserved_bytes < self.active_bytes:
            raise ValueError("reserved_bytes must not be smaller than active_bytes")
        if type(self.evidence) is not EvidenceLevel or self.evidence is EvidenceLevel.UNKNOWN:
            raise ValueError("an allocator reading requires non-unknown evidence")


@dataclass(frozen=True)
class TelemetryBatch:
    """Schema records emitted for one collector boundary."""

    boundary: BoundaryRecord
    device_coverage: Tuple[DeviceCoverageRecord, ...]
    storages: Tuple[StorageRecord, ...]
    views: Tuple[ViewRecord, ...]
    issues: Tuple[CollectorIssueRecord, ...]


_ISSUE_CODES = {
    "unsupported_root_type": ReasonCode.UNSUPPORTED_ROOT_TYPE,
    "cycle_reference": ReasonCode.CYCLE_REFERENCE,
    "unsupported_mapping_key_type": ReasonCode.UNSUPPORTED_MAPPING_KEY_TYPE,
    "unsupported_tensor_layout": ReasonCode.UNSUPPORTED_TENSOR_LAYOUT,
    "storage_identity_unavailable": ReasonCode.STORAGE_IDENTITY_UNAVAILABLE,
    "storage_metadata_conflict": ReasonCode.STORAGE_METADATA_CONFLICT,
    "storage_token_reused": ReasonCode.STORAGE_TOKEN_REUSED,
    "content_hash_failed": ReasonCode.CONTENT_HASH_FAILED,
}

_LIMITATION_CODES = {
    "collector_scope:pytorch_strided_tensor_storages_reachable_from_explicit_roots": ReasonCode.UNKNOWN,
    "coverage:native_or_custom_allocations_are_not_detected": ReasonCode.NATIVE_ALLOCATION_UNOBSERVABLE,
    "coverage:python_scalar_and_non_tensor_state_are_not_measured": ReasonCode.UNSUPPORTED_ROOT_TYPE,
    "consistency:caller_must_quiesce_cpu_mutation_at_each_boundary": ReasonCode.CALLER_QUIESCENCE_REQUIRED,
    "identity:continuity_depends_on_pytorch_cached_untyped_storage_wrappers": ReasonCode.STORAGE_IDENTITY_UNCERTAIN,
    "identity:storage_impl_reuse_entirely_between_boundaries_is_unobservable": (
        ReasonCode.BETWEEN_BOUNDARY_IDENTITY_REUSE_UNOBSERVABLE
    ),
    "timing:mutations_between_boundaries_are_unobservable": ReasonCode.BETWEEN_BOUNDARY_MUTATION_UNOBSERVABLE,
}


def _reason_from_collector(reason: str) -> ReasonCode:
    return _ISSUE_CODES.get(reason.split(":", 1)[0], ReasonCode.INTERNAL_MEASUREMENT_ERROR)


def _issue_records(
    snapshot: BoundarySnapshot,
    application_id: str,
    lineage_id: str,
) -> Tuple[CollectorIssueRecord, ...]:
    records = []
    for issue in snapshot.issues:
        base_reason = issue.reason.split(":", 1)[0]
        detail = issue.reason if issue.reason != base_reason else None
        records.append(
            CollectorIssueRecord(
                application_id=application_id,
                run_id=snapshot.run_id,
                boundary_id=snapshot.boundary_id,
                lineage_id=lineage_id,
                issue_id="issue-{:08d}".format(len(records)),
                path=issue.path,
                object_type=issue.object_type,
                reason_code=_reason_from_collector(issue.reason),
                evidence=EvidenceLevel.OBSERVED,
                detail=detail,
            )
        )
    for limitation in snapshot.limitations:
        records.append(
            CollectorIssueRecord(
                application_id=application_id,
                run_id=snapshot.run_id,
                boundary_id=snapshot.boundary_id,
                lineage_id=lineage_id,
                issue_id="issue-{:08d}".format(len(records)),
                path="collector",
                object_type="coverage_limitation",
                reason_code=_LIMITATION_CODES.get(limitation, ReasonCode.UNKNOWN),
                evidence=EvidenceLevel.DECLARED,
                detail=limitation,
            )
        )
    return tuple(records)


def adapt_snapshot(
    snapshot: BoundarySnapshot,
    *,
    application_id: str,
    lineage_id: str,
    phase: BoundaryPhase = BoundaryPhase.UNKNOWN,
    phase_evidence: EvidenceLevel = EvidenceLevel.UNKNOWN,
    allocator_readings: Optional[Mapping[str, AllocatorReading]] = None,
    include_pointer_diagnostics: bool = False,
) -> TelemetryBatch:
    """Convert one snapshot without inferring facts absent from the collector.

    Pointer-like StorageImpl and tensor tokens are redacted by default. The
    collector-issued storage/view identifiers retain run-local relationships.
    """

    if not application_id or not lineage_id:
        raise ValueError("application_id and lineage_id must be non-empty")
    if type(phase) is not BoundaryPhase or type(phase_evidence) is not EvidenceLevel:
        raise TypeError("phase and phase_evidence must use schema enums")
    allocator_readings = allocator_readings or {}
    if any(type(device) is not str or not device for device in allocator_readings):
        raise ValueError("allocator reading device names must be non-empty strings")
    if any(type(reading) is not AllocatorReading for reading in allocator_readings.values()):
        raise TypeError("allocator_readings values must be AllocatorReading instances")

    issues = _issue_records(snapshot, application_id, lineage_id)
    issue_reason_codes = tuple(dict.fromkeys(issue.reason_code for issue in issues))
    total_bytes = sum(storage.nbytes for storage in snapshot.storages)
    boundary = BoundaryRecord(
        application_id=application_id,
        run_id=snapshot.run_id,
        boundary_id=snapshot.boundary_id,
        lineage_id=lineage_id,
        sequence_index=snapshot.sequence_index,
        phase=phase,
        phase_evidence=phase_evidence,
        captured_at_ns=snapshot.captured_at_ns,
        total_supported_rooted_storage_bytes=total_bytes,
        rooted_storage_evidence=EvidenceLevel.AUTHORITATIVE,
        reason_codes=issue_reason_codes,
    )

    storage_records = []
    for storage in snapshot.storages:
        content_present = storage.content_digest is not None
        reason_codes = []
        if not include_pointer_diagnostics:
            reason_codes.append(ReasonCode.PRIVACY_REDACTION)
        if not content_present:
            reason_codes.append(
                ReasonCode.CONTENT_HASH_DISABLED
                if storage.content_hash_evidence == "not_requested"
                else ReasonCode.CONTENT_HASH_FAILED
            )
        storage_records.append(
            StorageRecord(
                application_id=application_id,
                run_id=snapshot.run_id,
                boundary_id=snapshot.boundary_id,
                storage_record_id=storage.storage_id,
                lineage_id=lineage_id,
                storage_epoch=storage.storage_epoch,
                size_bytes=storage.nbytes,
                device=storage.device,
                implementation_token=(
                    "pytorch_storage_impl:{}".format(storage.implementation_token)
                    if include_pointer_diagnostics
                    else None
                ),
                token_evidence=(EvidenceLevel.OBSERVED if include_pointer_diagnostics else EvidenceLevel.UNKNOWN),
                data_ptr=storage.data_ptr if include_pointer_diagnostics else None,
                data_ptr_evidence=(
                    EvidenceLevel.AUTHORITATIVE if include_pointer_diagnostics else EvidenceLevel.UNKNOWN
                ),
                identity_evidence=EvidenceLevel.OBSERVED,
                root_paths=storage.root_paths,
                root_provenance=tuple(RootProvenance(value) for value in storage.root_provenance),
                matched_to_allocator=None,
                allocator_match_evidence=EvidenceLevel.UNKNOWN,
                content_digest=storage.content_digest,
                content_hash_algorithm=storage.content_hash_algorithm,
                content_hash_evidence=(EvidenceLevel.OBSERVED if content_present else EvidenceLevel.UNKNOWN),
                reason_codes=tuple(reason_codes),
            )
        )

    view_records = []
    for view in snapshot.views:
        # Unsupported views have an explicit CollectorIssueRecord and cannot be
        # represented as supported ViewRecords without inventing metadata.
        if view.storage_id is None or view.stride is None or view.storage_offset is None:
            continue
        view_records.append(
            ViewRecord(
                application_id=application_id,
                run_id=snapshot.run_id,
                boundary_id=snapshot.boundary_id,
                storage_record_id=view.storage_id,
                view_id=view.view_id,
                lineage_id=lineage_id,
                tensor_token=(
                    "python_tensor:{}".format(view.tensor_object_token)
                    if include_pointer_diagnostics
                    else None
                ),
                tensor_token_evidence=(
                    EvidenceLevel.OBSERVED if include_pointer_diagnostics else EvidenceLevel.UNKNOWN
                ),
                root_path=view.root_path,
                root_provenance=RootProvenance(view.root_provenance),
                storage_offset_elements=view.storage_offset,
                shape=view.shape,
                stride=view.stride,
                dtype=view.dtype,
                layout=view.layout,
                device=view.device,
                requires_grad=view.requires_grad,
                view_evidence=EvidenceLevel.AUTHORITATIVE,
                reason_codes=(ReasonCode.PRIVACY_REDACTION,) if not include_pointer_diagnostics else (),
            )
        )

    rooted_bytes_by_device: Dict[str, int] = {}
    for storage in snapshot.storages:
        rooted_bytes_by_device[storage.device] = rooted_bytes_by_device.get(storage.device, 0) + storage.nbytes
    device_records = []
    for device in sorted(set(rooted_bytes_by_device) | set(allocator_readings)):
        matched = rooted_bytes_by_device.get(device, 0)
        reading = allocator_readings.get(device)
        unmatched = None if reading is None else max(0, reading.active_bytes - matched)
        coverage_reasons = (
            (ReasonCode.ALLOCATOR_DELTA_UNMATCHED,) if unmatched is not None and unmatched > 0 else ()
        )
        device_records.append(
            DeviceCoverageRecord(
                application_id=application_id,
                run_id=snapshot.run_id,
                boundary_id=snapshot.boundary_id,
                lineage_id=lineage_id,
                device=device,
                matched_rooted_storage_bytes=matched,
                rooted_storage_evidence=EvidenceLevel.AUTHORITATIVE,
                allocator_active_bytes=None if reading is None else reading.active_bytes,
                allocator_reserved_bytes=None if reading is None else reading.reserved_bytes,
                unmatched_allocator_active_bytes=unmatched,
                allocator_evidence=EvidenceLevel.UNKNOWN if reading is None else reading.evidence,
                reason_codes=coverage_reasons,
            )
        )

    return TelemetryBatch(
        boundary=boundary,
        device_coverage=tuple(device_records),
        storages=tuple(storage_records),
        views=tuple(view_records),
        issues=issues,
    )
