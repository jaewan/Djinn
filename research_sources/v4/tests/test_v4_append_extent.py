from __future__ import annotations

import pytest
import torch

from djinn.server.session_manager import SessionManager
from djinn.tensor_process import ProcessAuthority
from djinn.tensor_process.append_extent import (
    APPEND_EXTENT_DISCIPLINE,
    _CertifiedIdentityGuard,
    append_schema_digest,
    build_append_extent_seed,
)
from djinn.tensor_process.append_log import append_rollout_records, rollout_log_fields
from djinn.core.transition_registry import TransitionRegistry
from djinn.tensor_process.v4 import (
    AuthorityOutputArtifact,
    AppendExtentResidencyArena,
    AppendExtentV4Error,
    BatchCompatibility,
    CertifiedAppendExtentProducer,
    CertifiedLineage,
    CertifiedTorchExecutable,
    ExecutableKind,
    ExecutionSlot,
    LeaseDisposition,
    ProgramPlan,
    RepresentationKind,
    ResourceBounds,
    SealedArtifactManifest,
    LifecycleTier, OutputHandle, PreparedPublication,
    V4Receipt, output_artifact_id,
)
from djinn.tensor_process.resources import DeviceResourceLedger, ResourceTransferRequest
from tests.test_tensor_process_contract_v2 import MemoryV2Backend, _bundle


def _spec(fields):
    registry = TransitionRegistry()
    return registry.register(
        name="v4-test-append",
        implementation=append_rollout_records,
        input_schema={
            "actions": "tensor", "observations": "tensor",
            "rewards": "tensor", "terminals": "tensor",
        },
        output_schema={"appended_records": "int", "end_position": "int"},
        binds={
            "state_discipline": APPEND_EXTENT_DISCIPLINE,
            "append_schema_digest": append_schema_digest(fields),
        },
    )


def _inputs(start, records):
    return {
        "observations": torch.arange(start * 2, (start + records) * 2, dtype=torch.float32).reshape(records, 2),
        "actions": torch.arange(start, start + records, dtype=torch.int64),
        "rewards": torch.ones(records),
        "terminals": torch.zeros(records, dtype=torch.bool),
    }


def _plan(fields, capacity, page_records):
    return ProgramPlan(
        program_id="append-test", guard_id="guard", executable_kind=ExecutableKind.INFERENCE_EFFECT,
        text_ids=(),
        data_topology_digest=AppendExtentResidencyArena.topology_digest_for(
            fields=fields, capacity_records=capacity, page_records=page_records,
        ), effect_digest="append-effect", read_before_write_groups=(), full_overwrite_groups=(),
        representation=RepresentationKind.APPEND_EXTENT,
        resource_bounds=ResourceBounds(
            active_data_bytes=capacity * 21,
            candidate_data_bytes=capacity * 21,
        ), batch_compatibility=BatchCompatibility("append"),
    )


def _arena(*, metered=False):
    fields = rollout_log_fields(observation_width=2)
    capacity, page = 8, 2
    ledger = DeviceResourceLedger(4096) if metered else None
    arena = AppendExtentResidencyArena(ledger=ledger)
    plan = _plan(fields, capacity, page)
    seed = build_append_extent_seed(session_id="s", continuation_id="c", fields=fields)
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    capability = authority.create_process("owner", _bundle("append-v4"))
    process_id = capability.process_id
    root = arena.bind(
        process_id=process_id, plan=plan, bundle=seed, fields=fields,
        capacity_records=capacity, page_records=page,
    )
    authority.install_v4_binding(
        capability, plan=plan, snapshot=root, backend=arena,
        administration_token=admin,
    )
    return (
        arena, plan, _spec(fields), root, authority, capability, publisher,
        sessions, ledger,
    )


def _produced(plan, permit, inputs):
    names = tuple(inputs)

    def runner(*values):
        bound = dict(zip(names, values))
        records = int(bound["actions"].shape[0])
        return {
            **bound,
            "appended_records": records,
            "end_position": records,
        }

    manifest = SealedArtifactManifest(
        raw_export_digest="1" * 64,
        effect_witness_digest="2" * 64,
        package_digest="3" * 64,
        operator_schemas=(), mutations=(), input_names=names,
        output_names=(
            "observations", "actions", "rewards", "terminals",
            "appended_records", "end_position",
        ),
        toolchain_identity={"device_type": "cpu"},
        admission_runtime_identity={}, inductor_configs={},
    )
    executable = CertifiedTorchExecutable(
        plan=plan,
        lineage=CertifiedLineage("4" * 64, "5" * 64, "6" * 64),
        manifest=manifest,
        runner=runner,
        parameter_names=names,
        package_path="sealed-test-package",
        artifact_owner=None,
        allow_test_artifact=True,
    )
    producer = CertifiedAppendExtentProducer(
        executable=executable,
        extent_fields=("observations", "actions", "rewards", "terminals"),
    )
    return producer.produce(
        permit=permit, plan=plan, slot=ExecutionSlot("append-producer", {}, {}),
        inputs=inputs,
    )


def _package(arena, ledger, capability, permit, candidate, effect):
    source = ledger.reserve(category="OUTPUT", owner="attempt", nbytes=0)
    transfer = ledger.prepare_transfer((
        ResourceTransferRequest(
            candidate.candidate_lease, "ACTIVE_DATA", capability.process_id,
        ),
        ResourceTransferRequest(source, "OUTPUT", capability.process_id),
    ))
    successor = arena.publication_successor(candidate, transfer)
    handle = OutputHandle(
        output_artifact_id(
            process_id=capability.process_id, request_id=permit.request_id,
            request_digest=permit.request_digest,
            successor_root=successor.causal_root,
        ), capability.process_id, permit.request_id, 0,
        LifecycleTier.RESIDENT,
    )
    receipt = V4Receipt(
        capability.process_id, permit.request_id, permit.request_digest,
        successor.causal_root, successor.logical_version, handle,
    )
    package = PreparedPublication(
        permit, successor, receipt,
        AuthorityOutputArtifact(handle, transfer.targets[-1], b""), transfer,
        effect, candidate.terminal, candidate.physical_commit,
    )
    return package


def _publish(
    arena, ledger, authority, capability, publisher, permit, candidate, effect,
):
    return authority.publish_v4_attempt(
        capability,
        package=_package(arena, ledger, capability, permit, candidate, effect),
        publication_token=publisher,
    )


def test_append_candidate_publishes_without_capacity_copy():
    arena, plan, spec, root, authority, cap, publisher, sessions, ledger = _arena(
        metered=True,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root, request_id="r", request_digest="d",
    )
    effect = {"kind": "append"}
    candidate = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_produced(plan, permit, _inputs(0, 3)),
        deterministic_effect_metadata=effect,
    )
    assert tuple(policy.disposition for policy in candidate.lease_policies) == (
        LeaseDisposition.RETAINED,
        LeaseDisposition.SWAPPED,
    )
    assert candidate.lease_policies[-1].source is candidate.candidate_lease
    with pytest.raises(AppendExtentV4Error, match="ticket was not activated"):
        arena.validate_successor(root, candidate.successor, plan)
    with pytest.raises(AppendExtentV4Error, match="ProcessAuthority"):
        arena.publish(candidate)
    _publish(
        arena, ledger, authority, cap, publisher, permit, candidate, effect,
    )
    committed = authority.v4_binding(cap).snapshot
    assert committed.logical_version == 1
    assert committed.causal_root != committed.physical_root.backend_root
    assert arena.snapshot(process_id=cap.process_id, plan=plan) == committed
    logical = arena.snapshot_tensors_for_oracle(cap.process_id)
    expected = _inputs(0, 3)
    assert set(logical) == set(expected)
    assert all(torch.equal(logical[name], expected[name]) for name in expected)
    inventory = ledger.inventory()
    assert inventory["used_bytes"] == 3 * 21
    assert inventory["categories"]["ACTIVE_DATA"] == 3 * 21
    assert inventory["categories"].get("CANDIDATE_DATA", 0) == 0
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_append_quota_and_certified_byte_mismatch_leave_no_candidate_ticket():
    arena, plan, spec, root, authority, cap, _publisher, sessions, ledger = _arena(
        metered=True,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root, request_id="r", request_digest="d",
    )
    oversized = _inputs(0, 1)
    oversized["observations"] = torch.zeros((1, 3), dtype=torch.float32)
    with pytest.raises(Exception):
        arena.prepare(
            permit=permit, predecessor=root, plan=plan,
            produced=_produced(plan, permit, oversized),
            deterministic_effect_metadata={"kind": "append"},
        )
    assert ledger.inventory()["used_bytes"] == 0
    assert arena.snapshot(process_id=cap.process_id, plan=plan) == root
    authority.abort_v4_attempt(cap, permit=permit)
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_append_abort_leaves_authoritative_root_unchanged():
    arena, plan, spec, root, authority, cap, _publisher, sessions, _ledger = _arena()
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root, request_id="r", request_digest="d",
    )
    candidate = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_produced(plan, permit, _inputs(0, 1)),
        deterministic_effect_metadata={"kind": "append"},
    )
    arena.discard_candidate(candidate.successor)
    current = arena.snapshot(process_id=cap.process_id, plan=plan)
    assert current == root
    authority.abort_v4_attempt(cap, permit=permit)
    authority.destroy(cap); authority.close(); sessions.close()


def test_append_capacity_and_stale_successor_fail_closed():
    arena, plan, spec, root, authority, cap, publisher, sessions, ledger = _arena(
        metered=True,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root, request_id="r", request_digest="d",
    )
    effect = {"kind": "append"}
    candidate = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_produced(plan, permit, _inputs(0, 2)),
        deterministic_effect_metadata=effect,
    )
    _publish(
        arena, ledger, authority, cap, publisher, permit, candidate, effect,
    )
    with pytest.raises(AppendExtentV4Error, match="stale"):
        arena.validate_snapshot(root, plan)
    current = authority.v4_binding(cap).snapshot
    next_permit = authority.begin_v4_attempt(
        cap, expected_root=current.causal_root,
        request_id="r2", request_digest="d2",
    )
    with pytest.raises(Exception):
        arena.prepare(
            permit=next_permit, predecessor=current, plan=plan,
            produced=_produced(plan, next_permit, _inputs(2, 7)),
            deterministic_effect_metadata={"kind": "append"},
        )
    authority.abort_v4_attempt(cap, permit=next_permit)
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_sealed_append_path_never_enters_python_dispatch_guard(monkeypatch):
    arena, plan, _spec_value, root, authority, cap, _publisher, sessions, _ledger = _arena()
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root, request_id="r", request_digest="d",
    )

    def forbidden(_self):
        raise AssertionError("V4 entered the legacy TorchDispatchMode")

    monkeypatch.setattr(_CertifiedIdentityGuard, "__enter__", forbidden)
    candidate = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_produced(plan, permit, _inputs(0, 1)),
        deterministic_effect_metadata={"kind": "append"},
    )
    arena.discard_candidate(candidate.successor)
    authority.abort_v4_attempt(cap, permit=permit)
    authority.destroy(cap); authority.close(); sessions.close()


def test_sealed_append_receipt_is_immutable_and_detects_tensor_mutation():
    arena, plan, _spec_value, root, authority, cap, _publisher, sessions, ledger = _arena(
        metered=True,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root, request_id="r", request_digest="d",
    )
    produced = _produced(plan, permit, _inputs(0, 1))
    with pytest.raises(AttributeError, match="immutable"):
        produced.request_digest = "forged"
    produced.extent["actions"].add_(1)
    with pytest.raises(AppendExtentV4Error, match="changed before private adoption"):
        arena.prepare(
            permit=permit, predecessor=root, plan=plan, produced=produced,
            deterministic_effect_metadata={"kind": "append"},
        )
    assert ledger.inventory()["used_bytes"] == 0
    assert arena.snapshot(process_id=cap.process_id, plan=plan) == root
    authority.abort_v4_attempt(cap, permit=permit)
    authority.destroy(cap); authority.close(); sessions.close()


def test_append_post_submission_cancellation_releases_pages_and_retries():
    arena, plan, _spec_value, root, authority, cap, publisher, sessions, ledger = _arena(
        metered=True,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root, request_id="cancel", request_digest="d1",
    )
    candidate = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_produced(plan, permit, _inputs(0, 2)),
        deterministic_effect_metadata={"kind": "append"},
    )
    package = _package(
        arena, ledger, cap, permit, candidate, {"kind": "append"},
    )
    assert package.terminal is candidate.terminal
    assert candidate.attempt.completion_fence._terminal is candidate.terminal
    authority.discard_v4_publication(
        cap, package=package, publication_token=publisher, cancelled=True,
    )
    assert authority.v4_binding(cap).snapshot == root
    assert arena.snapshot(process_id=cap.process_id, plan=plan) == root
    assert ledger.inventory()["used_bytes"] == 0

    retry = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root, request_id="retry", request_digest="d2",
    )
    retry_candidate = arena.prepare(
        permit=retry, predecessor=root, plan=plan,
        produced=_produced(plan, retry, _inputs(0, 1)),
        deterministic_effect_metadata={"kind": "append"},
    )
    _publish(
        arena, ledger, authority, cap, publisher, retry, retry_candidate,
        {"kind": "append"},
    )
    assert torch.equal(
        arena.snapshot_tensors_for_oracle(cap.process_id)["actions"],
        torch.tensor([0]),
    )
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0
