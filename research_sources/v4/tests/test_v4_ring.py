from __future__ import annotations

import math
import random

import torch
import pytest

from djinn.core.continuation_bundle import build_continuation
from djinn.server.session_manager import SessionManager
from djinn.tensor_process import ProcessAuthority
from djinn.tensor_process.resources import (
    DeviceResourceLedger, ResourceTransferRequest,
)
from djinn.tensor_process.v4.transaction import AttemptPermit
from djinn.tensor_process.v4 import (
    AuthorityOutputArtifact, BatchCompatibility, CertifiedLineage,
    CertifiedRingDeltaProducer, CertifiedTorchExecutable,
    ContiguousKVAttentionTransition, ExecutableKind, ExecutionSlot,
    LeaseDisposition, LifecycleTier, OutputHandle, PreparedCandidateCustody,
    PreparedPublication, ProgramPlan,
    RepresentationKind, ResourceBounds, RingResidencyArena, RingV4Error,
    SealedArtifactManifest, V4Compiler, V4Receipt, output_artifact_id,
)
from tests.test_tensor_process_contract_v2 import MemoryV2Backend, _bundle


def _permit(root, plan, *, digest="request-a"):
    return AttemptPermit(
        "p", 0, root.logical_version + 1, f"r-{digest}", digest,
        root.causal_root, root.logical_version, plan.plan_digest, f"n-{digest}",
    )


def _produced(plan, permit, value):
    manifest = SealedArtifactManifest(
        raw_export_digest="1" * 64, effect_witness_digest="2" * 64,
        package_digest="3" * 64, operator_schemas=(), mutations=(),
        input_names=("value",), output_names=("delta",),
        toolchain_identity={"device_type": "cpu"},
        admission_runtime_identity={}, inductor_configs={},
    )
    executable = CertifiedTorchExecutable(
        plan=plan,
        lineage=CertifiedLineage("4" * 64, "5" * 64, "6" * 64),
        manifest=manifest, runner=lambda member: {"delta": member},
        parameter_names=("value",), package_path="sealed-ring-test",
        artifact_owner=None, allow_test_artifact=True,
    )
    producer = CertifiedRingDeltaProducer(
        executable=executable, delta_output_name="delta",
    )
    return producer.produce(
        permit=permit, plan=plan, slot=ExecutionSlot("ring-producer", {}, {}),
        inputs={"value": value},
    )


def _live_ring_producer(plan, *, runner=None):
    manifest = SealedArtifactManifest(
        raw_export_digest="1" * 64, effect_witness_digest="2" * 64,
        package_digest="3" * 64, operator_schemas=(), mutations=(),
        input_names=("storage", "metadata", "value"), output_names=("delta",),
        toolchain_identity={"device_type": "cpu"},
        admission_runtime_identity={}, inductor_configs={},
    )
    executable = CertifiedTorchExecutable(
        plan=plan, lineage=CertifiedLineage("4" * 64, "5" * 64, "6" * 64),
        manifest=manifest,
        runner=runner or (
            lambda _storage, _metadata, member: {"delta": member}
        ),
        parameter_names=manifest.input_names, package_path="live-ring-test",
        artifact_owner=None, allow_test_artifact=True,
    )
    return CertifiedRingDeltaProducer(
        executable=executable, delta_output_name="delta",
    )


def _live_ring_produced(arena, root, plan, permit, value):
    producer = _live_ring_producer(plan)
    return arena.produce_transition(
        permit=permit, predecessor=root, plan=plan, producer=producer,
        slot=ExecutionSlot("live-ring-test", {}, {}), inputs={"value": value},
    )


def _ring_package(*, arena, ledger, cap, permit, candidate, effect):
    source = ledger.reserve(category="OUTPUT", owner="attempt", nbytes=0)
    transfer = ledger.prepare_transfer((
        ResourceTransferRequest(source, "OUTPUT", cap.process_id),
    ))
    successor = arena.publication_successor(candidate, transfer)
    handle = OutputHandle(
        output_artifact_id(
            process_id=cap.process_id, request_id=permit.request_id,
            request_digest=permit.request_digest,
            successor_root=successor.causal_root,
        ), cap.process_id, permit.request_id, 0, LifecycleTier.RESIDENT,
    )
    receipt = V4Receipt(
        cap.process_id, permit.request_id, permit.request_digest,
        successor.causal_root, successor.logical_version, handle,
    )
    package = PreparedPublication(
        permit, successor, receipt,
        AuthorityOutputArtifact(handle, transfer.targets[0], b""), transfer,
        effect, candidate.terminal, candidate.physical_commit,
    )
    return package


def _publish_ring(
    *, arena, ledger, authority, cap, publisher, permit, candidate, effect,
):
    package = _ring_package(
        arena=arena, ledger=ledger, cap=cap, permit=permit,
        candidate=candidate, effect=effect,
    )
    authority.publish_v4_attempt(
        cap, package=package, publication_token=publisher,
    )
    return package.successor


def test_ring_wraparound_and_abort_preserve_root():
    seed_tensor = torch.arange(3, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    arena = RingResidencyArena()
    topo = arena.topology_digest_for(capacity=5, dtype=seed_tensor.dtype)
    plan = ProgramPlan(
        program_id="ring", guard_id="g", executable_kind=ExecutableKind.INFERENCE_EFFECT,
        text_ids=(), data_topology_digest=topo, effect_digest="e",
        read_before_write_groups=(), full_overwrite_groups=(), representation=RepresentationKind.RING,
        resource_bounds=ResourceBounds(
            active_data_bytes=2 * 5 * seed_tensor.element_size(),
            candidate_data_bytes=5 * seed_tensor.element_size(),
        ), batch_compatibility=BatchCompatibility("ring"),
    )
    root = arena.bind(process_id="p", plan=plan, bundle=seed, capacity=5)
    candidate = arena.prepare(
        permit=_permit(root, plan), predecessor=root, plan=plan,
        produced=_produced(plan, _permit(root, plan), torch.tensor([5., 6., 7.])),
        deterministic_effect_metadata={"kind": "ring"},
    )
    assert len(candidate.extents) == 2
    arena.discard_candidate(candidate.successor)
    assert arena.snapshot(process_id="p", plan=plan) == root
    candidate = arena.prepare(
        permit=_permit(root, plan), predecessor=root, plan=plan,
        produced=_produced(plan, _permit(root, plan), torch.tensor([5., 6., 7.])),
        deterministic_effect_metadata={"kind": "ring"},
    )
    with pytest.raises(RingV4Error, match="ProcessAuthority"):
        arena.publish(candidate)


def test_ring_root_binds_request_and_allocation_scales_with_delta():
    seed_tensor = torch.arange(3, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    arena = RingResidencyArena()
    topo = arena.topology_digest_for(capacity=4096, dtype=seed_tensor.dtype)
    plan = ProgramPlan(
        program_id="ring", guard_id="g",
        executable_kind=ExecutableKind.INFERENCE_EFFECT, text_ids=(),
        data_topology_digest=topo, effect_digest="e",
        read_before_write_groups=(), full_overwrite_groups=(),
        representation=RepresentationKind.RING,
        resource_bounds=ResourceBounds(
            active_data_bytes=2 * 4096 * seed_tensor.element_size(),
            candidate_data_bytes=seed_tensor.element_size(),
        ),
        batch_compatibility=BatchCompatibility("ring"),
    )
    root = arena.bind(process_id="p", plan=plan, bundle=seed, capacity=4096)
    one = arena.prepare(
        permit=_permit(root, plan, digest="one"), predecessor=root, plan=plan,
        produced=_produced(
            plan, _permit(root, plan, digest="one"), torch.tensor([9.]),
        ), deterministic_effect_metadata={"kind": "ring"},
    )
    arena.discard_candidate(one.successor)
    two = arena.prepare(
        permit=_permit(root, plan, digest="two"), predecessor=root, plan=plan,
        produced=_produced(
            plan, _permit(root, plan, digest="two"), torch.tensor([9.]),
        ), deterministic_effect_metadata={"kind": "ring"},
    )
    assert one.successor.causal_root != two.successor.causal_root
    assert one.successor.physical_root.backend_root != two.successor.physical_root.backend_root
    assert two.appended_bytes == torch.tensor([9.]).nbytes
    assert two.appended_bytes < 4096 * seed_tensor.element_size()


def test_ring_bound_region_is_one_shot_and_abandon_does_not_mutate_root():
    seed_tensor = torch.arange(3, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    arena = RingResidencyArena()
    topo = arena.topology_digest_for(
        capacity=5, dtype=seed_tensor.dtype, stable_device_metadata=True,
    )
    plan = ProgramPlan(
        "ring", "g", ExecutableKind.INFERENCE_EFFECT, (), topo, "e", (), (),
        RepresentationKind.RING,
        ResourceBounds(active_data_bytes=2 * 5 * seed_tensor.element_size() + 32,
                       candidate_data_bytes=seed_tensor.element_size()),
        BatchCompatibility("ring"),
    )
    root = arena.bind(
        process_id="p", plan=plan, bundle=seed, capacity=5,
        stable_device_metadata=True,
    )
    producer = _live_ring_producer(plan)
    permit = _permit(root, plan, digest="bound")
    bound = arena.bind_transition(
        permit=permit, predecessor=root, plan=plan, producer=producer,
        slot=ExecutionSlot("bound", {}, {}), inputs={"value": torch.tensor([9.])},
    )
    arena.abandon_bound_transition(bound)
    assert arena.snapshot(process_id="p", plan=plan) == root
    with pytest.raises(RingV4Error, match="cannot be abandoned"):
        arena.abandon_bound_transition(bound)

    permit = _permit(root, plan, digest="submit")
    bound = arena.bind_transition(
        permit=permit, predecessor=root, plan=plan, producer=producer,
        slot=ExecutionSlot("bound-submit", {}, {}), inputs={"value": torch.tensor([9.])},
    )
    produced = arena.submit_bound_transition(bound)
    with pytest.raises(RingV4Error, match="fresh arena binding"):
        arena.submit_bound_transition(bound)
    assert arena.abandon_transition(produced)
    with pytest.raises(RingV4Error, match="not an in-flight execution"):
        arena.abandon_transition(produced)


def test_ring_physical_state_changes_only_through_authority_publication():
    seed_tensor = torch.arange(3, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("ring-v4"))
    ledger = DeviceResourceLedger(64)
    arena = RingResidencyArena(ledger=ledger)
    topo = arena.topology_digest_for(capacity=5, dtype=seed_tensor.dtype)
    plan = ProgramPlan(
        "ring", "g", ExecutableKind.INFERENCE_EFFECT, (), topo, "e", (), (),
        RepresentationKind.RING, ResourceBounds(
            active_data_bytes=2 * 5 * seed_tensor.element_size(),
            candidate_data_bytes=3 * seed_tensor.element_size(),
        ), BatchCompatibility("ring"),
    )
    root = arena.bind(
        process_id=cap.process_id, plan=plan, bundle=seed, capacity=5,
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=root, backend=arena,
        administration_token=admin,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root, request_id="r", request_digest="d",
    )
    effect = {"kind": "ring"}
    candidate = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_produced(plan, permit, torch.tensor([5., 6., 7.])),
        deterministic_effect_metadata=effect,
    )
    assert tuple(policy.disposition for policy in candidate.lease_policies) == (
        LeaseDisposition.RETAINED,
    )
    assert isinstance(candidate, PreparedCandidateCustody)
    candidate.lease_policies[0].validate_target(
        candidate.successor.resource_leases[0]
    )
    assert torch.equal(arena.snapshot_tensor(cap.process_id), seed_tensor)
    successor = _publish_ring(
        arena=arena, ledger=ledger, authority=authority, cap=cap,
        publisher=publisher, permit=permit, candidate=candidate, effect=effect,
    )
    assert torch.equal(
        arena.snapshot_tensor(cap.process_id), torch.tensor([1., 2., 5., 6., 7.]),
    )
    assert arena.delta_allocated_bytes == 0
    assert arena.delta_written_bytes == 3 * seed_tensor.element_size()
    assert arena.allocation_counters()["data_allocations"] == 2
    inventory = ledger.inventory()
    assert inventory["used_bytes"] == 2 * 5 * seed_tensor.element_size()
    assert inventory["categories"]["ACTIVE_DATA"] == 2 * 5 * seed_tensor.element_size()
    assert inventory["categories"].get("CANDIDATE_DATA", 0) == 0

    # Alternate the same two physical generations. Only the blocks dirtied by
    # the preceding transition are repaired; no third Data allocation appears.
    permit2 = authority.begin_v4_attempt(
        cap, expected_root=successor.causal_root,
        request_id="r2", request_digest="d2",
    )
    candidate2 = arena.prepare(
        permit=permit2, predecessor=successor, plan=plan,
        produced=_produced(plan, permit2, torch.tensor([8.])),
        deterministic_effect_metadata=effect,
    )
    successor2 = _publish_ring(
        arena=arena, ledger=ledger, authority=authority, cap=cap,
        publisher=publisher, permit=permit2, candidate=candidate2, effect=effect,
    )
    assert torch.equal(
        arena.snapshot_tensor(cap.process_id), torch.tensor([2., 5., 6., 7., 8.]),
    )
    counters = arena.allocation_counters()
    assert counters["data_allocations"] == 2
    assert counters["delta_allocated_bytes"] == 0
    assert counters["delta_written_bytes"] == 4 * seed_tensor.element_size()
    assert counters["repair_copied_bytes"] == 3 * seed_tensor.element_size()
    assert counters["repair_copy_launches"] == 2
    assert counters["delta_write_launches"] == 3
    assert authority.v4_binding(cap).snapshot == successor2
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_layered_ring_tracks_authoritative_absolute_position_after_eviction():
    seed_tensor = torch.arange(3, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "layered-ring-test"}, version=0,
        produced_by="layered-ring-test",
    )
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("layered-ring-v4"))
    ledger = DeviceResourceLedger(256)
    arena = RingResidencyArena(ledger=ledger)
    topology = arena.topology_digest_for(
        capacity=3, dtype=seed_tensor.dtype, stable_device_metadata=True,
        absolute_position=True,
    )
    plan = ProgramPlan(
        "layered-ring", "g", ExecutableKind.INFERENCE_EFFECT, (), topology,
        "e", (), (), RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=2 * 3 * seed_tensor.element_size() + 64,
            candidate_data_bytes=seed_tensor.element_size(),
        ), BatchCompatibility("ring"),
    )
    root = arena.bind(
        process_id=cap.process_id, plan=plan, bundle=seed, capacity=3,
        stable_device_metadata=True, initial_absolute_position=32,
    )
    physical_metadata = arena._state[cap.process_id].metadata
    assert physical_metadata is not None
    assert physical_metadata.stride() == (4, 1)
    assert all(
        physical_metadata[row, :3].data_ptr() % 16 == 0 for row in range(2)
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=root, backend=arena,
        administration_token=admin,
    )
    effect = {"kind": "layered-ring"}
    for ordinal, value in enumerate((9.0, 10.0), start=1):
        predecessor = authority.v4_binding(cap).snapshot
        permit = authority.begin_v4_attempt(
            cap, expected_root=predecessor.causal_root,
            request_id=f"r-{ordinal}", request_digest=f"d-{ordinal}",
        )
        produced = _live_ring_produced(
            arena, predecessor, plan, permit, torch.tensor([value]),
        )
        candidate = arena.prepare(
            permit=permit, predecessor=predecessor, plan=plan,
            produced=produced, deterministic_effect_metadata=effect,
        )
        _publish_ring(
            arena=arena, ledger=ledger, authority=authority, cap=cap,
            publisher=publisher, permit=permit, candidate=candidate,
            effect=effect,
        )
        audit = arena.audit_logical_state(authority.v4_binding(cap).snapshot)
        assert audit["absolute_position"] == 32 + ordinal
        assert audit["length"] == 3
    assert torch.equal(
        arena.snapshot_tensor(cap.process_id), torch.tensor([2.0, 9.0, 10.0]),
    )
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_ring_prepare_failure_is_terminally_rolled_back_and_retryable(monkeypatch):
    seed_tensor = torch.arange(3, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-failure"}, version=0,
        produced_by="ring-failure",
    )
    arena = RingResidencyArena()
    topo = arena.topology_digest_for(
        capacity=8, dtype=seed_tensor.dtype, block_records=4,
        stable_device_metadata=True,
    )
    plan = ProgramPlan(
        "ring-failure", "g", ExecutableKind.INFERENCE_EFFECT, (), topo, "e",
        (), (), RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=2 * 8 * seed_tensor.element_size() + 32,
            candidate_data_bytes=seed_tensor.element_size(),
        ), BatchCompatibility("ring"),
    )
    root = arena.bind(
        process_id="p", plan=plan, bundle=seed, capacity=8, block_records=4,
        stable_device_metadata=True,
    )
    permit = _permit(root, plan)
    produced = _live_ring_produced(
        arena, root, plan, permit, torch.tensor([9.]),
    )
    original_snapshot = arena._snapshot
    armed = {"value": True}

    def fail_once(*args, **kwargs):
        if armed["value"]:
            armed["value"] = False
            raise RuntimeError("planted successor construction failure")
        return original_snapshot(*args, **kwargs)

    monkeypatch.setattr(arena, "_snapshot", fail_once)
    with pytest.raises(RuntimeError, match="planted successor"):
        arena.prepare(
            permit=permit, predecessor=root, plan=plan, produced=produced,
            deterministic_effect_metadata={"kind": "ring"},
        )
    assert produced.terminal.done
    assert arena.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }
    assert torch.equal(arena.snapshot_tensor("p"), seed_tensor)

    original_register = arena._register_pending_candidate

    def register_then_fail(**kwargs):
        original_register(**kwargs)
        raise RuntimeError("planted ring registration failure")

    monkeypatch.setattr(arena, "_register_pending_candidate", register_then_fail)
    with pytest.raises(RuntimeError, match="planted ring registration"):
        arena.prepare(
            permit=permit, predecessor=root, plan=plan,
            produced=_live_ring_produced(
                arena, root, plan, permit, torch.tensor([9.]),
            ),
            deterministic_effect_metadata={"kind": "ring"},
        )
    assert arena.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }
    monkeypatch.setattr(arena, "_register_pending_candidate", original_register)

    retry = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_live_ring_produced(
            arena, root, plan, permit, torch.tensor([9.]),
        ),
        deterministic_effect_metadata={"kind": "ring"},
    )
    arena.discard_candidate(retry.successor)
    assert arena.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }


def test_ring_producer_failure_releases_execution_after_terminal_safety():
    seed_tensor = torch.arange(3, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-producer-failure"}, version=0,
        produced_by="ring-producer-failure",
    )
    arena = RingResidencyArena()
    topo = arena.topology_digest_for(
        capacity=8, dtype=seed_tensor.dtype, stable_device_metadata=True,
    )
    plan = ProgramPlan(
        "ring-producer-failure", "g", ExecutableKind.INFERENCE_EFFECT, (),
        topo, "e", (), (), RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=2 * 8 * seed_tensor.element_size() + 32,
            candidate_data_bytes=seed_tensor.element_size(),
        ), BatchCompatibility("ring"),
    )
    root = arena.bind(
        process_id="p", plan=plan, bundle=seed, capacity=8,
        stable_device_metadata=True,
    )
    permit = _permit(root, plan)
    slot = ExecutionSlot("failing-ring-producer", {}, {})
    producer = _live_ring_producer(
        plan,
        runner=lambda *_args: (_ for _ in ()).throw(
            RuntimeError("planted producer failure")
        ),
    )
    with pytest.raises(RuntimeError, match="planted producer failure"):
        arena.produce_transition(
            permit=permit, predecessor=root, plan=plan, producer=producer,
            slot=slot, inputs={"value": torch.tensor([9.])},
        )
    assert slot.terminal is not None and slot.terminal.done
    assert arena.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }
    assert torch.equal(arena.snapshot_tensor("p"), seed_tensor)


def test_ring_quota_refuses_before_fixed_slab_allocation():
    seed_tensor = torch.arange(3, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    slab_bytes = 2 * 5 * seed_tensor.element_size()
    ledger = DeviceResourceLedger(slab_bytes - 1)
    arena = RingResidencyArena(ledger=ledger)
    topo = arena.topology_digest_for(capacity=5, dtype=seed_tensor.dtype)
    plan = ProgramPlan(
        "ring", "g", ExecutableKind.INFERENCE_EFFECT, (), topo, "e", (), (),
        RepresentationKind.RING, ResourceBounds(
            active_data_bytes=slab_bytes,
            candidate_data_bytes=seed_tensor.element_size(),
        ), BatchCompatibility("ring"),
    )
    with pytest.raises(Exception, match="capacity"):
        arena.bind(process_id="p", plan=plan, bundle=seed, capacity=5)
    assert ledger.inventory()["used_bytes"] == 0


def test_ring_refuses_raw_or_mutated_unsealed_delta_before_state_write():
    seed_tensor = torch.arange(3, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    arena = RingResidencyArena()
    topology = arena.topology_digest_for(capacity=5, dtype=seed_tensor.dtype)
    plan = ProgramPlan(
        "ring", "g", ExecutableKind.INFERENCE_EFFECT, (), topology, "e", (), (),
        RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=2 * 5 * seed_tensor.element_size(),
            candidate_data_bytes=seed_tensor.element_size(),
        ), BatchCompatibility("ring"),
    )
    root = arena.bind(process_id="p", plan=plan, bundle=seed, capacity=5)
    permit = _permit(root, plan)
    with pytest.raises(RingV4Error, match="sealed producer receipt"):
        arena.prepare(
            permit=permit, predecessor=root, plan=plan,
            produced=torch.tensor([9.]),
            deterministic_effect_metadata={"kind": "ring"},
        )
    produced = _produced(plan, permit, torch.tensor([9.]))
    produced.value.add_(1)
    with pytest.raises(RingV4Error, match="changed before private adoption"):
        arena.prepare(
            permit=permit, predecessor=root, plan=plan, produced=produced,
            deterministic_effect_metadata={"kind": "ring"},
        )
    assert torch.equal(arena.snapshot_tensor("p"), seed_tensor)
    assert arena.allocation_counters()["data_allocations"] == 2


def test_ring_randomized_publish_cancel_reuse_matches_oracle_and_tears_down():
    capacity = 11
    seed_tensor = torch.arange(4, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    slab_bytes = 2 * capacity * seed_tensor.element_size()
    ledger = DeviceResourceLedger(slab_bytes + 64)
    arena = RingResidencyArena(ledger=ledger)
    topology = arena.topology_digest_for(capacity=capacity, dtype=seed_tensor.dtype)
    plan = ProgramPlan(
        "ring-stress", "g", ExecutableKind.INFERENCE_EFFECT, (), topology, "e",
        (), (), RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=slab_bytes,
            candidate_data_bytes=3 * seed_tensor.element_size(),
        ),
        BatchCompatibility("ring"),
    )
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("ring-stress"))
    current = arena.bind(
        process_id=cap.process_id, plan=plan, bundle=seed, capacity=capacity,
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=current, backend=arena,
        administration_token=admin,
    )
    oracle = list(seed_tensor.tolist())
    rng = random.Random(20260901)
    published_bytes = 0
    for index in range(60):
        count = rng.randint(1, 3)
        values = torch.arange(
            1000 + index * 3, 1000 + index * 3 + count,
            dtype=torch.float32,
        )
        permit = authority.begin_v4_attempt(
            cap, expected_root=current.causal_root,
            request_id=f"r-{index}", request_digest=f"d-{index}",
        )
        candidate = arena.prepare(
            permit=permit, predecessor=current, plan=plan,
            produced=_produced(plan, permit, values),
            deterministic_effect_metadata={"kind": "ring"},
        )
        package = _ring_package(
            arena=arena, ledger=ledger, cap=cap, permit=permit,
            candidate=candidate, effect={"kind": "ring"},
        )
        if rng.random() < 0.35:
            authority.discard_v4_publication(
                cap, package=package, publication_token=publisher,
                cancelled=True,
            )
        else:
            authority.publish_v4_attempt(
                cap, package=package, publication_token=publisher,
            )
            current = package.successor
            oracle = (oracle + values.tolist())[-capacity:]
            published_bytes += values.nbytes
        assert torch.equal(
            arena.snapshot_tensor(cap.process_id), torch.tensor(oracle),
        )
        inventory = ledger.inventory()
        assert inventory["used_bytes"] == slab_bytes
        assert inventory["categories"]["ACTIVE_DATA"] == slab_bytes
        assert inventory["categories"].get("CANDIDATE_DATA", 0) == 0
    counters = arena.allocation_counters()
    assert counters["data_allocations"] == 2
    assert counters["delta_allocated_bytes"] == 0
    assert counters["delta_written_bytes"] == published_bytes
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_contiguous_live_attention_delta_uses_stable_metadata_and_publishes(
    tmp_path,
):
    capacity, block_records = 8, 4
    heads, width = 2, 5
    generator = torch.Generator().manual_seed(20260903)
    seed_tensor = torch.randn(3, 2, heads, width, generator=generator)
    query = torch.randn(heads, width, generator=generator)
    delta = torch.randn(1, 2, heads, width, generator=generator)
    arena = RingResidencyArena()
    topology = arena.topology_digest_for(
        capacity=capacity, dtype=seed_tensor.dtype,
        tail_shape=tuple(seed_tensor.shape[1:]), block_records=block_records,
        stable_device_metadata=True,
    )
    slab_bytes = 2 * capacity * seed_tensor[0].numel() * seed_tensor.element_size()
    active_bytes = slab_bytes + 2 * 2 * 8
    runtime = {"config": "contiguous-kv-live-transition-test"}
    raw_plan = ProgramPlan(
        "contiguous-live", "fixed", ExecutableKind.INFERENCE_EFFECT, (),
        topology, "contiguous-live-effect", (), (), RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=active_bytes,
            candidate_data_bytes=delta.nbytes,
            scratch_bytes=active_bytes, output_bytes=query.nbytes,
        ),
        BatchCompatibility("contiguous-live"), runtime_identity=runtime,
        max_delta_records=1,
    )
    example_storage = torch.zeros(capacity, 2, heads, width)
    example_metadata = torch.tensor([3, 3], dtype=torch.int64)
    args = (example_storage, example_metadata, query, delta)
    builder = object()
    module = ContiguousKVAttentionTransition()
    exported = torch.export.export(module, args, strict=True)
    targets = tuple(str(node.target) for node in exported.graph.nodes)
    assert not any("aten.cat" in target for target in targets)
    assert not any("aten.clone" in target for target in targets)
    executable = V4Compiler(
        runtime_identity=runtime, builder_authority=builder,
        artifact_directory=tmp_path,
    ).certify(
        module, args, plan=raw_plan, builder_authority=builder,
        output_alias_contract={"output_1": ("delta",)},
        dynamic_storage_offset_ports=("storage", "metadata"),
    )
    assert executable.input_names == ("storage", "metadata", "query", "delta")
    plan = executable.descriptor()
    producer = CertifiedRingDeltaProducer(
        executable=executable, delta_output_name="output_1",
    )

    ledger = DeviceResourceLedger(active_bytes + 1)
    arena = RingResidencyArena(ledger=ledger)
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("contiguous-live"))
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "contiguous-live"}, version=0,
        produced_by="contiguous-live-test",
    )
    root = arena.bind(
        process_id=cap.process_id, plan=plan, bundle=seed, capacity=capacity,
        block_records=block_records, stable_device_metadata=True,
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=root, backend=arena,
        administration_token=admin,
    )
    assert arena.metadata_census(cap.process_id) == {
        "stable_device_metadata": True, "active_index": 0,
        "head": 3, "length": 3,
    }
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root,
        request_id="live-r", request_digest="live-d",
    )
    produced = arena.produce_transition(
        permit=permit, predecessor=root, plan=plan, producer=producer,
        slot=ExecutionSlot("contiguous-live", {}, {}),
        inputs={
            "query": query, "delta": delta,
        },
    )
    attended = torch.cat((seed_tensor, delta), dim=0)
    scores = (
        (attended[:, 0] * query.unsqueeze(0)).sum(dim=-1)
        / (width ** 0.5)
    )
    weights = torch.softmax(scores, dim=0)
    expected_attention = (weights.unsqueeze(-1) * attended[:, 1]).sum(dim=0)
    torch.testing.assert_close(
        produced.outputs["output_0"], expected_attention,
        rtol=1e-5, atol=1e-6,
    )
    assert not produced.terminal.done
    candidate = arena.prepare(
        permit=permit, predecessor=root, plan=plan, produced=produced,
        deterministic_effect_metadata={"kind": "ring"},
    )
    package = _ring_package(
        arena=arena, ledger=ledger, cap=cap, permit=permit,
        candidate=candidate, effect={"kind": "ring"},
    )
    authority.publish_v4_attempt(
        cap, package=package, publication_token=publisher,
    )
    torch.testing.assert_close(
        arena.snapshot_tensor(cap.process_id),
        torch.cat((seed_tensor, delta), dim=0),
    )
    assert arena.metadata_census(cap.process_id) == {
        "stable_device_metadata": True, "active_index": 1,
        "head": 4, "length": 4,
    }
    assert arena.allocation_counters()["data_allocations"] == 3
    assert ledger.inventory()["used_bytes"] == active_bytes
    authority.destroy(cap)
    authority.close()
    sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_contiguous_attention_includes_current_token_with_empty_predecessor():
    storage = torch.zeros(8, 2, 2, 4)
    metadata = torch.tensor([0, 0], dtype=torch.int64)
    query = torch.randn(2, 4)
    delta = torch.randn(1, 2, 2, 4)
    attention, returned = ContiguousKVAttentionTransition()(
        storage, metadata, query, delta,
    )
    assert torch.isfinite(attention).all()
    torch.testing.assert_close(attention, delta[0, 1])
    assert returned is delta


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_contiguous_attention_uses_fp32_online_softmax_accumulation(dtype):
    generator = torch.Generator().manual_seed(20260904)
    storage = (torch.randn(8, 2, 2, 8, generator=generator) * 7).to(dtype)
    metadata = torch.tensor([6, 6], dtype=torch.int64)
    query = (torch.randn(2, 8, generator=generator) * 5).to(dtype)
    delta = (torch.randn(1, 2, 2, 8, generator=generator) * 7).to(dtype)

    attention, returned = ContiguousKVAttentionTransition()(
        storage, metadata, query, delta,
    )
    logical = torch.cat((storage[:6], delta), dim=0).float()
    scores = (
        logical[:, 0].mul(query.float().unsqueeze(0)).sum(dim=-1)
        / math.sqrt(query.shape[-1])
    )
    expected = (
        torch.softmax(scores, dim=0).unsqueeze(-1) * logical[:, 1]
    ).sum(dim=0).to(dtype)
    assert attention.dtype is dtype
    assert returned is delta
    torch.testing.assert_close(
        attention, expected,
        rtol=1e-5 if dtype is torch.float32 else 2e-2,
        atol=1e-6 if dtype is torch.float32 else 2e-2,
    )


def test_contiguous_metadata_topology_mismatch_refuses_before_allocation():
    seed_tensor = torch.arange(3, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    capacity = 8
    active_bytes = 2 * capacity * seed_tensor.element_size() + 32
    ledger = DeviceResourceLedger(active_bytes)
    arena = RingResidencyArena(ledger=ledger)
    legacy_topology = arena.topology_digest_for(
        capacity=capacity, dtype=seed_tensor.dtype,
        stable_device_metadata=False,
    )
    plan = ProgramPlan(
        "ring", "g", ExecutableKind.INFERENCE_EFFECT, (), legacy_topology, "e",
        (), (), RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=active_bytes,
            candidate_data_bytes=seed_tensor.element_size(),
        ),
        BatchCompatibility("ring"),
    )
    with pytest.raises(RingV4Error, match="topology differs"):
        arena.bind(
            process_id="p", plan=plan, bundle=seed, capacity=capacity,
            stable_device_metadata=True,
        )
    assert arena.allocation_counters()["data_allocations"] == 0
    assert ledger.inventory()["used_bytes"] == 0


def _rebind_plan(arena, seed_tensor, capacity):
    slab_bytes = 2 * capacity * seed_tensor.element_size()
    return slab_bytes, ProgramPlan(
        "ring-rebind", "g", ExecutableKind.INFERENCE_EFFECT, (),
        arena.topology_digest_for(capacity=capacity, dtype=seed_tensor.dtype),
        "e", (), (), RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=slab_bytes,
            candidate_data_bytes=3 * seed_tensor.element_size(),
        ),
        BatchCompatibility("ring"),
    )


def test_ring_rebinds_after_release_when_generations_publish_equally():
    # Every generation here publishes once, so every generation releases at
    # slot_epoch 1. Release keys that cannot separate bind generations would
    # treat the second release as a repeat, skip the state pop, and strand the
    # process in the arena for the third bind.
    capacity = 8
    seed_tensor = torch.arange(4, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    arena_probe = RingResidencyArena()
    slab_bytes, plan = _rebind_plan(arena_probe, seed_tensor, capacity)
    ledger = DeviceResourceLedger(slab_bytes + 64)
    arena = RingResidencyArena(ledger=ledger)
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("ring-rebind"))
    for cycle in range(4):
        current = arena.bind(
            process_id=cap.process_id, plan=plan, bundle=seed,
            capacity=capacity,
        )
        assert current.physical_root.slot_epoch == 0
        authority.install_v4_binding(
            cap, plan=plan, snapshot=current, backend=arena,
            administration_token=admin,
        )
        permit = authority.begin_v4_attempt(
            cap, expected_root=current.causal_root,
            request_id=f"r-{cycle}", request_digest=f"d-{cycle}",
        )
        candidate = arena.prepare(
            permit=permit, predecessor=current, plan=plan,
            produced=_produced(plan, permit, torch.tensor([float(cycle)])),
            deterministic_effect_metadata={"kind": "ring"},
        )
        current = _publish_ring(
            arena=arena, ledger=ledger, authority=authority, cap=cap,
            publisher=publisher, permit=permit, candidate=candidate,
            effect={"kind": "ring"},
        )
        assert current.physical_root.slot_epoch == 1
        authority.remove_v4_binding(cap, administration_token=admin)
    with pytest.raises(RingV4Error, match="unknown ring process"):
        arena.metadata_census(cap.process_id)
    authority.destroy(cap)
    authority.close()
    sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_ring_rebinds_after_release_without_any_publication():
    capacity = 8
    seed_tensor = torch.arange(4, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    arena = RingResidencyArena()
    _slab_bytes, plan = _rebind_plan(arena, seed_tensor, capacity)
    for _cycle in range(4):
        root = arena.bind(
            process_id="p", plan=plan, bundle=seed, capacity=capacity,
        )
        assert root.physical_root.slot_epoch == 0
        arena.release_snapshot(root)
        with pytest.raises(RingV4Error, match="unknown ring process"):
            arena.metadata_census("p")


def test_ring_double_release_of_one_snapshot_stays_a_no_op():
    capacity = 8
    seed_tensor = torch.arange(4, dtype=torch.float32)
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    arena = RingResidencyArena()
    _slab_bytes, plan = _rebind_plan(arena, seed_tensor, capacity)
    root = arena.bind(process_id="p", plan=plan, bundle=seed, capacity=capacity)
    arena.release_snapshot(root)
    arena.release_snapshot(root)
    arena.release_snapshot(root)
    with pytest.raises(RingV4Error, match="unknown ring process"):
        arena.metadata_census("p")
    # A snapshot this arena never released is still refused rather than ignored.
    other = RingResidencyArena()
    stranger = other.bind(
        process_id="q", plan=plan, bundle=seed, capacity=capacity,
    )
    with pytest.raises(RingV4Error, match="not owned by this arena"):
        arena.release_snapshot(stranger)
