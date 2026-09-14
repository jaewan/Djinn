from __future__ import annotations

import random

import pytest
import torch

from djinn.core.continuation_bundle import build_continuation
from djinn.server.session_manager import SessionManager
from djinn.tensor_process import ProcessAuthority
from djinn.tensor_process.resources import DeviceResourceLedger
from djinn.tensor_process.v4 import (
    BatchCompatibility, CertifiedLineage, CertifiedRingDeltaProducer,
    CertifiedTorchExecutable, ExecutableKind, ExecutionSlot, PagedKVBlockPool,
    LeaseDisposition, PagedKVError, PagedKVResidencyArena,
    PreparedCandidateCustody, ProgramPlan, RepresentationKind,
    ResourceBounds, SealedArtifactManifest,
)
from tests.test_tensor_process_contract_v2 import MemoryV2Backend, _bundle
from tests.test_v4_ring import _permit, _publish_ring, _ring_package


def _seed(values: torch.Tensor):
    return build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": values},
        metadata={"schema": "paged-kv-test"}, version=0,
        produced_by="paged-kv-test",
    )


def _plan(
    arena: PagedKVResidencyArena, seed: torch.Tensor, *, capacity: int,
    block_records: int, spare_blocks: int, max_delta: int,
) -> ProgramPlan:
    logical_blocks = (capacity + block_records - 1) // block_records
    row_elements = seed[0].numel() if seed.ndim > 1 else 1
    active_bytes = (
        (logical_blocks + spare_blocks) * block_records * row_elements
        * seed.element_size()
        + 2 * (logical_blocks + 2) * 8
    )
    topology = arena.topology_digest_for(
        capacity=capacity, block_records=block_records,
        spare_blocks=spare_blocks, dtype=seed.dtype,
        tail_shape=tuple(seed.shape[1:]),
    )
    return ProgramPlan(
        "paged-kv", "g", ExecutableKind.INFERENCE_EFFECT, (), topology, "e",
        (), (), RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=active_bytes,
            candidate_data_bytes=max_delta * row_elements * seed.element_size(),
        ),
        BatchCompatibility("paged-kv"),
    )


def _paged_produced(arena, root, plan, permit, value, *, runner=None):
    manifest = SealedArtifactManifest(
        raw_export_digest="1" * 64, effect_witness_digest="2" * 64,
        package_digest="3" * 64, operator_schemas=(), mutations=(),
        input_names=("pages", "block_table", "metadata", "delta"),
        output_names=("delta",), toolchain_identity={"device_type": "cpu"},
        admission_runtime_identity={}, inductor_configs={},
    )
    executable = CertifiedTorchExecutable(
        plan=plan, lineage=CertifiedLineage("4" * 64, "5" * 64, "6" * 64),
        manifest=manifest,
        runner=runner or (
            lambda pages, block_table, metadata, delta: delta
        ),
        parameter_names=manifest.input_names, package_path="paged-test-artifact",
        artifact_owner=None, allow_test_artifact=True,
    )
    producer = CertifiedRingDeltaProducer(
        executable=executable, delta_output_name="delta",
    )
    return arena.produce_transition(
        permit=permit, predecessor=root, plan=plan, producer=producer,
        slot=ExecutionSlot("paged-test", {}, {}), inputs={"delta": value},
    )


def test_paged_kv_partial_copy_full_overwrite_and_abort():
    seed = torch.arange(4, dtype=torch.float32)
    arena = PagedKVResidencyArena()
    plan = _plan(
        arena, seed, capacity=8, block_records=4, spare_blocks=2,
        max_delta=4,
    )
    root = arena.bind(
        process_id="p", plan=plan, bundle=_seed(seed), capacity=8,
        block_records=4, spare_blocks=2,
    )
    initial = arena.ownership_census("p")

    permit = _permit(root, plan, digest="full")
    full = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_paged_produced(
            arena, root, plan, permit, torch.tensor([4., 5., 6., 7.]),
        ),
        deterministic_effect_metadata={"kind": "ring"},
    )
    assert full.copied_bytes == 0
    assert full.appended_bytes == 4 * seed.element_size()
    assert len(full.replacement_pages) == 1
    arena.discard_candidate(full.successor)
    assert torch.equal(arena.snapshot_tensor("p"), seed)
    assert arena.ownership_census("p") == initial


def test_paged_audit_returns_chronological_owned_cpu_image():
    seed = torch.tensor([1.0, 2.0, 3.0])
    arena = PagedKVResidencyArena()
    plan = _plan(
        arena, seed, capacity=4, block_records=2, spare_blocks=1,
        max_delta=2,
    )
    root = arena.bind(
        process_id="p", plan=plan, bundle=_seed(seed), capacity=4,
        block_records=2, spare_blocks=1,
    )
    snapshot = arena.audit_logical_state(root)
    assert snapshot["records"].device.type == "cpu"
    torch.testing.assert_close(snapshot["records"], seed)
    assert snapshot["head"] == 3
    assert snapshot["length"] == 3
    assert snapshot["logical_version"] == 0
    snapshot["records"].zero_()
    torch.testing.assert_close(arena.snapshot_tensor("p"), seed)


def test_paged_kv_refuses_sealed_delta_that_did_not_consume_live_pages():
    from tests.test_v4_ring import _produced

    seed = torch.arange(3, dtype=torch.float32)
    arena = PagedKVResidencyArena()
    plan = _plan(
        arena, seed, capacity=8, block_records=4, spare_blocks=2,
        max_delta=1,
    )
    root = arena.bind(
        process_id="p", plan=plan, bundle=_seed(seed), capacity=8,
        block_records=4, spare_blocks=2,
    )
    permit = _permit(root, plan)
    detached = _produced(plan, permit, torch.tensor([9.]))
    with pytest.raises(PagedKVError, match="live predecessor"):
        arena.prepare(
            permit=permit, predecessor=root, plan=plan, produced=detached,
            deterministic_effect_metadata={"kind": "ring"},
        )
    assert not detached.terminal.done
    assert torch.equal(arena.snapshot_tensor("p"), seed)


def test_paged_bound_region_is_one_shot_and_abandon_preserves_root():
    seed = torch.arange(3, dtype=torch.float32)
    arena = PagedKVResidencyArena()
    plan = _plan(arena, seed, capacity=8, block_records=4, spare_blocks=2, max_delta=1)
    root = arena.bind(
        process_id="p", plan=plan, bundle=_seed(seed), capacity=8,
        block_records=4, spare_blocks=2,
    )
    # Build the exact producer used by the legacy helper, then consume the
    # explicit lane bind/submit seam instead of its compatibility wrapper.
    manifest = SealedArtifactManifest(
        raw_export_digest="1" * 64, effect_witness_digest="2" * 64,
        package_digest="3" * 64, operator_schemas=(), mutations=(),
        input_names=("pages", "block_table", "metadata", "delta"),
        output_names=("delta",), toolchain_identity={"device_type": "cpu"},
        admission_runtime_identity={}, inductor_configs={},
    )
    executable = CertifiedTorchExecutable(
        plan=plan, lineage=CertifiedLineage("4" * 64, "5" * 64, "6" * 64),
        manifest=manifest, runner=lambda _p, _b, _m, delta: delta,
        parameter_names=manifest.input_names, package_path="paged-bound-test",
        artifact_owner=None, allow_test_artifact=True,
    )
    producer = CertifiedRingDeltaProducer(executable=executable, delta_output_name="delta")
    permit = _permit(root, plan, digest="bound")
    bound = arena.bind_transition(
        permit=permit, predecessor=root, plan=plan, producer=producer,
        slot=ExecutionSlot("paged-bound", {}, {}), inputs={"delta": torch.tensor([9.])},
    )
    arena.abandon_bound_transition(bound)
    assert arena.snapshot(process_id="p", plan=plan) == root
    with pytest.raises(PagedKVError, match="cannot be abandoned"):
        arena.abandon_bound_transition(bound)

    permit = _permit(root, plan, digest="submit")
    bound = arena.bind_transition(
        permit=permit, predecessor=root, plan=plan, producer=producer,
        slot=ExecutionSlot("paged-bound-submit", {}, {}), inputs={"delta": torch.tensor([9.])},
    )
    produced = arena.submit_bound_transition(bound)
    with pytest.raises(PagedKVError, match="fresh arena binding"):
        arena.submit_bound_transition(bound)
    assert arena.abandon_transition(produced)
    with pytest.raises(PagedKVError, match="not an in-flight execution"):
        arena.abandon_transition(produced)


def test_paged_kv_authority_publication_recycles_old_page_and_stays_bounded():
    seed = torch.arange(4, dtype=torch.float32)
    capacity, block_records, spare_blocks = 8, 4, 2
    arena_probe = PagedKVResidencyArena()
    plan_probe = _plan(
        arena_probe, seed, capacity=capacity, block_records=block_records,
        spare_blocks=spare_blocks, max_delta=4,
    )
    active_bytes = plan_probe.resource_bounds.active_data_bytes
    ledger = DeviceResourceLedger(active_bytes + 64)
    arena = PagedKVResidencyArena(ledger=ledger)
    plan = _plan(
        arena, seed, capacity=capacity, block_records=block_records,
        spare_blocks=spare_blocks, max_delta=4,
    )
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("paged-kv"))
    root = arena.bind(
        process_id=cap.process_id, plan=plan, bundle=_seed(seed),
        capacity=capacity, block_records=block_records,
        spare_blocks=spare_blocks,
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=root, backend=arena,
        administration_token=admin,
    )
    before = arena.ownership_census(cap.process_id)
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root,
        request_id="r1", request_digest="d1",
    )
    candidate = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_paged_produced(
            arena, root, plan, permit, torch.tensor([4., 5., 6., 7.]),
        ),
        deterministic_effect_metadata={"kind": "ring"},
    )
    assert tuple(policy.disposition for policy in candidate.lease_policies) == (
        LeaseDisposition.RETAINED,
    )
    assert isinstance(candidate, PreparedCandidateCustody)
    candidate.lease_policies[0].validate_target(
        candidate.successor.resource_leases[0]
    )
    successor = _publish_ring(
        arena=arena, ledger=ledger, authority=authority, cap=cap,
        publisher=publisher, permit=permit, candidate=candidate,
        effect={"kind": "ring"},
    )
    after = arena.ownership_census(cap.process_id)
    assert torch.equal(
        arena.snapshot_tensor(cap.process_id), torch.arange(8, dtype=torch.float32),
    )
    assert set(before["active_pages"]) - set(after["active_pages"])
    assert set(after["active_pages"]).isdisjoint(after["free_pages"])
    assert (
        set(after["active_pages"]) | set(after["free_pages"])
        == set(range(after["physical_blocks"]))
    )
    assert arena.allocation_counters() == {
        "data_allocations": 2,
        "delta_allocated_bytes": 0,
        "delta_written_bytes": 4 * seed.element_size(),
        "partial_block_copied_bytes": 0,
        "partial_block_copy_launches": 0,
        "payload_write_launches": 1,
        "descriptor_repair_bytes": 0,
        "descriptor_update_bytes": 3 * 8,
        "descriptor_repair_launches": 0,
        "descriptor_update_launches": 3,
        "transition_state_bytes": 4 * seed.element_size() + 3 * 8,
        "transition_state_launches": 4,
        "pending_candidates": 0,
    }
    with pytest.raises(PagedKVError, match="stale"):
        arena.validate_snapshot(root, plan)

    permit2 = authority.begin_v4_attempt(
        cap, expected_root=successor.causal_root,
        request_id="r2", request_digest="d2",
    )
    partial = arena.prepare(
        permit=permit2, predecessor=successor, plan=plan,
        produced=_paged_produced(
            arena, successor, plan, permit2, torch.tensor([8.]),
        ),
        deterministic_effect_metadata={"kind": "ring"},
    )
    assert partial.copied_bytes == block_records * seed.element_size()
    assert partial.descriptor_repair_bytes == 3 * 8
    assert partial.descriptor_update_bytes == 3 * 8
    assert partial.state_movement_bytes == (
        seed.element_size() + block_records * seed.element_size() + 6 * 8
    )
    assert partial.state_movement_launches == 8
    package = _ring_package(
        arena=arena, ledger=ledger, cap=cap, permit=permit2,
        candidate=partial, effect={"kind": "ring"},
    )
    authority.discard_v4_publication(
        cap, package=package, publication_token=publisher, cancelled=True,
    )
    assert torch.equal(
        arena.snapshot_tensor(cap.process_id), torch.arange(8, dtype=torch.float32),
    )
    assert arena.allocation_counters()["data_allocations"] == 2
    assert ledger.inventory()["used_bytes"] == active_bytes
    authority.destroy(cap)
    authority.close()
    sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


@pytest.mark.parametrize("capacity", (128, 512, 2048))
def test_paged_descriptor_repair_scales_with_changed_slots_not_capacity(
    capacity, monkeypatch,
):
    """A discarded candidate leaves only its O(delta) descriptor slots dirty."""
    block_records = 8
    seed = torch.arange(block_records - 1, dtype=torch.float32)
    arena = PagedKVResidencyArena()
    plan = _plan(
        arena, seed, capacity=capacity, block_records=block_records,
        spare_blocks=2, max_delta=1,
    )
    root = arena.bind(
        process_id="p", plan=plan, bundle=_seed(seed), capacity=capacity,
        block_records=block_records, spare_blocks=2,
    )
    original_copy = torch.Tensor.copy_
    descriptor_copy_shapes: list[tuple[int, int]] = []

    def traced_copy(destination, source, *args, **kwargs):
        if destination.dtype is torch.int64 and source.dtype is torch.int64:
            descriptor_copy_shapes.append((destination.numel(), source.numel()))
        return original_copy(destination, source, *args, **kwargs)

    # Account against the actual Tensor operations, not only the backend's
    # counters: an accidental whole-table ``copy_`` would be visible here.
    monkeypatch.setattr(torch.Tensor, "copy_", traced_copy)
    first_permit = _permit(root, plan, digest=f"first-{capacity}")
    first = arena.prepare(
        permit=first_permit, predecessor=root, plan=plan,
        produced=_paged_produced(
            arena, root, plan, first_permit, torch.tensor([99.]),
        ), deterministic_effect_metadata={"kind": "ring"},
    )
    arena.discard_candidate(first.successor)
    second_permit = _permit(root, plan, digest=f"second-{capacity}")
    second = arena.prepare(
        permit=second_permit, predecessor=root, plan=plan,
        produced=_paged_produced(
            arena, root, plan, second_permit, torch.tensor([101.]),
        ), deterministic_effect_metadata={"kind": "ring"},
    )
    # One changed page-table entry plus head and length metadata. This is
    # independent of the number of logical blocks in the configured cache.
    assert second.descriptor_repair_bytes == 3 * 8
    assert second.descriptor_update_bytes == 3 * 8
    assert second.descriptor_repair_launches == 3
    assert second.descriptor_update_launches == 3
    assert second.state_movement_bytes == (
        seed.element_size() + block_records * seed.element_size() + 6 * 8
    )
    assert second.state_movement_launches == 8
    assert descriptor_copy_shapes == [(1, 1)] * 3
    arena.discard_candidate(second.successor)


@pytest.mark.parametrize("block_records", [8, 16, 32])
def test_paged_kv_randomized_wrap_cancel_and_page_ownership(block_records):
    capacity = block_records * 2 + 3
    seed = torch.arange(block_records - 1, dtype=torch.float32)
    spare_blocks = 2
    max_delta = 3
    arena = PagedKVResidencyArena()
    plan = _plan(
        arena, seed, capacity=capacity, block_records=block_records,
        spare_blocks=spare_blocks, max_delta=max_delta,
    )
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle(f"paged-{block_records}"))
    current = arena.bind(
        process_id=cap.process_id, plan=plan, bundle=_seed(seed), capacity=capacity,
        block_records=block_records, spare_blocks=spare_blocks,
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=current, backend=arena,
        administration_token=admin,
    )
    output_ledger = DeviceResourceLedger(1)
    oracle = seed.tolist()
    rng = random.Random(20260901 + block_records)
    for index in range(80):
        count = rng.randint(1, max_delta)
        values = torch.arange(
            1000 + index * max_delta,
            1000 + index * max_delta + count,
            dtype=torch.float32,
        )
        permit = authority.begin_v4_attempt(
            cap, expected_root=current.causal_root,
            request_id=f"r-{index}",
            request_digest=f"d-{block_records}-{index}",
        )
        candidate = arena.prepare(
            permit=permit, predecessor=current, plan=plan,
            produced=_paged_produced(arena, current, plan, permit, values),
            deterministic_effect_metadata={"kind": "ring"},
        )
        package = _ring_package(
            arena=arena, ledger=output_ledger, cap=cap,
            permit=permit, candidate=candidate, effect={"kind": "ring"},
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
        assert torch.equal(
            arena.snapshot_tensor(cap.process_id), torch.tensor(oracle),
        )
        census = arena.ownership_census(cap.process_id)
        active, free = set(census["active_pages"]), set(census["free_pages"])
        assert active.isdisjoint(free)
        assert active | free == set(range(census["physical_blocks"]))
        assert len(free) == spare_blocks
        assert arena.allocation_counters()["data_allocations"] == 2
    authority.destroy(cap)
    authority.close()
    sessions.close()
    assert output_ledger.inventory()["used_bytes"] == 0


def test_paged_prepare_failure_releases_execution_and_pages_for_retry(monkeypatch):
    seed = torch.arange(3, dtype=torch.float32)
    arena = PagedKVResidencyArena()
    plan = _plan(
        arena, seed, capacity=8, block_records=4, spare_blocks=2,
        max_delta=1,
    )
    root = arena.bind(
        process_id="p", plan=plan, bundle=_seed(seed), capacity=8,
        block_records=4, spare_blocks=2,
    )
    initial = arena.ownership_census("p")
    permit = _permit(root, plan)
    produced = _paged_produced(
        arena, root, plan, permit, torch.tensor([9.]),
    )
    original_snapshot = arena._snapshot
    armed = {"value": True}

    def fail_once(*args, **kwargs):
        if armed["value"]:
            armed["value"] = False
            raise RuntimeError("planted paged successor failure")
        return original_snapshot(*args, **kwargs)

    monkeypatch.setattr(arena, "_snapshot", fail_once)
    with pytest.raises(RuntimeError, match="planted paged successor"):
        arena.prepare(
            permit=permit, predecessor=root, plan=plan, produced=produced,
            deterministic_effect_metadata={"kind": "ring"},
        )
    assert produced.terminal.done
    assert arena.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }
    assert arena.ownership_census("p") == initial
    assert torch.equal(arena.snapshot_tensor("p"), seed)

    original_register = arena._register_pending_candidate

    def register_then_fail(**kwargs):
        original_register(**kwargs)
        raise RuntimeError("planted paged registration failure")

    monkeypatch.setattr(arena, "_register_pending_candidate", register_then_fail)
    with pytest.raises(RuntimeError, match="planted paged registration"):
        arena.prepare(
            permit=permit, predecessor=root, plan=plan,
            produced=_paged_produced(
                arena, root, plan, permit, torch.tensor([9.]),
            ),
            deterministic_effect_metadata={"kind": "ring"},
        )
    assert arena.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }
    assert arena.ownership_census("p") == initial
    monkeypatch.setattr(arena, "_register_pending_candidate", original_register)

    retry = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_paged_produced(
            arena, root, plan, permit, torch.tensor([9.]),
        ),
        deterministic_effect_metadata={"kind": "ring"},
    )
    arena.discard_candidate(retry.successor)
    assert arena.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }


def test_paged_producer_failure_releases_execution_after_terminal_safety():
    seed = torch.arange(3, dtype=torch.float32)
    arena = PagedKVResidencyArena()
    plan = _plan(
        arena, seed, capacity=8, block_records=4, spare_blocks=2,
        max_delta=1,
    )
    root = arena.bind(
        process_id="p", plan=plan, bundle=_seed(seed), capacity=8,
        block_records=4, spare_blocks=2,
    )
    permit = _permit(root, plan)
    with pytest.raises(RuntimeError, match="planted paged producer"):
        _paged_produced(
            arena, root, plan, permit, torch.tensor([9.]),
            runner=lambda *_args: (_ for _ in ()).throw(
                RuntimeError("planted paged producer failure")
            ),
        )
    assert arena.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }
    assert torch.equal(arena.snapshot_tensor("p"), seed)


def test_paged_kv_refuses_insufficient_spare_before_any_write():
    seed = torch.arange(3, dtype=torch.float32)
    arena = PagedKVResidencyArena()
    plan = _plan(
        arena, seed, capacity=12, block_records=4, spare_blocks=1,
        max_delta=4,
    )
    root = arena.bind(
        process_id="p", plan=plan, bundle=_seed(seed), capacity=12,
        block_records=4, spare_blocks=1,
    )
    permit = _permit(root, plan)
    # head=3; four rows span logical blocks 0 and 1.
    produced = _paged_produced(
        arena, root, plan, permit, torch.arange(4, dtype=torch.float32),
    )
    with pytest.raises(PagedKVError, match="reserve is exhausted"):
        arena.prepare(
            permit=permit, predecessor=root, plan=plan,
            produced=produced,
            deterministic_effect_metadata={"kind": "ring"},
        )
    assert produced.terminal.done
    assert torch.equal(arena.snapshot_tensor("p"), seed)
    assert arena.allocation_counters()["pending_candidates"] == 0
    assert arena.custody_census() == {
        "pending_candidates": 0, "inflight_executions": 0,
    }


def test_worker_page_slab_is_charged_once_and_reused_across_processes():
    seed = torch.arange(3, dtype=torch.float32)
    capacity, block_records, spare_blocks = 8, 4, 2
    logical_blocks = 2
    blocks_per_process = logical_blocks + spare_blocks
    descriptor_bytes = 2 * (logical_blocks + 2) * 8
    pool_bytes = 2 * blocks_per_process * block_records * seed.element_size()
    ledger = DeviceResourceLedger(pool_bytes + 3 * descriptor_bytes)
    pool = PagedKVBlockPool(
        physical_blocks=2 * blocks_per_process,
        block_records=block_records, tail_shape=(), dtype=seed.dtype,
        device="cpu", ledger=ledger,
    )
    arena = PagedKVResidencyArena(ledger=ledger, pool=pool)
    plan = _plan(
        arena, seed, capacity=capacity, block_records=block_records,
        spare_blocks=spare_blocks, max_delta=3,
    )
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )

    caps = []
    for index in range(2):
        cap = authority.create_process("owner", _bundle(f"shared-{index}"))
        process_seed = seed + index * 100
        snapshot = arena.bind(
            process_id=cap.process_id, plan=plan, bundle=_seed(process_seed),
            capacity=capacity, block_records=block_records,
            spare_blocks=spare_blocks,
        )
        authority.install_v4_binding(
            cap, plan=plan, snapshot=snapshot, backend=arena,
            administration_token=admin,
        )
        caps.append(cap)
    assert torch.equal(arena.snapshot_tensor(caps[0].process_id), seed)
    assert torch.equal(arena.snapshot_tensor(caps[1].process_id), seed + 100)
    assert pool.census() == {
        "physical_blocks": 8, "claimed_blocks": 8, "free_blocks": 0,
        "owners": {caps[0].process_id: 4, caps[1].process_id: 4},
        "data_allocations": 1, "nbytes": pool_bytes,
    }
    assert arena.allocation_counters()["data_allocations"] == 2
    assert ledger.inventory()["used_bytes"] == pool_bytes + 2 * descriptor_bytes

    first_root = authority.v4_binding(caps[0]).snapshot
    permit = authority.begin_v4_attempt(
        caps[0], expected_root=first_root.causal_root,
        request_id="shared-update", request_digest="shared-update-digest",
    )
    candidate = arena.prepare(
        permit=permit, predecessor=first_root, plan=plan,
        produced=_paged_produced(
            arena, first_root, plan, permit, torch.tensor([9.]),
        ),
        deterministic_effect_metadata={"kind": "ring"},
    )
    _publish_ring(
        arena=arena, ledger=ledger, authority=authority, cap=caps[0],
        publisher=publisher, permit=permit, candidate=candidate,
        effect={"kind": "ring"},
    )
    assert torch.equal(
        arena.snapshot_tensor(caps[0].process_id), torch.tensor([0., 1., 2., 9.]),
    )
    assert torch.equal(arena.snapshot_tensor(caps[1].process_id), seed + 100)

    authority.destroy(caps[0])
    assert pool.census()["free_blocks"] == blocks_per_process
    replacement = authority.create_process("owner", _bundle("shared-reuse"))
    snapshot = arena.bind(
        process_id=replacement.process_id, plan=plan, bundle=_seed(seed),
        capacity=capacity, block_records=block_records,
        spare_blocks=spare_blocks,
    )
    authority.install_v4_binding(
        replacement, plan=plan, snapshot=snapshot, backend=arena,
        administration_token=admin,
    )
    assert pool.data_allocations == 1
    assert pool.census()["free_blocks"] == 0

    authority.destroy(caps[1])
    authority.destroy(replacement)
    authority.close()
    sessions.close()
    assert pool.census()["claimed_blocks"] == 0
    assert ledger.inventory()["used_bytes"] == pool_bytes
    pool.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_worker_page_slab_returns_claim_when_descriptor_quota_refuses():
    seed = torch.arange(3, dtype=torch.float32)
    capacity, block_records, spare_blocks = 8, 4, 2
    physical_blocks = 4
    pool_bytes = physical_blocks * block_records * seed.element_size()
    descriptor_bytes = 2 * (2 + 2) * 8
    ledger = DeviceResourceLedger(pool_bytes + descriptor_bytes - 1)
    pool = PagedKVBlockPool(
        physical_blocks=physical_blocks, block_records=block_records,
        tail_shape=(), dtype=seed.dtype, device="cpu", ledger=ledger,
    )
    arena = PagedKVResidencyArena(ledger=ledger, pool=pool)
    plan = _plan(
        arena, seed, capacity=capacity, block_records=block_records,
        spare_blocks=spare_blocks, max_delta=1,
    )
    with pytest.raises(Exception, match="capacity"):
        arena.bind(
            process_id="p", plan=plan, bundle=_seed(seed), capacity=capacity,
            block_records=block_records, spare_blocks=spare_blocks,
        )
    assert pool.census()["claimed_blocks"] == 0
    assert ledger.inventory()["used_bytes"] == pool_bytes
    pool.close()
    assert ledger.inventory()["used_bytes"] == 0
