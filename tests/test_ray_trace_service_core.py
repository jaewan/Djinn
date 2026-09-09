from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
LT = ROOT / "experiments" / "lt"
sys.path.insert(0, str(LT))

from ray_trace_service_core import (  # noqa: E402
    CapacityExceeded,
    ComponentSpec,
    OwnershipError,
    ProgrammableServiceCore,
    RemoteProgramError,
    RequestIdentityConflict,
    StaleGenerationError,
    request_digest,
    _clone_declared_storage_graph,
)


class Clock:
    def __init__(self):
        self.now = 10.0

    def __call__(self):
        return self.now


def spec(name: str, size: int = 6, profile=None) -> ComponentSpec:
    return ComponentSpec(name, "rev-1", hashlib.sha256(name.encode()).hexdigest(),
                         size, profile or {"kind": "base", "latency_ms": 2.0})


def identity(ctx):
    return ctx["inputs"]["x"] + 1


def bad_program(ctx):
    raise ValueError("operation diagnostic")


def mutate_handle(ctx):
    handle = next(iter(ctx["handles"].values()))
    handle.add_(1)
    return handle


def return_input(ctx):
    return ctx["inputs"]["x"]


def mutate_then_raise(ctx):
    next(iter(ctx["handles"].values())).add_(10)
    raise RuntimeError("after mutation")


def mutate_component(ctx):
    ctx["component"].add_(9)
    return 1


def mutate_then_bad_output(ctx):
    next(iter(ctx["handles"].values())).add_(5)
    return object()


def make_disjoint(ctx):
    base = ctx["inputs"]["x"]
    return {"left": base[:2], "right": base[2:]}


PROGRAMS = {b"identity": identity, b"make": identity, b"use": identity,
            b"bad": bad_program, b"x": identity, b"mutate": mutate_handle,
            b"return-input": return_input, b"mutate-raise": mutate_then_raise,
            b"mutate-component": mutate_component,
            b"mutate-bad-output": mutate_then_bad_output,
            b"make-disjoint": make_disjoint}


def core(capacity=12, clock=None, program_loader=None):
    return ProgrammableServiceCore(
        device="cpu", dtype=torch.float32, component_capacity_bytes=capacity,
        clock=clock or Clock(), component_loader=lambda s, d, t: torch.zeros(1),
        program_loader=program_loader or PROGRAMS.__getitem__)


def test_baseline_closure_has_no_djinn_import():
    names = ["ray_trace_service_core.py", "ray_tensor_service.py", "ray_client_facade.py",
             "ray_trace_client_errors.py", "ray_trace_service_server.py"]
    offenders = []
    for name in names:
        tree = ast.parse((LT / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                offenders += [alias.name for alias in node.names
                              if alias.name.split(".")[0] == "djinn"]
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] == "djinn":
                    offenders.append(node.module)
    assert not offenders


def test_cpu_client_facade_does_not_import_torch_or_actor_implementation():
    tree = ast.parse((LT / "ray_client_facade.py").read_text())
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    roots = {name.split(".")[0] for name in imported}
    assert "torch" not in roots
    assert "ray_tensor_service" not in imported


def test_component_identity_covers_profile_and_lru_is_bounded():
    a = spec("a", profile={"kind": "base", "cost": 1})
    changed = spec("a", profile={"kind": "base", "cost": 2})
    assert a.identity != changed.identity
    service = core()
    assert service.ensure_component(a)["loaded"] is True
    assert service.ensure_component(a)["loaded"] is False
    service.ensure_component(spec("b"))
    service.ensure_component(spec("c"))
    snap = service.resource_snapshot()
    assert snap["component_cache_bytes"] <= 12
    assert snap["stats"]["component_loads"] == 3
    assert snap["stats"]["component_hits"] == 1
    assert snap["stats"]["component_evictions"] == 1
    assert [x["component_id"] for x in snap["components"]] == ["b", "c"]


def test_pinned_component_cannot_be_evicted():
    service = core(capacity=6)
    a = spec("a")
    service.ensure_component(a)
    service._components[a.identity].pins = 1
    with pytest.raises(CapacityExceeded, match="in use"):
        service.ensure_component(spec("b"))


def test_exact_request_digest_distinguishes_equal_sum_tensors_and_ttl():
    common = dict(program=b"p", handle_ids=["h"], expected_handle_versions={"h": 0},
                  component_identity=None,
                  keep=False, handle_ttl_s=3.0, receipt_ttl_s=4.0,
                  session_ttl_s=300.0)
    left = request_digest(inputs={"x": torch.tensor([1.0, 2.0])}, **common)
    right = request_digest(inputs={"x": torch.tensor([0.0, 3.0])}, **common)
    changed_ttl = request_digest(inputs={"x": torch.tensor([1.0, 2.0])},
                                 **{**common, "handle_ttl_s": 5.0})
    assert len({left, right, changed_ttl}) == 3
    with pytest.raises(TypeError, match="string keys"):
        request_digest(inputs={1: torch.tensor([1.0])}, **common)
    base = torch.arange(4.0)
    alias_inputs = {"a": base, "b": base.view(2, 2)}
    copy_inputs = {"a": base.clone(), "b": base.clone().view(2, 2)}
    no_handles = {**common, "handle_ids": [], "expected_handle_versions": {}}
    assert request_digest(inputs=alias_inputs, **no_handles) != \
        request_digest(inputs=copy_inputs, **no_handles)
    writable = request_digest(
        inputs={"x": torch.tensor([1.0, 2.0])},
        writable_handle_ids=["h"], **common,
    )
    readonly = request_digest(
        inputs={"x": torch.tensor([1.0, 2.0])},
        writable_handle_ids=[], **common,
    )
    assert writable != readonly


def test_exact_bound_program_executes_and_retained_input_is_isolated():
    service = core()
    generation = service.open_session("s")["generation"]
    source = torch.tensor([4.0])
    made = service.execute(
        session_id="s", generation=generation, request_id="r",
        program_bytes=b"return-input", inputs={"x": source}, keep=True)
    handle = made["handles"]["result"]
    retained = service._handles[handle]["tensor"]
    assert retained.data_ptr() != source.data_ptr()
    source.add_(100)
    assert retained.item() == 4.0


def test_mutable_handle_versions_fence_stale_content_identity():
    service = core()
    generation = service.open_session("s")["generation"]
    made = service.execute(
        session_id="s", generation=generation, request_id="make",
        program_bytes=b"return-input", inputs={"x": torch.tensor([1.0])}, keep=True)
    handle = made["handles"]["result"]
    mutated = service.execute(
        session_id="s", generation=generation, request_id="mutate",
        program_bytes=b"mutate", handle_ids=[handle],
        expected_handle_versions={handle: 0})
    assert mutated["receipt"]["resulting_handle_versions"][handle] == 1
    assert mutated["receipt"]["declared_writable_handles"] == [handle]
    with pytest.raises(StaleGenerationError, match="version 0 stale"):
        service.execute(
            session_id="s", generation=generation, request_id="stale",
            program_bytes=b"mutate", handle_ids=[handle],
            expected_handle_versions={handle: 0})


def test_declared_writable_handles_are_request_bound_and_must_be_submitted():
    service = core()
    generation = service.open_session("s")["generation"]
    made = service.execute(
        session_id="s", generation=generation, request_id="make",
        program_bytes=b"return-input", inputs={"x": torch.tensor([1.0])}, keep=True)
    handle = made["handles"]["result"]
    result = service.execute(
        session_id="s", generation=generation, request_id="write",
        program_bytes=b"mutate", handle_ids=[handle],
        writable_handle_ids=[handle], expected_handle_versions={handle: 0})
    assert result["receipt"]["declared_writable_handles"] == [handle]
    with pytest.raises(StaleGenerationError, match="subset"):
        service.execute(
            session_id="s", generation=generation, request_id="invalid-write-set",
            program_bytes=b"identity", handle_ids=[],
            writable_handle_ids=[handle], expected_handle_versions={})


def test_undeclared_authoritative_write_is_refused_without_publication():
    service = core()
    generation = service.open_session("s")["generation"]
    made = service.execute(
        session_id="s", generation=generation, request_id="make",
        program_bytes=b"return-input", inputs={"x": torch.tensor([1.0])}, keep=True)
    handle = made["handles"]["result"]
    with pytest.raises(RemoteProgramError, match="undeclared authoritative storage"):
        service.execute(
            session_id="s", generation=generation, request_id="undeclared",
            program_bytes=b"mutate", handle_ids=[handle],
            writable_handle_ids=[], expected_handle_versions={handle: 0})
    assert service._handles[handle]["tensor"].item() == 1.0
    assert service._handles[handle]["version"] == 0


def test_direct_storage_clone_preserves_views_and_distinct_storage_partition():
    base = torch.arange(24.0).reshape(4, 6)
    tensors = {
        "base": base, "transpose": base.t(), "offset": base[:, 2:5],
        "equal_copy": base.clone(),
    }
    cloned, unique_bytes, storages = _clone_declared_storage_graph(tensors)
    assert storages == 2
    assert unique_bytes == base.untyped_storage().nbytes() * 2
    assert cloned["base"].untyped_storage()._cdata == cloned["transpose"].untyped_storage()._cdata
    assert cloned["base"].untyped_storage()._cdata == cloned["offset"].untyped_storage()._cdata
    assert cloned["equal_copy"].untyped_storage()._cdata != cloned["base"].untyped_storage()._cdata
    for name in tensors:
        assert torch.equal(cloned[name], tensors[name])
        assert cloned[name].stride() == tensors[name].stride()
        assert cloned[name].storage_offset() == tensors[name].storage_offset()
    cloned["offset"].add_(100)
    assert torch.equal(cloned["base"][:, 2:5], tensors["base"][:, 2:5] + 100)
    assert torch.equal(tensors["base"], base)


def test_handle_mutation_is_atomic_across_program_and_output_failure():
    service = core()
    generation = service.open_session("s")["generation"]
    made = service.execute(
        session_id="s", generation=generation, request_id="make",
        program_bytes=b"return-input", inputs={"x": torch.tensor([1.0])}, keep=True)
    handle = made["handles"]["result"]
    for request_id, program in (("raise", b"mutate-raise"),
                                ("bad-output", b"mutate-bad-output")):
        with pytest.raises(RemoteProgramError):
            service.execute(
                session_id="s", generation=generation, request_id=request_id,
                program_bytes=program, handle_ids=[handle],
                expected_handle_versions={handle: 0}, keep=True)
        assert service._handles[handle]["tensor"].item() == 1.0
        assert service._handles[handle]["version"] == 0


def test_disjoint_views_advance_every_handle_in_changed_storage_group():
    service = core()
    generation = service.open_session("s")["generation"]
    made = service.execute(
        session_id="s", generation=generation, request_id="make-disjoint",
        program_bytes=b"make-disjoint", inputs={"x": torch.arange(4.0)}, keep=True)
    left, right = made["handles"]["left"], made["handles"]["right"]
    assert service._handles[left]["tensor"].untyped_storage().data_ptr() == \
        service._handles[right]["tensor"].untyped_storage().data_ptr()
    service.execute(
        session_id="s", generation=generation, request_id="mutate-left",
        program_bytes=b"mutate", handle_ids=[left],
        expected_handle_versions={left: 0})
    assert service._handles[left]["version"] == 1
    assert service._handles[right]["version"] == 1


def test_validation_guard_restores_and_refuses_component_mutation():
    service = core(capacity=6)
    component_identity = service.ensure_component(spec("a"))["identity"]
    generation = service.open_session("s")["generation"]
    with pytest.raises(RemoteProgramError) as caught:
        service.execute(
            session_id="s", generation=generation, request_id="mutate-component",
            program_bytes=b"mutate-component", component_identity=component_identity)
    assert caught.value.exc_type == "ComponentMutationRefused"
    assert torch.equal(service._components[component_identity].value, torch.zeros(1))


def test_owner_generation_replay_cleanup_and_receipt_observability():
    clock = Clock()
    service = core(clock=clock)
    owner_open = service.open_session("owner", ttl_s=20)
    generation = owner_open["generation"]
    other = service.open_session("other", ttl_s=20)["generation"]
    made = service.execute(
        session_id="owner", generation=generation, request_id="make",
        program_bytes=b"make", inputs={"x": torch.tensor([1.0])},
        keep=True, handle_ttl_s=5, receipt_ttl_s=5)
    handle = made["handles"]["result"]
    assert made["receipt"]["request_id"] == "make"
    assert made["receipt"]["transport_wire_request_bytes"] is None
    with pytest.raises(OwnershipError):
        service.execute(session_id="other", generation=other, request_id="steal",
                        program_bytes=b"use", handle_ids=[handle],
                        expected_handle_versions={handle: 0})

    replay = service.execute(
        session_id="owner", generation=generation, request_id="make",
        program_bytes=b"make", inputs={"x": torch.tensor([1.0])},
        keep=True, handle_ttl_s=5, receipt_ttl_s=5)
    assert replay == made
    assert service.resource_snapshot()["stats"]["programs"] == 1
    with pytest.raises(RequestIdentityConflict):
        service.execute(
            session_id="owner", generation=generation, request_id="make",
            program_bytes=b"make", inputs={"x": torch.tensor([2.0])},
            keep=True, handle_ttl_s=5, receipt_ttl_s=5)

    newer = service.open_session(
        "owner", ttl_s=20, adoption_token=owner_open["adoption_token"])["generation"]
    with pytest.raises(StaleGenerationError):
        service.close_session("owner", generation)
    assert newer == generation + 1
    clock.now += 6
    swept = service.sweep_expired()
    assert swept["handles"] == 1
    assert service.resource_snapshot()["stats"]["expired_handles"] == 1


def test_expired_session_is_swept_without_access_and_errors_keep_identity():
    clock = Clock()
    service = core(clock=clock)
    generation = service.open_session("s", ttl_s=1)["generation"]
    clock.now += 2
    assert service.sweep_expired()["sessions"] == 1
    with pytest.raises(OwnershipError):
        service.execute(session_id="s", generation=generation, request_id="late",
                        program_bytes=b"x", inputs={"x": 1})

    generation = service.open_session("fresh")["generation"]
    with pytest.raises(RemoteProgramError) as caught:
        service.execute(session_id="fresh", generation=generation, request_id="bad",
                        program_bytes=b"bad")
    assert caught.value.exc_type == "ValueError"
    assert caught.value.remote_message == "operation diagnostic"


def test_resource_and_traffic_endpoint_has_both_directions_and_unknown_wire():
    service = core()
    generation = service.open_session("s")["generation"]
    out = service.execute(session_id="s", generation=generation, request_id="r",
                          program_bytes=b"identity",
                          inputs={"x": torch.ones(2)})
    snap = service.resource_snapshot()
    assert out["receipt"]["logical_request_bytes"] > 0
    assert out["receipt"]["logical_reply_bytes"] > 0
    assert snap["stats"]["logical_request_bytes"] > 0
    assert snap["stats"]["logical_reply_bytes"] > 0
    assert snap["stats"]["transport_wire_request_bytes"] is None
    assert snap["stats"]["transport_wire_reply_bytes"] is None
    assert set(snap["hbm"]) == {"allocated_bytes", "reserved_bytes",
                                "device_total_bytes", "peak_allocated_bytes",
                                "peak_reserved_bytes"}
