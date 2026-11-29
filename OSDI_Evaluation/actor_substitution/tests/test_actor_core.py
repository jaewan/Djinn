from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from OSDI_Evaluation.actor_substitution.actor_core import ActorCore
from OSDI_Evaluation.actor_substitution.contract import BackendFailure


def seed(core):
    authority = core.open("A")
    w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    shared, capability = core.publish_shared("A", w, authority=authority)
    return authority, w, shared, capability


def test_live_aliases_base_release_relocation_and_shared_survivor():
    core = ActorCore()
    a, w, _, capability = seed(core)
    b = core.open("B")
    shared = core.attach("B", capability, authority=b)
    x = core.private_clone("B", shared, authority=b)
    v = core.view("B", x, "transpose", authority=b)
    row = core.view("B", x, "row_slice", 1, 3, authority=b)
    u = core.view("B", row, "transpose", authority=b)
    core.release("B", row, authority=b)
    snapshot = core.observe("B", v, authority=b)
    core.mutate("B", [(x, 1)], authority=b)
    assert torch.equal(core.observe("B", v, authority=b), w.t() + 1)
    assert torch.equal(core.observe("B", u, authority=b), w[1:3].t() + 1)
    core.release("B", x, authority=b)
    result = core.park("B", authority=b)
    assert len(result["blocked"]) == 1
    assert core.metadata("B", u, authority=b)["parked"]
    core.mutate("B", [(v, 1), (u, 2)], authority=b)
    expected = w + 2
    expected[1:3].add_(2)
    assert torch.equal(core.observe("B", v, authority=b), expected.t())
    assert torch.equal(snapshot, w.t())
    geometry = core.metadata("B", u, authority=b)
    assert (geometry["shape"], geometry["stride"], geometry["offset"]) == ([4, 2], [1, 4], 4)
    assert core.inventory()["staging_copy_bytes"] == 128
    core.close("A", authority=a)
    core.park("B", authority=b)
    assert core.metadata("B", shared, authority=b)["parked"]
    assert torch.equal(core.observe("B", shared, authority=b), w)
    core.close("B", authority=b)
    assert core.inventory()["unique_backing_bytes"] == 0


def test_restore_then_tentative_failure_preserves_values_versions_and_unrelated_park():
    core = ActorCore()
    a, w, shared, _ = seed(core)
    x = core.private_clone("A", shared, authority=a)
    y = core.private_clone("A", shared, authority=a)
    v = core.view("A", x, "transpose", authority=a)
    core.park("A", authority=a)
    seen = []
    core.hook = lambda point, **metadata: seen.append(point)
    with pytest.raises(BackendFailure, match="InjectedAfterWrite"):
        core.mutate("A", [(v, 2)], authority=a, fault="after_write")
    assert seen == ["after_write"]
    assert not core.metadata("A", x, authority=a)["parked"]
    assert core.metadata("A", y, authority=a)["parked"]
    assert core.metadata("A", x, authority=a)["version"] == 0
    evidence = core.fault_evidence()
    assert evidence["fault_id"]
    order = {event["name"]: event["t_ns"] for event in evidence["events"]}
    assert order["tentative_write"] < order["fault_injected"] < order["completion_known"]
    assert torch.equal(core.observe("A", x, authority=a), w)
    core.mutate("A", [(v, 2)], authority=a)
    assert torch.equal(core.observe("A", x, authority=a), w + 2)
    assert core.metadata("A", v, authority=a)["version"] == 1


def test_backend_rejects_shared_and_stale_tokens_and_reopened_authority():
    core = ActorCore()
    a, _, shared, _ = seed(core)
    with pytest.raises(BackendFailure, match="SharedWriteRefused"):
        core.mutate("A", [(shared, 1)], authority=a)
    x = core.private_clone("A", shared, authority=a)
    core.mutate("A", [(x, 1)], authority=a)
    with pytest.raises(BackendFailure, match="StaleVersion"):
        core.mutate("A", [(x, 1)], authority=a, expected_versions={x: 0})
    core.close("A", authority=a)
    core.open("A")
    with pytest.raises(BackendFailure, match="OwnerRevoked"):
        core.mutate("A", [(x, 1)], authority=a)


def test_exception_after_actual_copy_still_joins_before_custody_release():
    core = ActorCore()
    a, _, shared, _ = seed(core)
    x = core.private_clone("A", shared, authority=a)
    calls = []
    core._join_device = lambda: calls.append("join")
    with pytest.raises(BackendFailure, match="InjectedAfterWrite"):
        core.mutate("A", [(x, 2)], authority=a, fault="after_write")
    assert calls == ["join"]
    events = core.events()
    assert events[-2]["name"] == "completion_known"
    assert events[-1]["name"] == "custody_released"
    assert core.inventory()["staging_bytes"] == 0


def test_unknown_join_keeps_real_context_and_forbids_execution_safety_only():
    core = ActorCore()
    a, _, shared, _ = seed(core)
    x = core.private_clone("A", shared, authority=a)

    def unknown():
        raise RuntimeError("injected unknown completion; not device recovery")

    core._join_device = unknown
    with pytest.raises(BackendFailure, match="CompletionUnknown"):
        core.mutate("A", [(x, 1)], authority=a)
    assert core.quarantined and core.active_request.references
    assert core.inventory()["staging_bytes"] == 64
    with pytest.raises(BackendFailure, match="WorkerQuarantined"):
        core.close("A", authority=a)


def test_control_import_closure_has_no_djinn_imports():
    root = Path(__file__).resolve().parents[1]
    for name in ("actor_core.py", "actor_endpoint.py", "adapters/actor.py"):
        tree = ast.parse((root / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "djinn" for alias in node.names)
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "djinn"


def test_shared_capability_preserves_published_geometry_after_base_release():
    core = ActorCore()
    a, w, shared, capability = seed(core)
    core.view("A", shared, "transpose", authority=a)
    core.release("A", shared, authority=a)
    b = core.open("B")
    attached = core.attach("B", capability, authority=b)
    assert torch.equal(core.observe("B", attached, authority=b), w)
    assert core.metadata("B", attached, authority=b)["stride"] == [4, 1]
