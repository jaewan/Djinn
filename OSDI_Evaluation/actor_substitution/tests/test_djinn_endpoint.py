"""Positive and fault controls on the actual production process endpoint."""
from pathlib import Path
import os

import pytest
import torch

from OSDI_Evaluation.actor_substitution.adapters.djinn import DjinnAdapter
from OSDI_Evaluation.actor_substitution.contract import BackendFailure
from OSDI_Evaluation.actor_substitution.oracle import tensor_record
from OSDI_Evaluation.actor_substitution.validate import validate_probe


@pytest.fixture
def adapter(tmp_path):
    path = Path(os.environ.get("DJINN_STUDY_TEST_OUTPUT", str(tmp_path)))
    value = DjinnAdapter(work_dir=path)
    try:
        yield value
    finally:
        value.shutdown()


def setup_pair(adapter):
    value = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    adapter.open("A")
    shared, capability = adapter.publish_shared("A", value)
    adapter.open("B")
    attached = adapter.attach("B", capability)
    return value, shared, attached


def test_cross_call_aliases_base_release_and_move(adapter):
    before = adapter.runtime_evidence("before_history")
    value, shared, attached = setup_pair(adapter)
    x = adapter.private_clone("B", attached)
    v = adapter.view("B", x, "transpose")
    row = adapter.view("B", x, "row_slice", 1, 3)
    u = adapter.view("B", row, "transpose")
    adapter.release("B", row)
    snapshot = adapter.observe("B", v)
    adapter.mutate("B", [(x, 1)])
    assert torch.equal(adapter.observe("B", u), value[1:3].t() + 1)
    adapter.release("B", x)
    adapter.park("B")
    assert adapter.metadata("B", u)["parked"]
    adapter.mutate("B", [(v, 1)])
    assert torch.equal(adapter.observe("B", u), value[1:3].t() + 2)
    adapter.mutate("B", [(u, 2)])
    expected = value.clone() + 2
    expected[1:3] += 2
    assert torch.equal(adapter.observe("B", v), expected.t())
    assert torch.equal(snapshot, value.t())
    assert adapter.metadata("B", u)["offset"] == 4
    assert torch.equal(adapter.observe("A", shared), value)
    adapter.close("A")
    assert torch.equal(adapter.observe("B", attached), value)
    adapter.close("B")
    assert all(adapter.inventory()[key] == 0 for key in
               ("owners", "handles", "backings", "parked_bytes", "pending_response_bytes"))
    after = adapter.runtime_evidence("after_history")
    assert set(before) == set(after) == {"driver", "worker", "supervisor"}
    assert len({row["pid"] for row in after.values()}) == 3
    for row in after.values():
        assert not row["wrong_checkout"] and not row["cuda_initialized"]
        assert row["dependencies"]["torch"]["version"]
    assert "djinn.server.remote_tensor_runtime" in after["worker"]["module_origins"]
    assert "djinn.server.worker_supervisor" in after["supervisor"]["module_origins"]


def test_restore_tentative_write_rollback_stale_and_shared_refusal(adapter):
    value, shared, attached = setup_pair(adapter)
    x = adapter.private_clone("B", attached)
    v = adapter.view("B", x, "transpose")
    y = adapter.private_clone("B", attached)
    version = adapter.metadata("B", x)["version"]
    adapter.park("B")
    with pytest.raises(BackendFailure) as failed:
        adapter.mutate("B", [(v, 2)], fault="after_write")
    assert failed.value.category == "known_uncommitted"
    evidence = adapter.fault_evidence()
    names = [row["name"] for row in evidence["events"]]
    # Restore has its own earlier fence. The failed tentative write must also
    # have a subsequent actual completion join, independently of its outcome.
    issued = names.index("work_issued")
    written = names.index("tentative_write")
    injected = names.index("fault_injected")
    completed = names.index("completion_known", injected)
    assert issued < written < injected < completed
    assert evidence["events"][injected]["fault_id"] == evidence["fault_id"]
    assert adapter.metadata("B", x)["version"] == version
    assert not adapter.metadata("B", v)["parked"]
    assert adapter.metadata("B", y)["parked"]
    assert torch.equal(adapter.observe("B", x), value)
    adapter.mutate("B", [(v, 2)])
    assert torch.equal(adapter.observe("B", x), value + 2)
    stale = adapter.stale_mutation("B", x, version)
    assert stale["outcome"] == "known_uncommitted"
    assert stale["raw_backend_outcome"]["error"] == "stale operator group base versions"
    assert torch.equal(adapter.observe("B", x), value + 2)
    with pytest.raises(BackendFailure) as shared_error:
        adapter.mutate("B", [(attached, 1)])
    assert shared_error.value.category == "known_uncommitted"
    assert "immutable" in shared_error.value.detail
    assert torch.equal(adapter.observe("A", shared), value)
    adapter.close("A")
    adapter.close("B")


def test_close_after_tentative_write_keeps_real_custody(adapter):
    value, _, attached = setup_pair(adapter)
    x = adapter.private_clone("B", attached)
    report = adapter.close_during_mutation("B", x)
    validate_probe({"op": "close_during_mutation"}, report)
    assert report["raw_backend_outcome"]["commit_state"] == "uncommitted"
    adapter.close("A")
    assert adapter.inventory()["backings"] == 0


@pytest.mark.parametrize("abandon", [False, True])
def test_actual_supervisor_response_survives_close_and_drains(adapter, abandon):
    value, shared, attached = setup_pair(adapter)
    report = adapter.delivery_during_close("A", shared, abandon=abandon)
    if report["delivered"] is not None:
        report["delivered"] = tensor_record(report["delivered"])
    validate_probe({"op": "delivery_during_close", "abandon": abandon}, report,
                   tensor_record(value))
    assert report["pre_release"]["cleanup_terminal"]
    assert report["response_charged_after_close_while_paused"] > 0
    assert torch.equal(adapter.observe("B", attached), value)
    adapter.close("B")
    assert adapter.inventory()["pending_response_bytes"] == 0
