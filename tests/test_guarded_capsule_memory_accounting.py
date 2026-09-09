"""Non-vacuity plants for frozen guarded-capsule memory accounting."""

from __future__ import annotations

import os
import sys
import types

import pytest
import torch

from djinn.server.guarded_semantic_capsule import GuardedSemanticCapsule
from scripts.asplos_guarded_capsule_mutable_memory import (
    TensorBinding,
    audit_native_effects,
    capsule_accounting,
    characterize_frozen_resnet18_closure,
    cuda_snapshot,
    derived_layout_bindings,
    exact_write_closure,
    isolated_resnet_environment,
    storage_inventory,
    torchvision_resnet18_availability,
    unexplained_residual,
)


class TinyStateful(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = torch.nn.Linear(4, 4, bias=False)
        self.frozen.weight.requires_grad_(False)
        self.bn = torch.nn.BatchNorm1d(4)
        for parameter in self.bn.parameters():
            parameter.requires_grad_(False)
        self.head = torch.nn.Linear(4, 2, bias=False)

    def forward(self, value):
        return self.head(self.bn(self.frozen(value)))


def stateful_body(module, state, value, target):
    module.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(module(value), target)
    loss.backward()
    with torch.no_grad():
        module.head.weight.add_(module.head.weight.grad, alpha=-0.01)
        state["view"].add_(1)
    return loss.detach()


def output_body(module, state, value):
    del state
    return module(value)


def test_unique_storage_distinguishes_aliases_from_equal_distinct_tensors():
    base = torch.arange(8.0)
    alias = base[2:6]
    equal_but_distinct = alias.clone()
    inventory = storage_inventory([
        TensorBinding("base", "persistent", base),
        TensorBinding("alias", "persistent", alias),
        TensorBinding("equal", "persistent", equal_but_distinct),
    ])
    assert inventory["unique_storage_count"] == 2
    assert inventory["unique_storage_bytes"] == 8 * 4 + 4 * 4
    assert sorted(len(row["names"]) for row in inventory["storages"]) == [1, 2]


def test_parameter_and_grad_are_distinct_categories_and_storages():
    layer = torch.nn.Linear(4, 2, bias=False)
    layer(torch.ones(1, 4)).sum().backward()
    inventory = storage_inventory([
        TensorBinding("parameter:weight", "parameter", layer.weight),
        TensorBinding("grad:weight", "active_grad", layer.weight.grad),
    ])
    assert inventory["unique_storage_count"] == 2
    assert inventory["category_unique_bytes"]["parameter"] == 32
    assert inventory["category_unique_bytes"]["active_grad"] == 32


def test_capsule_accounts_slots_persistent_aliases_replay_and_return_separately():
    module = torch.nn.Linear(4, 2, bias=False)
    base = torch.arange(8.0)
    capsule = GuardedSemanticCapsule(
        module=module, persistent_state={"base": base, "view": base[2:6]},
        body=output_body, example_inputs=(torch.ones(1, 4),),
        certified_no_external_effects=True,
    )
    output, _ = capsule.execute(torch.ones(1, 4), request_id="accounting")
    report = capsule_accounting(capsule, returned_output=output)
    categories = report["inventory"]["category_unique_bytes"]
    assert categories["active_parameter"] == module.weight.untyped_storage().nbytes()
    assert categories["inactive_parameter"] == module.weight.untyped_storage().nbytes()
    assert categories["active_persistent"] == 32
    assert categories["inactive_persistent"] == 32
    assert categories["replay_output"] == output.untyped_storage().nbytes()
    assert categories["returned_output"] == output.untyped_storage().nbytes()
    replay_storage = capsule._receipts["accounting"][2].untyped_storage()._cdata
    assert replay_storage != output.untyped_storage()._cdata


def test_exact_write_closure_includes_bn_buffer_missed_by_requires_grad():
    torch.manual_seed(7)
    module = TinyStateful()
    base = torch.zeros(8)
    inputs = (torch.randn(4, 4), torch.tensor([0, 1, 0, 1]))
    persistent = {"base": base, "view": base[2:6]}
    _, operations, changed = audit_native_effects(
        module, persistent, stateful_body, inputs,
    )
    closure = exact_write_closure(
        module, persistent, operations, changed_logical_state=changed,
    )
    assert closure["exact"] is True
    assert "parameter:head.weight" in closure["logical_writes"]
    assert any(name.startswith("buffer:bn.") for name in closure["logical_writes"])
    assert "state:view" in closure["logical_writes"]
    assert "parameter:frozen.weight" not in closure["logical_writes"]
    assert "buffer:bn.running_mean" in closure["byte_oracle_only_writes"]
    assert 0 < closure["D_bytes"] < closure["S_bytes"]
    candidate = characterize_frozen_resnet18_closure(module, operations, changed)
    assert candidate["requires_grad_rule_misses_write"] is True
    assert candidate["consequential_buffer_writes"]


def test_inactive_gradient_category_is_empty_after_successful_commit():
    module = TinyStateful()
    module.bn.eval()
    base = torch.zeros(8)
    inputs = (torch.randn(4, 4), torch.tensor([0, 1, 0, 1]))
    capsule = GuardedSemanticCapsule(
        module=module, persistent_state={"base": base, "view": base[2:6]},
        body=stateful_body, example_inputs=inputs,
        certified_no_external_effects=True,
    )
    capsule.execute(*inputs, request_id="grad-accounting-1")
    capsule.execute(*inputs, request_id="grad-accounting-2")
    categories = capsule_accounting(capsule)["inventory"]["category_unique_bytes"]
    assert categories["active_grad"] > 0
    assert categories.get("inactive_grad", 0) == 0


def test_same_commit_ablation_retains_inactive_gradient_scratch():
    module = TinyStateful()
    module.bn.eval()
    base = torch.zeros(8)
    inputs = (torch.randn(4, 4), torch.tensor([0, 1, 0, 1]))
    capsule = GuardedSemanticCapsule(
        module=module, persistent_state={"base": base, "view": base[2:6]},
        body=stateful_body, example_inputs=inputs,
        certified_no_external_effects=True,
        retain_inactive_gradients_for_ablation=True,
    )
    capsule.execute(*inputs, request_id="retain-grad-ablation-1")
    _, receipt = capsule.execute(*inputs, request_id="retain-grad-ablation-2")
    categories = capsule_accounting(capsule)["inventory"]["category_unique_bytes"]
    assert categories["active_grad"] > 0
    assert categories["inactive_grad"] > 0
    assert receipt.versions_after == capsule.versions


def test_inactive_gradient_ablation_flag_is_exact_bool():
    with pytest.raises(ValueError, match="must be a bool"):
        GuardedSemanticCapsule(
            module=TinyStateful(), persistent_state={}, body=stateful_body,
            example_inputs=(torch.randn(4, 4), torch.tensor([0, 1, 0, 1])),
            certified_no_external_effects=True,
            retain_inactive_gradients_for_ablation=1,
        )


def test_lstm_flat_weight_layout_is_observable_and_aliases_parameters():
    module = torch.nn.LSTM(3, 4)
    derived, notes = derived_layout_bindings(module)
    assert derived
    combined = storage_inventory(
        [TensorBinding(f"parameter:{n}", "parameter", p) for n, p in module.named_parameters()]
        + derived
    )
    assert combined["category_unique_bytes"]["derived_rnn_flat_weight_alias"] > 0
    assert combined["unique_storage_bytes"] == combined["category_unique_bytes"]["parameter"]
    assert any("_flat_weights" in note for note in notes)


def test_allocator_residual_and_cpu_cuda_snapshot_are_explicit():
    residual = unexplained_residual(
        allocated_now=1_000, allocated_baseline=100, accounted_incremental=850,
    )
    assert residual["unexplained_residual"] == 50
    assert residual["absolute_fraction_of_allocated"] == 0.05
    snapshot = cuda_snapshot("cpu")
    assert snapshot == {"available": False, "reason": "CUDA unavailable"}


def test_cuda_and_nvml_snapshot_fields_are_not_vacuous(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 101)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 202)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 303)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 404)
    fake = types.SimpleNamespace(
        nvmlInit=lambda: None, nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda index: f"gpu-{index}",
        nvmlDeviceGetMemoryInfo=lambda handle: types.SimpleNamespace(total=1000, used=600),
        nvmlDeviceGetComputeRunningProcesses=lambda handle: [
            types.SimpleNamespace(pid=os.getpid(), usedGpuMemory=123),
            types.SimpleNamespace(pid=os.getpid() + 1, usedGpuMemory=456),
        ],
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    snapshot = cuda_snapshot("cuda:0", phase="after_boundary")
    assert snapshot["phase"] == "after_boundary"
    assert [snapshot[key] for key in (
        "allocated", "max_allocated", "reserved", "max_reserved",
    )] == [101, 202, 303, 404]
    assert snapshot["nvml"] == {
        "available": True, "device_index": 0,
        "device_total": 1000, "device_used": 600, "process_used": 123,
    }


def test_resnet18_availability_is_total_even_when_dependency_is_absent():
    result = torchvision_resnet18_availability()
    assert "torchvision_available" in result
    assert "pretrained_weights_cached" in result
    if result["torchvision_available"]:
        assert "torchvision_version" in result
        assert "checkpoint" in result
    else:
        assert result["pretrained_weights_cached"] is False
    isolated = isolated_resnet_environment()
    assert isinstance(isolated["python_exists"], bool)
    assert isinstance(isolated["expected_distribution_present"], bool)
    assert isinstance(isolated["torchvision_distributions"], list)
