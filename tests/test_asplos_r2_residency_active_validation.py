from __future__ import annotations

import torch

from scripts.asplos_r2_residency_active_validation import (
    ActiveStorageTrace,
    FRAME_MODELS,
    unique_bytes,
)


class UnusedParameterModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.used = torch.nn.Linear(4, 4, bias=False)
        self.unused = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.used(x)


def test_unused_parameter_plant_reduces_invocation_coverage():
    model = UnusedParameterModel()
    total = unique_bytes(model.parameters())
    with ActiveStorageTrace({"model": model}) as trace:
        model(torch.ones(1, 4))
    active = trace.bytes(trace.active)
    assert 0 < active < total


def test_active_trace_counts_alias_storage_once():
    model = torch.nn.Linear(4, 4, bias=False)
    total = unique_bytes([model.weight, model.weight.view(-1)])
    assert total == model.weight.untyped_storage().nbytes()


def test_trace_excludes_storage_not_in_post_load_immutable_allowset():
    model = UnusedParameterModel()
    allowset = {
        (model.used.weight.untyped_storage().data_ptr(),
         model.used.weight.untyped_storage().nbytes(), str(model.used.weight.device))
    }
    with ActiveStorageTrace({"model": model}, allowset) as trace:
        model(torch.ones(1, 4))
    assert trace.bytes(trace.active) == model.used.weight.untyped_storage().nbytes()
    assert not trace.runtime_created


def test_active_validator_covers_the_entire_frozen_frame():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    frame = json.loads((root / "experiments/asplos_r2_residency_population_frame_v1.json").read_text())
    assert set(FRAME_MODELS) == {row["id"] for row in frame["entries"]}


def test_two_phase_model_plant_exposes_disjoint_active_storages():
    phase_a = torch.nn.Linear(8, 8, bias=False)
    phase_b = torch.nn.Linear(8, 8, bias=False)
    all_tensors = list(phase_a.parameters()) + list(phase_b.parameters())
    allowset = {
        (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes(), str(t.device))
        for t in all_tensors
    }
    with ActiveStorageTrace({"phase_a": phase_a, "phase_b": phase_b}, allowset) as trace:
        value = phase_a(torch.ones(1, 8))
        phase_b(value)
    total = unique_bytes(all_tensors)
    phase_bytes = {name: trace.bytes(keys) for name, keys in trace.by_root.items()}
    assert phase_bytes["phase_a"] == phase_bytes["phase_b"] == total // 2
    # At an HBM budget of 1.5 whole models, whole packing is one while a
    # phase-local policy packs three: the plant is non-vacuously Q2-positive.
    hbm = total + total // 2
    assert hbm // total == 1
    assert hbm // max(phase_bytes.values()) == 3
