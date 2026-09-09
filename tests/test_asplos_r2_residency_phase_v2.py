from __future__ import annotations

import torch

from scripts.asplos_r2_residency_phase_v2 import (
    evaluate_frontier,
    public_phase_frontier,
    storage_bytes,
)


class SequentialPhases(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(8, 8, bias=False)
        self.decoder = torch.nn.Linear(8, 8, bias=False)

    def forward(self, value):
        return self.decoder(self.encoder(value))


class DominantWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.small = torch.nn.Linear(1, 1, bias=False)
        self.body = SequentialPhases()

    def forward(self, value):
        return self.body(value) + self.small(value[:, :1]).expand(-1, 8)


def test_single_root_finds_public_encoder_decoder_frontier():
    model = SequentialPhases()
    frontier = public_phase_frontier({"model": model})
    assert frontier.names == ["model.decoder", "model.encoder"]
    result = evaluate_frontier(frontier, [lambda: model(torch.ones(1, 8))] * 3, hbm_bytes=800)
    assert result["phase_valid"]
    assert result["q2_passes"]


def test_dominant_wrapper_descends_without_losing_small_overhead():
    model = DominantWrapper()
    frontier = public_phase_frontier({"model": model})
    assert frontier.names == ["model.body.decoder", "model.body.encoder"]
    assert storage_bytes(frontier.always_resident) == model.small.weight.untyped_storage().nbytes()
    result = evaluate_frontier(frontier, [lambda: model(torch.ones(1, 8))], hbm_bytes=800)
    assert result["storage_partition_exact"]


def test_monolithic_module_is_q2_false_not_unavailable():
    model = torch.nn.Linear(8, 8, bias=False)
    frontier = public_phase_frontier({"model": model})
    result = evaluate_frontier(frontier, [lambda: model(torch.ones(1, 8))], hbm_bytes=800)
    assert frontier.names == []
    assert result["phase_valid"] is False
    assert result["q2_passes"] is False


class CallbackPhase(torch.nn.Module):
    def __init__(self, callback=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.eye(8))
        # Keep the callback outside Module registration so the two public roots
        # remain storage-disjoint while one executes inside the other.
        object.__setattr__(self, "callback", callback)

    def forward(self, value):
        if self.callback is not None:
            value = self.callback(value)
        return value @ self.weight


def test_temporal_overlap_plant_invalidates_frontier():
    inner = CallbackPhase()
    outer = CallbackPhase(callback=inner)
    frontier = public_phase_frontier({"outer": outer, "inner": inner})
    result = evaluate_frontier(frontier, [lambda: outer(torch.ones(1, 8))], hbm_bytes=800)
    assert result["temporal_validation"][0]["candidate_intervals_nonoverlapping"] is False
    assert result["phase_valid"] is False


def test_pipeline_roots_use_same_public_component_rule():
    roots = {
        "text": torch.nn.Linear(8, 8, bias=False),
        "image": torch.nn.Linear(8, 8, bias=False),
    }
    frontier = public_phase_frontier(roots)
    result = evaluate_frontier(
        frontier,
        [lambda: roots["image"](roots["text"](torch.ones(1, 8)))],
        hbm_bytes=800,
    )
    assert frontier.names == ["image", "text"]
    assert result["phase_valid"]
