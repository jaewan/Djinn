from __future__ import annotations

import json
from pathlib import Path

import torch

from scripts.asplos_r2_residency_census import (
    choose_physical_subset,
    metadata_consistent,
    q2_packing,
    unique_tensor_bytes,
)


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_frame_has_required_breadth_and_no_repo_dominates():
    frame = json.loads((ROOT / "experiments/asplos_r2_residency_population_frame_v1.json").read_text())
    rows = frame["entries"]
    assert len(rows) == 18
    assert len({r["domain"] for r in rows}) >= 6
    counts = {m: sum(r["maintainer"] == m for r in rows) for m in {r["maintainer"] for r in rows}}
    assert max(counts.values()) <= 4
    assert len({r["id"] for r in rows}) == len(rows)


def test_alias_plant_does_not_double_count_one_storage():
    base = torch.arange(20, dtype=torch.float32)
    view = base[2:10]
    assert unique_tensor_bytes([base, view, base]) == base.untyped_storage().nbytes()


def test_checkpoint_undercount_plant_is_detected():
    files = [{"path": "model.safetensors", "size": 1_000_000}]
    assert metadata_consistent(1_000_000, files)
    assert not metadata_consistent(500_000, files)
    assert metadata_consistent(1_000_000, files + [{"path": "model.bin", "size": 1_000_000}]) is None


def test_q2_requires_both_fraction_and_real_packing_gain():
    hbm = 1000
    assert q2_packing(600, 400, hbm)["passes"]  # 1 -> 2 instances
    assert not q2_packing(600, 500, hbm)["passes"]  # active fraction too high
    assert q2_packing(400, 300, hbm)["passes"]  # 2 -> 3 at the inclusive .75 boundary


def test_physical_subset_is_domain_maxima_then_global_smallest():
    rows = [
        {"id": "a1", "domain": "a", "estimated_fp16_immutable_bytes": 9},
        {"id": "a2", "domain": "a", "estimated_fp16_immutable_bytes": 8},
        {"id": "b", "domain": "b", "estimated_fp16_immutable_bytes": 7},
        {"id": "c", "domain": "c", "estimated_fp16_immutable_bytes": 6},
        {"id": "d", "domain": "d", "estimated_fp16_immutable_bytes": 5},
        {"id": "e", "domain": "e", "estimated_fp16_immutable_bytes": 4},
        {"id": "f", "domain": "f", "estimated_fp16_immutable_bytes": 3},
    ]
    assert choose_physical_subset(rows) == ["a1", "b", "c", "d", "e", "f"]


def test_torchvision_task_constructors_resolve_in_pinned_environment():
    import pytest
    models = pytest.importorskip("torchvision.models")

    assert callable(models.detection.maskrcnn_resnet50_fpn_v2)
    assert callable(models.video.swin3d_b)
    assert callable(models.optical_flow.raft_large)
