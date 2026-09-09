"""Focused runner controls; real payload discrimination belongs to the reader."""
from copy import deepcopy

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.response_attribution import protocol, run


def test_complete_small_round_uses_original_format_after_span(tmp_path):
    value = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    row = run.roundtrip(value, {"session_id": "test"}, name="warmup", out=tmp_path,
                       host_limit_bytes=4*1024**3)
    assert row["returned"] == {"metrics": {"session_id": "test"}, "status": "success", "message": None}
    decoded = torch.load(tmp_path / row["tensor_file"], weights_only=True)
    assert torch.equal(value, decoded)
    assert row["input_storage_pointer"] != row["output_storage_pointer"]
    assert all(event["end_ns"] < row["evidence_started_ns"] <= row["evidence_completed_ns"]
               for event in row["events"])
    assert len(row["events"]) == 6
    assert len(row["sources"]) == len(row["restoration"]) == 5
    assert all(entry["exact_original_restored"] for entry in row["restoration"])


@pytest.mark.parametrize("key,value", [("cuda_initialized", True), ("rss_bytes", 0),
    ("peak_rss_bytes", 4097), ("rss_bytes", 2049)])
def test_resource_gate_fails_closed(key, value):
    row = {"rss_bytes": 1024, "peak_rss_bytes": 2048, "cuda_initialized": False}
    row[key] = value
    with pytest.raises(RuntimeError):
        run.check_resources(row, 4096)


def test_components_refuse_visible_gpu_before_output(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="CPU-only"):
        run.acquire({}, tmp_path / "capture")
    assert not (tmp_path / "capture").exists()


def test_spec_binds_actual_input_without_loading_tensor():
    # Small fixtures are intentionally not accepted as actual250-MiB captures.
    root = run.support.REPO / "artifacts/resubmission/20260909_r9ag_actual_djinn_pilot_v1"
    spec = protocol.make_spec(root)
    assert spec["input"]["payload_bytes"] == 262144000
    changed = deepcopy(spec)
    changed["input"]["shape"] = [1, 3, 8]
    with pytest.raises(ValueError):
        protocol.validate(changed)
