"""CPU-only synthetic metadata and format controls; no model payload loading."""
import json
from pathlib import Path
import struct

import pytest

from OSDI_Evaluation.resubmission_replay.model_readiness import readiness as r


def tensor_file(path, tensors=None, trailer=None):
    tensors = tensors or {"weight": {"dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]}}
    raw = json.dumps(tensors).encode()
    payload_length = max(v["data_offsets"][1] for k, v in tensors.items() if k != "__metadata__")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + (b"\0"*payload_length if trailer is None else trailer))


@pytest.fixture
def cache(tmp_path):
    model = tmp_path/"hub/models--gpt2"
    snap = model/"snapshots"/("a"*40)
    snap.mkdir(parents=True)
    blobs = model/"blobs"
    blobs.mkdir()
    (snap/"config.json").write_text('{"model_type":"gpt2"}')
    (snap/"tokenizer.json").write_text('{"version":"1.0"}')
    tensor_file(blobs/"weights")
    (snap/"model.safetensors").symlink_to(blobs/"weights")
    return snap


def test_complete_safetensors_inputs(cache):
    value = r.inspect_snapshot(cache)
    assert value["checkpoint_inputs_materialized"]
    assert not value["correctness_qualified"]
    assert not value["original_submitted_revision_recovered"]
    route = next(x for x in value["weight_routes"] if x["available"])
    assert route["tensor_bytes"] == 12 and route["tensor_numel"] == 6
    assert not route["payload_read"] and not route["payload_digest_verified"]


def test_header_reads_stop_before_payload(cache, monkeypatch):
    path = (cache/"model.safetensors").resolve()
    original_open = Path.open
    reads = []

    class Wrapped:
        def __init__(self, f):
            self.f = f
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.f.close()
        def read(self, length=-1):
            assert length > 0
            start = self.f.tell()
            data = self.f.read(length)
            reads.append((start, len(data)))
            return data

    def opening(p, *args, **kwargs):
        value = original_open(p, *args, **kwargs)
        return Wrapped(value) if p == path else value

    monkeypatch.setattr(Path, "open", opening)
    value = r.safetensors_header(path)
    assert len(reads) == 2
    assert sum(length for _, length in reads) == value["header_bytes_read"] < path.stat().st_size


@pytest.mark.parametrize("missing", ["config.json", "tokenizer.json", "model.safetensors"])
def test_missing_input_never_qualifies(cache, missing):
    (cache/missing).unlink()
    assert not r.inspect_snapshot(cache)["checkpoint_inputs_materialized"]


def test_dangling_blob_refuses(cache):
    (cache/"model.safetensors").resolve().unlink()
    route = r.weight_route(cache, "model.safetensors")
    assert not route["available"] and "missing/dangling" in route["reason"]


def test_available_route_survives_missing_alternative(cache):
    (cache/"pytorch_model.bin.index.json").write_text(json.dumps({"weight_map": {"weight": "missing.bin"}}))
    value = r.inspect_snapshot(cache)
    assert value["checkpoint_inputs_materialized"]
    assert not value["weight_routes"][2]["available"]


@pytest.mark.parametrize("bad_name", ["../outside.bin", "/tmp/outside.bin", ""])
def test_escaping_weight_members_refuse(cache, bad_name):
    (cache/"pytorch_model.bin.index.json").write_text(json.dumps({"weight_map": {"weight": bad_name}}))
    assert not r.weight_route(cache, "pytorch_model.bin.index.json")["available"]


def test_symlink_outside_model_cache_refuses(cache, tmp_path):
    outside = tmp_path/"outside.safetensors"
    tensor_file(outside)
    (cache/"model.safetensors").unlink()
    (cache/"model.safetensors").symlink_to(outside)
    assert not r.weight_route(cache, "model.safetensors")["available"]


@pytest.mark.parametrize("mutation", ["empty", "bad_shape", "wrong_extent", "overlap", "short_payload", "huge_header"])
def test_invalid_header_refuses(cache, mutation):
    target = (cache/"model.safetensors").resolve()
    values = {"weight": {"dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]}}
    if mutation == "empty":
        target.write_bytes(struct.pack("<Q", 2) + b"{}")
    elif mutation == "huge_header":
        target.write_bytes(struct.pack("<Q", r.MAX_HEADER+1))
    else:
        if mutation == "bad_shape":
            values["weight"]["shape"] = [True, 6]
        if mutation == "wrong_extent":
            values["weight"]["shape"] = [3, 3]
        if mutation == "overlap":
            values["other"] = values["weight"].copy()
        tensor_file(target, values, trailer=b"\0" if mutation == "short_payload" else None)
    assert not r.weight_route(cache, "model.safetensors")["available"]


def test_index_must_name_actual_tensor(cache):
    (cache/"model.safetensors.index.json").write_text(json.dumps({"weight_map": {"wrong": "model.safetensors"}}))
    assert not r.weight_route(cache, "model.safetensors.index.json")["available"]


def test_inventory_scopes_absence(cache, tmp_path):
    values = r.inventory([cache.parents[2], tmp_path/"absent"])
    assert len(values["roots"]) == 2
    assert not values["roots"][1]["exists"]
    gpt2 = next(x for x in values["roots"][0]["models"] if x["model_id"] == "gpt2")
    assert gpt2["snapshots"][0]["checkpoint_inputs_materialized"]
    absent = next(x for x in values["roots"][0]["models"] if x["model_id"] == "meta-llama/Llama-2-13b-hf")
    assert not absent["snapshots"]


def test_llama13_geometry():
    value = r.llama_geometry(40, 5120, 13824, 40, 40)
    assert value["parameter_numel"] == 13_015_864_320
    assert value["one_fp16_hidden_activation_bytes"] == 20_971_520
    assert value["fp16_kv_bytes_at_tokens"] == 1_677_721_600
    assert value["full_float32_logits_bytes"] == 262_144_000


def test_llama70_geometry():
    value = r.llama_geometry(80, 8192, 28672, 64, 8)
    assert value["parameter_numel"] == 68_976_648_192
    assert value["fp16_kv_bytes_per_token"] == 327_680
    assert value["fp16_kv_bytes_at_tokens"] == 671_088_640


def test_invalid_geometry_refuses():
    with pytest.raises(ValueError):
        r.llama_geometry(40, 5120, 13824, 39, 40)


def test_meta_probe_refuses_gpu_visibility(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError):
        r.meta_probe({})
