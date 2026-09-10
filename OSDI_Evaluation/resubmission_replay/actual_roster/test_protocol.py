"""CPU scope controls; shape-only records are explicitly not real assets."""
import copy
import json
import math

import pytest

from . import protocol as p


def receipt_fixture(tmp_path):
    models = {}
    for index, key in enumerate(p.KEYS):
        c = p.original.config_values(key)
        c["architectures"] = [p.original.ROSTER[key]["class"]]
        members = []
        for name, shape in p.original.parameter_shapes(key).items():
            members.append(dict(name=name, shape=shape, kind="parameter", persistent=True,
                logical_bytes=math.prod(shape)*2, dtype="torch.float16", device="meta",
                storage_group=len(members)))
        weight = sum(m["logical_bytes"] for m in members)
        for name, shape in p.original.buffer_shapes(key).items():
            width = 4 if name.endswith("inv_freq") else 2
            members.append(dict(name=name, shape=shape, kind="buffer", persistent=False,
                logical_bytes=math.prod(shape)*width, dtype="torch.float32" if width==4 else "torch.float16",
                device="meta", storage_group=len(members)))
        aux = sum(m["logical_bytes"] for m in members if not m["persistent"])
        revision = str(index+1)*40
        model_id = p.original.ROSTER[key]["model_id"]
        snapshot = tmp_path / ("models--"+model_id.replace("/", "--")) / "snapshots" / revision
        models[key] = dict(model_id=model_id, revision=revision, snapshot=str(snapshot),
            completed=True, payloads_verified=True, config=c, input_ids=list(range(23)),
            forward_input_ids=list(range(128)), tokenizer={}, input_construction={"test_only": True},
            checkpoint_manifest={n:dict(size=4,sha256="a"*64) for n in
                ("config.json", "tokenizer.json", "model.safetensors")},
            geometry=dict(fp16_unique_parameter_bytes=weight, constructor_auxiliary_bytes=aux,
                inventory=dict(members=members,unique_weight_bytes=weight,unique_auxiliary_bytes=aux)),
            weight_header_inventory={"test_only": True})
    return dict(schema="r9ai-assets/1", completed=True, payloads_verified=True, models=models)


def test_scope_has_real_geometry_and_separate_control(tmp_path):
    receipt = receipt_fixture(tmp_path)
    full = p.make_scope(receipt)
    control = p.make_scope(receipt, stage="control")
    assert p.validate_scope(full) == full
    assert control["trace"] == ["llama7b"]
    assert set(control["models"]) == set(p.KEYS)  # deliberately full-roster setup
    assert full["models"]["phi2"]["p128_logits_shape"] == [1,128,51200]
    assert full["models"]["llama7b"]["expected_weight_bytes"] == 13476831232
    assert full["models"]["mistral7b"]["expected_aux_bytes"] == 8192


@pytest.mark.parametrize("mutation", ["tiny", "budget", "precision", "stop", "trace", "input",
    "manifest_path", "output", "alias", "missing_payload", "config", "aux", "stage", "extra",
    "old_monitor", "missing_monitor", "unbounded_monitor", "monitor_period"])
def test_mutated_scopes_refuse(tmp_path, mutation):
    spec = p.make_scope(receipt_fixture(tmp_path))
    row = spec["models"]["llama7b"]
    if mutation == "tiny": row["config"]["vocab_size"] = 128
    elif mutation == "budget": spec["ring_capacity_bytes"] += 16
    elif mutation == "precision": spec["dtype"] = "bfloat16"
    elif mutation == "stop": spec["stop_on_eos"] = True
    elif mutation == "trace": spec["trace"].pop()
    elif mutation == "input": row["input_ids"][0] = True
    elif mutation == "manifest_path": row["checkpoint_manifest"]["../secret"] = dict(size=4,sha256="a"*64)
    elif mutation == "output": row["g50_logits_shape"][-1] = 128
    elif mutation == "alias": row["meta_inventory"]["members"][1]["storage_group"] = 0
    elif mutation == "missing_payload": del row["checkpoint_manifest"]["model.safetensors"]
    elif mutation == "config": row["config"]["architectures"] = ["GPT2LMHeadModel"]
    elif mutation == "aux": row["expected_aux_bytes"] = 0
    elif mutation == "stage": spec["stage"] = "publication"
    elif mutation == "extra": spec["accept_missing"] = True
    elif mutation == "old_monitor": spec["monitor_query_timeout_s"] = 3
    elif mutation == "missing_monitor": del spec["monitor_query_timeout_s"]
    elif mutation == "unbounded_monitor": spec["monitor_query_timeout_s"] = float("inf")
    elif mutation == "monitor_period": spec["monitor_nominal_period_s"] = 0.0
    with pytest.raises((ValueError,KeyError)):
        p.validate_scope(spec)


def test_incomplete_assets_are_not_scopes(tmp_path):
    receipt = receipt_fixture(tmp_path)
    receipt["payloads_verified"] = False
    with pytest.raises(ValueError): p.make_scope(receipt)
    receipt["payloads_verified"] = True
    receipt["models"]["phi2"]["completed"] = False
    with pytest.raises(ValueError): p.make_scope(receipt)


def test_payload_hash_checks_same_size_content_drift(tmp_path, monkeypatch):
    data = tmp_path / "model.safetensors"
    cfg = tmp_path / "config.json"
    cfg.write_text("{}")
    data.write_bytes(b"ABCD")
    row = dict(snapshot=str(tmp_path), config={}, checkpoint_manifest={
        q.name:dict(size=q.stat().st_size,sha256=p.file_sha(q)) for q in (data,cfg)})
    original = p.file_sha
    calls = []
    def observed(path):
        calls.append(str(path))
        return original(path)
    monkeypatch.setattr(p,"file_sha",observed)
    p.verify_model_files(row)
    p.verify_model_files(row)
    assert len(calls) == 4  # never accept stat timestamps as a content hash
    data.write_bytes(b"ABCE")
    with pytest.raises(ValueError): p.verify_model_files(row)


def test_index_cannot_redirect_to_unverified_weights(tmp_path):
    cfg = tmp_path/"config.json"
    cfg.write_text("{}")
    index = tmp_path/"model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map":{"weight":"unhashed.safetensors"}}))
    row = dict(snapshot=str(tmp_path),config={},checkpoint_manifest={
        q.name:dict(size=q.stat().st_size,sha256=p.file_sha(q)) for q in (cfg,index)})
    with pytest.raises(ValueError): p.verify_model_files(row)
