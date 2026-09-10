"""CPU asset integrity controls; no network, actual credentials or weights."""
import copy
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

from OSDI_Evaluation.resubmission_replay.actual_roster import assets as a


def tensor_file(path, header=None, payload=b"\x00\x00\x00\x00"):
    header = header or {"weight": {"shape": [2], "dtype": "F16", "data_offsets": [0, 4]}}
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    return path


def complete_fixture(tmp_path):
    models = {}
    for i, (key, (model_id, kind)) in enumerate(a.MODELS.items()):
        revision = str(i + 1) * 40
        snapshot = tmp_path / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision
        snapshot.mkdir(parents=True)
        config = {"vocab_size": 256, "model_type": kind}
        (snapshot / "config.json").write_text(json.dumps(config))
        (snapshot / "tokenizer.json").write_text("{}")
        tensor_file(snapshot / "model.safetensors")
        names = ["config.json", "tokenizer.json", "model.safetensors"]
        manifest = {name: {"size": (snapshot / name).stat().st_size,
                           "sha256": a.file_sha(snapshot / name)} for name in names}
        geometry = {"inventory": {"members": [{"name": "weight", "kind": "parameter", "shape": [2]}]}}
        models[key] = {"model_id": model_id, "revision": revision, "snapshot": str(snapshot),
            "config": config, "input_ids": list(range(23)), "forward_input_ids": list(range(128)),
            "checkpoint_manifest": manifest, "requested_files": names,
            "remote_files": {name: {"size": manifest[name]["size"], "upstream_lfs_sha256": None,
                                   "upstream_git_blob_id": None} for name in names},
            "weight_files": ["model.safetensors"], "weight_index": None, "geometry": geometry,
            "completed": True, "payloads_verified": True,
            "weight_header_inventory": a.validate_weight_headers(snapshot, ["model.safetensors"], geometry, None)}
    return {"schema": a.SCHEMA, "models": models, "metadata_complete": True,
            "completed": True, "payloads_verified": True}


@pytest.mark.parametrize("value", ["../config.json", "/tmp/config.json", "model/../../x", "a\\b", "./x", ""])
def test_checkpoint_paths_do_not_escape(value):
    with pytest.raises(ValueError):
        a.safe_name(value)


def test_file_plan_is_index_authoritative():
    names = ["config.json", "tokenizer.json", "model.safetensors.index.json", "one.safetensors",
             "two.safetensors", "pytorch_model.bin", "unrequested.safetensors"]
    small, weights = a.selected_files(names, {"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}})
    assert weights == ["one.safetensors", "two.safetensors"]
    assert "pytorch_model.bin" not in small + weights
    with pytest.raises(ValueError):
        a.selected_files(names, {"weight_map": {"a": "missing.safetensors"}})
    with pytest.raises(ValueError):
        a.selected_files(names, {"weight_map": {"a": "../one.safetensors"}})


def test_unsharded_model_requires_fast_tokenizer_and_safetensors():
    assert a.selected_files(["config.json", "tokenizer.json", "model.safetensors"], None)[1] == ["model.safetensors"]
    with pytest.raises(ValueError):
        a.selected_files(["config.json", "model.safetensors"], None)
    with pytest.raises(ValueError):
        a.selected_files(["config.json", "tokenizer.json", "pytorch_model.bin"], None)


def test_fixed_text_vectors_preserve_actual_tokenizer_bos():
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            assert text == a.INPUT_TEXT * 8 and add_special_tokens is True
            return [50256] + list(range(1, 600))
    value = a.frozen_input_vectors(Tokenizer(), 51200)
    assert value["input_ids"][0] == value["forward_input_ids"][0] == 50256
    assert len(value["input_ids"]) == 23 and len(value["forward_input_ids"]) == 128
    with pytest.raises(ValueError):
        a.frozen_input_vectors(Tokenizer(), 32000)


@pytest.mark.parametrize("ids", [list(range(127)), [True] * 128, [-1] * 128])
def test_tokenization_refuses_short_invalid_or_boolean_ids(ids):
    tokenizer = SimpleNamespace(encode=lambda *_args, **_kwargs: ids)
    with pytest.raises(ValueError):
        a.frozen_input_vectors(tokenizer, 32000)


def test_lfs_metadata_keeps_disk_identity_separate():
    row = a.remote_file_row(SimpleNamespace(size=123, lfs={"sha256": "a" * 64}, blob_id="b" * 40))
    assert row == {"size": 123, "upstream_lfs_sha256": "a" * 64, "upstream_git_blob_id": "b" * 40}
    with pytest.raises(ValueError):
        a.remote_file_row(SimpleNamespace(size=None, lfs=None))


def test_header_reports_bf16_without_loading_weights(tmp_path):
    path = tensor_file(tmp_path / "a.safetensors", {"weight": {"shape": [2], "dtype": "BF16", "data_offsets": [0, 4]}})
    value = a.inspect_safetensors(path)
    assert value["tensors"]["weight"]["dtype"] == "BF16" and value["payload_bytes"] == 4


@pytest.mark.parametrize("mutation", ["shape", "overlap", "gap", "trailing", "truncated", "oversized", "bad_dtype"])
def test_header_rejects_corrupt_extent_controls(tmp_path, mutation):
    header = {"weight": {"shape": [2], "dtype": "F16", "data_offsets": [0, 4]}}
    payload = b"\x00" * 4
    if mutation == "shape": header["weight"]["shape"] = [3]
    if mutation == "overlap": header["other"] = dict(header["weight"])
    if mutation == "gap": header["weight"]["data_offsets"] = [2, 6]; payload += b"\x00" * 2
    if mutation == "trailing": payload += b"x"
    if mutation == "truncated": payload = payload[:-1]
    if mutation == "bad_dtype": header["weight"]["dtype"] = "F128"
    path = tensor_file(tmp_path / "bad.safetensors", header, payload)
    if mutation == "oversized": path.write_bytes(struct.pack("<Q", a.HEADER_LIMIT + 1))
    with pytest.raises(ValueError):
        a.inspect_safetensors(path)


def test_index_is_checked_against_actual_headers(tmp_path):
    path = tensor_file(tmp_path / "a.safetensors")
    geometry = {"inventory": {"members": [{"kind": "parameter", "name": "weight", "shape": [2]}]}}
    good = {"weight_map": {"weight": "a.safetensors"}}
    assert a.validate_weight_headers(tmp_path, [path.name], geometry, good)["payload_bytes_by_disk_dtype"] == {"F16": 4}
    with pytest.raises(ValueError):
        a.validate_weight_headers(tmp_path, [path.name], geometry, {"weight_map": {"wrong": path.name}})
    geometry["inventory"]["members"][0]["shape"] = [3]
    with pytest.raises(ValueError):
        a.validate_weight_headers(tmp_path, [path.name], geometry, good)


def test_manifest_sealing_checks_complete_payloads_and_stat_identity(tmp_path):
    receipt = complete_fixture(tmp_path)
    sealed = a.verify_complete_receipt(receipt)
    assert sealed["sealed_with_full_payload_hashes"] is True
    row = sealed["models"]["phi2"]
    assert row["checkpoint_stat_signatures"]["config.json"] == a.stat_signature(Path(row["snapshot"]) / "config.json")
    for mutation in ("drop_payload", "same_size_byte_change", "incomplete"):
        bad = copy.deepcopy(receipt)
        if mutation == "drop_payload": del bad["models"]["llama7b"]["checkpoint_manifest"]["model.safetensors"]
        if mutation == "incomplete": bad["payloads_verified"] = False
        if mutation == "same_size_byte_change": bad["models"]["llama7b"]["checkpoint_manifest"]["model.safetensors"]["sha256"] = "f" * 64
        with pytest.raises(ValueError):
            a.verify_complete_receipt(bad)


@pytest.mark.parametrize("mutation", ["missing_model", "mutable_revision", "wrong_model", "out_of_vocab", "wrong_vector_length"])
def test_receipt_identity_mutations_are_discriminating(tmp_path, mutation):
    row = complete_fixture(tmp_path)
    if mutation == "missing_model": del row["models"]["phi2"]
    if mutation == "mutable_revision": row["models"]["phi2"]["revision"] = "main"
    if mutation == "wrong_model": row["models"]["phi2"]["model_id"] = "other/phi2"
    if mutation == "out_of_vocab": row["models"]["phi2"]["input_ids"][0] = 51200
    if mutation == "wrong_vector_length": row["models"]["phi2"]["input_ids"].pop()
    with pytest.raises(ValueError):
        a.validate_metadata_receipt(row)


def test_secret_bearing_exception_is_not_printed_or_persisted(tmp_path, monkeypatch, capsys):
    credential = tmp_path / "credentials.json"
    credential.write_text(json.dumps({"HUGGINGFACE_API_KEY": "fake_authorized_test_value", "unrelated": "never-persist-me"}))
    def broken(*args, **kwargs):
        raise RuntimeError("hf_secret_url_must_never_appear_in_output")
    monkeypatch.setattr(a, "resolve", broken)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    output = tmp_path / "new-output"
    status = a.main(["resolve", "--credential-file", str(credential), "--cache-dir", str(tmp_path / "cache"), "--out", str(output)])
    assert status == 2
    text = (output / "assets.json").read_text() + capsys.readouterr().out
    for secret in ("fake_authorized_test_value", "never-persist-me", "hf_secret_url_must_never_appear_in_output"):
        assert secret not in text
    receipt = json.loads((output / "assets.json").read_text())
    assert receipt["exception_type"] == "RuntimeError"
    assert receipt["completed"] is False and receipt["payloads_verified"] is False
    assert receipt["started_utc"] and receipt["completed_utc"]
