"""Small metadata fixtures; none is evidence of actual 13B qualification."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from OSDI_Evaluation.resubmission_replay.whitebox_13b import prepare as m
from OSDI_Evaluation.resubmission_replay.whitebox_13b import protocol as p
from OSDI_Evaluation.resubmission_replay.whitebox_13b.test_whitebox13b_protocol import filled_actual


def json_file(path, value):
    path.write_text(json.dumps(value))


def tensor_file(path, tensors, *, trailer=b""):
    header, offset = {}, 0
    for name, (shape, dtype) in tensors.items():
        count = 1
        for n in shape:
            count *= n
        size = count * (2 if dtype == "F16" else 4)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset+size]}
        offset += size
    raw = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(raw))+raw+b"\0"*offset+trailer)
    return header, len(raw)+8


def root_fixture(tmp_path):
    root = tmp_path/"models--meta-llama--Llama-2-13b-hf"/"snapshots"/("a"*40)
    root.mkdir(parents=True)
    scope = filled_actual()
    scope["model"]["snapshot"] = str(root)
    model = scope["model"]
    config = {"model_type": "llama", "num_hidden_layers": 40,
        "hidden_size": model["hidden_size"], "intermediate_size": model["intermediate_size"],
        "num_attention_heads": 40, "num_key_value_heads": 40, "vocab_size": 32000,
        "pretraining_tp": 1, "tie_word_embeddings": False, "rope_scaling": None}
    json_file(root/"config.json", config)
    json_file(root/"tokenizer.json", {})
    json_file(root/"tokenizer_config.json", {"tokenizer_class": "LlamaTokenizerFast"})
    return root, scope


def small_model():
    return {"hidden_size": 4, "intermediate_size": 8, "num_attention_heads": 2,
        "num_key_value_heads": 2, "vocab_size": 16, "layers": 2}


def small_route(root, indexed=False):
    model = small_model()
    tensors = {name: (shape, "F16") for name, shape in m.expected_parameters(model).items()}
    if indexed:
        first, second = list(tensors)[:7], list(tensors)[7:]
        mapping = {}
        for name, keys in (("model-01.safetensors", first), ("model-02.safetensors", second)):
            tensor_file(root/name, {key: tensors[key] for key in keys})
            mapping.update({key: name for key in keys})
        json_file(root/"model.safetensors.index.json", {"metadata": {}, "weight_map": mapping})
    else:
        tensor_file(root/"model.safetensors", tensors)
    return model


def fake_tokenizer(vocab=32000):
    return SimpleNamespace(get_vocab_size=lambda **kwargs: vocab)


def mock_checkpoint(scope, verified=True):
    return {"tokenizer_identity": copy.deepcopy(scope["inputs"]["tokenizer_identity"]),
        "tokenizer_files": [], "weight_route": {"payload_identities_verified": verified}}


def test_default_actual_refuses_without_model_import_or_launch(monkeypatch):
    inspect = Mock(wraps=m.inspect_local_checkpoint)
    monkeypatch.setattr(m, "inspect_local_checkpoint", inspect)
    report = m.assess(p.actual_protocol())
    assert report["status"] == "NOT_LAUNCHABLE" and not report["prerequisites_validated"]
    assert not report["actual_model_launch_ready"] and not report["actual_model_qualified"]
    assert not report["gpu_executed"] and report["submitted_revision"] is None
    assert any("immutable checkpoint identity unresolved" in row for row in report["blockers"])
    assert len(report["blockers"]) == 19
    assert inspect.call_count == 1


def test_tiny_ready_means_only_cpu_structural_preparation():
    report = m.assess(p.tiny_protocol())
    assert report["status"] == "TINY_CPU_PREPARATION_ONLY" and report["prerequisites_validated"]
    assert not report["actual_model_launch_ready"] and not report["actual_model_qualified"]
    assert report["checkpoint"] is None and not report["gpu_executed"]
    with pytest.raises(ValueError):
        m.assess(p.tiny_protocol(), verify_payloads=True)


def test_header_reads_no_tensor_payload(tmp_path, monkeypatch):
    path = tmp_path/"fixture.safetensors"
    _, extent = tensor_file(path, {"value": ([4, 8], "F16")})
    ordinary_open, requested = Path.open, []
    class LimitedReader:
        def __init__(self, stream):
            self.stream = stream
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.stream.close()
        def read(self, size=-1):
            requested.append(size)
            assert size >= 0 and sum(requested) <= extent
            return self.stream.read(size)
    monkeypatch.setattr(Path, "open", lambda self, *args, **kwargs: LimitedReader(ordinary_open(self, *args, **kwargs)))
    result = m.safetensors_header(path)
    assert result["header_bytes_read"] == extent
    assert result["tensors"]["value"]["bytes"] == 64
    assert requested == [8, extent-8]


@pytest.mark.parametrize("kind", ["short", "huge", "shape", "bool", "dtype", "overlap", "gap", "trailer", "duplicate"])
def test_malformed_safetensors_refused(tmp_path, kind):
    path = tmp_path/"bad.safetensors"
    header, _ = tensor_file(path, {"a": ([2], "F16"), "b": ([2], "F16")})
    if kind == "short":
        path.write_bytes(b"short")
    elif kind == "huge":
        path.write_bytes(struct.pack("<Q", m.MAX_HEADER+1))
    elif kind == "trailer":
        path.write_bytes(path.read_bytes()+b"x")
    else:
        if kind == "shape":
            header["a"]["shape"] = [3]
        elif kind == "bool":
            header["a"]["shape"] = [True]
        elif kind == "dtype":
            header["a"]["dtype"] = "I64"
        elif kind == "overlap":
            header["b"]["data_offsets"] = [0, 4]
        elif kind == "gap":
            header["a"]["data_offsets"] = [1, 5]
        raw = json.dumps(header).encode()
        if kind == "duplicate":
            raw = b'{"a":'+json.dumps(header["a"]).encode()+b',"a":'+json.dumps(header["a"]).encode()+b'}'
        path.write_bytes(struct.pack("<Q", len(raw))+raw+b"\0"*8)
    with pytest.raises(ValueError):
        m.safetensors_header(path)


@pytest.mark.parametrize("raw", [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}'])
def test_ambiguous_json_refused(raw):
    with pytest.raises(ValueError):
        m.unique_json(raw)


def test_members_allow_real_hf_blobs_but_reject_escapes(tmp_path):
    root, _ = root_fixture(tmp_path)
    blobs = root.parent.parent/"blobs"
    blobs.mkdir()
    (blobs/"payload").write_bytes(b"valid")
    (root/"linked.json").symlink_to(blobs/"payload")
    assert m._member(root, "linked.json").resolve() == blobs/"payload"
    foreign = tmp_path/"foreign"
    foreign.write_bytes(b"foreign")
    (root/"foreign.json").symlink_to(foreign)
    (root/"missing.json").symlink_to(blobs/"missing")
    for name in ("foreign.json", "missing.json", "../config.json", str(foreign), ".", ""):
        with pytest.raises(ValueError):
            m._member(root, name)


@pytest.mark.parametrize("indexed", [False, True])
def test_complete_small_route_and_explicit_payload_hashing(tmp_path, monkeypatch, indexed):
    root, _ = root_fixture(tmp_path)
    model = small_route(root, indexed)
    original_hash, hashed = m.hash_file, []
    def observed(path):
        hashed.append(Path(path).name)
        return original_hash(path)
    monkeypatch.setattr(m, "hash_file", observed)
    metadata = m._route(root, indexed, model, False)
    assert metadata["parameter_count"] == 21
    assert not metadata["payload_identities_verified"]
    assert not any(name.endswith(".safetensors") for name in hashed)
    assert all(row["payload_sha256"] is None for row in metadata["files"])
    complete = m._route(root, indexed, model, True)
    assert complete["payload_identities_verified"]
    for row in complete["files"]:
        assert row["payload_sha256"] == hashlib.sha256((root/row["file"]).read_bytes()).hexdigest()
    # This is only a two-layer header fixture, not a 40-layer model checkpoint.
    assert model["layers"] == 2


@pytest.mark.parametrize("kind", ["missing", "mapping", "escape", "duplicate", "geometry"])
def test_incomplete_or_misindexed_small_routes_refused(tmp_path, kind):
    root, _ = root_fixture(tmp_path)
    model = small_route(root, True)
    index = m.read_json(root/"model.safetensors.index.json")
    key = next(iter(index["weight_map"]))
    if kind == "missing":
        (root/"model-02.safetensors").unlink()
    elif kind == "mapping":
        index["weight_map"][key] = "model-02.safetensors"
    elif kind == "escape":
        index["weight_map"][key] = "../outside.safetensors"
    elif kind == "duplicate":
        (root/"model-02.safetensors").write_bytes((root/"model-01.safetensors").read_bytes())
    else:
        model["hidden_size"] = 8
    json_file(root/"model.safetensors.index.json", index)
    with pytest.raises(ValueError):
        m._route(root, True, model, False)


def test_actual_geometry_cannot_be_qualified_by_small_weight_file(tmp_path, monkeypatch):
    root, scope = root_fixture(tmp_path)
    small_route(root)
    monkeypatch.setattr(m, "_load_tokenizer", lambda root: fake_tokenizer())
    report = m.assess(scope, verify_payloads=True)
    assert report["status"] == "NOT_LAUNCHABLE"
    assert any("Llama parameter inventory incomplete" in row for row in report["blockers"])
    assert not report["actual_model_qualified"]


@pytest.mark.parametrize("field,value", [("hidden_size", 32), ("pretraining_tp", 2),
    ("pretraining_tp", True), ("tie_word_embeddings", True), ("_commit_hash", "b"*40),
    ("rope_scaling", {"type": "linear", "factor": 2.0})])
def test_actual_config_failures_before_weight_inspection(tmp_path, monkeypatch, field, value):
    root, scope = root_fixture(tmp_path)
    config = m.read_json(root/"config.json")
    config[field] = value
    json_file(root/"config.json", config)
    route = Mock(side_effect=AssertionError("must not inspect weights"))
    monkeypatch.setattr(m, "_route", route)
    with pytest.raises(ValueError):
        m.inspect_local_checkpoint(scope)
    route.assert_not_called()


@pytest.mark.parametrize("kind", ["vocab", "class", "missing"])
def test_local_tokenizer_prerequisites_are_real_checks(tmp_path, monkeypatch, kind):
    root, scope = root_fixture(tmp_path)
    monkeypatch.setattr(m, "_load_tokenizer", lambda root: fake_tokenizer(128 if kind == "vocab" else 32000))
    if kind == "class":
        json_file(root/"tokenizer_config.json", {"tokenizer_class": "GPT2Tokenizer"})
    elif kind == "missing":
        (root/"tokenizer.json").unlink()
    with pytest.raises(ValueError):
        m.inspect_local_checkpoint(scope)


def test_metadata_orchestration_never_claims_observed_runtime(tmp_path, monkeypatch):
    # Mock only the huge route so config/tokenizer identity orchestration can be
    # checked cheaply. This is deliberately not an actual-model qualification.
    root, scope = root_fixture(tmp_path)
    (root/"model.safetensors").write_bytes(b"route sentinel")
    monkeypatch.setattr(m, "_load_tokenizer", lambda root: fake_tokenizer())
    monkeypatch.setattr(m, "_route", lambda *args: {"payload_identities_verified": True})
    checkpoint = m.inspect_local_checkpoint(scope, verify_payloads=True)
    assert checkpoint["model_id"] == p.ACTUAL_MODEL_ID and checkpoint["revision"] == "a"*40
    assert checkpoint["tokenizer_constructed_locally"]
    assert not checkpoint["execution_overrides_observed_on_model"]
    assert not checkpoint["actual_model_qualified"]
    assert checkpoint["required_execution_overrides"]["attn_implementation"] == "eager"
    assert set(checkpoint["tokenizer_identity"]["files_sha256"]) == {"tokenizer.json", "tokenizer_config.json"}


@pytest.mark.parametrize("verified", [False, True])
def test_prerequisite_status_never_authorizes_actual_execution(monkeypatch, verified):
    scope = filled_actual()
    monkeypatch.setattr(m, "inspect_local_checkpoint", lambda *args, **kwargs: mock_checkpoint(scope, verified))
    report = m.assess(scope, verify_payloads=verified)
    assert report["prerequisites_validated"] is verified
    assert report["status"] == ("PREREQUISITES_VALIDATED_REQUIRES_MAIN_SCHEDULING" if verified else "NOT_LAUNCHABLE")
    assert not report["actual_model_launch_ready"] and not report["actual_model_qualified"]
    assert not report["gpu_executed"] and len(report["remaining_gates"]) == 4


def test_tokenized_input_recipe_reproduces_ids_and_clears_saved_padding(monkeypatch):
    scope = filled_actual()
    scope["inputs"]["construction"] = {"kind": "tokenized_text", "description": "Frozen text recipe",
        "recipient_text": "recipient", "donor_text": "donor",
        "tokenization_options": {"add_special_tokens": True, "truncate_to_length": 2048}}
    events = []
    class Tokenizer:
        def no_padding(self): events.append("no_padding")
        def no_truncation(self): events.append("no_truncation")
        def enable_truncation(self, **kwargs): events.append(("truncate", kwargs))
        def encode(self, text, **kwargs):
            events.append(("encode", text, kwargs))
            return SimpleNamespace(ids=scope["inputs"][text+"_ids"].copy())
    monkeypatch.setattr(m, "_load_tokenizer", lambda root: Tokenizer())
    assert m._input_blockers(scope, mock_checkpoint(scope)) == []
    assert events[:3] == ["no_padding", "no_truncation", ("truncate", {"max_length": 2048, "direction": "right"})]
    assert len(events) == 5
    monkeypatch.setattr(Tokenizer, "encode", lambda *args, **kwargs: SimpleNamespace(ids=[1]*1031))
    with pytest.raises(ValueError, match="frozen IDs"):
        m._input_blockers(scope, mock_checkpoint(scope))


def test_tokenizer_content_identity_mismatch_fails_even_with_valid_ids():
    scope = filled_actual()
    checkpoint = mock_checkpoint(scope)
    checkpoint["tokenizer_identity"]["files_sha256"]["tokenizer.json"] = "c"*64
    assert m._input_blockers(scope, checkpoint)


def test_metadata_capture_excludes_weights_and_escaping_links(tmp_path):
    root, scope = root_fixture(tmp_path)
    small_route(root)
    other = tmp_path/"private.json"
    other.write_bytes(b"not checkpoint content")
    (root/"added_tokens.json").symlink_to(other)
    names = {path.name for path in m._metadata_sources(scope)}
    assert names == {"config.json", "tokenizer.json", "tokenizer_config.json"}


@pytest.mark.parametrize("failure", ["none", "source_change", "source_missing", "exception", "interrupt"])
def test_preparation_seals_failures_and_does_not_launder_sources(tmp_path, monkeypatch, failure):
    from OSDI_Evaluation.resubmission_continuation import evidence
    source, out = tmp_path/"source.py", tmp_path/"capture"
    source.write_text("unchanged\n")
    def snapshot(target, extra=()):
        target.mkdir(exist_ok=False)
        evidence.write_json(target/"source_manifest.json", {"files": [
            {"file": "captured.py", "original": str(source), "sha256": evidence.digest(source)}]})
        (target/"captured.py").write_bytes(source.read_bytes())
    monkeypatch.setattr(evidence, "snapshot", snapshot)
    ordinary = m.assess
    def action(*args, **kwargs):
        if failure == "source_change": source.write_text("changed\n")
        if failure == "source_missing": source.unlink()
        if failure == "exception": raise ValueError("qualification exploded")
        if failure == "interrupt": raise KeyboardInterrupt("owner interrupted")
        return ordinary(*args, **kwargs)
    monkeypatch.setattr(m, "assess", action)
    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            m.prepare_capture(p.tiny_protocol(), out)
    else:
        m.prepare_capture(p.tiny_protocol(), out)
    report = m.read_json(out/"preparation.json")
    assert report["prerequisites_validated"] is (failure == "none")
    assert report["source_unchanged"] is (failure not in {"source_change", "source_missing"})
    assert not report["actual_model_qualified"] and not report["gpu_executed"]
    assert evidence.verify(out)
    with pytest.raises(FileExistsError):
        m.prepare_capture(p.tiny_protocol(), out)


def test_cli_dry_run_never_writes_or_promotes_actual_scope(monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    assert m.main(["dry-run", "--profile", "tiny_cpu"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "TINY_CPU_PREPARATION_ONLY"
    assert m.main(["dry-run"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "NOT_LAUNCHABLE"
    for args in (["dry-run", "--verify-payloads"], ["dry-run", "--out", "/never-written"], ["prepare"]):
        with pytest.raises(SystemExit) as exc:
            m.main(args)
        assert exc.value.code == 2


def test_cli_requires_cpu_hidden_and_no_bytecode(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(SystemExit):
        m.main(["dry-run"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    with pytest.raises(SystemExit):
        m.main(["dry-run"])
