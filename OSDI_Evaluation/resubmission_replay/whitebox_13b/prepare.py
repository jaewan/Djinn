"""CPU-only local input/resource preparation; no implicit network or GPU launch.

Default inspection reads metadata and safetensors headers, never weight values.
Full payload hashing requires explicit --verify-payloads; even complete local
prerequisites do not authorize or qualify an actual-model execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import traceback

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_replay.whitebox_13b import protocol as p

SCHEMA = "whitebox13b-preparation/1"
MAX_METADATA = 32 * p.MIB
MAX_HEADER = 16 * p.MIB
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json",
                   "special_tokens_map.json", "added_tokens.json")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_json(raw):
    def unique(pairs):
        keys = [k for k, _ in pairs]
        _require(len(keys) == len(set(keys)), "duplicate JSON key")
        return dict(pairs)
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON constant")))


def read_json(path):
    path = Path(path)
    _require(path.is_file() and 0 < path.stat().st_size <= MAX_METADATA, "missing/oversized JSON metadata")
    return unique_json(path.read_bytes())


def _stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def hash_file(path):
    path = Path(path)
    before, result = _stamp(path), hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(p.MIB), b""):
            result.update(chunk)
    _require(_stamp(path) == before, "file changed while hashing")
    return result.hexdigest()


def _member(root, name):
    _require(type(name) is str and bool(name) and not Path(name).is_absolute()
             and len(Path(name).parts) == 1 and name not in {".", ".."}, "escaping checkpoint member")
    path = root / name
    _require(path.is_file(), "missing/dangling checkpoint member: " + name)
    resolved = path.resolve(strict=True)
    _require(resolved.is_relative_to(root.parent.parent.resolve()), "checkpoint symlink escapes model cache")
    _require(path.stat().st_size > 0, "empty checkpoint member")
    return path


def _metadata(root, name):
    path = _member(root, name)
    _require(path.stat().st_size <= MAX_METADATA, "oversized checkpoint metadata")
    return {"file": name, "bytes": path.stat().st_size, "sha256": hash_file(path),
            "resolved_path": str(path.resolve())}


def safetensors_header(path):
    """Read a strict bounded header/extent; do not allocate or read tensors."""
    path = Path(path)
    before = _stamp(path)
    with path.open("rb") as stream:
        prefix = stream.read(8)
        _require(len(prefix) == 8, "short safetensors prefix")
        length = struct.unpack("<Q", prefix)[0]
        _require(0 < length <= MAX_HEADER and 8 + length <= before[2], "invalid safetensors header extent")
        raw = stream.read(length)
    _require(_stamp(path) == before, "weight file changed while reading header")
    header = unique_json(raw)
    _require(type(header) is dict, "safetensors header is not an object")
    tensors, intervals = {}, []
    for name, value in header.items():
        if name == "__metadata__":
            _require(type(value) is dict and all(type(k) is str and type(v) is str for k, v in value.items()),
                     "invalid safetensors metadata")
            continue
        _require(type(name) is str and bool(name) and type(value) is dict
                 and set(value) == {"dtype", "shape", "data_offsets"}, "invalid tensor header fields")
        shape, dtype, offsets = value["shape"], value["dtype"], value["data_offsets"]
        _require(type(shape) is list and all(type(n) is int and n > 0 for n in shape)
                 and dtype in {"F16", "F32"} and type(offsets) is list and len(offsets) == 2
                 and all(type(n) is int for n in offsets), "invalid tensor shape/dtype/offset")
        start, end = offsets
        _require(0 <= start < end and end - start == math.prod(shape)*(2 if dtype == "F16" else 4)
                 and 8 + length + end <= before[2], "tensor payload extent differs from shape")
        tensors[name] = {"dtype": dtype, "shape": shape, "bytes": end-start}
        intervals.append((start, end))
    intervals.sort()
    _require(intervals and intervals[0][0] == 0 and intervals[-1][1] + 8 + length == before[2]
             and all(a[1] == b[0] for a, b in zip(intervals, intervals[1:])),
             "safetensors payload has gaps/overlap/trailing bytes")
    return {"tensors": tensors, "file_bytes": before[2], "header_bytes_read": 8+length,
            "header_sha256": hashlib.sha256(prefix+raw).hexdigest()}


def expected_parameters(model):
    """Named standard Llama tensors; no model import/construction is required."""
    width, middle = model["hidden_size"], model["intermediate_size"]
    kv = model["num_key_value_heads"] * (width // model["num_attention_heads"])
    result = {"model.embed_tokens.weight": [model["vocab_size"], width],
              "model.norm.weight": [width], "lm_head.weight": [model["vocab_size"], width]}
    for index in range(model["layers"]):
        prefix = f"model.layers.{index}."
        for key, shape in {"self_attn.q_proj.weight": [width, width],
            "self_attn.k_proj.weight": [kv, width], "self_attn.v_proj.weight": [kv, width],
            "self_attn.o_proj.weight": [width, width], "mlp.gate_proj.weight": [middle, width],
            "mlp.up_proj.weight": [middle, width], "mlp.down_proj.weight": [width, middle],
            "input_layernorm.weight": [width], "post_attention_layernorm.weight": [width]}.items():
            result[prefix+key] = shape
    return result


def _route(root, indexed, model, verify_payloads):
    index_name = "model.safetensors.index.json"
    index_meta = None
    if indexed:
        index_meta = _metadata(root, index_name)
        mapping = read_json(root/index_name).get("weight_map")
        _require(type(mapping) is dict and mapping and all(type(k) is str and type(v) is str for k, v in mapping.items()),
                 "missing or invalid weight index")
        names = sorted(set(mapping.values()))
    else:
        mapping, names = None, ["model.safetensors"]
    all_tensors, actual_mapping, files = {}, {}, []
    for name in names:
        _require(name.endswith(".safetensors"), "only safetensors payload routes are qualified by CPU preparation")
        path = _member(root, name)
        header = safetensors_header(path)
        overlap = set(all_tensors) & set(header["tensors"])
        _require(not overlap, "tensor appears in multiple shards")
        all_tensors.update(header["tensors"])
        actual_mapping.update({key: name for key in header["tensors"]})
        files.append({"file": name, "resolved_path": str(path.resolve()),
            "bytes": header["file_bytes"], "header_bytes_read": header["header_bytes_read"],
            "header_sha256": header["header_sha256"],
            "file_identity": list(_stamp(path)), "payload_sha256": None})
    _require(mapping is None or mapping == actual_mapping, "weight index/header mapping is not exact")
    expected = expected_parameters(model)
    _require(set(expected) <= set(all_tensors), "Llama parameter inventory incomplete")
    for name, shape in expected.items():
        _require(all_tensors[name]["shape"] == shape and all_tensors[name]["dtype"] == "F16",
                 "actual FP16 Llama tensor geometry differs: " + name)
    # Some historical Llama checkpoints also stored rotary buffers, now
    # nonpersistent. Their exact names/shape/dtype are bounded and disclosed.
    extras = set(all_tensors) - set(expected)
    allowed = {f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(model["layers"])}
    allowed.add("model.rotary_emb.inv_freq")
    _require(extras <= allowed, "unexpected non-Llama tensor in checkpoint")
    for name in extras:
        _require(all_tensors[name]["shape"] == [model["hidden_size"]//model["num_attention_heads"]//2]
                 and all_tensors[name]["dtype"] == "F32", "unexpected rotary buffer geometry")
    # Geometry failures must not provoke an unnecessary full 26 GB read.
    for row in files:
        path = root/row["file"]
        _require(list(_stamp(path)) == row["file_identity"], "weight file changed after header inspection")
        if verify_payloads:
            row["payload_sha256"] = hash_file(path)
    for row in files:
        _require(list(_stamp(root/row["file"])) == row["file_identity"], "weight file changed during route inspection")
    if index_meta is not None:
        _require(hash_file(root/index_name) == index_meta["sha256"], "weight index changed during route inspection")
    return {"entry": index_name if indexed else "model.safetensors", "index": index_meta,
        "files": files, "parameter_count": len(expected),
        "parameter_bytes": sum(all_tensors[n]["bytes"] for n in expected),
        "extra_rotary_buffers": sorted(extras), "payload_identities_verified": bool(verify_payloads),
        "identity_scope": "local file content hashes, not independent proof of remote repository origin"}


def _load_tokenizer(root):
    # Rust tokenizer parsing is CPU/local-only. No AutoModel, remote code,
    # Torch tensor materialization or tokenizer download is permitted here.
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(root / "tokenizer.json"))


def inspect_local_checkpoint(scope, *, verify_payloads=False):
    p.validate_protocol(scope)
    _require(scope["profile"] == "actual13b", "actual checkpoint inspector refuses a tiny fixture")
    model = scope["model"]
    _require(model["revision"] is not None and model["snapshot"] is not None, "immutable checkpoint identity unresolved")
    root = Path(model["snapshot"])
    _require(root.is_dir() and not root.is_symlink() and root.name == model["revision"]
             and root.parent.name == "snapshots"
             and root.parent.parent.name == "models--" + model["model_id"].replace("/", "--"),
             "snapshot must identify the exact selected HF model cache/revision")
    config_meta = _metadata(root, "config.json")
    config = read_json(root / "config.json")
    expected_config = {"model_type": "llama", "num_hidden_layers": model["layers"],
        "hidden_size": model["hidden_size"], "intermediate_size": model["intermediate_size"],
        "num_attention_heads": model["num_attention_heads"],
        "num_key_value_heads": model["num_key_value_heads"], "vocab_size": model["vocab_size"]}
    for key, value in expected_config.items():
        _require(p.fingerprint(config.get(key)) == p.fingerprint(value), "checkpoint config mismatch: " + key)
    _require(config.get("pretraining_tp", 1) == 1 and type(config.get("pretraining_tp", 1)) is int,
             "unsupported actual pretraining_tp; no implicit override")
    _require(config.get("tie_word_embeddings", False) is False, "unexpected tied embeddings")
    _require(config.get("_commit_hash", model["revision"]) == model["revision"], "config revision contradicts selected snapshot")
    _require(config.get("rope_scaling") is None, "unqualified rotary scaling override")
    tokenizer_files = [_metadata(root, name) for name in TOKENIZER_FILES
                       if (root/name).exists() or (root/name).is_symlink()]
    hashes = {row["file"]: row["sha256"] for row in tokenizer_files}
    _require({"tokenizer.json", "tokenizer_config.json"} <= set(hashes), "complete local fast-tokenizer inputs required")
    token_config = read_json(root/"tokenizer_config.json")
    _require(token_config.get("tokenizer_class") in {"LlamaTokenizer", "LlamaTokenizerFast"}, "tokenizer class differs")
    tokenizer = _load_tokenizer(root)
    _require(tokenizer.get_vocab_size(with_added_tokens=True) == model["vocab_size"], "actual tokenizer vocabulary differs")
    for row in tokenizer_files:
        _require(hash_file(root/row["file"]) == row["sha256"], "tokenizer changed while constructing")
    errors, route = [], None
    for indexed in (True, False):
        entry = root/("model.safetensors.index.json" if indexed else "model.safetensors")
        if entry.exists() or entry.is_symlink():
            try:
                route = _route(root, indexed, model, verify_payloads)
                break
            except (OSError, ValueError, TypeError, KeyError) as exc:
                errors.append({"entry": entry.name, "error": repr(exc)})
    _require(route is not None, "no complete supported safetensors route: " + repr(errors))
    _require(hash_file(root/"config.json") == config_meta["sha256"], "config changed during checkpoint inspection")
    return {"model_id": model["model_id"], "revision": model["revision"], "snapshot": str(root),
        "config": config_meta, "config_values": expected_config,
        "tokenizer_files": tokenizer_files, "tokenizer_constructed_locally": True,
        "tokenizer_identity": {"model_id": model["model_id"], "revision": model["revision"], "files_sha256": hashes},
        "weight_route": route, "alternative_route_errors": errors,
        "required_execution_overrides": {"torch_dtype": "float16", "attn_implementation": "eager", "use_cache": False, "eval": True},
        "execution_overrides_observed_on_model": False, "actual_model_qualified": False}


def _input_blockers(scope, checkpoint):
    values = scope["inputs"]
    missing = ["inputs." + key for key, value in values.items() if value is None]
    if missing or checkpoint is None:
        return missing
    if values["tokenizer_identity"] != checkpoint["tokenizer_identity"]:
        return ["inputs.tokenizer_identity: does not match all actual local tokenizer files"]
    construction = values["construction"]
    if construction["kind"] == "tokenized_text":
        options = construction["tokenization_options"]
        _require(set(options) == {"add_special_tokens", "truncate_to_length"}
                 and type(options["add_special_tokens"]) is bool
                 and options["truncate_to_length"] in {None, scope["sequence_length"]},
                 "unsupported tokenization recipe")
        tokenizer = _load_tokenizer(Path(scope["model"]["snapshot"]))
        # A tokenizer JSON can itself contain saved padding/truncation state.
        # The declared recipe must be the sole source of either behavior.
        tokenizer.no_padding()
        tokenizer.no_truncation()
        if options["truncate_to_length"] is not None:
            tokenizer.enable_truncation(max_length=options["truncate_to_length"], direction="right")
        for prefix in ("recipient", "donor"):
            observed = tokenizer.encode(construction[prefix+"_text"],
                                        add_special_tokens=options["add_special_tokens"]).ids
            _require(observed == values[prefix+"_ids"], "frozen IDs do not match local tokenization")
        for row in checkpoint["tokenizer_files"]:
            _require(hash_file(Path(scope["model"]["snapshot"])/row["file"]) == row["sha256"],
                     "tokenizer changed during input verification")
    return []


def assess(scope, *, verify_payloads=False):
    p.validate_protocol(scope)
    actual = scope["profile"] == "actual13b"
    report = {"schema": SCHEMA, "scope_fingerprint": p.fingerprint(scope), "profile": scope["profile"],
        "actual_model_qualified": False, "actual_model_launch_ready": False, "gpu_executed": False,
        "performance_comparison": False, "submitted_revision": None, "geometry": p.geometry(scope),
        "checkpoint": None, "blockers": [], "payload_hashing_requested": bool(verify_payloads)}
    if not actual:
        _require(not verify_payloads, "tiny random fixture has no checkpoint payload to verify")
        report.update(status="TINY_CPU_PREPARATION_ONLY", prerequisites_validated=True,
                      qualification_scope="fixed tiny structure only; actual13B remains unqualified")
        return report
    try:
        report["checkpoint"] = inspect_local_checkpoint(scope, verify_payloads=verify_payloads)
    except Exception as exc:
        report["blockers"].append("checkpoint: " + repr(exc))
    try:
        report["blockers"].extend(_input_blockers(scope, report["checkpoint"]))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report["blockers"].append("inputs: " + repr(exc))
    report["blockers"].extend(p.resource_blockers(scope))
    if report["checkpoint"] is not None and not report["checkpoint"]["weight_route"]["payload_identities_verified"]:
        report["blockers"].append("checkpoint.payload_identities: metadata/header inspection did not hash full weight payloads")
    valid = not report["blockers"]
    report.update(prerequisites_validated=valid,
        status="PREREQUISITES_VALIDATED_REQUIRES_MAIN_SCHEDULING" if valid else "NOT_LAUNCHABLE",
        qualification_scope="local identities/input geometry/declared necessary resource floors only; no runtime or hardware observation",
        remaining_gates=["main GPU scheduling/authorization", "live driver/allocator/resource guard",
            "actual registered dtype/config/revision/placement", "independent numerical/public-path/cleanup qualification"])
    return report


def _sources():
    return [Path(__file__), Path(p.__file__),
        REPO/"OSDI_Evaluation/resubmission_replay/model_readiness/WHITEBOX13B_WORK_ORDER_20260909.md"]


def _metadata_sources(scope):
    """Copy only bounded local identity metadata, never a weight payload."""
    if scope.get("profile") != "actual13b" or not scope.get("model", {}).get("snapshot"):
        return []
    root, result = Path(scope["model"]["snapshot"]), []
    for name in ("config.json", "model.safetensors.index.json") + TOKENIZER_FILES:
        try:
            _metadata(root, name)
            result.append(root/name)
        except (OSError, ValueError):
            # Invalid metadata is refused by assess, not copied through an
            # escaping symlink merely to produce a failure record.
            continue
    return result


def prepare_capture(scope, out, *, verify_payloads=False, scope_path=None):
    from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, write_json
    out = Path(out)
    extra = _sources() + _metadata_sources(scope) + ([] if scope_path is None else [Path(scope_path)])
    snapshot(out, extra=extra)
    result = {"schema": SCHEMA, "status": "NOT_LAUNCHABLE", "prerequisites_validated": False,
        "actual_model_qualified": False, "actual_model_launch_ready": False, "gpu_executed": False}
    interrupted = None
    try:
        write_json(out/"scope.json", scope)
        result = assess(scope, verify_payloads=verify_payloads)
    except BaseException as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
        if not isinstance(exc, Exception):
            interrupted = exc
    finally:
        source = read_json(out/"source_manifest.json")["files"]
        boundary = []
        for row in source:
            entry = {"file": row["file"], "original": row["original"],
                "captured_sha256": row["sha256"], "live_sha256": None}
            try:
                entry["live_sha256"] = digest(row["original"])
            except OSError as exc:
                entry["error"] = repr(exc)
            boundary.append(entry)
        unchanged = bool(boundary) and all(row["captured_sha256"] == row["live_sha256"] for row in boundary)
        result["source_unchanged"] = unchanged
        if not unchanged:
            result.update(status="NOT_LAUNCHABLE", prerequisites_validated=False)
            result.setdefault("blockers", []).append("source changed during CPU preparation")
        write_json(out/"source_boundary.json", {"files": boundary})
        write_json(out/"preparation.json", result)
        seal(out)
    if interrupted is not None:
        raise interrupted
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dry-run", "prepare"))
    parser.add_argument("--profile", choices=("actual13b", "tiny_cpu"), default="actual13b")
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify-payloads", action="store_true",
                        help="Explicit CPU streaming hash of existing weight files; no loading or downloading")
    args = parser.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        parser.error("CPU preparation requires CUDA_VISIBLE_DEVICES='' and Python -B")
    if args.command == "dry-run" and (args.out is not None or args.verify_payloads):
        parser.error("dry-run writes nothing and never reads weight payloads")
    scope = read_json(args.scope) if args.scope else (p.actual_protocol() if args.profile == "actual13b" else p.tiny_protocol())
    if args.scope is not None and args.profile != "actual13b" and scope.get("profile") != args.profile:
        parser.error("--profile contradicts supplied scope")
    if args.command == "prepare":
        if args.out is None:
            parser.error("prepare requires fresh --out")
        result = prepare_capture(scope, args.out, verify_payloads=args.verify_payloads, scope_path=args.scope)
    else:
        result = assess(scope)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["prerequisites_validated"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
