"""CPU-only immutable actual-roster assets; credentials never enter receipts.

``resolve`` downloads only configuration/tokenizer/index metadata, freezes input
vectors without observing model outputs, and records remote payload identities.
``materialize`` accepts that frozen receipt, downloads its exact safetensors set,
then verifies local SHA256s and safetensors headers. No command loads weights.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import time
import traceback

SCHEMA = "r9ai-assets/1"
MODELS = {
    "llama7b": ("meta-llama/Llama-2-7b-hf", "llama"),
    "mistral7b": ("mistralai/Mistral-7B-v0.1", "mistral"),
    "phi2": ("microsoft/phi-2", "phi"),
}
SMALL_FILES = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer.model",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "merges.txt", "model.safetensors.index.json",
)
# Predeclared neutral text: a mechanics fixture, not the unrecovered paper input
# and not an application-quality task. Tokenization precedes any model output.
INPUT_TEXT = (
    "A shared computing service receives requests from several researchers. "
    "Each request names a model and supplies a sequence of tokens. The service "
    "must preserve the requested computation while managing limited memory. "
    "The following observation records the complete output for comparison. "
)
HEADER_LIMIT = 16 * 1024**2
DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2,
               "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4,
               "I64": 8, "U64": 8, "F64": 8}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def stat_signature(path):
    stat = Path(path).stat()
    return {name: getattr(stat, "st_" + name) for name in
            ("dev", "ino", "size", "mtime_ns", "ctime_ns")}


def verify_complete_receipt(receipt):
    """Rehash an already complete receipt and seal cheap child drift sentinels."""
    result = copy.deepcopy(validate_metadata_receipt(receipt))
    if result.get("completed") is not True or result.get("payloads_verified") is not True:
        raise ValueError("sealing requires a completed materialization receipt")
    for row in result["models"].values():
        if set(row["checkpoint_manifest"]) != set(row["requested_files"]):
            raise ValueError("completed receipt lacks payload manifest members")
        signatures = {}
        for name, expected in row["checkpoint_manifest"].items():
            path = Path(row["snapshot"]) / safe_name(name)
            before = stat_signature(path)
            if before["size"] != expected["size"] or file_sha(path) != expected["sha256"]:
                raise ValueError("completed checkpoint changed before sealing")
            if stat_signature(path) != before:
                raise ValueError("checkpoint changed while sealing")
            signatures[name] = before
        row["checkpoint_stat_signatures"] = signatures
        observed = validate_weight_headers(row["snapshot"], row["weight_files"],
                                          row["geometry"], row["weight_index"])
        if observed != row["weight_header_inventory"]:
            raise ValueError("weight header inventory changed before sealing")
    result["sealed_with_full_payload_hashes"] = True
    result["stat_signature_role"] = "cheap post-full-hash drift check, not content identity by itself"
    return result


def safe_name(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("invalid checkpoint-relative filename")
    p = PurePosixPath(value)
    if p.is_absolute() or any(part in (".", "..") for part in value.split("/")):
        raise ValueError("checkpoint filename escapes snapshot")
    return value


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def frozen_input_vectors(tokenizer, vocab_size):
    encoded = tokenizer.encode(INPUT_TEXT * 8, add_special_tokens=True)
    if len(encoded) < 128:
        raise ValueError("predeclared text did not yield at least 128 tokens")
    if any(type(value) is not int or not 0 <= value < vocab_size for value in encoded):
        raise ValueError("tokenizer emitted IDs outside actual model vocabulary")
    return {"input_ids": encoded[:23], "forward_input_ids": encoded[:128],
        "input_construction": {"schema": "r9ai-tokenized-fixed-text/1", "text": INPUT_TEXT,
            "repeat_count": 8, "add_special_tokens": True, "take_first": [23, 128],
            "full_encoded_token_count": len(encoded),
            "source": "predeclared_current_build_mechanics_not_submitted_prompt",
            "chosen_without_observing_model_outputs": True}}


def selected_files(sibling_names, index):
    names = {safe_name(name) for name in sibling_names}
    small = sorted(set(SMALL_FILES) & names)
    if "config.json" not in small or "tokenizer.json" not in small:
        raise ValueError("actual config and fast-tokenizer JSON are required")
    if index is None:
        if "model.safetensors" not in names:
            raise ValueError("no supported safetensors checkpoint inventory")
        weights = ["model.safetensors"]
    else:
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("empty or malformed safetensors index")
        weights = sorted({safe_name(value) for value in weight_map.values()})
        if any(not name.endswith(".safetensors") or name not in names for name in weights):
            raise ValueError("index references absent/non-safetensors payload")
    return small, weights


def remote_file_row(sibling):
    size = sibling.size
    if type(size) is not int or size < 0:
        raise ValueError("upstream file metadata has no valid length")
    lfs = getattr(sibling, "lfs", None)
    sha = getattr(lfs, "sha256", None) if lfs is not None else None
    if isinstance(lfs, dict):
        sha = lfs.get("sha256")
    if sha is not None and not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("invalid upstream LFS payload digest")
    return {"size": size, "upstream_lfs_sha256": sha,
            "upstream_git_blob_id": getattr(sibling, "blob_id", None)}


def derive_geometry(snapshot, expected_type):
    """Meta constructor inventory, explicitly not observed loaded weights."""
    from OSDI_Evaluation.resubmission_replay.original_roster import adapters
    torch, transformers = adapters.cpu_only()
    config = transformers.AutoConfig.from_pretrained(str(snapshot), local_files_only=True,
                                                    trust_remote_code=False)
    if config.model_type != expected_type:
        raise ValueError("upstream configuration architecture differs")
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = transformers.AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16)
    model.eval().requires_grad_(False)
    inv = adapters.inventory(model)
    if any(row["device"] != "meta" for row in inv["members"]):
        raise ValueError("meta construction allocated real tensor backing")
    c = config.to_dict()
    head_dim = c["hidden_size"] // c["num_attention_heads"]
    kv_heads = c.get("num_key_value_heads", c["num_attention_heads"])
    result = {"kind": "actual_config_meta_constructor_not_loaded_checkpoint",
        "inventory": inv, "fp16_unique_parameter_bytes": inv["unique_weight_bytes"],
        "constructor_auxiliary_bytes": inv["unique_auxiliary_bytes"],
        "parameter_numel": sum(p.numel() for p in model.parameters()),
        "forward_output_shape": [1, 128, c["vocab_size"]],
        "forward_fp32_output_bytes": 128 * c["vocab_size"] * 4,
        "generation_final_shape": [1, 1, c["vocab_size"]],
        "kv_bytes_per_token_fp16": 2 * c["num_hidden_layers"] * kv_heads * head_dim * 2,
        "resolved_config": c, "execution_parameter_dtype": "torch.float16",
        "buffer_dtypes_preserved_from_constructor": True,
        "loaded_weight_values_observed": False}
    del model
    return result


def inspect_safetensors(path):
    """Validate header geometry/file extents without mapping/loading tensors."""
    path = Path(path)
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated safetensors header length")
        length = struct.unpack("<Q", prefix)[0]
        if not 0 < length <= HEADER_LIMIT or length + 8 > path.stat().st_size:
            raise ValueError("invalid safetensors header length")
        header = json.loads(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not a mapping")
    tensors, intervals = {}, []
    for name, row in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(row, dict):
            raise ValueError("malformed safetensors tensor row")
        shape, dtype, offsets = row.get("shape"), row.get("dtype"), row.get("data_offsets")
        if (not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape)
                or dtype not in DTYPE_BYTES or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int or n < 0 for n in offsets)):
            raise ValueError("invalid safetensors tensor geometry")
        start, end = offsets
        size = math.prod(shape) * DTYPE_BYTES[dtype]
        if end - start != size or end + 8 + length > path.stat().st_size:
            raise ValueError("safetensors extent/shape mismatch")
        intervals.append((start, end))
        tensors[name] = {"shape": shape, "dtype": dtype, "bytes": size,
                         "data_offsets": offsets}
    if not tensors:
        raise ValueError("empty safetensors payload")
    boundary = 0
    for start, end in sorted(intervals):
        if start != boundary:
            raise ValueError("safetensors payload has overlapping or missing extents")
        boundary = end
    if boundary + length + 8 != path.stat().st_size:
        raise ValueError("safetensors payload has trailing or missing bytes")
    return {"header_bytes": length + 8, "payload_bytes": boundary,
            "tensors": tensors, "metadata": header.get("__metadata__", {})}


def validate_weight_headers(snapshot, weights, geometry, index):
    inventory, per_file = {}, {}
    for name in weights:
        row = inspect_safetensors(Path(snapshot) / name)
        per_file[name] = {k: v for k, v in row.items() if k != "tensors"}
        for tensor, record in row["tensors"].items():
            if tensor in inventory:
                raise ValueError("duplicate tensor across safetensors shards")
            inventory[tensor] = {**record, "file": name}
    if index is not None:
        mapping = {key: row["file"] for key, row in inventory.items()}
        if mapping != index["weight_map"]:
            raise ValueError("safetensors headers disagree with index weight_map")
    parameters = {r["name"]: r for r in geometry["inventory"]["members"]
                  if r["kind"] == "parameter"}
    if any(name not in inventory or inventory[name]["shape"] != row["shape"]
           for name, row in parameters.items()):
        raise ValueError("checkpoint parameter names/shapes disagree with meta model")
    # Extra serialized nonpersistent buffers are disclosed, never counted as
    # FP16 weights. Native HF may ignore these historical checkpoint entries.
    extras = {k: v for k, v in inventory.items() if k not in parameters}
    known_buffers = {r["name"]: r["shape"] for r in geometry["inventory"]["members"]
                     if r["kind"] == "buffer"}
    if any(k not in known_buffers or v["shape"] != known_buffers[k] for k, v in extras.items()):
        raise ValueError("checkpoint contains unexplained non-parameter tensors")
    by_dtype = {}
    for row in inventory.values():
        by_dtype[row["dtype"]] = by_dtype.get(row["dtype"], 0) + row["bytes"]
    return {"inspection": "local_headers_and_complete_file_hashes_no_weight_values_loaded",
        "files": per_file, "tensors": inventory, "payload_bytes_by_disk_dtype": by_dtype,
        "extra_serialized_buffers": sorted(extras),
        "disk_precision_is_not_execution_precision": True}


def validate_metadata_receipt(value):
    if (value.get("schema") != SCHEMA or value.get("metadata_complete") is not True
            or set(value.get("models", {})) != set(MODELS)):
        raise ValueError("complete actual-roster metadata receipt required")
    for key, row in value["models"].items():
        if (row.get("model_id") != MODELS[key][0]
                or not re.fullmatch("[0-9a-f]{40}", row.get("revision", ""))
                or Path(row["snapshot"]).name != row["revision"]):
            raise ValueError("checkpoint identity differs")
        if set(row["requested_files"]) != set(row["remote_files"]):
            raise ValueError("requested file inventory differs from remote metadata")
        for name in row["requested_files"]:
            safe_name(name)
        for field, length in (("input_ids", 23), ("forward_input_ids", 128)):
            ids = row.get(field)
            if (not isinstance(ids, list) or len(ids) != length
                    or any(type(i) is not int or not 0 <= i < row["config"]["vocab_size"] for i in ids)):
                raise ValueError("actual model input vector malformed")
    return value


def resolve(cache, token, api, download, state=None):
    from transformers import AutoTokenizer
    result = {} if state is None else state
    result.update({"schema": SCHEMA, "metadata_complete": False, "completed": False,
        "payloads_verified": False, "models": {}, "credential_saved": False,
        "current_build_revalidation": True, "submitted_revisions_recovered": False,
        "source_precision_note": "config torch_dtype is metadata; local tensor headers verify disk dtype later"})
    for key, (model_id, expected_type) in MODELS.items():
        info = api.model_info(model_id, revision="main", files_metadata=True)
        revision = info.sha
        if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("upstream resolver did not return immutable40hex revision")
        siblings = {safe_name(s.rfilename): s for s in info.siblings}
        metadata = sorted(set(SMALL_FILES) & set(siblings))
        files = {}
        snapshot = None
        for name in metadata:
            local = Path(download(model_id, name, revision=revision, token=token, cache_dir=str(cache)))
            snapshot = local.parent
            remote = remote_file_row(siblings[name])
            if local.stat().st_size != remote["size"]:
                raise ValueError("metadata download length differs from upstream")
            files[name] = {"size": local.stat().st_size, "sha256": file_sha(local)}
            if remote["upstream_lfs_sha256"] and files[name]["sha256"] != remote["upstream_lfs_sha256"]:
                raise ValueError("metadata payload SHA256 differs from upstream")
        if snapshot is None or snapshot.name != revision:
            raise ValueError("metadata did not materialize an immutable snapshot")
        index_file = snapshot / "model.safetensors.index.json"
        index = json.loads(index_file.read_text()) if index_file.exists() else None
        small, weights = selected_files(siblings, index)
        config = json.loads((snapshot / "config.json").read_text())
        if config.get("model_type") != expected_type:
            raise ValueError("unexpected architecture in immutable config")
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True,
            trust_remote_code=False, use_fast=True)
        if not tokenizer.is_fast:
            raise ValueError("selected qualification requires actual fast tokenizer")
        row = {"model_id": model_id, "revision": revision, "snapshot": str(snapshot),
            "resolution": "upstream_main_resolved_once_to_immutable_current_build_not_historical",
            "checkpoint_manifest": files, "config": config,
            "requested_files": small + weights, "weight_files": weights,
            "remote_files": {name: remote_file_row(siblings[name]) for name in small + weights},
            "weight_index": index, "metadata_complete": True, "completed": False,
            "payloads_verified": False,
            "tokenizer": {"class": type(tokenizer).__name__, "is_fast": tokenizer.is_fast,
                "vocab_size": tokenizer.vocab_size, "length": len(tokenizer),
                "special_tokens_map": tokenizer.special_tokens_map,
                "bos_token_id": tokenizer.bos_token_id, "eos_token_id": tokenizer.eos_token_id,
                "pad_token_id": tokenizer.pad_token_id,
                "files": {k: v for k, v in files.items() if k not in ("config.json", "generation_config.json", "model.safetensors.index.json")}},
            "geometry": derive_geometry(snapshot, expected_type),
            **frozen_input_vectors(tokenizer, config["vocab_size"])}
        row["expected_download_bytes"] = sum(r["size"] for r in row["remote_files"].values())
        result["models"][key] = row
        print(json.dumps({"status": "metadata_resolved", "key": key, "revision": revision,
            "checkpoint_bytes": row["expected_download_bytes"], "config_torch_dtype": config.get("torch_dtype"),
            "fp16_weight_bytes": row["geometry"]["fp16_unique_parameter_bytes"],
            "aux_bytes": row["geometry"]["constructor_auxiliary_bytes"],
            "vocab_size": config["vocab_size"], "bos": config.get("bos_token_id"),
            "eos": config.get("eos_token_id")}), flush=True)
    result["metadata_complete"] = True
    return validate_metadata_receipt(result)


def materialize(metadata, cache, token, download, state=None):
    result = {} if state is None else state
    result.update(copy.deepcopy(validate_metadata_receipt(metadata)))
    for key, row in result["models"].items():
        snapshot = Path(row["snapshot"])
        # The frozen small files must still be precisely the inputs that were
        # tokenized; do not silently regenerate a favorable replacement.
        for name, expected in row["checkpoint_manifest"].items():
            local = snapshot / name
            if not local.is_file() or local.stat().st_size != expected["size"] or file_sha(local) != expected["sha256"]:
                raise ValueError("frozen metadata changed before materialization")
        for name in row["requested_files"]:
            local = Path(download(row["model_id"], name, revision=row["revision"], token=token,
                                  cache_dir=str(cache)))
            if local.parent != snapshot:
                raise ValueError("materialized snapshot moved from frozen identity")
            expected = row["remote_files"][name]
            if local.stat().st_size != expected["size"]:
                raise ValueError("checkpoint file length differs from upstream")
            digest = file_sha(local)
            upstream = expected["upstream_lfs_sha256"]
            if upstream and digest != upstream:
                raise ValueError("checkpoint SHA256 differs from pinned upstream LFS identity")
            row["checkpoint_manifest"][name] = {"size": local.stat().st_size, "sha256": digest}
            print(json.dumps({"status": "file_verified", "key": key, "file": name,
                              "bytes": local.stat().st_size}), flush=True)
        row["weight_header_inventory"] = validate_weight_headers(snapshot, row["weight_files"],
                                                                row["geometry"], row["weight_index"])
        row["completed"] = row["payloads_verified"] = True
        print(json.dumps({"status": "checkpoint_verified", "key": key,
            "disk_dtype_bytes": row["weight_header_inventory"]["payload_bytes_by_disk_dtype"]}), flush=True)
    result["completed"] = result["payloads_verified"] = True
    result["ready_for_gpu_launch"] = False
    result["remaining_gate"] = "main-owned resource/profile and numerical/public qualification"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("resolve", "materialize", "verify"))
    parser.add_argument("--credential-file", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("asset commands require CUDA_VISIBLE_DEVICES='' and Python -B")
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    started_utc = utc_now()
    executed_helper_sha = file_sha(__file__)
    result = {"schema": SCHEMA, "metadata_complete": False, "completed": False,
              "payloads_verified": False, "credential_saved": False, "mode": args.mode}
    try:
        if args.mode == "verify":
            if args.metadata is None:
                raise ValueError("verification requires a completed asset receipt")
            result["parent_receipt"] = {"path": str(args.metadata.resolve()), "sha256": file_sha(args.metadata)}
            parent_receipt = result["parent_receipt"]
            result = verify_complete_receipt(json.loads(args.metadata.read_text()))
            result["parent_receipt"] = parent_receipt
        else:
            if args.credential_file is None or args.cache_dir is None:
                raise ValueError("network modes require explicit credential file and cache")
            # Only this named field is used; never persist the dictionary or print
            # arbitrary exceptions, HTTP URLs, response bodies, or request headers.
            token = json.loads(args.credential_file.read_text()).get("HUGGINGFACE_API_KEY")
            if not isinstance(token, str) or not token.strip():
                raise ValueError("named HuggingFace credential missing")
            os.environ["HF_HUB_OFFLINE"] = "0"
            os.environ["TRANSFORMERS_OFFLINE"] = "0"
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
            os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
            from huggingface_hub import HfApi, hf_hub_download
            from huggingface_hub.utils import disable_progress_bars
            disable_progress_bars()
            logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
            if args.mode == "resolve":
                result = resolve(args.cache_dir, token, HfApi(token=token), hf_hub_download, state=result)
            else:
                if args.metadata is None:
                    raise ValueError("materialization requires frozen metadata receipt")
                result = materialize(json.loads(args.metadata.read_text()), args.cache_dir, token, hf_hub_download, state=result)
    except Exception as exc:
        result.update(exception_type=type(exc).__name__,
            http_status=getattr(getattr(exc, "response", None), "status_code", None),
            exception_frames=[{"file": Path(frame.filename).name, "line": frame.lineno,
                               "function": frame.name} for frame in traceback.extract_tb(exc.__traceback__)],
            completed=False, payloads_verified=False)
    finally:
        result["elapsed_s"] = time.time() - start
        result["started_utc"] = started_utc
        result["completed_utc"] = utc_now()
        result["asset_helper_sha256"] = executed_helper_sha
        result["asset_helper_unchanged_during_execution"] = file_sha(__file__) == executed_helper_sha
        result["mode"] = args.mode
        write_json(args.out / "assets.json", result)
    ok = result.get("metadata_complete") if args.mode == "resolve" else result.get("payloads_verified")
    print(json.dumps({"status": "complete" if ok else "incomplete", "mode": args.mode,
        "receipt": str(args.out / "assets.json"), "exception_type": result.get("exception_type"),
        "http_status": result.get("http_status")}), flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
