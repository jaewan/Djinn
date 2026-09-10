"""Prospectively frozen actual-roster functional scope (stdlib only).

Full payload verification belongs at acquisition boundaries, not per request.
Callers may retain a validated frozen scope in memory within a guarded role.
Stat identity alone is not payload identity (rapid same-size edits can retain
timestamps). This is not a recovered historical cloud protocol.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from OSDI_Evaluation.resubmission_replay.original_roster import protocol as original

SCHEMA = "r9ai-actual-roster/2"
KEYS = original.KEYS
TRACE = original.TRACE
GIB = 1024 ** 3
PORTS = dict(control=16980, data=16981, client_control=16982,
             client_data=16983, observer=16984)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(4 * 1024 ** 2):
            h.update(chunk)
    return h.hexdigest()


def file_identity(path):
    s = Path(path).stat()
    return {k: getattr(s, "st_" + k) for k in ("dev", "ino", "size", "mtime_ns", "ctime_ns")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def worker_environment():
    return {
        "DJINN_ENABLE_RING_TURNOVER": "1",
        "DJINN_RING_TURNOVER_ALLOWED_MODELS": ",".join(original.ROSTER[k]["model_id"] for k in KEYS),
        "GENIE_VMU_RING_THRESHOLD": "0", "GENIE_VMU_RING_BUFFER_GB": "25",
        "GENIE_VMU_TEXT_CAP_GB": "26", "GENIE_VMU_TEXT_RATIO": "0.90",
        "GENIE_VMU_DATA_RATIO": "0.067", "GENIE_VMU_STACK_RATIO": "0.033",
        "GENIE_VMU_OS_RESERVE_GB": "2", "GENIE_VMU_SAFETY_MARGIN_GB": "1",
        "GENIE_VMU_MIN_VIABLE_GB": "6", "GENIE_VMU_SESSION_ARENA_MB": "1",
        "DJINN_RING_REQUIRE_VMU": "1", "DJINN_RING_STREAMING_SLOTS": "2",
        "DJINN_RING_SLOT_SIZING": "exact", "DJINN_RING_RESIDENT_ALIASES": "separate",
        "DJINN_RING_RESIDENCY_POLICY": "registration",
        "DJINN_SESSION_LEASE_TIMEOUT_SECONDS": "7200",
        "DJINN_MODEL_REGISTRATION_TIMEOUT_S": "1200",
    }


def fixed_fields(stage):
    require(stage in {"control", "roster"}, "unknown qualification stage")
    return dict(schema=SCHEMA, profile="actual_roster_a40", stage=stage,
        trace=["llama7b"] if stage == "control" else list(TRACE),
        generated_tokens=50, batch=1, dtype="float16", attention="eager",
        stop_on_eos=False, do_sample=False, native_repeats=2,
        gpu_weight_budget_bytes=25*GIB, ring_capacity_bytes=25*GIB,
        text_capacity_bytes=26*GIB, host_budget_bytes=96*GIB,
        host_headroom_bytes=16*GIB, client_host_limit_bytes=4*GIB,
        device_limit_bytes=36*GIB, device_headroom_bytes=4*GIB,
        deadline_s=1800, monitor_query_timeout_s=30,
        monitor_nominal_period_s=1.0, ports=dict(PORTS), atol=0.0, rtol=0.0,
        timing_comparison=False, original_model_qualified=False,
        upstream_revision_recovered=False, current_build_revalidation=True,
        worker_environment=worker_environment(),
        forward_contract=dict(input_length=128, attention_mask="all_ones",
            position_ids="arange_128", use_cache=True, return_dict=True,
            output="full_raw_float32_logits", native_repeats=2))


def make_scope(receipt, *, stage="roster"):
    require(receipt.get("schema") == "r9ai-assets/1" and
            receipt.get("completed") is True and receipt.get("payloads_verified") is True,
            "complete, payload-verified actual assets required")
    require(set(receipt["models"]) == set(KEYS), "complete actual roster required")
    spec = fixed_fields(stage)
    spec["asset_receipt_sha256"] = fingerprint(receipt)
    spec["models"] = {}
    for key in KEYS:
        row = receipt["models"][key]
        require(row.get("completed") is True and row.get("payloads_verified") is True,
                "partial model assets cannot launch")
        inv = row["geometry"]["inventory"]
        members = inv["members"]
        weights = [m for m in members if m["kind"] == "parameter" or m["persistent"]]
        offset = 0
        for m in weights:
            offset = (offset + 15) // 16 * 16 + m["logical_bytes"]
        spec["models"][key] = dict(
            model_id=row["model_id"], revision=row["revision"], snapshot=row["snapshot"],
            identity_kind="resolved_upstream_git_revision_not_recovered_submission_revision",
            checkpoint_manifest=copy.deepcopy(row["checkpoint_manifest"]),
            config=copy.deepcopy(row["config"]),
            input_ids=list(row["input_ids"]), forward_input_ids=list(row["forward_input_ids"]),
            tokenizer=copy.deepcopy(row["tokenizer"]),
            input_construction=copy.deepcopy(row["input_construction"]),
            expected_weight_bytes=row["geometry"]["fp16_unique_parameter_bytes"],
            expected_ring_bytes=offset,
            expected_aux_bytes=row["geometry"]["constructor_auxiliary_bytes"],
            g50_logits_shape=[1, 1, row["config"]["vocab_size"]],
            p128_logits_shape=[1, 128, row["config"]["vocab_size"]],
            meta_inventory=copy.deepcopy(inv),
            weight_header_inventory=copy.deepcopy(row["weight_header_inventory"]))
    validate_scope(spec)
    return spec


def validate_scope(spec, files=False):
    fixed = fixed_fields(spec.get("stage"))
    require(set(spec) == set(fixed) | {"models", "asset_receipt_sha256"}, "scope fields differ")
    require(all(spec[k] == v and type(spec[k]) is type(v) for k, v in fixed.items()),
            "prospective resource/execution profile differs")
    require(re.fullmatch("[0-9a-f]{64}", spec["asset_receipt_sha256"]) is not None,
            "asset receipt identity missing")
    require(set(spec["models"]) == set(KEYS), "actual roster differs")
    roots = set()
    for key in KEYS:
        row, declared = spec["models"][key], original.ROSTER[key]
        require(row["model_id"] == declared["model_id"] and
                re.fullmatch("[0-9a-f]{40}", row["revision"]) is not None,
                "actual pinned model identity required")
        base = Path(row["snapshot"])
        require(base.is_absolute() and base.name == row["revision"] and base.parent.name == "snapshots"
                and base.parent.parent.name == "models--" + row["model_id"].replace("/", "--"),
                "snapshot/cache identity differs")
        roots.add(str(base.parent.parent.parent))
        cfg = row["config"]
        expected_cfg = original.config_values(key, tiny=False)
        require(cfg.get("architectures") == [declared["class"]], "actual model class differs")
        for field in ("model_type", "hidden_size", "intermediate_size",
                      "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                      "vocab_size", "max_position_embeddings", "tie_word_embeddings", "use_cache"):
            require(cfg.get(field) == expected_cfg[field], "actual geometry/config differs: " + key + "/" + field)
        if key == "phi2":
            require(cfg.get("partial_rotary_factor") == .4 and cfg.get("qk_layernorm", False) is False,
                    "unsupported Phi rotary/qk contract")
        for name, length in (("input_ids", 23), ("forward_input_ids", 128)):
            ids = row[name]
            require(isinstance(ids, list) and len(ids) == length and
                    all(type(v) is int and 0 <= v < cfg["vocab_size"] for v in ids),
                    "actual input vector differs")
        require(row["input_ids"] == row["forward_input_ids"][:23], "input prefix contract differs")
        shapes = original.parameter_shapes(key, tiny=False)
        expected_weight = sum(math.prod(shape) * 2 for shape in shapes.values())
        inv = row["meta_inventory"]
        weights = [m for m in inv["members"] if m["kind"] == "parameter"]
        require({m["name"]: m["shape"] for m in weights} == {k: list(v) for k, v in shapes.items()},
                "actual constructor parameter names/shapes differ")
        require(len(weights) == len(shapes) == len({m["storage_group"] for m in weights}),
                "unqualified tied/duplicate parameter storage")
        require(all(m["dtype"] == "torch.float16" and m["persistent"] and m["device"] == "meta"
                    and m["logical_bytes"] == math.prod(m["shape"])*2 for m in weights),
                "constructor FP16 geometry differs")
        aux = [m for m in inv["members"] if m["kind"] == "buffer"]
        require(all(not m["persistent"] for m in aux), "unqualified persistent buffer")
        require(row["expected_weight_bytes"] == inv["unique_weight_bytes"] == expected_weight
                and 0 < expected_weight <= spec["gpu_weight_budget_bytes"], "unique weight budget/geometry differs")
        offset = 0
        for m in weights:
            offset = (offset+15)//16*16 + m["logical_bytes"]
        require(row["expected_ring_bytes"] == offset <= spec["ring_capacity_bytes"], "aligned ring budget differs")
        require(row["expected_aux_bytes"] == inv["unique_auxiliary_bytes"] == sum(m["logical_bytes"] for m in aux),
                "auxiliary accounting differs")
        require(row["g50_logits_shape"] == [1,1,cfg["vocab_size"]] and
                row["p128_logits_shape"] == [1,128,cfg["vocab_size"]], "full output geometry differs")
        manifest = row["checkpoint_manifest"]
        require("config.json" in manifest and "tokenizer.json" in manifest and
                any(n.endswith(".safetensors") for n in manifest), "incomplete weight/tokenizer manifest")
        for name, info in manifest.items():
            q = Path(name)
            require(not q.is_absolute() and q.parts and ".." not in q.parts and
                    type(info["size"]) is int and info["size"] > 0 and
                    re.fullmatch("[0-9a-f]{64}", info["sha256"]) is not None, "invalid checkpoint member")
        if files:
            verify_model_files(row)
    require(len(roots) == 1, "one explicit materialized HF cache required")
    return spec


def verify_model_files(row):
    base, manifest = Path(row["snapshot"]), row["checkpoint_manifest"]
    for name, info in manifest.items():
        path = base / name
        before = file_identity(path)
        require(path.is_file() and before["size"] == info["size"], "checkpoint missing/size changed")
        require(file_sha(path) == info["sha256"] and file_identity(path) == before,
                "checkpoint hash changed/during verification")
    require(json.loads((base / "config.json").read_text()) == row["config"], "scope config differs from payload")
    for index in base.glob("*.safetensors.index.json"):
        require(index.name in manifest, "unmanifested safetensors index")
        require(set(json.loads(index.read_text())["weight_map"].values()) <= set(manifest),
                "weight shards not in manifest")
    require(all(p.name in manifest for p in base.glob("*.safetensors")), "unmanifested safetensors weights")


def load_scope(path, verify_payloads=True):
    return validate_scope(json.loads(Path(path).read_text()), files=verify_payloads)


def cache_root(spec):
    return str(Path(spec["models"][KEYS[0]]["snapshot"]).parent.parent.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("control", "roster"), default="roster")
    args = parser.parse_args()
    spec = make_scope(json.loads(args.assets.read_text()), stage=args.stage)
    validate_scope(spec, files=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(spec, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(scope_sha256=fingerprint(spec), stage=args.stage, gpu_executed=False)))


if __name__ == "__main__":
    main()
