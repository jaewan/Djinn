"""R9-AC metadata-only readiness: no checkpoint tensor payloads or CUDA.

Inventory runs using only the standard library, including over SSH stdin. It
reads small metadata/tokenizer files, bounded safetensors headers, and file
stats; it never loads or hashes the tensor payload. Missing inputs are not a
failed experiment, and available bytes are not a correctness qualification.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import struct
import subprocess
import sys

SCHEMA = "r9ac-original-model-readiness/1"
MODEL_IDS = (
    "meta-llama/Llama-2-13b-hf", "meta-llama/Llama-2-70b-hf",
    "meta-llama/Llama-2-7b-hf", "mistralai/Mistral-7B-v0.1", "microsoft/phi-2",
    "NousResearch/Llama-2-7b-hf", "facebook/opt-30b", "facebook/opt-66b",
    "gpt2", "gpt2-medium", "distilgpt2", "Qwen/Qwen2.5-7B-Instruct",
)
DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2,
    "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1}
MAX_HEADER = 16 * 1024 * 1024
MAX_METADATA = 32 * 1024 * 1024


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def metadata(path):
    path = Path(path)
    row = {"path": str(path), "exists": path.exists(), "is_symlink": path.is_symlink()}
    if not path.is_file():
        return dict(row, materialized=False)
    size = path.stat().st_size
    if size > MAX_METADATA:
        raise ValueError("metadata exceeds bounded read: " + str(path))
    data = path.read_bytes()
    return dict(row, materialized=bool(data), bytes=size, sha256=sha_bytes(data),
                resolved_path=str(path.resolve()))


def safe_member(root, name):
    # HF index members are snapshot-relative paths, never blob-directory paths.
    relative = Path(name)
    if not name or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("escaping/empty checkpoint member: " + repr(name))
    candidate = root / relative
    if candidate.is_file() and not candidate.resolve().is_relative_to(root.parent.parent):
        raise ValueError("checkpoint symlink escapes its model cache: " + str(candidate))
    return candidate


def safetensors_header(path):
    """Validate header and extent without reading a single tensor-payload byte."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("short safetensors prefix")
        length = struct.unpack("<Q", prefix)[0]
        if not 1 <= length <= MAX_HEADER or 8 + length > size:
            raise ValueError("invalid safetensors header extent")
        header_bytes = stream.read(length)
    header = json.loads(header_bytes)
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be an object")
    tensors, ranges = {}, []
    for name, value in header.items():
        if name == "__metadata__":
            continue
        shape, dtype, offsets = value["shape"], value["dtype"], value["data_offsets"]
        if (not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape)
                or dtype not in DTYPE_BYTES or not isinstance(offsets, list)
                or len(offsets) != 2 or any(type(n) is not int for n in offsets)):
            raise ValueError("invalid tensor metadata")
        start, end = offsets
        elements = math.prod(shape)
        if start < 0 or end - start != elements * DTYPE_BYTES[dtype] or 8 + length + end > size:
            raise ValueError("tensor extent/shape mismatch")
        tensors[name] = {"shape": shape, "dtype": dtype, "bytes": end - start, "numel": elements}
        if end > start:
            ranges.append((start, end))
    ranges.sort()
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
        raise ValueError("overlapping safetensors payloads")
    if not tensors:
        raise ValueError("empty safetensors checkpoint")
    return {"header_bytes_read": 8 + length, "header_sha256": sha_bytes(prefix + header_bytes),
        "tensors": tensors, "tensor_bytes": sum(t["bytes"] for t in tensors.values()),
        "numel": sum(t["numel"] for t in tensors.values())}


def weight_route(snapshot, filename):
    snapshot = Path(snapshot)
    route = {"entry": filename, "available": False, "payload_read": False,
             "payload_digest_verified": False, "files": []}
    entry = snapshot / filename
    if not entry.exists() and not entry.is_symlink():
        return dict(route, reason="entry absent")
    try:
        if filename.endswith(".index.json"):
            route["index"] = metadata(entry)
            index = json.loads(entry.read_text())
            mapping = index["weight_map"]
            if not isinstance(mapping, dict) or not mapping or any(
                    not isinstance(k, str) or not isinstance(v, str) for k, v in mapping.items()):
                raise ValueError("empty/malformed weight map")
            names = sorted(set(mapping.values()))
        else:
            mapping, names = None, [filename]
        headers = {}
        for name in names:
            path = safe_member(snapshot, name)
            row = {"file": name, "materialized": path.is_file() and path.stat().st_size > 0,
                "resolved_path": str(path.resolve()), "is_symlink": path.is_symlink(),
                "bytes": path.stat().st_size if path.is_file() else None}
            route["files"].append(row)
            if not row["materialized"]:
                raise ValueError("missing/dangling/empty weight member: " + name)
            if name.endswith(".safetensors"):
                details = safetensors_header(path)
                headers[name] = details.pop("tensors")
                row.update(details)
        if mapping is not None and headers:
            if any(shard not in headers or key not in headers[shard] for key, shard in mapping.items()):
                raise ValueError("index tensor missing from named safetensors shard")
            actual = [(key, shard) for shard, tensors in headers.items() for key in tensors]
            if len(actual) != len(mapping) or any(mapping.get(k) != s for k, s in actual):
                raise ValueError("safetensors/index mapping not exact")
        route.update(available=True, total_file_bytes=sum(r["bytes"] for r in route["files"]),
            tensor_bytes=sum(r.get("tensor_bytes", 0) for r in route["files"]) if headers else None,
            tensor_numel=sum(r.get("numel", 0) for r in route["files"]) if headers else None,
            validation="bounded headers and file extents" if headers else "file materialization/stat only; no pickle load")
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        route["reason"] = type(error).__name__ + ": " + str(error)
    return route


def inspect_snapshot(path):
    path = Path(path)
    config = metadata(path / "config.json")
    value = json.loads((path / "config.json").read_text()) if config["materialized"] else None
    tokenizer_names = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json",
        "special_tokens_map.json", "vocab.json", "merges.txt", "generation_config.json")
    tokenizer = {n: metadata(path / n) for n in tokenizer_names}
    has = lambda name: tokenizer[name]["materialized"]
    tokenizer_materialized = has("tokenizer.json") or has("tokenizer.model") or (has("vocab.json") and has("merges.txt"))
    routes = [weight_route(path, n) for n in ("model.safetensors.index.json",
        "model.safetensors", "pytorch_model.bin.index.json", "pytorch_model.bin")]
    return {"revision": path.name, "revision_is_commit_shaped": bool(re.fullmatch(r"[0-9a-f]{40}", path.name)),
        "path": str(path), "config": config, "config_content": value, "tokenizer_files": tokenizer,
        "tokenizer_inputs_materialized": tokenizer_materialized, "tokenizer_constructed": False,
        "weight_routes": routes, "checkpoint_inputs_materialized": bool(config["materialized"]
            and tokenizer_materialized and any(r["available"] for r in routes)),
        "original_submitted_revision_recovered": False,
        "correctness_qualified": False, "gpu_qualified": False}


def inventory(roots):
    rows = []
    for root_name in roots:
        root = Path(root_name).expanduser().absolute()
        models = []
        for model_id in MODEL_IDS:
            model = root / ("models--" + model_id.replace("/", "--"))
            snapshots = model / "snapshots"
            refs = {str(p.relative_to(model / "refs")): p.read_text().strip()
                for p in (model / "refs").rglob("*") if p.is_file()} if (model / "refs").is_dir() else {}
            models.append({"model_id": model_id, "cache_directory_present": model.is_dir(), "refs": refs,
                "snapshots": [inspect_snapshot(p) for p in sorted(snapshots.iterdir()) if p.is_dir()]
                    if snapshots.is_dir() else []})
        rows.append({"path": str(root), "exists": root.is_dir(), "models": models})
    versions = {}
    for package in ("torch", "transformers", "accelerate", "safetensors", "tokenizers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    mem = {}
    if Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable"}:
                mem[key + "_bytes"] = int(value.strip().split()[0]) * 1024
    return {"schema": SCHEMA, "hostname": platform.node(), "python": platform.python_version(),
        "executable": sys.executable, "home_directory": str(Path.home()), "versions": versions,
        "cpu_memory_observation": mem, "roots": rows, "torch_imported": "torch" in sys.modules,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "scope": "Only listed user cache roots; absence is not global-machine absence. No payload loads, GPU queries, or downloads."}


def llama_geometry(layers, hidden, intermediate, query_heads, kv_heads, vocab=32000, tokens=2048):
    if any(type(v) is not int or v <= 0 for v in
           (layers, hidden, intermediate, query_heads, kv_heads, vocab, tokens)) or hidden % query_heads:
        raise ValueError("positive integral divisible geometry required")
    head_dim = hidden // query_heads
    # Untied input/output embeddings, no linear biases, two RMSNorms/block + final.
    params = 2*vocab*hidden + layers*(2*hidden*hidden + 2*hidden*kv_heads*head_dim
                 + 3*hidden*intermediate + 2*hidden) + hidden
    return {"layers": layers, "hidden_size": hidden, "intermediate_size": intermediate,
        "num_attention_heads": query_heads, "num_key_value_heads": kv_heads,
        "vocab_size": vocab, "tokens": tokens, "parameter_numel": params,
        "fp16_weight_bytes": params*2, "one_fp16_hidden_activation_bytes": tokens*hidden*2,
        "full_float32_logits_bytes": tokens*vocab*4,
        "fp16_kv_bytes_per_token": 2*layers*kv_heads*head_dim*2,
        "fp16_kv_bytes_at_tokens": 2*layers*kv_heads*head_dim*2*tokens,
        "one_float32_eager_attention_score_bytes": query_heads*tokens*tokens*4,
        "one_float32_dense_mask_bytes": tokens*tokens*4,
        "assumptions": "Declared Llama geometry, batch 1, fp16 untied weights, fp32 returned logits. Not recovered checkpoint metadata or measured peak. Whitebox use_cache=False: KV column is counterfactual, not its allocation. Context copies, workspace, attention temporaries, ring slots and host staging require extra budget."}


def meta_probe(configs):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("meta construction requires CUDA hidden and Python -B")
    import torch
    import transformers
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized before meta probe")
    rows = []
    for label, config in configs.items():
        row = {"label": label, "config_source": config["source"], "checkpoint_qualified": False}
        try:
            values = dict(config["config"])
            model_type = values.pop("model_type")
            cfg = transformers.AutoConfig.for_model(model_type, **values)
            cfg._attn_implementation = "eager"
            with torch.device("meta"):
                model = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float16)
            params = list(model.parameters())
            buffers = list(model.buffers())
            if not params or any(p.device.type != "meta" for p in params + buffers):
                raise RuntimeError("construction materialized a non-meta tensor")
            row.update(constructible=True, model_class=type(model).__name__,
                unique_parameter_numel=sum(p.numel() for p in params),
                unique_parameter_bytes=sum(p.numel()*p.element_size() for p in params),
                buffer_bytes=sum(p.numel()*p.element_size() for p in buffers),
                all_parameters_and_buffers_meta=True)
            del model, params, buffers
        except (ValueError, TypeError, RuntimeError, ImportError) as error:
            row.update(constructible=False, error=type(error).__name__ + ": " + str(error))
        rows.append(row)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized by meta construction")
    return {"torch": torch.__version__, "transformers": transformers.__version__,
        "cuda_initialized": False, "rows": rows,
        "scope": "Class/shape construction only, no tokenizer, checkpoint values, execution, GPU or semantic correctness."}


def tokenizer_probe(snapshot):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("tokenizer probe requires CUDA hidden and Python -B")
    import torch
    import transformers
    snapshot = Path(snapshot)
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Exactly the source expression shared by the three legacy whitebox scripts.
    prompt = "The future of AI is" + " context token" * (2048 // 4)
    encoded = tokenizer(prompt, padding=True, truncation=True, max_length=2048)
    ids = encoded["input_ids"]
    if torch.cuda.is_initialized():
        raise RuntimeError("tokenizer probe initialized CUDA")
    return {"snapshot": str(snapshot), "revision": snapshot.name,
        "transformers": transformers.__version__, "tokenizer_class": type(tokenizer).__name__,
        "prompt": prompt, "max_length": 2048, "padding": True, "input_ids": ids,
        "actual_tokens": len(ids), "fp16_hidden_bytes_if_13b_hidden5120": len(ids)*5120*2,
        "cuda_initialized": False, "checkpoint_weights_loaded": False,
        "scope": "Actual tokenizer at this MIRROR revision; not recovery of submitted13B token IDs or checkpoint."}


def acquire(out, remotes):
    here = Path(__file__).resolve().parent
    repo = here.parents[2]
    sys.path.insert(0, str(repo))
    from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, verify, write_json
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("capture requires CUDA hidden and Python -B")
    sources = list(here.glob("*.py")) + list(here.glob("*.md")) + [repo / name for name in (
        "OSDI_Paper/Texts/Sec6_Evaluation.tex",
        "OSDI_Evaluation/resubmission_replay/original_axes/READINESS.md",
        "OSDI_Evaluation/resubmission_replay/original_axes/common_endpoint.py",
        "OSDI_Evaluation/capacity_rebase/output_oracle.py",
        "OSDI_Evaluation/capacity_rebase/djinn_public_arm.py",
        "OSDI_Evaluation/exp3_whitebox_debugging/scripts/benchmark_djinn_resume.py",
        "OSDI_Evaluation/exp3_whitebox_debugging/scripts/benchmark_recompute.py",
        "OSDI_Evaluation/exp3_whitebox_debugging/scripts/benchmark_manual_offload.py",
        "OSDI_Evaluation/exp1_semantic_scheduler/traces/multimodel_7b_n30.json")]
    out = snapshot(out, sources)
    inventories = {"local": inventory([str(Path.home()/".cache/huggingface/hub")])}
    write_json(out / "inventory_local.json", inventories["local"])
    for remote in remotes:
        if remote not in {"ut", "na1"}:
            raise ValueError("only owner-named read-only SSH hosts are allowed")
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", remote,
            "env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python3 -B - inventory"]
        result = subprocess.run(cmd, input=Path(__file__).read_text(), capture_output=True, text=True, timeout=40)
        write_json(out / ("ssh_" + remote + ".json"), {"command": cmd, "returncode": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr, "source_sha256": digest(__file__)})
        if result.returncode != 0:
            raise RuntimeError("remote metadata inventory failed: " + remote)
        inventories[remote] = json.loads(result.stdout)
        write_json(out / ("inventory_" + remote + ".json"), inventories[remote])
        if remote == "ut":
            candidates = [s for root in inventories[remote]["roots"] for model in root["models"]
                if model["model_id"] == "NousResearch/Llama-2-7b-hf" for s in model["snapshots"]
                if s["checkpoint_inputs_materialized"]]
            if len(candidates) == 1:
                command = "env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -B - tokenizer --snapshot " + shlex.quote(candidates[0]["path"])
                argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", remote, command]
                tok = subprocess.run(argv, input=Path(__file__).read_text(), capture_output=True, text=True, timeout=40)
                write_json(out/"tokenizer_ut_command.json", {"command": argv, "returncode": tok.returncode,
                    "stdout": tok.stdout, "stderr": tok.stderr, "source_sha256": digest(__file__)})
                if tok.returncode == 0:
                    write_json(out/"tokenizer_ut.json", json.loads(tok.stdout))
    geometry = {"llama_13b_assumption": llama_geometry(40, 5120, 13824, 40, 40),
                "llama_70b_assumption": llama_geometry(80, 8192, 28672, 64, 8)}
    write_json(out / "geometry.json", geometry)
    configs = {}
    for label, values in geometry.items():
        configs[label] = {"source": "declared geometry assumption; actual checkpoint/config unavailable",
            "config": {"model_type": "llama", "num_hidden_layers": values["layers"],
                **{k: values[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "vocab_size")},
                "max_position_embeddings": 4096, "tie_word_embeddings": False}}
    for host, inv in inventories.items():
        for root in inv["roots"]:
            for model in root["models"]:
                if model["model_id"] not in {"NousResearch/Llama-2-7b-hf", "gpt2"}:
                    continue
                for snap in model["snapshots"]:
                    if snap["config_content"]:
                        configs[host + ":" + model["model_id"] + "@" + snap["revision"]] = {
                            "source": snap["config"]["resolved_path"], "config": snap["config_content"]}
    write_json(out / "meta_construction.json", meta_probe(configs))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(repo))
    cmd = [sys.executable, "-B", "-m", "pytest", str(here/"test_readiness.py"),
        "-q", "-p", "no:cacheprovider", "--import-mode=importlib", "--junitxml=" + str(out/"junit.xml")]
    result = subprocess.run(cmd, env=env, cwd=repo, capture_output=True, text=True, timeout=90)
    (out/"pytest.log").write_text(result.stdout + result.stderr)
    write_json(out/"tests.json", {"command": cmd, "exit_code": result.returncode,
        "full_repository_suite": False, "gpu_tests": False})
    entries = json.loads((out/"source_manifest.json").read_text())["files"]
    changes = [r["original"] for r in entries if r["sha256"] != digest(r["original"])]
    write_json(out/"source_boundary.json", {"changed_sources": changes,
        "executed_helper_sha256": digest(__file__), "source_unchanged": not changes})
    write_json(out/"summary.json", {"schema": SCHEMA, "metadata_capture_complete": True,
        "cpu_tests_pass": result.returncode == 0, "source_unchanged": not changes,
        "gpu_qualification": False, "original_13b_70b_ready": False,
        "note": "Missing inputs and runner glue remain; see report. No full weight payload read/hash/load."})
    seal(out)
    manifest = verify(out)
    print(json.dumps({"out": str(out), "manifest_sha256": digest(out/"manifest.json"),
        "files": len(manifest["files"]), "tests_exit": result.returncode, "source_changes": changes}))
    return 0 if result.returncode == 0 and not changes else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inv = commands.add_parser("inventory")
    inv.add_argument("--root", action="append")
    tok = commands.add_parser("tokenizer")
    tok.add_argument("--snapshot", type=Path, required=True)
    cap = commands.add_parser("capture")
    cap.add_argument("--out", type=Path, required=True)
    cap.add_argument("--remote", action="append", default=[])
    args = parser.parse_args()
    if args.command == "inventory":
        print(json.dumps(inventory(args.root or [str(Path.home()/".cache/huggingface/hub")]), allow_nan=False))
        return 0
    if args.command == "tokenizer":
        print(json.dumps(tokenizer_probe(args.snapshot), allow_nan=False))
        return 0
    return acquire(args.out.resolve(), args.remote)


if __name__ == "__main__":
    raise SystemExit(main())
