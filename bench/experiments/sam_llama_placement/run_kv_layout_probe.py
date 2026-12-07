"""Run four matched resident-KV blocks on the calibrated GPU model. Use --list or --check before timing."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


BENCH = Path(__file__).resolve().parents[2]
ROOT = BENCH.parent
LOCKS = Path("/tmp/djinn-resource-locks")


def cells():
    order = (("native", "dense", False), ("djinn", "spare", True),
             ("djinn", "dense", False), ("native", "spare", True),
             ("native", "spare", False), ("djinn", "dense", True),
             ("djinn", "spare", False), ("native", "dense", True))
    for block in range(4):
        for cap in ((19.5, 16.5) if block % 2 else (16.5, 19.5)):
            for index in range(len(order)):
                yield block, cap, *order[(index + 2 * block) % len(order)]


def inspect_gpu():
    def query(option, fields):
        return subprocess.check_output(
            ["nvidia-smi", "-i", "0", f"--{option}={fields}", "--format=csv,noheader,nounits"],
            text=True).strip()

    name, uuid, driver, total, used, free = query(
        "query-gpu", "name,uuid,driver_version,memory.total,memory.used,memory.free").split(", ")
    return dict(name=name, uuid=uuid, driver=driver, total_mib=int(total), used_mib=int(used),
                free_mib=int(free), compute_processes=len(query("query-compute-apps", "pid").splitlines()))


def llama_snapshot(profile):
    from workload.models import resolve_snapshot
    return resolve_snapshot(os.environ.get("DJINN_LLAMA_SNAPSHOT", profile["llama_snapshot"]))


def inputs(manifest, baseline):
    profile = json.loads(manifest.read_bytes())["baseline"]
    from experiments.sam2_edit_recovery.prepare_inputs import DEFAULT_ASSETS
    assets = DEFAULT_ASSETS
    checkpoint = assets / "checkpoints/sam2.1_hiera_tiny.pt"
    sam_repo = assets / "sam2"
    snapshot = llama_snapshot(profile)
    files = {snapshot / name: digest for name, digest in profile["llama_assets"].items()}
    files[checkpoint] = profile["sam_assets"]["checkpoint_sha256"]
    files[baseline / "baseline-images/oracle.json"] = profile["sam_oracle_sha256"]
    for tenant in ("alice", "bob"):
        for i, frame in enumerate(profile["sam_assets"][tenant + "_frames"]):
            files[baseline / "inputs" / tenant / f"{i:05}.jpg"] = frame["file_sha256"]
    required = [*files, sam_repo / "sam2/build_sam.py", baseline / "llama-19.5.json",
                baseline / "inputs/input_manifest.json"]
    return files, sam_repo, profile, [str(path) for path in required if not path.is_file()]


def verify_files(files, sam_repo, profile, baseline):
    if (json.loads((baseline / "inputs/input_manifest.json").read_bytes()) != profile["sam_assets"]
            or json.loads((baseline / "llama-19.5.json").read_bytes())["oracle_sha256"] != profile["llama_oracle_sha256"]):
        raise ValueError("prepared inputs or Llama oracle differ from the frozen manifest")
    for path, expected in files.items():
        # The frozen Hub snapshot uses Git blob IDs for ordinary files and SHA-256 for LFS objects.
        digest = sha1(f"blob {path.stat().st_size}\0".encode()) if len(expected) == 40 else sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"asset content differs from the frozen manifest: {path}")
    revision = subprocess.check_output(["git", "-C", sam_repo, "rev-parse", "HEAD"], text=True).strip()
    if revision != profile["sam_assets"]["sam2_revision"]:
        raise ValueError("SAM checkout differs from the frozen revision")
    subprocess.run(["git", "-C", sam_repo, "diff", "--quiet", "HEAD", "--", "sam2"], check=True)


def idle(gpu, expected_name):
    return gpu["name"] == expected_name and gpu["compute_processes"] == 0 and gpu["free_mib"] >= 19.5 * 1024


def summarize(out, manifest):
    config = json.loads(manifest.read_bytes())
    manifest_id = sha256(manifest.read_bytes()).hexdigest()
    deadline = config["deadlines_ns"]["decode"]
    groups = {}
    pairs = {}
    for block, cap, arm, layout, warm in cells():
        cell = f"block-{block}-{cap}-{arm}-{layout}-{'warm' if warm else 'cold'}"
        row = json.loads((out / (cell + ".json")).read_bytes())
        expected = (block, cap, arm, layout, warm, 11, manifest_id)
        identity = tuple(row[k] for k in ("block", "cap_gib", "arm", "kv_layout", "prewarmed",
                                          "live_prefixes", "manifest_sha256"))
        if identity != expected:
            raise ValueError(f"wrong identity in {cell}")
        key = (cap, arm, warm)
        group = groups.setdefault(key, dict(cap_gib=cap, arm=arm, prewarmed=warm, matched=0,
                                           dense_admitted=0, spare_admitted=0, dense_on_time=0, spare_on_time=0,
                                           admission_gains=0, admission_losses=0, deadline_gains=0, deadline_losses=0,
                                           over_quote=0, setup_refused=0))
        if row["status"] == "setup_refused":
            if (row["stage"] not in ("setup", "retaining prefixes") or row["refusal"]["code"] != "RESOURCE_EXHAUSTED"
                    or "sample" in row):
                raise ValueError(f"invalid setup refusal in {cell}")
            group["setup_refused"] += 1
            continue
        if row["status"] != "complete" or row.get("exact_sam_resume") is not True:
            raise ValueError(f"missing exact follow-up in {cell}")
        sample = row["sample"]
        receipt = sample["receipt"]
        ok = receipt["status"] == "ok"
        on_time = ok and receipt["received_ns"] <= deadline
        destination = (64 << 20) + (128 << 10) if layout == "dense" else 0
        prefill = (64 << 20) + ((128 << 10) if layout == "spare" else 0)
        peak_growth = sample["peak_allocated"] - sample["initial_memory"]["allocated"]
        quote = config["execution_profile"]["decode_workspace_bytes"] + destination
        within = peak_growth <= quote
        if (sample["deadline_ns"] != deadline or sample["admitted"] != ok or sample["on_time"] != on_time
                or sample["destination_bytes"] != destination or sample["prefill_kv_bytes"] != prefill
                or sample["new_kv_backing_bytes"] != (destination if ok else 0)
                or sample["within_decode_quote"] != within or sample["quoted_peak_growth_bytes"] != quote
                or sample["peak_reserved"] > int(cap * (1 << 30))
                or (ok and (receipt["logits"] != [config["baseline"]["llama_oracle_sha256"]]
                            or receipt["revision"] != 2 or receipt["seq_length"] != 513))
                or (not ok and receipt.get("reason") != "physical_hbm_reservation")):
            raise ValueError(f"inconsistent measurements in {cell}")
        group["over_quote"] += int(not within)
        pairs.setdefault((key, block), {})[layout] = (ok, on_time)
    for (key, _), pair in pairs.items():
        if len(pair) == 2:
            group = groups[key]
            group["matched"] += 1
            for i, metric in enumerate(("admission", "deadline")):
                dense, spare = pair["dense"][i], pair["spare"][i]
                suffix = ("admitted", "on_time")[i]
                group["dense_" + suffix] += dense
                group["spare_" + suffix] += spare
                group[metric + "_gains"] += spare and not dense
                group[metric + "_losses"] += dense and not spare
    return list(groups.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--score", action="store_true", help="grade a completed pilot from disk")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.list:
        for block, cap, arm, layout, warm in cells():
            print(block, cap, arm, layout, "warm" if warm else "cold", sep="\t")
        return
    if args.score:
        if not args.output or not args.manifest:
            parser.error("--score needs --output and --manifest")
        print(json.dumps(summarize(args.output, args.manifest), indent=2))
        return
    if not args.baseline or not args.manifest or (not args.check and not args.output):
        parser.error("--baseline and --manifest are required; timing also needs a new --output directory")
    baseline, manifest = args.baseline.resolve(), args.manifest.resolve()
    files, sam_repo, profile, missing = inputs(manifest, baseline)
    gpu = inspect_gpu()
    expected_gpu = profile["gpu"].split(",")[0].strip()
    state = dict(utc=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(), gpu=gpu, expected_gpu=expected_gpu,
                 manifest_sha256=sha256(manifest.read_bytes()).hexdigest(), missing_files=missing,
                 enough_idle_gpu=idle(gpu, expected_gpu), assets_verified=False, ready=idle(gpu, expected_gpu) and not missing)
    if state["ready"]:
        try:
            verify_files(files, sam_repo, profile, baseline)
            state["assets_verified"] = True
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            state.update(ready=False, asset_error=str(error))
    if args.check:
        print(json.dumps(state, indent=2))
        return 0 if state["ready"] else 2
    if not state["ready"]:
        sys.exit(json.dumps(state, indent=2))

    env = dict(os.environ, DJINN_LLAMA_SNAPSHOT=str(llama_snapshot(profile)),
               PYTHONPATH=f"{BENCH}:{ROOT}:{baseline}/sam-deps", DJINN_IMPORT_MODE="managed",
               CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               TQDM_DISABLE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    for key in ("PYTORCH_ALLOC_CONF", "CUDA_LAUNCH_BLOCKING", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    out = args.output.resolve()
    out.mkdir()
    state["source"] = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    (out / "host.json").write_text(json.dumps(state, indent=2) + "\n")
    LOCKS.mkdir(exist_ok=True)
    for block, cap, arm, layout, warm in cells():
        cell = f"block-{block}-{cap}-{arm}-{layout}-{'warm' if warm else 'cold'}"
        command = [sys.executable, "-B", "-m", "experiments.sam_llama_placement.kv_layout_probe",
                   "--cap", str(cap), "--block", str(block), "--arm", arm, "--kv-layout", layout,
                   "--manifest", str(manifest), "--inputs", str(baseline / "inputs"),
                   "--sam-oracle", str(baseline / "baseline-images/oracle.json"),
                   "--llama-oracle", str(baseline / "llama-19.5.json"), "--output", str(out / (cell + ".json"))]
        if warm:
            command.append("--prewarm")
        with ExitStack() as stack:
            for name in ("host-performance.lock", "gpu0.lock"):
                lock = stack.enter_context((LOCKS / name).open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not idle(inspect_gpu(), expected_gpu):
                sys.exit(f"device occupied before {cell}")
            with (out / (cell + ".log")).open("x") as log:
                subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not idle(inspect_gpu(), expected_gpu):
                sys.exit(f"device occupied after {cell}; this block requires review")
        print(cell, flush=True)
    (out / "summary.json").write_text(json.dumps(summarize(out, manifest), indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
