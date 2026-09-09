"""M0 requirement 8: two real checkpoints under one public model name.

Requirement 8 is that "different model contents under the same public model name
do not alias", and is explicit that two ordinary loads of one unchanged Hub
revision do not test the collision -- it has to be constructed from distinct
checkpoint revisions, adapters, or deliberately modified weights.

The existing oracle for this (``test_asplos_m0_text_identity.py``) runs against a
worker double and a *fake* ``transformers``, so it pins the fingerprint contract
but proves nothing about real weight loading. This builds two genuine
``distilgpt2`` checkpoints that differ in one weight tensor, publishes them as two
revisions of the same public name in a scratch Hugging Face cache, and drives the
production ``DjinnServer``.

Why this is the hard case: a Djinn client holds a ghost, so it cannot hash weight
values to tell two checkpoints apart. Its only content identity is the public
name, the pinned revision, the resolved config and the parameter signature -- and
here name, config, shapes and dtypes are all *identical*. Only the revision
distinguishes them. If it did not, the worker's fingerprint-keyed cache would
serve one tenant the other's weights.

The oracle is differential, and both tenants live in one worker at once:

1. load revision A and revision B as separate ghosts;
2. forward A, forward B, then forward A **again** -- A's second result must equal
   its first, so registering B did not displace or overwrite A's entry;
3. A and B must return different values, since their weights differ;
4. each must match a fully resident local reference loaded from *its own*
   checkpoint directory, and must not match the other's reference.

Step 4 is what makes step 3 meaningful: two different-but-wrong answers would
also satisfy step 3.

Nothing is downloaded and nothing is written into the user's real cache: the
scratch cache root is built by copying one cached snapshot and is removed by the
caller. The modified checkpoint is generated data and must never be committed.

Resource protocol: the caller holds the locks. Run as

    flock -s /tmp/djinn-resource-locks/host-performance.lock \\
    flock -x /tmp/djinn-resource-locks/gpu0.lock \\
    python scripts/asplos_m0_checkpoint_identity.py --report <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from asplos_experiment import (
    launch_logged_process,
    stop_logged_process,
    wait_for_log_marker,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

SERVER_CONTROL_PORT = 15980
SERVER_DATA_PORT = 15981
CLIENT_CONTROL_PORT = 15982
CLIENT_DATA_PORT = 15983

DEFAULT_MODEL = "distilgpt2"
DEFAULT_SOURCE_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
PROMPT_TOKENS = [15496, 11, 616, 1438, 318]

# Forty hex characters so huggingface_hub treats each as a commit sha and resolves
# it straight to snapshots/<sha> without needing a refs/ entry.
REVISION_A = "aaaaaaaa1111111111111111111111111111aaaa"
REVISION_B = "bbbbbbbb2222222222222222222222222222bbbb"

# The single deliberate content difference between the two checkpoints. Same
# shape, same dtype, same architecture: only the values differ, which is exactly
# the residual aliasing case FingerprintPolicy's own comment names.
MODIFIED_TENSOR = "transformer.h.5.mlp.c_proj.weight"
MODIFIED_SCALE = 1.25


CLIENT_CODE = r'''
import json, os, sys
from importlib.abc import MetaPathFinder

attempted_server_imports = []


class Sentinel(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "djinn.server" or fullname.startswith("djinn.server."):
            attempted_server_imports.append(fullname)
            raise ModuleNotFoundError("client boundary forbids " + fullname, name=fullname)
        return None


sys.meta_path.insert(0, Sentinel())

import torch
import djinn
import transformers

model_id = os.environ["DJINN_MODEL_ID"]
revision_a = os.environ["DJINN_REVISION_A"]
revision_b = os.environ["DJINN_REVISION_B"]
input_ids = torch.tensor([json.loads(os.environ["DJINN_PROMPT"])])

report = {"client_torch_cuda_devices": torch.cuda.device_count()}

init_result = djinn.init(
    server_address=os.environ["DJINN_SERVER_ADDRESS"],
    auto_connect=True,
    intercept_huggingface=True,
)
report["init_status"] = init_result.get("status")


def fingerprint_of(model):
    """The identity the client actually sends, read through the public manager."""
    from djinn.core.enhanced_model_manager import get_model_manager

    fingerprint, _ = get_model_manager()._compute_fingerprint(
        model.model, model_id=model.model_id
    )
    return fingerprint


# Same public name, two pinned revisions.
model_a = transformers.AutoModelForCausalLM.from_pretrained(model_id, revision=revision_a)
model_b = transformers.AutoModelForCausalLM.from_pretrained(model_id, revision=revision_b)
report["is_ghost_a"] = bool(getattr(model_a.model, "_djinn_ghost_metadata", {}).get("ghost"))
report["is_ghost_b"] = bool(getattr(model_b.model, "_djinn_ghost_metadata", {}).get("ghost"))
report["revision_a_seen"] = getattr(model_a.model, "_djinn_ghost_metadata", {}).get("revision")
report["revision_b_seen"] = getattr(model_b.model, "_djinn_ghost_metadata", {}).get("revision")

fp_a = fingerprint_of(model_a)
fp_b = fingerprint_of(model_b)
report["fingerprint_a"] = fp_a
report["fingerprint_b"] = fp_b
report["fingerprints_differ"] = fp_a != fp_b

# The config the client resolved must be identical, so the differing
# fingerprints above cannot be explained by anything except the revision.
def config_dict(model):
    config = getattr(model.model, "config", None)
    if config is None:
        return {}
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    config = dict(config)
    # The resolved config records which revision produced it; that is the very
    # thing under test, so comparing it would make this check circular.
    for key in ("_djinn_revision", "revision", "_commit_hash", "_name_or_path"):
        config.pop(key, None)
    return config


config_a = config_dict(model_a)
config_b = config_dict(model_b)
report["config_keys"] = len(config_a)
report["configs_identical"] = json.dumps(
    config_a, sort_keys=True, default=str
) == json.dumps(config_b, sort_keys=True, default=str)

# Interleaved so both registrations are live in the worker at the same time.
logits_a1 = model_a(input_ids).logits.float().cpu()
logits_b1 = model_b(input_ids).logits.float().cpu()
logits_a2 = model_a(input_ids).logits.float().cpu()

report["a_stable_after_b_registered_max_abs_err"] = float(
    (logits_a1 - logits_a2).abs().max()
)
report["a_vs_b_max_abs_err"] = float((logits_a1 - logits_b1).abs().max())
report["logits_shape"] = list(logits_a1.shape)

torch.save(logits_a1, os.environ["DJINN_REMOTE_A"])
torch.save(logits_b1, os.environ["DJINN_REMOTE_B"])

report["server_imports"] = attempted_server_imports
print("CLIENT_REPORT=" + json.dumps(report), flush=True)
'''


SERVER_CODE = r'''
import asyncio, json, os

async def main():
    import torch
    info = {"torch_cuda_devices": torch.cuda.device_count()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
    print("SERVER_INFO=" + json.dumps(info), flush=True)

    from djinn.server.server import DjinnServer, ServerConfig

    server = DjinnServer(ServerConfig(
        node_id="asplos-m0-checkpoint-identity",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    await server.start()
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "600")))
    finally:
        await server.stop()

asyncio.run(main())
'''


REFERENCE_CODE = r'''
import json, os
import torch, transformers

mode = os.environ["DJINN_REFERENCE_MODE"]
if mode == "gpu-fp16":
    if not torch.cuda.is_available():
        raise RuntimeError("checkpoint-identity fp16 reference requires the worker GPU")
    device = torch.device("cuda:0")
    dtype = torch.float16
elif mode == "cpu-fp32":
    device = torch.device("cpu")
    dtype = torch.float32
else:
    raise RuntimeError("unknown reference mode: " + mode)
input_ids = torch.tensor([json.loads(os.environ["DJINN_PROMPT"])], device=device)
report = {}
for label in ("A", "B"):
    # Loaded straight from the checkpoint directory, so this reference cannot
    # be affected by revision resolution or by anything Djinn does. Match the
    # production worker's fp16 device and kernels: comparing its fp16 A40 result
    # against a CPU fp32 reference and then requiring exact top-k order makes a
    # quantization tie look like checkpoint aliasing (observed on the first A40
    # Job-1 gate for tokens whose fp16 logits were exactly equal).
    path = os.environ["DJINN_SNAPSHOT_" + label]
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype
    ).eval().to(device)
    with torch.no_grad():
        logits = model(input_ids).logits.float().cpu()
    torch.save(logits, os.environ["DJINN_LOCAL_" + label])
    report["shape_" + label] = list(logits.shape)
    del model
    torch.cuda.empty_cache()

local_a = torch.load(os.environ["DJINN_LOCAL_A"], weights_only=True)
local_b = torch.load(os.environ["DJINN_LOCAL_B"], weights_only=True)
# If the two checkpoints did not actually differ, everything below would pass
# vacuously, so state the difference the references themselves observe.
report["local_a_vs_b_max_abs_err"] = float((local_a - local_b).abs().max())
report["reference_mode"] = mode
report["reference_device"] = (
    torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
)
report["reference_dtype"] = str(dtype)
print("REFERENCE_REPORT=" + json.dumps(report), flush=True)
'''


def _source_snapshot(model_id: str, source_revision: str) -> Path:
    """Locate one cached snapshot to copy; never downloads."""
    roots = [
        os.environ.get("HF_HUB_CACHE"),
        os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
        os.path.expanduser("~/.cache/huggingface/hub"),
    ]
    folder = "models--" + model_id.replace("/", "--")
    for root in roots:
        if not root:
            continue
        candidate = Path(root) / folder / "snapshots" / source_revision
        if (candidate / "model.safetensors").exists():
            return candidate
    raise SystemExit(
        f"{model_id}@{source_revision} is not in any known Hugging Face cache root with safetensors; "
        "this harness never downloads."
    )


def _snapshot_hashes(snapshot: Path) -> dict:
    hashes = {}
    for item in sorted(snapshot.iterdir()):
        if item.is_file():
            hashes[item.name] = hashlib.sha256(item.read_bytes()).hexdigest()
    return hashes


def _build_two_revisions(
    model_id: str, source_revision: str, cache_root: Path
) -> dict:
    """Publish two revisions of one public name that differ in one tensor.

    Files are copied rather than symlinked so the scratch cache is standalone and
    removing it cannot touch the user's real cache blobs.
    """
    from safetensors.torch import load_file, save_file

    source = _source_snapshot(model_id, source_revision)
    folder = cache_root / ("models--" + model_id.replace("/", "--"))
    snapshots = folder / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)

    built = {}
    for revision, modify in ((REVISION_A, False), (REVISION_B, True)):
        target = snapshots / revision
        target.mkdir(parents=True, exist_ok=False)
        for item in source.iterdir():
            # copy2 follows symlinks, which is what makes the copy standalone.
            shutil.copy2(item, target / item.name)
        if modify:
            weights_path = target / "model.safetensors"
            tensors = load_file(str(weights_path))
            if MODIFIED_TENSOR not in tensors:
                raise SystemExit(
                    f"{MODIFIED_TENSOR} is not in {model_id}; cannot construct the "
                    "content difference this oracle depends on"
                )
            tensors[MODIFIED_TENSOR] = tensors[MODIFIED_TENSOR] * MODIFIED_SCALE
            save_file(tensors, str(weights_path), metadata={"format": "pt"})
        built[revision] = target

    return {
        "source_snapshot": str(source),
        "source_revision": source_revision,
        "source_files_sha256": _snapshot_hashes(source),
        "cache_root": str(cache_root),
        "revision_a_path": str(built[REVISION_A]),
        "revision_b_path": str(built[REVISION_B]),
        "modified_tensor": MODIFIED_TENSOR,
        "modified_scale": MODIFIED_SCALE,
    }


def _extract(prefix: str, text: str):
    for line in text.splitlines():
        if line.startswith(prefix):
            return json.loads(line[len(prefix):])
    return None


def _write_summary(scratch: Path, summary: dict) -> None:
    try:
        (scratch / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    except Exception as exc:  # pragma: no cover
        print(f"could not write summary: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--source-revision", default=DEFAULT_SOURCE_REVISION)
    parser.add_argument("--server-cuda", default="0")
    parser.add_argument("--report", default=None)
    parser.add_argument(
        "--cache-root",
        default=None,
        help=(
            "where to build the two-revision scratch cache. Defaults to a "
            "'hf_cache' directory inside the report directory. Generated model "
            "data: never point this inside the repository."
        ),
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="leave the built checkpoints in place for inspection",
    )
    args = parser.parse_args()

    scratch = (
        Path(args.report)
        if args.report
        else REPO_ROOT / "artifacts/asplos/m0_checkpoint_identity_scratch"
    )
    scratch.mkdir(parents=True, exist_ok=False)
    if args.cache_root:
        cache_parent = Path(args.cache_root).resolve()
        if cache_parent == REPO_ROOT or REPO_ROOT in cache_parent.parents:
            raise SystemExit("--cache-root must not be inside the repository")
        cache_parent.mkdir(parents=True, exist_ok=True)
        cache_root = cache_parent / (
            f"djinn-m0-checkpoint-{os.getpid()}-{uuid.uuid4().hex}"
        )
    else:
        cache_root = scratch / "hf_cache"
    cache_root.mkdir(parents=True, exist_ok=False)

    paths = {
        "DJINN_REMOTE_A": scratch / "remote_a.pt",
        "DJINN_REMOTE_B": scratch / "remote_b.pt",
        "DJINN_LOCAL_A": scratch / "local_a.pt",
        "DJINN_LOCAL_B": scratch / "local_b.pt",
        "DJINN_CPU_A": scratch / "cpu_a.pt",
        "DJINN_CPU_B": scratch / "cpu_b.pt",
    }

    summary: dict = {
        "model_id": args.model_id,
        "prompt_tokens": PROMPT_TOKENS,
        "revision_a": REVISION_A,
        "revision_b": REVISION_B,
        "server_cuda_visible_devices": args.server_cuda,
    }

    try:
        summary["checkpoints"] = _build_two_revisions(
            args.model_id, args.source_revision, cache_root
        )
        print(json.dumps(summary["checkpoints"], indent=2))

        base = os.environ.copy()
        base["PYTHONPATH"] = str(REPO_ROOT)
        base["PYTHONUNBUFFERED"] = "1"
        # Thread-count hazard fix (2026-08-07) -- see asplos_fleet_fanout.py's
        # identical comment for the full measured account.
        for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            base[_var] = "1"
        # Both the worker and the client resolve against the scratch cache only.
        base["HF_HUB_OFFLINE"] = "1"
        base["HF_HUB_CACHE"] = str(cache_root)
        base["HF_HOME"] = str(cache_root.parent)
        base["TRANSFORMERS_CACHE"] = str(cache_root)

        workload = {
            "DJINN_MODEL_ID": args.model_id,
            "DJINN_REVISION_A": REVISION_A,
            "DJINN_REVISION_B": REVISION_B,
            "DJINN_PROMPT": json.dumps(PROMPT_TOKENS),
            "DJINN_SNAPSHOT_A": summary["checkpoints"]["revision_a_path"],
            "DJINN_SNAPSHOT_B": summary["checkpoints"]["revision_b_path"],
        }

        server_env = dict(base)
        server_env.update(workload)
        server_env.update(
            {
                "CUDA_VISIBLE_DEVICES": args.server_cuda,
                "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
                "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
                "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
                "HOLD_SECONDS": "900",
            }
        )
        server_log_path = scratch / "server.log"
        server, server_log_handle = launch_logged_process(
            [sys.executable, "-c", SERVER_CODE],
            server_log_path,
            env=server_env,
            cwd=str(REPO_ROOT),
        )

        try:
            ready, server_log_text = wait_for_log_marker(
                server, server_log_path, "SERVER_READY", 180
            )
            server_log = server_log_text.splitlines()
            for line in server_log:
                if line.startswith("SERVER_INFO="):
                    summary["server_info"] = json.loads(line[len("SERVER_INFO="):])
            summary["server_ready"] = ready
            if not ready:
                summary["error"] = "server did not become ready"
                summary["server_log_tail"] = server_log[-40:]
                _write_summary(scratch, summary)
                return 2

            client_env = dict(base)
            client_env.update(workload)
            client_env.update({key: str(path) for key, path in paths.items()})
            client_env.update(
                {
                    "CUDA_VISIBLE_DEVICES": "",
                    "GENIE_CONTROL_PORT": str(CLIENT_CONTROL_PORT),
                    "GENIE_DATA_PORT": str(CLIENT_DATA_PORT),
                    "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                }
            )
            client = subprocess.run(
                [sys.executable, "-c", CLIENT_CODE],
                capture_output=True,
                text=True,
                timeout=1800,
                env=client_env,
                cwd=str(REPO_ROOT),
            )
            summary["client_returncode"] = client.returncode
            (scratch / "client.stdout.log").write_text(client.stdout)
            (scratch / "client.stderr.log").write_text(client.stderr)
            summary["client"] = _extract("CLIENT_REPORT=", client.stdout)
            if client.returncode != 0:
                summary["client_stdout_tail"] = client.stdout[-3000:]
                summary["client_stderr_tail"] = client.stderr[-4000:]
                summary["server_log_tail"] = server_log[-40:]
                _write_summary(scratch, summary)
                return 3
        finally:
            server_returncode, server_log_text = stop_logged_process(
                server, server_log_handle, server_log_path
            )
            summary["server_returncode"] = server_returncode
            server_log = server_log_text.splitlines()
            summary["server_log_tail"] = server_log[-40:]

        ref_env = dict(base)
        ref_env.update(workload)
        ref_env.update({key: str(path) for key, path in paths.items()})
        # Run only after the worker has terminated, on the same physical GPU
        # and precision as the worker, so this is a resident execution-equivalence
        # oracle rather than a cross-device fp32-vs-fp16 ranking test.
        ref_env["CUDA_VISIBLE_DEVICES"] = args.server_cuda
        ref_env["DJINN_REFERENCE_MODE"] = "gpu-fp16"
        reference = subprocess.run(
            [sys.executable, "-c", REFERENCE_CODE],
            capture_output=True,
            text=True,
            timeout=1800,
            env=ref_env,
            cwd=str(REPO_ROOT),
        )
        summary["reference_returncode"] = reference.returncode
        (scratch / "gpu-reference.stdout.log").write_text(reference.stdout)
        (scratch / "gpu-reference.stderr.log").write_text(reference.stderr)
        summary["reference"] = _extract("REFERENCE_REPORT=", reference.stdout)
        if reference.returncode != 0:
            summary["reference_stderr_tail"] = reference.stderr[-4000:]
            _write_summary(scratch, summary)
            return 4

        cpu_ref_env = dict(ref_env)
        cpu_ref_env["CUDA_VISIBLE_DEVICES"] = ""
        cpu_ref_env["DJINN_REFERENCE_MODE"] = "cpu-fp32"
        cpu_ref_env["DJINN_LOCAL_A"] = str(paths["DJINN_CPU_A"])
        cpu_ref_env["DJINN_LOCAL_B"] = str(paths["DJINN_CPU_B"])
        cpu_reference = subprocess.run(
            [sys.executable, "-c", REFERENCE_CODE],
            capture_output=True,
            text=True,
            timeout=1800,
            env=cpu_ref_env,
            cwd=str(REPO_ROOT),
        )
        summary["cpu_reference_returncode"] = cpu_reference.returncode
        (scratch / "cpu-reference.stdout.log").write_text(cpu_reference.stdout)
        (scratch / "cpu-reference.stderr.log").write_text(cpu_reference.stderr)
        summary["cpu_reference"] = _extract(
            "REFERENCE_REPORT=", cpu_reference.stdout
        )
        if cpu_reference.returncode != 0:
            summary["cpu_reference_stderr_tail"] = cpu_reference.stderr[-4000:]
            _write_summary(scratch, summary)
            return 5

        import torch

        remote_a = torch.load(paths["DJINN_REMOTE_A"], weights_only=True)
        remote_b = torch.load(paths["DJINN_REMOTE_B"], weights_only=True)
        local_a = torch.load(paths["DJINN_LOCAL_A"], weights_only=True)
        local_b = torch.load(paths["DJINN_LOCAL_B"], weights_only=True)
        cpu_a = torch.load(paths["DJINN_CPU_A"], weights_only=True)
        cpu_b = torch.load(paths["DJINN_CPU_B"], weights_only=True)

        def err(x, y):
            return round(float((x - y).abs().max()), 6)

        def tie_aware_topk(remote, cpu, k=5, boundary_epsilon=0.05):
            remote_last = remote[0, -1]
            cpu_last = cpu[0, -1]
            observed = remote_last.topk(k).indices.tolist()
            cpu_values, cpu_indices = cpu_last.topk(k)
            boundary = float(cpu_values[-1])
            allowed = set(
                torch.nonzero(cpu_last >= boundary - boundary_epsilon)
                .flatten().tolist()
            )
            return {
                "k": k,
                "boundary_epsilon": boundary_epsilon,
                "remote_topk": observed,
                "cpu_topk": cpu_indices.tolist(),
                "cpu_boundary": boundary,
                "remote_tokens_within_cpu_boundary_class": set(observed) <= allowed,
            }

        summary["correctness"] = {
            # Each tenant against its OWN checkpoint's resident reference.
            "a_vs_own_reference_max_abs_err": err(remote_a, local_a),
            "b_vs_own_reference_max_abs_err": err(remote_b, local_b),
            "a_matches_own_reference": bool(
                torch.allclose(remote_a, local_a, rtol=1e-2, atol=5e-2)
            ),
            "b_matches_own_reference": bool(
                torch.allclose(remote_b, local_b, rtol=1e-2, atol=5e-2)
            ),
            "a_equals_gpu_fp16_reference": bool(torch.equal(remote_a, local_a)),
            "b_equals_gpu_fp16_reference": bool(torch.equal(remote_b, local_b)),
            "a_matches_cpu_fp32_reference": bool(
                torch.allclose(remote_a, cpu_a, rtol=1e-2, atol=5e-2)
            ),
            "b_matches_cpu_fp32_reference": bool(
                torch.allclose(remote_b, cpu_b, rtol=1e-2, atol=5e-2)
            ),
            "a_cpu_fp32_tie_aware_topk": tie_aware_topk(remote_a, cpu_a),
            "b_cpu_fp32_tie_aware_topk": tie_aware_topk(remote_b, cpu_b),
            # ...and against the OTHER checkpoint's, which must not match. This is
            # the aliasing check: matching both would mean the content difference
            # was too small to detect, not that isolation held.
            "a_vs_other_reference_max_abs_err": err(remote_a, local_b),
            "b_vs_other_reference_max_abs_err": err(remote_b, local_a),
            "a_matches_other_reference": bool(
                torch.allclose(remote_a, local_b, rtol=1e-2, atol=5e-2)
            ),
            "b_matches_other_reference": bool(
                torch.allclose(remote_b, local_a, rtol=1e-2, atol=5e-2)
            ),
            "top5_a_remote": remote_a[0, -1].topk(5).indices.tolist(),
            "top5_a_local": local_a[0, -1].topk(5).indices.tolist(),
            "top5_b_remote": remote_b[0, -1].topk(5).indices.tolist(),
            "top5_b_local": local_b[0, -1].topk(5).indices.tolist(),
        }

        _write_summary(scratch, summary)
        print(json.dumps(summary["correctness"], indent=2))
        print("client=", json.dumps(summary.get("client"), indent=2))
        print("reference=", json.dumps(summary.get("reference"), indent=2))
        print(f"artifact written to {scratch}")

        client_report = summary.get("client") or {}
        reference_report = summary.get("reference") or {}
        cpu_reference_report = summary.get("cpu_reference") or {}
        correctness = summary["correctness"]
        ok = (
            client_report.get("init_status") == "success"
            and client_report.get("is_ghost_a") is True
            and client_report.get("is_ghost_b") is True
            and client_report.get("revision_a_seen") == REVISION_A
            and client_report.get("revision_b_seen") == REVISION_B
            and client_report.get("client_torch_cuda_devices") == 0
            and client_report.get("server_imports") == []
            and client_report.get("logits_shape") == [1, len(PROMPT_TOKENS), 50257]
            and reference_report.get("shape_A") == [1, len(PROMPT_TOKENS), 50257]
            and reference_report.get("shape_B") == [1, len(PROMPT_TOKENS), 50257]
            and reference_report.get("reference_dtype") == "torch.float16"
            and cpu_reference_report.get("reference_dtype") == "torch.float32"
            # The two checkpoints genuinely differ, per the references themselves.
            and (reference_report.get("local_a_vs_b_max_abs_err") or 0) > 0.1
            # Identity: same name, identical config, different revision ->
            # different fingerprint.
            and client_report.get("configs_identical") is True
            and client_report.get("fingerprints_differ") is True
            # No bleed: A is unchanged after B registered in the same worker.
            and client_report.get("a_stable_after_b_registered_max_abs_err") == 0.0
            and (client_report.get("a_vs_b_max_abs_err") or 0) > 0.1
            # Each tenant got its own content, and not the other's.
            and correctness["a_matches_own_reference"]
            and correctness["b_matches_own_reference"]
            and correctness["a_equals_gpu_fp16_reference"]
            and correctness["b_equals_gpu_fp16_reference"]
            and correctness["a_matches_cpu_fp32_reference"]
            and correctness["b_matches_cpu_fp32_reference"]
            and correctness["a_cpu_fp32_tie_aware_topk"][
                "remote_tokens_within_cpu_boundary_class"
            ]
            and correctness["b_cpu_fp32_tie_aware_topk"][
                "remote_tokens_within_cpu_boundary_class"
            ]
            and not correctness["a_matches_other_reference"]
            and not correctness["b_matches_other_reference"]
            and correctness["top5_a_remote"] == correctness["top5_a_local"]
            and correctness["top5_b_remote"] == correctness["top5_b_local"]
        )
        return 0 if ok else 1
    finally:
        if not args.keep_cache:
            # ~700 MB of generated checkpoints; never leave them lying around and
            # never let them reach a commit.
            shutil.rmtree(cache_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
