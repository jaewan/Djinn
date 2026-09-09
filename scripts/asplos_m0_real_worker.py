"""M0 north-star check against the REAL production worker.

Every other ASPLOS M0 oracle in this repository answers the protocol with a
loopback worker double.  This one boots ``djinn.server.server.DjinnServer`` and
drives it from a separate CPU-only client process, so it is the only evidence
that the doubles match production.

What it establishes:

- a client process with no visible CUDA and no ``djinn.server`` import loads a
  standard Hugging Face model through ordinary ``from_pretrained`` and calls it
  ordinarily, after exactly one ``djinn.init(...)``;
- the forward runs on a real GPU in the worker process;
- the returned logits match a fully resident local CPU reference.

Deliberate limits:

- the worker executes in fp16, so agreement is numerically justified, not
  bit-exact; the report records max/mean absolute error and top-k agreement;
- one client, one model, no parking, no idle interval, no second tenant;
- the model must already be in the Hugging Face cache. Nothing is downloaded.

Resource protocol: the caller must hold the locks. Run it as

    flock -s /tmp/djinn-resource-locks/host-performance.lock \\
    flock -x /tmp/djinn-resource-locks/gpu0.lock \\
    python scripts/asplos_m0_real_worker.py --report <dir>

with ``--server-cuda 0``. The client is always launched with CUDA hidden.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from asplos_experiment import (
    launch_logged_process,
    stop_logged_process,
    wait_for_log_marker,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# ASPLOS band. Requested ports are asserted, never silently substituted.
SERVER_CONTROL_PORT = 15930
SERVER_DATA_PORT = 15931
CLIENT_CONTROL_PORT = 15940
CLIENT_DATA_PORT = 15941

DEFAULT_MODEL = "distilgpt2"
DEFAULT_MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
PROMPT_TOKENS = [15496, 11, 616, 1438, 318]


SERVER_CODE = r'''
import asyncio, json, os, sys

async def main():
    import torch
    info = {"torch_cuda_devices": torch.cuda.device_count()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
    print("SERVER_INFO=" + json.dumps(info), flush=True)

    from djinn.server.server import DjinnServer, ServerConfig

    server = DjinnServer(ServerConfig(
        node_id="asplos-m0-real-worker",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    started = await server.start()
    print("SERVER_STARTED=" + json.dumps(bool(started)), flush=True)
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "300")))
    finally:
        await server.stop()

asyncio.run(main())
'''


CLIENT_CODE = r'''
import json, os, sys
from importlib.abc import MetaPathFinder

attempted_server_imports = []


class Sentinel(MetaPathFinder):
    """The client boundary, enforced rather than assumed."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "djinn.server" or fullname.startswith("djinn.server."):
            attempted_server_imports.append(fullname)
            raise ModuleNotFoundError("client boundary forbids " + fullname, name=fullname)
        return None


sys.meta_path.insert(0, Sentinel())

import torch

report = {
    "client_torch_cuda_devices": torch.cuda.device_count(),
    "client_torch_version": torch.__version__,
    # None means a CPU-only wheel: the decisive check for M0 requirement 1,
    # as opposed to a CUDA build with its devices hidden.
    "client_torch_version_cuda": torch.version.cuda,
    "client_cuda_available": torch.cuda.is_available(),
    "client_executable": sys.executable,
}

# Prove the environment rather than asserting it: a CPU-only wheel plus, when
# run under scripts/asplos_cpu_only_client.sh, device nodes that are no longer
# character devices and an nvidia-smi that cannot execute.
import stat as _stat
import subprocess as _subprocess

try:
    _st = os.stat("/dev/nvidia0")
    report["client_dev_nvidia0_is_chardev"] = _stat.S_ISCHR(_st.st_mode)
except FileNotFoundError:
    report["client_dev_nvidia0_is_chardev"] = None
try:
    _smi = _subprocess.run(["nvidia-smi"], capture_output=True, timeout=60)
    report["client_nvidia_smi_returncode"] = _smi.returncode
except Exception as _exc:
    report["client_nvidia_smi_returncode"] = "%s: %s" % (type(_exc).__name__, _exc)

import djinn

init_result = djinn.init(
    server_address=os.environ["DJINN_SERVER_ADDRESS"],
    auto_connect=True,
    intercept_huggingface=True,
)
report["init_status"] = init_result.get("status")
report["init_error"] = init_result.get("error")
report["init_gpu_count"] = init_result.get("gpu_count")

import transformers

model = transformers.AutoModelForCausalLM.from_pretrained(
    os.environ["DJINN_MODEL_ID"], revision=os.environ["DJINN_MODEL_REVISION"]
)
report["wrapper_type"] = type(model).__name__
report["is_ghost"] = bool(
    getattr(model.model, "_djinn_ghost_metadata", {}).get("ghost")
)
report["model_revision_seen"] = getattr(
    model.model, "_djinn_ghost_metadata", {}
).get("revision")

input_ids = torch.tensor([json.loads(os.environ["DJINN_PROMPT"])])
out = model(input_ids)

report["output_type"] = type(out).__name__
report["output_has_logits_attr"] = hasattr(out, "logits")
# Ordinary Hugging Face usage: this is the access pattern real code writes.
try:
    logits = out.logits
    report["ordinary_logits_access"] = "ok"
except AttributeError as exc:
    report["ordinary_logits_access"] = "AttributeError: %s" % exc
    logits = out if torch.is_tensor(out) else None
if logits is not None:
    # Mapping and tuple access must keep working alongside attribute access.
    try:
        report["mapping_access_matches"] = bool(
            torch.equal(out["logits"], logits)
        )
    except Exception as exc:
        report["mapping_access_matches"] = "error: %s" % exc
report["past_key_values_is_none"] = getattr(out, "past_key_values", "absent") is None

report["logits_shape"] = None if logits is None else list(logits.shape)
report["logits_dtype"] = None if logits is None else str(logits.dtype)
report["server_imports"] = attempted_server_imports
if logits is not None:
    torch.save(logits.float().cpu(), os.environ["DJINN_REMOTE_LOGITS"])

# Second scenario: a captured tensor program, materialized on the worker.
# Deterministic input so the expected value needs no reference run: ones * 2 + 1.
captured = torch.ones(4, 8, device="remote_accelerator:0")
program = captured * 2 + 1
try:
    materialized = program.materialize()
    report["materialize_type"] = type(materialized).__name__
    report["materialize_is_lazy"] = type(materialized).__name__ == "LazyTensor"
    report["materialize_shape"] = list(materialized.shape)
    report["materialize_correct"] = bool(
        torch.allclose(materialized, torch.full((4, 8), 3.0))
    )
except BaseException as exc:
    report["materialize_error"] = "%s: %s" % (type(exc).__name__, exc)

report["server_imports"] = attempted_server_imports
print("CLIENT_REPORT=" + json.dumps(report), flush=True)
'''


REFERENCE_CODE = r'''
import json, os
import torch, transformers

model = transformers.AutoModelForCausalLM.from_pretrained(
    os.environ["DJINN_MODEL_ID"], revision=os.environ["DJINN_MODEL_REVISION"]
).eval()
input_ids = torch.tensor([json.loads(os.environ["DJINN_PROMPT"])])
with torch.no_grad():
    logits = model(input_ids).logits.float()
torch.save(logits, os.environ["DJINN_LOCAL_LOGITS"])
print("REFERENCE_REPORT=" + json.dumps({
    "logits_shape": list(logits.shape),
    "logits_dtype": str(logits.dtype),
}), flush=True)
'''


def _cache_root_for(model_id: str, revision: str):
    """Find a cache root that actually holds ``model_id``.

    The ambient ``HF_HUB_CACHE`` on this host does not contain every cached model,
    and inheriting it blindly turned "the model is not in the root you configured"
    into a confusing offline-download failure deep in ``huggingface_hub``. This
    harness previously relied on its pytest wrapper to set the right root, so it
    failed whenever it was run any other way -- which the M0 gate runner
    immediately hit. Resolve the root against the model instead, so the harness is
    self-sufficient.
    """
    candidates = [
        os.environ.get("HF_HUB_CACHE"),
        os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
        os.path.expanduser("~/.cache/huggingface/hub"),
    ]
    folder = "models--" + model_id.replace("/", "--")
    for root in candidates:
        if root and (Path(root) / folder / "snapshots" / revision).is_dir():
            return Path(root)
    return None


def _hf_env(model_id: str, revision: str) -> dict:
    """Read-only use of an already-populated cache; never downloads."""
    root = _cache_root_for(model_id, revision)
    if root is None:
        raise SystemExit(
            f"{model_id}@{revision} is not in any known Hugging Face cache root; this harness "
            "never downloads. Populate the cache or set HF_HUB_CACHE."
        )
    return {
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_CACHE": str(root),
        "HF_HOME": str(root.parent),
        "TRANSFORMERS_CACHE": str(root),
    }


def _extract(prefix: str, text: str):
    for line in text.splitlines():
        if line.startswith(prefix):
            return json.loads(line[len(prefix):])
    return None


def _write_summary(scratch, summary):
    """Persist the report on every path, including failures."""
    try:
        (scratch / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    except Exception as exc:  # pragma: no cover - diagnostics must not mask errors
        print(f"could not write summary: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--server-cuda", default="0")
    parser.add_argument("--report", default=None, help="artifact directory")
    parser.add_argument(
        "--client-python",
        default=None,
        help=(
            "interpreter for the client and reference processes. Point this at a "
            "CPU-only-wheel environment to run the decisive M0 requirement-1 "
            "check instead of merely hiding CUDA devices."
        ),
    )
    args = parser.parse_args()

    scratch = Path(args.report) if args.report else REPO_ROOT / "artifacts/asplos/m0_real_worker_scratch"
    scratch.mkdir(parents=True, exist_ok=False)
    remote_logits = scratch / "remote_logits.pt"
    local_logits = scratch / "local_logits.pt"

    client_python = args.client_python or sys.executable
    base = os.environ.copy()
    base.update(_hf_env(args.model_id, args.model_revision))
    base["PYTHONPATH"] = str(REPO_ROOT)
    base["PYTHONUNBUFFERED"] = "1"
    base["DJINN_MODEL_REVISION"] = args.model_revision
    # Thread-count hazard fix (2026-08-07) -- see asplos_fleet_fanout.py's
    # identical comment for the full measured account.
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        base[_var] = "1"

    server_env = dict(base)
    server_env.update(
        {
            "CUDA_VISIBLE_DEVICES": args.server_cuda,
            "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
            "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
            # Do not expose diagnostics on every interface.
            "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
            "HOLD_SECONDS": "300",
        }
    )

    server_log_path = scratch / "server.log"
    server, server_log_handle = launch_logged_process(
        [sys.executable, "-c", SERVER_CODE],
        server_log_path,
        env=server_env,
        cwd=str(REPO_ROOT),
    )

    summary: dict = {
        "client_python": client_python,
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "prompt_tokens": PROMPT_TOKENS,
        "server_cuda_visible_devices": args.server_cuda,
        "server_data_port": SERVER_DATA_PORT,
    }
    server_log: list[str] = []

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
            _write_summary(scratch, summary)
            return 2

        client_env = dict(base)
        client_env.update(
            {
                # The whole point: the client cannot see a GPU.
                "CUDA_VISIBLE_DEVICES": "",
                "GENIE_CONTROL_PORT": str(CLIENT_CONTROL_PORT),
                "GENIE_DATA_PORT": str(CLIENT_DATA_PORT),
                "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                "DJINN_MODEL_ID": args.model_id,
                "DJINN_PROMPT": json.dumps(PROMPT_TOKENS),
                "DJINN_REMOTE_LOGITS": str(remote_logits),
            }
        )
        client = subprocess.run(
            [client_python, "-c", CLIENT_CODE],
            capture_output=True,
            text=True,
            timeout=900,
            env=client_env,
            cwd=str(REPO_ROOT),
        )
        summary["client_returncode"] = client.returncode
        (scratch / "client.stdout.log").write_text(client.stdout)
        (scratch / "client.stderr.log").write_text(client.stderr)
        summary["client"] = _extract("CLIENT_REPORT=", client.stdout)
        if client.returncode != 0:
            summary["client_stderr_tail"] = client.stderr[-4000:]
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
    ref_env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "DJINN_MODEL_ID": args.model_id,
            "DJINN_PROMPT": json.dumps(PROMPT_TOKENS),
            "DJINN_LOCAL_LOGITS": str(local_logits),
        }
    )
    reference = subprocess.run(
        [client_python, "-c", REFERENCE_CODE],
        capture_output=True,
        text=True,
        timeout=900,
        env=ref_env,
        cwd=str(REPO_ROOT),
    )
    summary["reference_returncode"] = reference.returncode
    (scratch / "reference.stdout.log").write_text(reference.stdout)
    (scratch / "reference.stderr.log").write_text(reference.stderr)
    summary["reference"] = _extract("REFERENCE_REPORT=", reference.stdout)
    if reference.returncode != 0:
        summary["reference_stderr_tail"] = reference.stderr[-4000:]
        _write_summary(scratch, summary)
        return 4

    import torch

    remote = torch.load(remote_logits, weights_only=True)
    local = torch.load(local_logits, weights_only=True)
    delta = (remote - local).abs()
    summary["correctness"] = {
        "shape_match": list(remote.shape) == list(local.shape),
        "max_abs_err": round(float(delta.max()), 6),
        "mean_abs_err": round(float(delta.mean()), 6),
        "argmax_last_match": int(remote[0, -1].argmax()) == int(local[0, -1].argmax()),
        "top5_remote": remote[0, -1].topk(5).indices.tolist(),
        "top5_local": local[0, -1].topk(5).indices.tolist(),
        # fp16 worker vs fp32 reference: justified, not bit-exact.
        "allclose_fp16_tolerance": bool(
            torch.allclose(remote, local, rtol=1e-2, atol=5e-2)
        ),
    }

    _write_summary(scratch, summary)
    print(json.dumps(summary["correctness"], indent=2))
    print("client=", json.dumps(summary.get("client"), indent=2))
    print(f"artifact written to {scratch}")

    correctness = summary["correctness"]
    client_report = summary.get("client") or {}
    ok = (
        correctness["shape_match"]
        and correctness["argmax_last_match"]
        and correctness["allclose_fp16_tolerance"]
        and correctness["top5_remote"] == correctness["top5_local"]
        and client_report.get("init_status") == "success"
        and client_report.get("is_ghost") is True
        and client_report.get("client_torch_cuda_devices") == 0
        and client_report.get("server_imports") == []
        and client_report.get("model_revision_seen") == args.model_revision
        # Ordinary Hugging Face code must work, not just tensor-positional use.
        and client_report.get("ordinary_logits_access") == "ok"
        and client_report.get("mapping_access_matches") is True
        # A captured tensor program materializes from the worker, correctly.
        and client_report.get("materialize_correct") is True
        and client_report.get("materialize_is_lazy") is False
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
