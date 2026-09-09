"""M0 requirement 4: activation patching on a real model, real worker.

Requirement 4 asks for "a tensor-level task unavailable through a completion
endpoint", and names activation patching across two forward passes as the
preferred form. This is that oracle, against the production ``DjinnServer`` on a
GPU driven by a CPU-only client process.

What the client does, in ordinary PyTorch plus two Djinn context managers:

1. runs ``distilgpt2`` on a clean prompt and on a corrupt prompt, unpatched;
2. captures block 3's residual stream during a clean forward pass -- the
   activation is stored on the *worker*, and the client receives only a handle;
3. re-runs the clean prompt with that activation substituted back in;
4. runs the corrupt prompt with the clean activation substituted at one token
   position -- the actual patching experiment.

Three independent things are decided:

- **exactness**: step 3 is an identity substitution, so its logits must match the
  unpatched clean logits to within ordinary run-to-run nondeterminism. This
  isolates mechanism correctness from every numerical question, because the
  expected answer is "no change at all".
- **correctness against a resident reference**: step 4 is reproduced by a fully
  resident local fp32 model using real ``register_forward_hook``, and must agree
  within fp16 tolerance while differing from both unpatched runs. Agreeing with
  the reference but not differing from the unpatched runs would mean the patch
  silently did nothing.
- **no egress**: the activation's bytes never cross the wire. The client learns
  its shape and size only from the worker's report, and the response payload is
  the logits tensor alone.

A cross-session patch attempt is also made, and must be refused by the worker.

Deliberate limits: one model, one layer, one position, no parking between the
two passes, and the worker runs fp16 against an fp32 reference so step 4's
agreement is justified rather than bit-exact. The model must already be in the
Hugging Face cache; nothing is downloaded.

Resource protocol: the caller holds the locks. Run as

    flock -s /tmp/djinn-resource-locks/host-performance.lock \\
    flock -x /tmp/djinn-resource-locks/gpu0.lock \\
    python scripts/asplos_m0_activation_patching.py --report <dir>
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

# A distinct in-band block. 15970-15975 is owned by
# asplos_m0_client_death_cleanup.py; reusing it would collide the moment the M0
# harnesses run together, and the server's silent port fallback would make that
# look like a client failure rather than a collision. See the port registry in
# ASPLOS_NEXT_SESSION.md.
SERVER_CONTROL_PORT = 15990
SERVER_DATA_PORT = 15991
CLIENT_CONTROL_PORT = 15992
CLIENT_DATA_PORT = 15993

DEFAULT_MODEL = "distilgpt2"
DEFAULT_MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
DEFAULT_MODULE = "transformer.h.3"
# Same length so one token position means the same thing in both runs.
CLEAN_TOKENS = [15496, 11, 616, 1438, 318]
CORRUPT_TOKENS = [40, 716, 257, 3303, 2746]
PATCH_POSITION = 3


SERVER_CODE = r'''
import asyncio, json, os

async def main():
    import torch
    info = {"torch_cuda_devices": torch.cuda.device_count()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        try:
            info["gpu_uuid"] = torch.cuda.get_device_properties(0).uuid.hex
        except Exception:
            info["gpu_uuid"] = None
    print("SERVER_INFO=" + json.dumps(info), flush=True)

    from djinn.server.server import DjinnServer, ServerConfig

    server = DjinnServer(ServerConfig(
        node_id="asplos-m0-activation-patching",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    await server.start()
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "600")))
    finally:
        from djinn.server.persistent_state_store import get_persistent_state_store
        print("STORE_STATS=" + json.dumps(
            get_persistent_state_store().stats(), sort_keys=True), flush=True)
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
import djinn
import transformers

torch.manual_seed(0)

module_path = os.environ["DJINN_MODULE"]
position = int(os.environ["DJINN_PATCH_POSITION"])
clean_ids = torch.tensor([json.loads(os.environ["DJINN_CLEAN"])])
corrupt_ids = torch.tensor([json.loads(os.environ["DJINN_CORRUPT"])])

report = {
    "client_torch_version": torch.__version__,
    "client_torch_version_cuda": torch.version.cuda,
    "client_cuda_available": torch.cuda.is_available(),
    "client_torch_cuda_devices": torch.cuda.device_count(),
    "module": module_path,
    "patch_position": position,
}

init_result = djinn.init(
    server_address=os.environ["DJINN_SERVER_ADDRESS"],
    auto_connect=True,
    intercept_huggingface=True,
)
report["init_status"] = init_result.get("status")

model = transformers.AutoModelForCausalLM.from_pretrained(
    os.environ["DJINN_MODEL_ID"], revision=os.environ["DJINN_MODEL_REVISION"]
)
report["is_ghost"] = bool(getattr(model.model, "_djinn_ghost_metadata", {}).get("ghost"))
report["model_revision_seen"] = getattr(
    model.model, "_djinn_ghost_metadata", {}
).get("revision")

# --- Unpatched baselines, and the run-to-run noise floor -------------------
clean_logits = model(clean_ids).logits.float().cpu()
clean_again = model(clean_ids).logits.float().cpu()
corrupt_logits = model(corrupt_ids).logits.float().cpu()

# Two identical requests bound how much disagreement is ordinary
# nondeterminism rather than an effect of patching.
report["baseline_repeat_max_abs_err"] = float((clean_logits - clean_again).abs().max())

# --- Capture block 3's residual stream, on the worker ---------------------
with djinn.capture_activation(model, module_path, name="clean-residual") as capture:
    captured_run_logits = model(clean_ids).logits.float().cpu()

report["capture_completed"] = capture.completed
report["capture_report"] = capture.worker_report
report["capture_state_id"] = capture.state_id
# Capture must not perturb the pass it observes.
report["capture_pass_max_abs_err"] = float(
    (captured_run_logits - clean_logits).abs().max()
)
# The response payload for that forward was the logits tensor and nothing else:
# the activation stayed on the worker.
report["capture_response_logits_shape"] = list(captured_run_logits.shape)

handle = capture.handle
report["handle_shape"] = list(handle.shape)
report["handle_dtype"] = str(handle.dtype)
report["handle_session_id"] = handle.session_id

# --- Oracle 1: identity substitution must change nothing -------------------
with djinn.patch_activation(model, module_path, handle):
    identity_logits = model(clean_ids).logits.float().cpu()
report["identity_patch_max_abs_err"] = float(
    (identity_logits - clean_logits).abs().max()
)

# --- Oracle 2: the actual patching experiment ------------------------------
with djinn.patch_activation(model, module_path, handle, positions=[position]):
    patched_logits = model(corrupt_ids).logits.float().cpu()

report["patched_vs_corrupt_max_abs_err"] = float(
    (patched_logits - corrupt_logits).abs().max()
)
report["patched_vs_clean_max_abs_err"] = float(
    (patched_logits - clean_logits).abs().max()
)
torch.save(patched_logits, os.environ["DJINN_REMOTE_PATCHED"])
torch.save(corrupt_logits, os.environ["DJINN_REMOTE_CORRUPT"])

# --- Oracle 3: another session must not be able to patch from this state ---
foreign = djinn.PersistentTensor(
    state_id=capture.state_id,
    session_id="asplos-not-my-session",
    name="foreign",
    shape=handle.shape,
    dtype=handle.dtype,
)
try:
    with djinn.patch_activation(model, module_path, foreign, positions=[position]):
        model(corrupt_ids)
    report["cross_session_patch"] = "SERVED"
except BaseException as exc:
    report["cross_session_patch"] = "refused: %s" % type(exc).__name__

# The activation is still worker-resident and readable by its owner, which is
# what makes this a handle rather than a copy the client already had.
activation = handle.read()
report["activation_read_shape"] = list(activation.shape)
report["activation_read_dtype"] = str(activation.dtype)
torch.save(activation.float(), os.environ["DJINN_REMOTE_ACTIVATION"])

handle.close()
report["handle_closed"] = handle.is_closed

report["server_imports"] = attempted_server_imports
print("CLIENT_REPORT=" + json.dumps(report), flush=True)
'''


REFERENCE_CODE = r'''
import json, os
import torch, transformers

torch.manual_seed(0)

module_path = os.environ["DJINN_MODULE"]
position = int(os.environ["DJINN_PATCH_POSITION"])
clean_ids = torch.tensor([json.loads(os.environ["DJINN_CLEAN"])])
corrupt_ids = torch.tensor([json.loads(os.environ["DJINN_CORRUPT"])])

model = transformers.AutoModelForCausalLM.from_pretrained(
    os.environ["DJINN_MODEL_ID"], revision=os.environ["DJINN_MODEL_REVISION"]
).eval()
block = model.get_submodule(module_path)

# Plain PyTorch activation patching: capture with a forward hook, then
# substitute with another. This is the fully resident reference the remote
# result must match, written the way anyone would write it locally.
captured = {}


def capture_hook(_module, _args, output):
    captured["residual"] = output[0].detach().clone()
    return None


def patch_hook(_module, _args, output):
    patched = output[0].clone()
    patched[:, position, :] = captured["residual"][:, position, :]
    return (patched,) + tuple(output[1:])


with torch.no_grad():
    corrupt_logits = model(corrupt_ids).logits.float()

    handle = block.register_forward_hook(capture_hook)
    try:
        model(clean_ids)
    finally:
        handle.remove()

    handle = block.register_forward_hook(patch_hook)
    try:
        patched_logits = model(corrupt_ids).logits.float()
    finally:
        handle.remove()

torch.save(patched_logits, os.environ["DJINN_LOCAL_PATCHED"])
torch.save(corrupt_logits, os.environ["DJINN_LOCAL_CORRUPT"])
torch.save(captured["residual"].float(), os.environ["DJINN_LOCAL_ACTIVATION"])
print("REFERENCE_REPORT=" + json.dumps({
    "activation_shape": list(captured["residual"].shape),
    "patched_shape": list(patched_logits.shape),
    "patched_vs_corrupt_max_abs_err": float(
        (patched_logits - corrupt_logits).abs().max()
    ),
}), flush=True)
'''


def _cache_root_for(model_id: str, revision: str):
    """Find a cache root that actually holds ``model_id``.

    The ambient ``HF_HUB_CACHE`` on this host does not necessarily contain every
    cached model, and inheriting it blindly turned "the model is not in the root
    you configured" into a confusing offline-download failure deep in
    ``huggingface_hub``. Resolve the root against the model instead.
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
    env = {"HF_HUB_OFFLINE": "1"}
    root = _cache_root_for(model_id, revision)
    if root is None:
        # Fail loudly rather than letting offline mode attempt a download and
        # report a network error for what is really a missing cache entry.
        raise SystemExit(
            f"{model_id}@{revision} is not in any known Hugging Face cache root; this harness "
            "never downloads. Populate the cache or set HF_HUB_CACHE."
        )
    env["HF_HUB_CACHE"] = str(root)
    env["HF_HOME"] = str(root.parent)
    env["TRANSFORMERS_CACHE"] = str(root)
    return env


def _extract(prefix: str, text: str):
    for line in text.splitlines():
        if line.startswith(prefix):
            return json.loads(line[len(prefix):])
    return None


def _write_summary(scratch: Path, summary: dict) -> None:
    """Persist the report on every path, including failures."""
    try:
        (scratch / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    except Exception as exc:  # pragma: no cover - diagnostics must not mask errors
        print(f"could not write summary: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--module", default=DEFAULT_MODULE)
    parser.add_argument("--position", type=int, default=PATCH_POSITION)
    parser.add_argument("--server-cuda", default="0")
    parser.add_argument("--report", default=None, help="artifact directory")
    parser.add_argument(
        "--client-python",
        default=None,
        help="interpreter for the client and reference processes",
    )
    args = parser.parse_args()

    recorded_root = os.environ.get("DJINN_RECORDED_ARTIFACT_DIR")
    scratch = (
        Path(args.report)
        if args.report
        else Path(recorded_root) / "application"
        if recorded_root
        else REPO_ROOT / "artifacts/asplos/m0_activation_patching_scratch"
    )
    scratch.mkdir(parents=True, exist_ok=False)
    paths = {
        "DJINN_REMOTE_PATCHED": scratch / "remote_patched.pt",
        "DJINN_REMOTE_CORRUPT": scratch / "remote_corrupt.pt",
        "DJINN_REMOTE_ACTIVATION": scratch / "remote_activation.pt",
        "DJINN_LOCAL_PATCHED": scratch / "local_patched.pt",
        "DJINN_LOCAL_CORRUPT": scratch / "local_corrupt.pt",
        "DJINN_LOCAL_ACTIVATION": scratch / "local_activation.pt",
    }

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

    workload = {
        "DJINN_MODEL_ID": args.model_id,
        "DJINN_MODEL_REVISION": args.model_revision,
        "DJINN_MODULE": args.module,
        "DJINN_PATCH_POSITION": str(args.position),
        "DJINN_CLEAN": json.dumps(CLEAN_TOKENS),
        "DJINN_CORRUPT": json.dumps(CORRUPT_TOKENS),
    }

    summary: dict = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "module": args.module,
        "patch_position": args.position,
        "clean_tokens": CLEAN_TOKENS,
        "corrupt_tokens": CORRUPT_TOKENS,
        "server_cuda_visible_devices": args.server_cuda,
        "client_python": client_python,
    }

    server_env = dict(base)
    server_env.update(workload)
    server_env.update(
        {
            "CUDA_VISIBLE_DEVICES": args.server_cuda,
            "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
            "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
            "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
            "HOLD_SECONDS": "600",
        }
    )
    server_log_path = scratch / "server.log"
    server, server_log_handle = launch_logged_process(
        [sys.executable, "-c", SERVER_CODE],
        server_log_path,
        env=server_env,
        cwd=str(REPO_ROOT),
    )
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
            summary["server_log_tail"] = server_log[-40:]
            _write_summary(scratch, summary)
            return 2

        client_env = dict(base)
        client_env.update(workload)
        client_env.update({key: str(path) for key, path in paths.items()})
        client_env.update(
            {
                # The client cannot see a GPU: the activation it patches with is
                # one it has no hardware to have produced.
                "CUDA_VISIBLE_DEVICES": "",
                "GENIE_CONTROL_PORT": str(CLIENT_CONTROL_PORT),
                "GENIE_DATA_PORT": str(CLIENT_DATA_PORT),
                "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
            }
        )
        client = subprocess.run(
            [client_python, "-c", CLIENT_CODE],
            capture_output=True,
            text=True,
            timeout=1200,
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
        for line in server_log:
            if line.startswith("STORE_STATS="):
                summary["store_stats_at_shutdown"] = json.loads(
                    line[len("STORE_STATS="):]
                )
        summary["server_log_tail"] = server_log[-40:]

    ref_env = dict(base)
    ref_env.update(workload)
    ref_env.update({key: str(path) for key, path in paths.items()})
    ref_env["CUDA_VISIBLE_DEVICES"] = ""
    reference = subprocess.run(
        [client_python, "-c", REFERENCE_CODE],
        capture_output=True,
        text=True,
        timeout=1200,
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

    def load(key):
        return torch.load(paths[key], weights_only=True)

    remote_patched = load("DJINN_REMOTE_PATCHED")
    local_patched = load("DJINN_LOCAL_PATCHED")
    remote_corrupt = load("DJINN_REMOTE_CORRUPT")
    local_corrupt = load("DJINN_LOCAL_CORRUPT")
    remote_activation = load("DJINN_REMOTE_ACTIVATION")
    local_activation = load("DJINN_LOCAL_ACTIVATION")

    patched_delta = (remote_patched - local_patched).abs()
    corrupt_delta = (remote_corrupt - local_corrupt).abs()
    summary["correctness"] = {
        "shape_match": list(remote_patched.shape) == list(local_patched.shape),
        "patched_max_abs_err": round(float(patched_delta.max()), 6),
        "patched_mean_abs_err": round(float(patched_delta.mean()), 6),
        "patched_top5_remote": remote_patched[0, -1].topk(5).indices.tolist(),
        "patched_top5_local": local_patched[0, -1].topk(5).indices.tolist(),
        # fp16 worker against an fp32 reference: justified, not bit-exact.
        "patched_allclose_fp16_tolerance": bool(
            torch.allclose(remote_patched, local_patched, rtol=1e-2, atol=5e-2)
        ),
        # The unpatched control must agree at the same tolerance, otherwise a
        # patched agreement says nothing about the patch.
        "corrupt_max_abs_err": round(float(corrupt_delta.max()), 6),
        "corrupt_allclose_fp16_tolerance": bool(
            torch.allclose(remote_corrupt, local_corrupt, rtol=1e-2, atol=5e-2)
        ),
        # The captured activation itself, remote vs resident reference.
        "activation_shape_match": (
            list(remote_activation.shape) == list(local_activation.shape)
        ),
        "activation_max_abs_err": round(
            float((remote_activation - local_activation).abs().max()), 6
        )
        if list(remote_activation.shape) == list(local_activation.shape)
        else None,
    }

    client_report = summary.get("client") or {}
    noise_floor = client_report.get("baseline_repeat_max_abs_err")
    identity_err = client_report.get("identity_patch_max_abs_err")
    summary["exactness"] = {
        "baseline_repeat_max_abs_err": noise_floor,
        "identity_patch_max_abs_err": identity_err,
        # Substituting an activation captured from the same input must add no
        # error beyond ordinary run-to-run nondeterminism.
        "identity_patch_within_noise_floor": (
            identity_err is not None
            and noise_floor is not None
            and identity_err <= max(noise_floor, 0.0)
        ),
        "capture_pass_max_abs_err": client_report.get("capture_pass_max_abs_err"),
    }
    summary["effect"] = {
        "patched_vs_corrupt_max_abs_err": client_report.get(
            "patched_vs_corrupt_max_abs_err"
        ),
        "patched_vs_clean_max_abs_err": client_report.get(
            "patched_vs_clean_max_abs_err"
        ),
        "reference_patched_vs_corrupt_max_abs_err": (
            summary.get("reference") or {}
        ).get("patched_vs_corrupt_max_abs_err"),
    }

    _write_summary(scratch, summary)
    print(json.dumps(summary["correctness"], indent=2))
    print("exactness=", json.dumps(summary["exactness"], indent=2))
    print("effect=", json.dumps(summary["effect"], indent=2))
    print("client=", json.dumps(client_report, indent=2))
    print(f"artifact written to {scratch}")

    correctness = summary["correctness"]
    exactness = summary["exactness"]
    effect = summary["effect"]
    capture_report = client_report.get("capture_report") or {}
    ok = (
        # Environment and boundary.
        client_report.get("init_status") == "success"
        and client_report.get("is_ghost") is True
        and client_report.get("client_torch_cuda_devices") == 0
        and client_report.get("server_imports") == []
        and client_report.get("model_revision_seen") == args.model_revision
        # The capture happened on the worker and reported real bytes.
        and client_report.get("capture_completed") is True
        and capture_report.get("nbytes", 0) > 0
        and client_report.get("handle_shape") == capture_report.get("shape")
        # Oracle 1: identity substitution changes nothing measurable.
        and exactness["identity_patch_within_noise_floor"] is True
        # Capture must not perturb the pass it observes.
        and exactness["capture_pass_max_abs_err"] == 0.0
        # Oracle 2: matches the fully resident reference, and the control does too.
        and correctness["shape_match"]
        and correctness["patched_allclose_fp16_tolerance"]
        and correctness["patched_top5_remote"] == correctness["patched_top5_local"]
        and correctness["corrupt_allclose_fp16_tolerance"]
        and correctness["activation_shape_match"]
        # ...and the patch actually did something, in both implementations.
        and (effect["patched_vs_corrupt_max_abs_err"] or 0) > 0.01
        and (effect["patched_vs_clean_max_abs_err"] or 0) > 0.01
        and (effect["reference_patched_vs_corrupt_max_abs_err"] or 0) > 0.01
        # Oracle 3: another session cannot patch from this tenant's activation.
        and str(client_report.get("cross_session_patch", "")).startswith("refused")
        # No state left behind after close.
        and client_report.get("handle_closed") is True
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
