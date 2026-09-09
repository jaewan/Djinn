"""GPU-less-worker cold-start (Fig.3, MVP-1 half B): how fast a NEW CPU-only
Djinn client joins an ALREADY-WARM fleet.

The claim (ASPLOS_PAPER_SKELETON.md Fig.3, "fan-out + cold-start"; DIRECTION_MEMO
v3 SS4 item 1): Fig.1/Run F already measured the *density* half of the GPU-free
client payoff (N clients sharing one warm GPU pool). This measures the other,
still-unmeasured half -- the *marginal cost of adding one more client* to a
fleet that already has a resident, warm model. Because the client never touches
CUDA (no driver init, no context creation, no framebuffer allocation, no
weights) that cost should be dominated by ordinary process/network overhead,
not GPU warm-up -- structurally different from the "hold GPU & strand compute"
alternative (ASPLOS_PAPER_SKELETON.md SS2), where acquiring a new GPU-resident
worker means paying the FULL checkpoint load (independently measured elsewhere
in this repo at ~7 minutes for Llama-2-7B off this box's NFS filer -- see
ASPLOS_FLEET_FANOUT_FINDINGS.md's original N=1 measurement, and this script's
own anchor_register_seconds field, which reproduces that same cold load as the
run's baseline/contrast number).

Phases measured per trial, all client-process-local wall-clock deltas (a fresh
python process per trial, none reused, so nothing benefits from a warm
interpreter/import cache):
  proc_start        -- first executable line of the client process
  after_import      -- torch + djinn imported (Sentinel-enforced CPU-only, same
                        boundary check as asplos_fleet_fanout.py's CLIENT_CODE)
  after_init        -- djinn.init(...) has connected to the already-running,
                        already-warm server
  after_ghost       -- transformers.AutoModelForCausalLM.from_pretrained(...)
                        has produced Djinn's meta/CPU ghost module (no GPU
                        touched by construction -- this IS the C2 claim)
  after_first_op    -- one real forward has round-tripped through a finalized
                        session on the (already-registered) server and returned

total_cold_start_ms = after_first_op - proc_start is the number this figure
reports: process launch to "this client has served one real request."

Scope, honestly stated: this measures ONE new client joining a fleet with ONE
resident anchor session (a warm-but-otherwise-idle server). It does NOT yet
measure join latency while the fleet is under concurrent load (Run F's N-way
pressure regime) -- a natural follow-up, not required for the headline number.

Resource protocol (this box is shared), same as asplos_fleet_fanout.py:

    flock -s /tmp/djinn-resource-locks/host-performance.lock \\
      flock -x /tmp/djinn-resource-locks/gpu1.lock \\
      python scripts/asplos_client_cold_start.py --server-cuda 1 --report <dir>

Every trial client is launched with CUDA hidden (CUDA_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Reuses the ASPLOS port band (15000-15999), a distinct sub-range from
# asplos_fleet_fanout.py's so both can run concurrently on this shared box.
SERVER_CONTROL_PORT = 15690
SERVER_DATA_PORT = 15691
ANCHOR_CONTROL_PORT = 15692
ANCHOR_DATA_PORT = 15693
TRIAL_PORT_BASE = 15700  # trial i uses (BASE + 2i, BASE + 2i + 1)


SERVER_CODE = r'''
import asyncio, json, os, time
from pathlib import Path


async def main():
    import torch
    from djinn.server.server import DjinnServer, ServerConfig

    run_dir = Path(os.environ["RUN_DIR"])
    info = {"torch_cuda_devices": torch.cuda.device_count()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        info["hbm_total_bytes"] = int(total)
        info["hbm_free_at_boot_bytes"] = int(free)
    print("SERVER_INFO=" + json.dumps(info), flush=True)

    server = DjinnServer(ServerConfig(
        node_id="asplos-cold-start",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    started = await server.start()
    print("SERVER_STARTED=" + json.dumps(bool(started)), flush=True)
    (run_dir / "server_ready").write_text("ready\n")
    print("SERVER_READY", flush=True)
    await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "3600")))
    await server.stop()


asyncio.run(main())
'''


ANCHOR_CODE = r'''
# Same role as asplos_fleet_fanout.py's ANCHOR_CODE: register the model once
# and hold ONE session open so the weights stay resident -- this IS the "fleet
# is already warm" precondition the cold-start trials measure joining.
import os, json, time
from pathlib import Path
import torch
import djinn
djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True,
           intercept_huggingface=True)
import transformers
model = transformers.AutoModelForCausalLM.from_pretrained(
    os.environ["DJINN_MODEL_ID"], revision=os.environ["DJINN_MODEL_REVISION"]
)
stop_file = Path(os.environ["ANCHOR_STOP_FILE"])
ready_file = Path(os.environ["ANCHOR_READY_FILE"])
t0 = time.time()
with djinn.session(session_id="coldstart-anchor"):
    _ = model(input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long))  # register + place
    register_s = round(time.time() - t0, 1)
    ready_file.write_text(json.dumps({"register_s": register_s}))
    print("ANCHOR_READY=" + json.dumps({"register_s": register_s}), flush=True)
    while not stop_file.exists():
        time.sleep(1.0)
print("ANCHOR_STOP", flush=True)
import asyncio
from djinn.backend.runtime.initialization import shutdown as _sd
try:
    asyncio.run(_sd())
except Exception:
    pass
'''


# One fresh process per trial -- nothing is reused (no warm interpreter, no
# warm import cache, no warm TCP connection) so the measured cost is a fair
# "this client did not exist a moment ago" number, not an amortized one.
TRIAL_CODE = r'''
import json, os, sys, time
from importlib.abc import MetaPathFinder
from pathlib import Path

t_proc_start = time.time()
attempted_server_imports = []


class Sentinel(MetaPathFinder):
    """Same client boundary as asplos_fleet_fanout.py: no djinn.server import."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "djinn.server" or fullname.startswith("djinn.server."):
            attempted_server_imports.append(fullname)
            raise ModuleNotFoundError("client boundary forbids " + fullname, name=fullname)
        return None


sys.meta_path.insert(0, Sentinel())

import torch
import djinn
from djinn.backend.runtime.initialization import shutdown as shutdown_runtime

t_after_import = time.time()

label = os.environ["TRIAL_LABEL"]
run_dir = Path(os.environ["RUN_DIR"])

report = {
    "label": label,
    "client_torch_cuda_devices": torch.cuda.device_count(),
    "client_torch_version_cuda": torch.version.cuda,  # None => CPU-only wheel
    "errors": [],
}

try:
    init_result = djinn.init(
        server_address=os.environ["DJINN_SERVER_ADDRESS"],
        auto_connect=True,
        intercept_huggingface=True,
    )
    report["init_status"] = init_result.get("status")
    t_after_init = time.time()

    import transformers
    model = transformers.AutoModelForCausalLM.from_pretrained(
        os.environ["DJINN_MODEL_ID"], revision=os.environ["DJINN_MODEL_REVISION"]
    )
    report["is_ghost"] = bool(getattr(model.model, "_djinn_ghost_metadata", {}).get("ghost"))
    t_after_ghost = time.time()

    with djinn.session(session_id="coldstart-" + label, session_finalize=True):
        _ = model(input_ids=torch.tensor([[1]], dtype=torch.long))
    t_after_first_op = time.time()

    report.update({
        "t_proc_start": t_proc_start,
        "t_after_import": t_after_import,
        "t_after_init": t_after_init,
        "t_after_ghost": t_after_ghost,
        "t_after_first_op": t_after_first_op,
        "import_ms": (t_after_import - t_proc_start) * 1000.0,
        "connect_ms": (t_after_init - t_after_import) * 1000.0,
        "ghost_create_ms": (t_after_ghost - t_after_init) * 1000.0,
        "first_op_ms": (t_after_first_op - t_after_ghost) * 1000.0,
        "total_cold_start_ms": (t_after_first_op - t_proc_start) * 1000.0,
        "completed": True,
    })
except BaseException as exc:
    import traceback
    report["completed"] = False
    report["errors"].append("%s: %s" % (type(exc).__name__, exc))
    report["traceback"] = traceback.format_exc()[-2000:]

report["server_imports"] = attempted_server_imports
try:
    import asyncio
    asyncio.run(shutdown_runtime())
except Exception:
    pass
(run_dir / ("report_%s.json" % label)).write_text(json.dumps(report, indent=2))
print("TRIAL_REPORT=" + json.dumps({k: report.get(k) for k in
    ("label", "completed", "total_cold_start_ms", "client_torch_cuda_devices")}), flush=True)
'''


def _cache_root_for(model_id: str):
    candidates = [
        os.environ.get("HF_HUB_CACHE"),
        os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
        os.path.expanduser("~/.cache/huggingface/hub"),
    ]
    folder = "models--" + model_id.replace("/", "--")
    for root in candidates:
        if root and (Path(root) / folder / "snapshots").is_dir():
            return Path(root)
    return None


def _hf_env(model_id: str, revision: str) -> dict:
    root = _cache_root_for(model_id)
    if root is None:
        raise SystemExit(
            f"{model_id} is not in any known Hugging Face cache root; this harness "
            "never downloads. Populate the cache or set HF_HUB_CACHE."
        )
    snapshot = root / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision
    if not snapshot.is_dir():
        raise SystemExit(
            f"pinned snapshot {model_id}@{revision} is absent from {root}; "
            "this harness never resolves a mutable cache ref or downloads"
        )
    return {
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_CACHE": str(root),
        "HF_HOME": str(root.parent),
        "TRANSFORMERS_CACHE": str(root),
    }


def _pct(values, q):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="openai-community/gpt2-xl")
    ap.add_argument(
        "--model-revision", default="15ea56dee5df4983c59b2538573817e1667135e2"
    )
    ap.add_argument(
        "--client-python",
        default=None,
        help="CPU-only interpreter used for the anchor and fresh clients",
    )
    ap.add_argument("--server-cuda", default="0")
    ap.add_argument("--trials", type=int, default=10,
                     help="number of independent fresh-process cold-start trials")
    ap.add_argument("--reg-timeout-s", type=float, default=900.0)
    ap.add_argument("--server-hold-s", type=float, default=3600.0)
    ap.add_argument("--report", default=None)
    ap.add_argument("--smoke", action="store_true",
                     help="fast mechanics check: distilgpt2, 3 trials")
    args = ap.parse_args()

    if args.smoke:
        args.model_id = "distilgpt2"
        args.model_revision = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
        args.trials = min(args.trials, 3)
        args.reg_timeout_s = min(args.reg_timeout_s, 180.0)

    recorded_root = os.environ.get("DJINN_RECORDED_ARTIFACT_DIR")
    out_root = (
        Path(args.report)
        if args.report
        else Path(recorded_root) / "cold_start"
        if recorded_root
        else REPO_ROOT / "artifacts/asplos/client_cold_start_scratch"
    )
    out_root.mkdir(parents=True, exist_ok=False)
    client_python = args.client_python or sys.executable

    base_env = os.environ.copy()
    base_env.update(_hf_env(args.model_id, args.model_revision))
    base_env["PYTHONPATH"] = str(REPO_ROOT)
    base_env["PYTHONUNBUFFERED"] = "1"
    # Thread-count hazard fix (2026-08-07, found while investigating the
    # asplos_fleet_fanout.py machine-choke incident -- same root cause
    # applies to every CPU-only-client harness). See that file's identical
    # comment for the full measured account.
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        base_env[_var] = "1"

    server_env = dict(base_env)
    server_env.update({
        "CUDA_VISIBLE_DEVICES": args.server_cuda,
        "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
        "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
        "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
        "HOLD_SECONDS": str(args.server_hold_s),
        "RUN_DIR": str(out_root),
    })
    server_log = out_root / "server.log"
    slh = server_log.open("w")
    server = subprocess.Popen([sys.executable, "-c", SERVER_CODE],
                              stdout=slh, stderr=subprocess.STDOUT, text=True,
                              env=server_env, cwd=str(REPO_ROOT))

    summary = {
        "config": vars(args),
        "client_python": client_python,
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "trials": [],
    }
    anchor = None
    try:
        deadline = time.time() + 300
        ready = False
        while time.time() < deadline:
            if (out_root / "server_ready").exists():
                ready = True
                break
            if server.poll() is not None:
                break
            time.sleep(0.1)
        if not ready:
            print("server did not become ready", flush=True)
            summary["error"] = "server did not become ready"
            (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
            return 2
        print("[coldstart] server ready", flush=True)

        # Warm the fleet: one anchor session, resident weights -- the
        # precondition every trial measures joining. Its own register_s is
        # the run's "hold GPU & strand compute" contrast number for free.
        anchor_stop = out_root / "anchor_stop"
        anchor_ready = out_root / "anchor_ready"
        for f in (anchor_stop, anchor_ready):
            if f.exists():
                f.unlink()
        print("[coldstart] starting anchor (one-time model load, keeps weights resident) ...", flush=True)
        anchor_env = dict(base_env)
        anchor_env.update({
            "CUDA_VISIBLE_DEVICES": "",
            "GENIE_CONTROL_PORT": str(ANCHOR_CONTROL_PORT),
            "GENIE_DATA_PORT": str(ANCHOR_DATA_PORT),
            "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
            "DJINN_SESSION_LEASE_RENEW_INTERVAL_SECONDS": "30",
            "DJINN_MODEL_REGISTRATION_TIMEOUT_S": str(args.reg_timeout_s),
            "DJINN_MODEL_ID": args.model_id,
            "DJINN_MODEL_REVISION": args.model_revision,
            "ANCHOR_STOP_FILE": str(anchor_stop),
            "ANCHOR_READY_FILE": str(anchor_ready),
        })
        alog = (out_root / "anchor.log").open("w")
        at0 = time.time()
        anchor = subprocess.Popen([client_python, "-c", ANCHOR_CODE],
                                  stdout=alog, stderr=subprocess.STDOUT, text=True,
                                  env=anchor_env, cwd=str(REPO_ROOT))
        adeadline = time.time() + args.reg_timeout_s + 180
        while time.time() < adeadline:
            if anchor_ready.exists():
                break
            if anchor.poll() is not None:
                break
            time.sleep(1.0)
        anchor_ok = anchor_ready.exists() and anchor.poll() is None
        summary["anchor_ok"] = anchor_ok
        summary["anchor_wall_seconds"] = round(time.time() - at0, 1)
        if anchor_ok:
            try:
                summary["anchor_register_seconds"] = json.loads(anchor_ready.read_text()).get("register_s")
            except Exception:
                pass
        print(f"[coldstart] anchor_ok={anchor_ok} register_seconds="
              f"{summary.get('anchor_register_seconds')}", flush=True)
        if not anchor_ok:
            summary["error"] = "model anchor/registration failed"
            (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
            anchor_stop.write_text("stop\n")
            return 3

        # Sequential trials: one fresh client process at a time, each timed
        # independently. Sequential (not concurrent) is deliberate here -- this
        # measures a single client's OWN join cost against an already-warm
        # fleet, not fan-out under N-way pressure (that is Fig.1/Run F).
        for i in range(args.trials):
            label = "t%02d" % i
            cp, dp = TRIAL_PORT_BASE + 2 * i, TRIAL_PORT_BASE + 2 * i + 1
            tenv = dict(base_env)
            tenv.update({
                "CUDA_VISIBLE_DEVICES": "",
                "GENIE_CONTROL_PORT": str(cp),
                "GENIE_DATA_PORT": str(dp),
                "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                "DJINN_SESSION_LEASE_RENEW_INTERVAL_SECONDS": "30",
                "DJINN_MODEL_REGISTRATION_TIMEOUT_S": str(args.reg_timeout_s),
                "DJINN_MODEL_ID": args.model_id,
                "DJINN_MODEL_REVISION": args.model_revision,
                "TRIAL_LABEL": label, "RUN_DIR": str(out_root),
            })
            tlog = (out_root / f"trial_{label}.log").open("w")
            t_launch = time.time()
            proc = subprocess.Popen([client_python, "-c", TRIAL_CODE],
                                    stdout=tlog, stderr=subprocess.STDOUT, text=True,
                                    env=tenv, cwd=str(REPO_ROOT))
            try:
                proc.wait(timeout=args.reg_timeout_s + 60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30)
            tlog.close()
            t_wall = round(time.time() - t_launch, 3)

            rp = out_root / f"report_{label}.json"
            report = json.loads(rp.read_text()) if rp.exists() else {"completed": False, "errors": ["no report written"]}
            report["trial"] = i
            report["parent_measured_wall_s"] = t_wall
            summary["trials"].append(report)
            print(f"[coldstart] trial {i}: completed={report.get('completed')} "
                  f"total_cold_start_ms={report.get('total_cold_start_ms')} "
                  f"(parent wall {t_wall}s)", flush=True)

        completed = [r for r in summary["trials"] if r.get("completed")]
        isolation_ok = all(
            r.get("client_torch_cuda_devices") == 0 and not r.get("server_imports")
            for r in completed
        )
        totals = [r["total_cold_start_ms"] for r in completed]
        imports = [r["import_ms"] for r in completed]
        connects = [r["connect_ms"] for r in completed]
        ghosts = [r["ghost_create_ms"] for r in completed]
        first_ops = [r["first_op_ms"] for r in completed]
        summary["fig3_cold_start"] = {
            "n_trials": args.trials,
            "n_completed": len(completed),
            "isolation_ok": isolation_ok,
            "total_cold_start_ms_p50": _pct(totals, 0.50),
            "total_cold_start_ms_p95": _pct(totals, 0.95),
            "import_ms_p50": _pct(imports, 0.50),
            "connect_ms_p50": _pct(connects, 0.50),
            "ghost_create_ms_p50": _pct(ghosts, 0.50),
            "first_op_ms_p50": _pct(first_ops, 0.50),
            "contrast_gpu_resident_cold_load_seconds": summary.get("anchor_register_seconds"),
        }
        print("=== Fig.3 (cold-start half) ===", flush=True)
        print(json.dumps(summary["fig3_cold_start"], indent=2), flush=True)
    finally:
        if anchor is not None and anchor.poll() is None:
            (out_root / "anchor_stop").write_text("stop\n")
            try:
                anchor.wait(timeout=30)
            except subprocess.TimeoutExpired:
                anchor.kill()
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"artifact written to {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
