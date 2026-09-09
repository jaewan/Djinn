#!/usr/bin/env python3
"""T4 capability kill test, Djinn arm: adaptive cross-request state.

The boundary this tests is the one that matters, per protocol v2.1 §4:

  1. Request A captures an activation.
  2. Request A completes.
  3. The client observes its result.
  4. ONLY THEN does the client choose Request B's intervention.
  5. Request B uses the activation from A.

To make step 3-4 real rather than notional, A and B run in **separate client
processes**. Process A exits before process B is launched, so nothing can be held
in client memory, no connection persists, and B's intervention is chosen after
A's result is on disk. This also tests whether the client may disconnect between
requests.

Capability only. No latency or concurrency is measured here.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from asplos_experiment import (  # noqa: E402
    launch_logged_process,
    stop_logged_process,
    wait_for_log_marker,
)
from asplos_m0_real_worker import _hf_env  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_CONTROL_PORT = 15920
SERVER_DATA_PORT = 15921
MODEL = "distilgpt2"
MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
MODULE = "transformer.h.3"

SERVER_CODE = r'''
import asyncio, json, os
async def main():
    import torch
    print("SERVER_INFO=" + json.dumps({"cuda": torch.cuda.device_count()}), flush=True)
    from djinn.server.server import DjinnServer, ServerConfig
    s = DjinnServer(ServerConfig(node_id="asplos-t4",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"])))
    await s.start()
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "300")))
    finally:
        await s.stop()
asyncio.run(main())
'''

# ---- Process A: capture, record identity, exit without closing the handle ----
CLIENT_A = r'''
import json, os, torch, djinn, transformers

djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True,
           intercept_huggingface=True)

out = {}
with djinn.session(session_id=os.environ["T4_SESSION"]):
    model = transformers.AutoModelForCausalLM.from_pretrained(
        os.environ["DJINN_MODEL_ID"], revision=os.environ["DJINN_MODEL_REVISION"])
    ids = torch.tensor([json.loads(os.environ["T4_PROMPT"])], dtype=torch.long)
    with djinn.capture_activation(model, os.environ["T4_MODULE"]) as cap:
        res = model(ids)
        logits = res.logits
    h = cap.handle
    out["state_id"] = h.state_id
    out["session_id"] = h.session_id
    out["shape"] = list(h.shape)
    out["dtype"] = str(h.dtype)
    out["name"] = h.name
    out["version"] = getattr(h, "version", None)
    out["top1"] = int(logits[0, -1].argmax())
    # DELIBERATELY do not close: the question is whether B can adopt it.
print("A_REPORT=" + json.dumps(out), flush=True)
'''

# ---- Process B: fresh process, adopt by identity, use it -------------------
CLIENT_B = r'''
import json, os, torch, djinn, transformers
from djinn.core.persistent_state import PersistentTensor

djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True,
           intercept_huggingface=True)
a = json.loads(os.environ["T4_A_REPORT"])
out = {"adopted": False}

dtype = getattr(torch, a["dtype"].split(".")[-1])
try:
    with djinn.session(session_id=a["session_id"]):
        handle = PersistentTensor(
            state_id=a["state_id"], session_id=a["session_id"], name=a["name"],
            shape=torch.Size(a["shape"]), dtype=dtype, version=a["version"] or 0)
        value = handle.read()
        out["adopted"] = True
        out["read_shape"] = list(value.shape)
        out["read_dtype"] = str(value.dtype)
        out["read_finite"] = bool(torch.isfinite(value).all())
        out["read_sum"] = float(value.to(torch.float64).sum())
except Exception as exc:
    out["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"

# Foreign-session ownership check: a DIFFERENT session must be refused.
try:
    with djinn.session(session_id="t4-foreign-session"):
        foreign = PersistentTensor(
            state_id=a["state_id"], session_id="t4-foreign-session", name=a["name"],
            shape=torch.Size(a["shape"]), dtype=dtype)
        foreign.read()
    out["foreign_read_refused"] = False
except Exception as exc:
    out["foreign_read_refused"] = True
    out["foreign_error_type"] = type(exc).__name__

# Stale/nonexistent state id must be refused, not silently zero-filled.
try:
    with djinn.session(session_id=a["session_id"]):
        stale = PersistentTensor(
            state_id="djinn-state-does-not-exist", session_id=a["session_id"],
            name=None, shape=torch.Size(a["shape"]), dtype=dtype)
        stale.read()
    out["stale_read_refused"] = False
except Exception as exc:
    out["stale_read_refused"] = True
    out["stale_error_type"] = type(exc).__name__

print("B_REPORT=" + json.dumps(out), flush=True)
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--server-cuda", default="0")
    args = ap.parse_args()

    scratch = Path(args.report)
    scratch.mkdir(parents=True, exist_ok=False)

    base = os.environ.copy()
    base.update(_hf_env(MODEL, MODEL_REVISION))
    base["PYTHONPATH"] = str(REPO_ROOT)
    base["PYTHONUNBUFFERED"] = "1"
    base["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        base[v] = "1"

    server_env = dict(base)
    server_env.update({
        "CUDA_VISIBLE_DEVICES": args.server_cuda,
        "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
        "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
        "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
        "HOLD_SECONDS": "300",
    })
    log = scratch / "server.log"
    server, handle = launch_logged_process(
        [sys.executable, "-c", SERVER_CODE], log, env=server_env, cwd=str(REPO_ROOT))

    summary = {"boundary": "separate client processes; A exits before B starts"}
    try:
        ready, _ = wait_for_log_marker(server, log, "SERVER_READY", 180)
        summary["server_ready"] = ready
        if not ready:
            summary["error"] = "server not ready"
            (scratch / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
            return 2

        client_env = dict(base)
        client_env.update({
            "CUDA_VISIBLE_DEVICES": "",
            "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
            "DJINN_MODEL_ID": MODEL, "DJINN_MODEL_REVISION": MODEL_REVISION,
            "T4_MODULE": MODULE, "T4_SESSION": "t4-adaptive-session",
            "T4_PROMPT": json.dumps([464, 27882, 8765, 318, 5140, 287, 262, 1748, 286]),
        })

        a = subprocess.run([sys.executable, "-c", CLIENT_A], capture_output=True,
                           text=True, env=client_env, cwd=str(REPO_ROOT), timeout=600)
        (scratch / "client_a.out").write_text(a.stdout)
        (scratch / "client_a.err").write_text(a.stderr)
        summary["a_returncode"] = a.returncode
        a_report = None
        for line in a.stdout.splitlines():
            if line.startswith("A_REPORT="):
                a_report = line[len("A_REPORT="):]
        summary["a_report"] = json.loads(a_report) if a_report else None
        if a_report is None:
            summary["error"] = "process A produced no report"
            (scratch / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
            return 3

        # Process A has now exited. Its handle was never closed.
        b_env = dict(client_env); b_env["T4_A_REPORT"] = a_report
        b = subprocess.run([sys.executable, "-c", CLIENT_B], capture_output=True,
                           text=True, env=b_env, cwd=str(REPO_ROOT), timeout=600)
        (scratch / "client_b.out").write_text(b.stdout)
        (scratch / "client_b.err").write_text(b.stderr)
        summary["b_returncode"] = b.returncode
        for line in b.stdout.splitlines():
            if line.startswith("B_REPORT="):
                summary["b_report"] = json.loads(line[len("B_REPORT="):])
    finally:
        stop_logged_process(server, handle, log)

    (scratch / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
