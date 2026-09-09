#!/usr/bin/env python3
"""H-LT1 sealed pass, Djinn arm. Protocol v1.3 controlling.

Runs P1-P5 through Djinn against a real worker. Unsupported behaviour is recorded
as an OUTCOME; Djinn is not repaired during the confirmatory pass.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asplos_experiment import launch_logged_process, stop_logged_process, wait_for_log_marker
from asplos_m0_real_worker import _hf_env

REPO = Path(__file__).resolve().parents[1]
CTRL, DATA = 15902, 15903

SERVER_CODE = r'''
import asyncio, json, os
async def main():
    import torch
    print("SERVER_INFO=" + json.dumps({"cuda": torch.cuda.device_count()}), flush=True)
    from djinn.server.server import DjinnServer, ServerConfig
    s = DjinnServer(ServerConfig(node_id="hlt1",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"])))
    await s.start(); print("SERVER_READY", flush=True)
    try: await asyncio.sleep(float(os.environ.get("HOLD_SECONDS","600")))
    finally: await s.stop()
asyncio.run(main())
'''

CLIENT_CODE = r'''
import json, os, sys, traceback
sys.path.insert(0, os.environ["LT_DIR"])
import torch
from inputs import make, digests
import arm_djinn as A

d = make()
out = {"input_digests": digests(d), "results": {}, "unsupported": {}}
A.djinn_connect(os.environ["DJINN_SERVER_ADDRESS"])

for name, fn in (("P1", lambda: A.djinn_p1(d)),
                 ("P2", lambda: A.djinn_p2(d)),
                 ("P3", lambda: A.djinn_p3(d)),
                 ("P4_reps0", lambda: A.djinn_p4(d, 0)),
                 ("P4_reps3", lambda: A.djinn_p4(d, 3)),
                 ("P5", lambda: A.djinn_p5(d))):
    try:
        out["results"][name] = fn()
    except Exception as exc:
        out["unsupported"][name] = {"type": type(exc).__name__, "message": str(exc)[:400]}
print("ARM_REPORT=" + json.dumps(out), flush=True)
'''


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--report", required=True)
    ap.add_argument("--server-cuda", default="0"); args = ap.parse_args()
    out = Path(args.report); out.mkdir(parents=True, exist_ok=True)

    base = os.environ.copy()
    base.update(_hf_env("distilgpt2", "2290a62682d06624634c1f46a6ad5be0f47f38aa"))
    base["PYTHONPATH"] = str(REPO); base["PYTHONUNBUFFERED"] = "1"
    base["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    base["LT_DIR"] = str(REPO / "experiments" / "lt")
    for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        base[v] = "1"

    senv = dict(base); senv.update({"CUDA_VISIBLE_DEVICES": args.server_cuda,
        "GENIE_CONTROL_PORT": str(CTRL), "GENIE_DATA_PORT": str(DATA),
        "GENIE_DIAGNOSTICS_HOST": "127.0.0.1", "HOLD_SECONDS": "600"})
    log = out / "server.log"
    server, handle = launch_logged_process([sys.executable, "-c", SERVER_CODE], log,
                                           env=senv, cwd=str(REPO))
    summary = {"protocol": "v1.3", "arm": "djinn"}
    try:
        ready, _ = wait_for_log_marker(server, log, "SERVER_READY", 240)
        summary["server_ready"] = ready
        if not ready:
            summary["error"] = "server not ready"
        else:
            cenv = dict(base); cenv.update({"CUDA_VISIBLE_DEVICES": "",
                "DJINN_SERVER_ADDRESS": f"127.0.0.1:{DATA}"})
            c = subprocess.run([sys.executable, "-c", CLIENT_CODE], capture_output=True,
                               text=True, env=cenv, cwd=str(REPO), timeout=1800)
            (out / "client.out").write_text(c.stdout); (out / "client.err").write_text(c.stderr)
            summary["returncode"] = c.returncode
            for line in c.stdout.splitlines():
                if line.startswith("ARM_REPORT="):
                    summary.update(json.loads(line[len("ARM_REPORT="):]))
    finally:
        stop_logged_process(server, handle, log)
    (out / "djinn_arm.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps({k: v for k, v in summary.items() if k != "input_digests"},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
