#!/usr/bin/env python3
"""A1 vs A2: does LazyTensor capture actually reduce remote requests?

Protocol: experiments/asplos_lazytensor_causal_advantage_protocol_v1.md, F1.
Djinn-internal; no baseline needed. If capture does not batch, H-LT1 dies here.

Requests are counted at the transport boundary from the worker-authored
capability receipts (djinn/server/capability_receipts.py), one per executed
subgraph, each carrying its operation count -- not from client-side counters.

A1 eager: materialize after every operation.
A2 lazy:  build the whole chain, materialize once.
Identical arithmetic in both arms; only the materialization points differ.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asplos_experiment import launch_logged_process, stop_logged_process, wait_for_log_marker
from asplos_m0_real_worker import _hf_env

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_CONTROL_PORT = 15912
SERVER_DATA_PORT = 15913

SERVER_CODE = r'''
import asyncio, json, os
async def main():
    import torch
    print("SERVER_INFO=" + json.dumps({"cuda": torch.cuda.device_count()}), flush=True)
    from djinn.server.server import DjinnServer, ServerConfig
    s = DjinnServer(ServerConfig(node_id="asplos-lt-ablation",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"])))
    await s.start(); print("SERVER_READY", flush=True)
    try: await asyncio.sleep(float(os.environ.get("HOLD_SECONDS","300")))
    finally: await s.stop()
asyncio.run(main())
'''

CLIENT_CODE = r'''
import json, os, time, torch, djinn
djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True)
N = int(os.environ["LT_CHAIN"]); ARM = os.environ["LT_ARM"]
a = torch.randn(64, 64, device="remote_accelerator:0")
b = torch.randn(64, 64, device="remote_accelerator:0")

t0 = time.perf_counter()
if ARM == "eager":
    # Force a boundary crossing after every operation. Djinn has no native
    # per-operation eager mode, so this control is CONSTRUCTED: each step
    # materializes to the client and re-enters the remote domain through the
    # documented persist/as_lazy path. That round trip is inherent to forcing a
    # boundary per operation and is reported as part of the control's cost.
    x = a
    handles = []
    for _ in range(N):
        v = (x + b).cpu()
        h = djinn.persist(v)
        handles.append(h)
        x = h.as_lazy()
    final = x.cpu() if hasattr(x, "cpu") else x
    for h in handles:
        try: h.close()
        except Exception: pass
else:
    # Build the chain; materialize once.
    x = a
    for _ in range(N):
        x = x + b
    final = x.cpu()
elapsed = time.perf_counter() - t0
print("CLIENT_REPORT=" + json.dumps({
    "arm": ARM, "chain": N, "elapsed_s": elapsed,
    "final_shape": list(final.shape), "finite": bool(torch.isfinite(final).all()),
    "checksum": float(final.to(torch.float64).sum()),
}), flush=True)
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--chain", type=int, default=16)
    ap.add_argument("--server-cuda", default="0")
    args = ap.parse_args()
    out = Path(args.report); out.mkdir(parents=True, exist_ok=False)

    base = os.environ.copy()
    base.update(_hf_env("distilgpt2", "2290a62682d06624634c1f46a6ad5be0f47f38aa"))
    base["PYTHONPATH"] = str(REPO_ROOT); base["PYTHONUNBUFFERED"] = "1"
    base["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        base[v] = "1"

    summary = {"chain": args.chain, "arms": {}}
    for arm in ("eager", "lazy"):
        receipts = out / f"receipts_{arm}.jsonl"
        server_env = dict(base)
        server_env.update({
            "CUDA_VISIBLE_DEVICES": args.server_cuda,
            "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
            "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
            "GENIE_DIAGNOSTICS_HOST": "127.0.0.1", "HOLD_SECONDS": "300",
            "DJINN_CAPABILITY_RECEIPT_LOG": str(receipts),
        })
        log = out / f"server_{arm}.log"
        server, handle = launch_logged_process([sys.executable, "-c", SERVER_CODE], log,
                                               env=server_env, cwd=str(REPO_ROOT))
        try:
            ready, _ = wait_for_log_marker(server, log, "SERVER_READY", 180)
            if not ready:
                summary["arms"][arm] = {"error": "server not ready"}; continue
            cenv = dict(base)
            cenv.update({"CUDA_VISIBLE_DEVICES": "",
                         "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                         "LT_CHAIN": str(args.chain), "LT_ARM": arm})
            c = subprocess.run([sys.executable, "-c", CLIENT_CODE], capture_output=True,
                               text=True, env=cenv, cwd=str(REPO_ROOT), timeout=900)
            (out / f"client_{arm}.out").write_text(c.stdout)
            (out / f"client_{arm}.err").write_text(c.stderr)
            rec = {"returncode": c.returncode}
            for line in c.stdout.splitlines():
                if line.startswith("CLIENT_REPORT="):
                    rec.update(json.loads(line[len("CLIENT_REPORT="):]))
            summary["arms"][arm] = rec
        finally:
            stop_logged_process(server, handle, log)

        if receipts.exists():
            rows = [json.loads(l) for l in receipts.read_text().splitlines() if l.strip()]
            ops = sum(r.get("operation_count", 0) for r in rows)
            summary["arms"][arm].update({
                "remote_requests": len(rows),
                "operations_executed": ops,
                "batching_factor": (ops / len(rows)) if rows else None,
            })
        else:
            summary["arms"][arm]["remote_requests"] = None

    e, l = summary["arms"].get("eager", {}), summary["arms"].get("lazy", {})
    if e.get("remote_requests") and l.get("remote_requests"):
        summary["request_reduction_factor"] = e["remote_requests"] / l["remote_requests"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
