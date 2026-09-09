"""ASPLOS: profile the client->worker request path (previously never measured).

A runtime paper's first reviewer question is "what does a remote request cost?".
This harness boots the production ``DjinnServer`` on a GPU and drives it from a
separate CPU-only client over the real socket -- the same path M0 validates
(``djinn.init`` -> ghost ``from_pretrained`` -> ordinary ``model(input_ids)`` =
REGISTER_MODEL then EXECUTE_MODEL) -- and records, with no fabrication:

  * one-time costs: ``djinn.init``, ghost ``from_pretrained``, and the COLD first
    invocation (which carries REGISTER_MODEL + first EXECUTE);
  * WARM per-request latency distribution (p50/p90/p99/mean/std) over N calls,
    for several prompt lengths, so request overhead is separated from payload
    scaling; and
  * request/response payload sizes for context.

distilgpt2 is used deliberately: a small model makes warm latency dominated by
the request-path OVERHEAD (serialize + socket RTT + dispatch + decode), which is
what we want to characterize, not GPU compute. This is a latency profile of the
overhead, explicitly NOT a throughput or capacity claim.

GPU protocol: run under a shared host-performance flock + an exclusive gpu lock,
e.g.
  flock -s /tmp/djinn-resource-locks/host-performance.lock \
    flock -x /tmp/djinn-resource-locks/gpu0.lock \
    env CUDA_VISIBLE_DEVICES=0 python scripts/asplos_profile_request_path.py \
      --report artifacts/asplos/request_path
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

# Distinct in-band block (15950-15953); see the port registry in
# ASPLOS_NEXT_SESSION.md. A collision or silent fallback is a failed run.
SERVER_CONTROL_PORT = 15950
SERVER_DATA_PORT = 15951
CLIENT_CONTROL_PORT = 15952
CLIENT_DATA_PORT = 15953

DEFAULT_MODEL = "distilgpt2"

SERVER_CODE = r'''
import asyncio, json, os
async def main():
    import torch
    info = {"torch_cuda_devices": torch.cuda.device_count()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    print("SERVER_INFO=" + json.dumps(info), flush=True)
    from djinn.server.server import DjinnServer, ServerConfig
    server = DjinnServer(ServerConfig(
        node_id="asplos-request-path",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    started = await server.start()
    print("SERVER_STARTED=" + json.dumps(bool(started)), flush=True)
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "600")))
    finally:
        await server.stop()
asyncio.run(main())
'''

CLIENT_CODE = r'''
import json, os, sys, time, statistics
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

def pct(xs, p):
    xs = sorted(xs)
    if not xs: return None
    k = (len(xs) - 1) * (p / 100.0)
    lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

report = {"server_imports_during_run": None}

t = time.perf_counter()
init_result = djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"],
                         auto_connect=True, intercept_huggingface=True)
report["t_init_ms"] = (time.perf_counter() - t) * 1000
report["init_status"] = init_result.get("status")
report["init_error"] = init_result.get("error")
if init_result.get("status") != "success":
    print("PROFILE_REPORT=" + json.dumps(report), flush=True); sys.exit(4)

import transformers
t = time.perf_counter()
model = transformers.AutoModelForCausalLM.from_pretrained(os.environ["DJINN_MODEL_ID"])
report["t_from_pretrained_ms"] = (time.perf_counter() - t) * 1000

warm = int(os.environ.get("WARMUP", "5"))
n = int(os.environ.get("ITERS", "50"))
sizes = json.loads(os.environ.get("PROMPT_SIZES", "[8,128,512]"))

# COLD first invocation (carries REGISTER_MODEL + first EXECUTE), smallest prompt.
cold_ids = torch.ones(1, sizes[0], dtype=torch.long)
t = time.perf_counter()
_ = model(cold_ids)
report["t_cold_first_call_ms"] = (time.perf_counter() - t) * 1000

by_size = {}
for s in sizes:
    ids = torch.ones(1, s, dtype=torch.long)
    for _ in range(warm):
        _ = model(ids)
    lat = []
    out = None
    for _ in range(n):
        t = time.perf_counter()
        out = model(ids)
        lat.append((time.perf_counter() - t) * 1000)
    logits = out.logits if hasattr(out, "logits") else out
    in_bytes = int(ids.numel() * ids.element_size())
    out_bytes = int(logits.numel() * logits.element_size()) if torch.is_tensor(logits) else None
    by_size[str(s)] = {
        "prompt_tokens": s, "iters": n,
        "warm_ms_mean": statistics.mean(lat),
        "warm_ms_std": statistics.pstdev(lat),
        "warm_ms_p50": pct(lat, 50), "warm_ms_p90": pct(lat, 90),
        "warm_ms_p99": pct(lat, 99), "warm_ms_min": min(lat), "warm_ms_max": max(lat),
        "request_input_bytes": in_bytes, "response_logits_bytes": out_bytes,
        "logits_shape": list(logits.shape) if torch.is_tensor(logits) else None,
    }

report["by_prompt_size"] = by_size
report["server_imports_during_run"] = attempted_server_imports
report["client_cuda_available"] = torch.cuda.is_available()
print("PROFILE_REPORT=" + json.dumps(report), flush=True)
'''


def _extract(prefix, text):
    for line in text.splitlines():
        if line.startswith(prefix):
            return json.loads(line[len(prefix):])
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--server-cuda", default="0")
    ap.add_argument("--iters", default="50")
    ap.add_argument("--warmup", default="5")
    ap.add_argument("--prompt-sizes", default="[8,128,512]")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    scratch = Path(args.report) if args.report else REPO_ROOT / "artifacts/asplos/request_path"
    scratch.mkdir(parents=True, exist_ok=True)

    base = os.environ.copy()
    base["PYTHONPATH"] = str(REPO_ROOT)
    base["PYTHONUNBUFFERED"] = "1"
    base["HF_HUB_OFFLINE"] = "1"

    server_env = dict(base)
    server_env.update({
        "CUDA_VISIBLE_DEVICES": args.server_cuda,
        "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
        "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
        "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
        "HOLD_SECONDS": "600",
    })
    server = subprocess.Popen([sys.executable, "-c", SERVER_CODE],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, env=server_env, cwd=str(REPO_ROOT))
    summary = {"model_id": args.model_id, "server_cuda": args.server_cuda,
               "server_data_port": SERVER_DATA_PORT, "iters": int(args.iters),
               "warmup": int(args.warmup)}
    log = []
    try:
        deadline = time.time() + 180
        ready = False
        while time.time() < deadline:
            line = server.stdout.readline()
            if not line:
                break
            log.append(line.rstrip())
            if line.startswith("SERVER_INFO="):
                summary["server_info"] = json.loads(line[len("SERVER_INFO="):])
            if "SERVER_READY" in line:
                ready = True
                break
        summary["server_ready"] = ready
        if not ready:
            summary["error"] = "server did not become ready"
            summary["server_log_tail"] = log[-20:]
            (scratch / "summary.json").write_text(json.dumps(summary, indent=2))
            return 2

        client_env = dict(base)
        client_env.update({
            "CUDA_VISIBLE_DEVICES": "",
            "GENIE_CONTROL_PORT": str(CLIENT_CONTROL_PORT),
            "GENIE_DATA_PORT": str(CLIENT_DATA_PORT),
            "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
            "DJINN_MODEL_ID": args.model_id,
            "ITERS": args.iters, "WARMUP": args.warmup,
            "PROMPT_SIZES": args.prompt_sizes,
        })
        client = subprocess.run([sys.executable, "-c", CLIENT_CODE],
                                capture_output=True, text=True, timeout=1200,
                                env=client_env, cwd=str(REPO_ROOT))
        summary["client_returncode"] = client.returncode
        summary["profile"] = _extract("PROFILE_REPORT=", client.stdout)
        if client.returncode != 0:
            summary["client_stderr_tail"] = client.stderr[-4000:]
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()

    (scratch / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    p = summary.get("profile")
    if p and p.get("by_prompt_size"):
        print("\n=== request-path profile (warm, ms) ===")
        print(f"init={p.get('t_init_ms',0):.1f}  from_pretrained={p.get('t_from_pretrained_ms',0):.1f}  "
              f"cold_first_call={p.get('t_cold_first_call_ms',0):.1f}")
        for s, d in p["by_prompt_size"].items():
            print(f"  prompt={s:>4}: p50={d['warm_ms_p50']:.2f} p90={d['warm_ms_p90']:.2f} "
                  f"p99={d['warm_ms_p99']:.2f} mean={d['warm_ms_mean']:.2f} "
                  f"(in={d['request_input_bytes']}B out={d['response_logits_bytes']}B)")
        print(f"server_imports_during_run={p.get('server_imports_during_run')}")
        print(f"wrote {scratch/'summary.json'}")
        return 0
    print("PROFILE FAILED; see", scratch / "summary.json")
    return 3


if __name__ == "__main__":
    sys.exit(main())
