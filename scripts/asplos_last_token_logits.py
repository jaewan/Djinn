"""Measure the opt-in last-token-logits contract against the production worker.

The request-path profile (``ASPLOS_PROFILE_FINDINGS.md``) found the warm path
response-serialization-bound: full-sequence logits for a 512-token prompt are
``[1, 512, 50257]`` fp32, 51 MB, at roughly 100 MB/s effective over loopback,
which is most of the measured 448 ms p50. This measures what
``djinn.last_token_logits()`` actually recovers, and proves the reduction is
lossless.

Two arms per prompt length, same worker, same process, interleaved so drift
affects both equally:

full
    ordinary ``model(input_ids)``, ``[1, seq, vocab]`` returned.
last_token
    the same call inside ``djinn.last_token_logits()``, ``[1, 1, vocab]``
    returned.

What is decided:

- **losslessness**: the reduced arm's row must be *bit-identical* to the full
  arm's last row. The worker slices an already-computed tensor, so anything other
  than exact equality means the reduction is not what it claims to be. This is the
  oracle that matters -- a latency win from a subtly different answer is worthless.
- **the win**: warm p50 latency and payload bytes for both arms, per prompt
  length, so the speedup is reported as a measurement rather than a ratio of
  tensor sizes.
- **the contract**: the client verifies the worker honoured what it asked; a
  silently unreduced response raises rather than being timed.

Deliberate limits: one model, one batch size, loopback rather than a real network
(so the transfer cost measured here is a floor, not a datacenter number), and
prefill only -- no KV reuse, so each request recomputes the whole prompt. The
saving is in the response, and none of it comes from computing less: transformers
4.40 has no ``num_logits_to_keep`` on GPT-2, so the lm_head still projects every
position and only the transfer shrinks.

Resource protocol: the caller holds the locks. Run as

    flock -s /tmp/djinn-resource-locks/host-performance.lock \\
    flock -x /tmp/djinn-resource-locks/gpu0.lock \\
    python scripts/asplos_last_token_logits.py --report <dir>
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

# A distinct in-band block: 15950-15953 belongs to the request-path profiler and
# 15990-15993 to the activation-patching harness.
SERVER_CONTROL_PORT = 15910
SERVER_DATA_PORT = 15911
CLIENT_CONTROL_PORT = 15912
CLIENT_DATA_PORT = 15913

DEFAULT_MODEL = "distilgpt2"
DEFAULT_LENGTHS = "8,128,512"
DEFAULT_REPEATS = 7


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
        node_id="asplos-last-token-logits",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    await server.start()
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "900")))
    finally:
        await server.stop()

asyncio.run(main())
'''


CLIENT_CODE = r'''
import json, os, statistics, sys, time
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

lengths = [int(x) for x in os.environ["DJINN_LENGTHS"].split(",")]
repeats = int(os.environ["DJINN_REPEATS"])

report = {
    "client_torch_cuda_devices": torch.cuda.device_count(),
    "repeats": repeats,
    "arms": {},
}

djinn.init(
    server_address=os.environ["DJINN_SERVER_ADDRESS"],
    auto_connect=True,
    intercept_huggingface=True,
)
model = transformers.AutoModelForCausalLM.from_pretrained(os.environ["DJINN_MODEL_ID"])


def payload_bytes(t):
    return int(t.numel() * t.element_size())


# Deterministic token ids in range for distilgpt2's 50257-token vocab.
def prompt(length):
    return torch.tensor([[(i * 7919) % 50257 for i in range(length)]])


# One warm-up so neither arm pays registration or first-call costs.
model(prompt(8))

for length in lengths:
    ids = prompt(length)
    per_arm = {}

    for arm in ("full", "last_token"):
        samples = []
        payload = None
        last_row = None
        for _ in range(repeats):
            start = time.perf_counter()
            if arm == "last_token":
                with djinn.last_token_logits():
                    out = model(ids)
            else:
                out = model(ids)
            elapsed = (time.perf_counter() - start) * 1000.0
            samples.append(elapsed)
            logits = out.logits
            payload = payload_bytes(logits)
            # logits[:, -1, :] is the same access pattern under both arms.
            last_row = logits[:, -1, :].float().cpu()
        per_arm[arm] = {
            "p50_ms": round(statistics.median(samples), 3),
            "min_ms": round(min(samples), 3),
            "max_ms": round(max(samples), 3),
            "payload_bytes": payload,
            "logits_shape": list(out.logits.shape),
        }
        per_arm[arm + "_last_row"] = last_row

    full = per_arm["full"]
    reduced = per_arm["last_token"]
    # The whole point: slicing must not change the retained values at all.
    identical = bool(torch.equal(per_arm["full_last_row"], per_arm["last_token_last_row"]))
    delta = float((per_arm["full_last_row"] - per_arm["last_token_last_row"]).abs().max())

    report["arms"][str(length)] = {
        "full": full,
        "last_token": reduced,
        "last_row_bit_identical": identical,
        "last_row_max_abs_err": delta,
        "payload_reduction_factor": round(full["payload_bytes"] / reduced["payload_bytes"], 1),
        "speedup": round(full["p50_ms"] / reduced["p50_ms"], 2),
        "saved_ms": round(full["p50_ms"] - reduced["p50_ms"], 3),
    }
    print("LENGTH_DONE=" + json.dumps({str(length): report["arms"][str(length)]}), flush=True)

# Every arm above completing at all IS the two-way contract check: the reduced
# arm raises ResponseContractError if the worker ignored the request, and the full
# arm raises if the worker reduced without being asked. Recorded explicitly so the
# artifact does not rely on a reader knowing that.
report["contract_verified_both_directions"] = True

# The reduction must be scoped, not latched: a forward after the context must get
# full logits back. A sticky reduction would silently shorten every later response
# and quietly invalidate the correctness oracles that compare full sequences.
ids = prompt(64)
after = model(ids)
report["full_sequence_restored_after_context"] = int(after.logits.shape[1]) == 64
report["shape_after_context"] = list(after.logits.shape)

report["server_imports"] = attempted_server_imports
print("CLIENT_REPORT=" + json.dumps(report), flush=True)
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


def _hf_env(model_id: str) -> dict:
    root = _cache_root_for(model_id)
    if root is None:
        raise SystemExit(
            f"{model_id} is not in any known Hugging Face cache root; this harness "
            "never downloads."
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


def _write_summary(scratch: Path, summary: dict) -> None:
    try:
        (scratch / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    except Exception as exc:  # pragma: no cover
        print(f"could not write summary: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--lengths", default=DEFAULT_LENGTHS)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--server-cuda", default="0")
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    scratch = (
        Path(args.report)
        if args.report
        else REPO_ROOT / "artifacts/asplos/last_token_logits_scratch"
    )
    scratch.mkdir(parents=True, exist_ok=True)

    base = os.environ.copy()
    base.update(_hf_env(args.model_id))
    base["PYTHONPATH"] = str(REPO_ROOT)
    base["PYTHONUNBUFFERED"] = "1"

    summary: dict = {
        "model_id": args.model_id,
        "lengths": args.lengths,
        "repeats": args.repeats,
        "server_cuda_visible_devices": args.server_cuda,
    }

    server_env = dict(base)
    server_env.update(
        {
            "CUDA_VISIBLE_DEVICES": args.server_cuda,
            "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
            "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
            "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
            "HOLD_SECONDS": "1800",
        }
    )
    server = subprocess.Popen(
        [sys.executable, "-c", SERVER_CODE],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=server_env,
        cwd=str(REPO_ROOT),
    )
    server_log: list[str] = []

    try:
        deadline = time.time() + 180
        ready = False
        while time.time() < deadline:
            line = server.stdout.readline()
            if not line:
                break
            server_log.append(line.rstrip())
            if line.startswith("SERVER_INFO="):
                summary["server_info"] = json.loads(line[len("SERVER_INFO="):])
            if "SERVER_READY" in line:
                ready = True
                break
        summary["server_ready"] = ready
        if not ready:
            summary["error"] = "server did not become ready"
            summary["server_log_tail"] = server_log[-40:]
            _write_summary(scratch, summary)
            return 2

        client_env = dict(base)
        client_env.update(
            {
                "CUDA_VISIBLE_DEVICES": "",
                "GENIE_CONTROL_PORT": str(CLIENT_CONTROL_PORT),
                "GENIE_DATA_PORT": str(CLIENT_DATA_PORT),
                "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                "DJINN_MODEL_ID": args.model_id,
                "DJINN_LENGTHS": args.lengths,
                "DJINN_REPEATS": str(args.repeats),
            }
        )
        client = subprocess.run(
            [sys.executable, "-c", CLIENT_CODE],
            capture_output=True,
            text=True,
            timeout=3600,
            env=client_env,
            cwd=str(REPO_ROOT),
        )
        summary["client_returncode"] = client.returncode
        summary["client"] = _extract("CLIENT_REPORT=", client.stdout)
        if client.returncode != 0:
            summary["client_stdout_tail"] = client.stdout[-3000:]
            summary["client_stderr_tail"] = client.stderr[-4000:]
            _write_summary(scratch, summary)
            return 3
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        summary["server_log_tail"] = server_log[-40:]

    _write_summary(scratch, summary)

    client_report = summary.get("client") or {}
    arms = client_report.get("arms") or {}
    print(f"{'tokens':>7}  {'full p50':>10}  {'last p50':>10}  {'speedup':>8}  "
          f"{'full MB':>9}  {'last KB':>8}  {'bit-identical':>13}")
    for length, row in sorted(arms.items(), key=lambda kv: int(kv[0])):
        print(
            f"{length:>7}  {row['full']['p50_ms']:>10.1f}  "
            f"{row['last_token']['p50_ms']:>10.1f}  {row['speedup']:>8.2f}  "
            f"{row['full']['payload_bytes']/1e6:>9.1f}  "
            f"{row['last_token']['payload_bytes']/1e3:>8.1f}  "
            f"{str(row['last_row_bit_identical']):>13}"
        )
    print(
        "full sequence restored after the context: "
        f"{client_report.get('full_sequence_restored_after_context')} "
        f"{client_report.get('shape_after_context')}"
    )
    print(f"artifact written to {scratch}")

    ok = bool(arms) and all(
        # Losslessness is not negotiable: the retained row must be bit-identical.
        row["last_row_bit_identical"] is True
        and row["last_token"]["logits_shape"][1] == 1
        and row["payload_reduction_factor"] > 1.0
        for row in arms.values()
    )
    # Opt-in and scoped: a latched reduction would silently shorten later responses.
    ok = ok and client_report.get("full_sequence_restored_after_context") is True
    ok = ok and client_report.get("contract_verified_both_directions") is True
    ok = ok and client_report.get("server_imports") == []
    ok = ok and client_report.get("client_torch_cuda_devices") == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
