#!/usr/bin/env python3
"""End-to-end: does the REAL worker refuse an uncertified overload?

Strict mode is only meaningful if it binds where execution happens. A client-side
context manager is a local convenience that a client can decline to enter, so it
cannot be what a measured claim rests on. This probe starts a real ``DjinnServer``
with a strict capability policy bound from the environment at startup, drives it
from a CPU-only client that submits one certified and one uncertified operation,
and checks that the worker refused the uncertified one -- without the client
having asked for strict mode at all.

It also reads back the worker-authored capability receipts, so the refusal is
evidenced by the worker's own record rather than only by the client's exception.

Resource protocol matches the other real-worker harnesses.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_CONTROL_PORT = 15990
SERVER_DATA_PORT = 15991
CLIENT_CONTROL_PORT = 15994
CLIENT_DATA_PORT = 15995

# A deliberately tiny certified closure: enough for `a + b`, and nothing for
# multiplication, so the refusal is unambiguous.
CERTIFIED = ["aten::add.Tensor"]

SERVER_CODE = r'''
import asyncio, json, os

async def main():
    import torch
    from djinn.frontend.core.execution_mode import bind_worker_policy

    policy = bind_worker_policy()
    print("POLICY=" + json.dumps(policy.describe() if policy else None), flush=True)

    from djinn.server.server import DjinnServer, ServerConfig
    server = DjinnServer(ServerConfig(
        node_id="asplos-strict-probe",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    await server.start()
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "240")))
    finally:
        await server.stop()

asyncio.run(main())
'''

# The client never enters strict mode. Any refusal is the worker's doing.
CLIENT_CODE = r'''
import json, os, sys
from importlib.abc import MetaPathFinder


class Sentinel(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "djinn.server" or fullname.startswith("djinn.server."):
            raise ModuleNotFoundError("client boundary forbids " + fullname, name=fullname)
        return None


sys.meta_path.insert(0, Sentinel())

import torch
import djinn

djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True)

report = {"client_asked_for_strict_mode": False, "cases": {}}


def run(name, fn):
    try:
        value = fn()
        report["cases"][name] = {"raised": False, "value_finite": bool(torch.isfinite(value).all())}
    except Exception as exc:
        report["cases"][name] = {
            "raised": True, "type": type(exc).__name__, "message": str(exc)[:400],
        }


a = torch.randn(4, 4, device="remote_accelerator:0")
b = torch.randn(4, 4, device="remote_accelerator:0")

run("certified_add", lambda: (a + b).cpu())
run("uncertified_mul", lambda: (a * b).cpu())

print("CLIENT_REPORT=" + json.dumps(report), flush=True)
'''


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--server-cuda", default="0")
    args = parser.parse_args()

    scratch = Path(args.report)
    scratch.mkdir(parents=True, exist_ok=False)

    # Build a manifest whose certified closure is exactly CERTIFIED.
    sys.path.insert(0, str(REPO_ROOT))
    from djinn.frontend.core.capability_manifest import build_manifest
    from djinn.frontend.core.execution_mode import manifest_digest, operator_schema_digest

    manifest = build_manifest(application_certified=CERTIFIED)
    manifest_path = scratch / "capability_manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
    digest = manifest_digest(manifest)
    schema_digest = operator_schema_digest()

    receipt_log = scratch / "capability_receipts.jsonl"

    base = os.environ.copy()
    base["PYTHONPATH"] = str(REPO_ROOT)
    base["PYTHONUNBUFFERED"] = "1"
    base["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        base[var] = "1"

    server_env = dict(base)
    server_env.update({
        "CUDA_VISIBLE_DEVICES": args.server_cuda,
        "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
        "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
        "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
        "HOLD_SECONDS": "240",
        # The policy the worker binds at startup.
        "DJINN_EXECUTION_MODE": "strict",
        "DJINN_REQUIRED_CAPABILITY_LEVEL": "APPLICATION_CERTIFIED",
        "DJINN_CAPABILITY_MANIFEST": str(manifest_path),
        "DJINN_CAPABILITY_MANIFEST_DIGEST": digest,
        "DJINN_OPERATOR_SCHEMA_DIGEST": schema_digest,
        "DJINN_CAPABILITY_RECEIPT_LOG": str(receipt_log),
    })

    server_log_path = scratch / "server.log"
    server, handle = launch_logged_process(
        [sys.executable, "-c", SERVER_CODE], server_log_path, env=server_env, cwd=str(REPO_ROOT)
    )

    summary: dict = {
        "certified_closure": CERTIFIED,
        "manifest_digest": digest,
        "operator_schema_digest": schema_digest,
    }
    try:
        ready, log_text = wait_for_log_marker(server, server_log_path, "SERVER_READY", 180)
        summary["server_ready"] = ready
        for line in log_text.splitlines():
            if line.startswith("POLICY="):
                summary["worker_policy"] = json.loads(line[len("POLICY="):])
        if not ready:
            summary["error"] = "server did not become ready"
            (scratch / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
            return 2

        client_env = dict(base)
        client_env.update({
            "CUDA_VISIBLE_DEVICES": "",
            "GENIE_CONTROL_PORT": str(CLIENT_CONTROL_PORT),
            "GENIE_DATA_PORT": str(CLIENT_DATA_PORT),
            "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
        })
        client = subprocess.run(
            [sys.executable, "-c", CLIENT_CODE], capture_output=True, text=True,
            env=client_env, cwd=str(REPO_ROOT), timeout=600,
        )
        summary["client_returncode"] = client.returncode
        (scratch / "client_stdout.txt").write_text(client.stdout)
        (scratch / "client_stderr.txt").write_text(client.stderr)
        for line in client.stdout.splitlines():
            if line.startswith("CLIENT_REPORT="):
                summary["client_report"] = json.loads(line[len("CLIENT_REPORT="):])
    finally:
        stop_logged_process(server, handle, server_log_path)

    receipts = []
    if receipt_log.exists():
        receipts = [json.loads(line) for line in receipt_log.read_text().splitlines() if line.strip()]
    summary["receipt_count"] = len(receipts)
    summary["refused_in_receipts"] = sorted(
        {name for r in receipts for name in r.get("refused", [])}
    )
    summary["receipt_modes"] = sorted({r.get("mode") for r in receipts})
    summary["receipt_digests_match_policy"] = all(
        r.get("manifest_digest") == digest for r in receipts
    ) if receipts else None

    cases = summary.get("client_report", {}).get("cases", {})
    summary["verdict"] = {
        "certified_add_succeeded": cases.get("certified_add", {}).get("raised") is False,
        "uncertified_mul_refused": cases.get("uncertified_mul", {}).get("raised") is True,
        "worker_authored_a_refusal": bool(summary["refused_in_receipts"]),
    }

    (scratch / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
