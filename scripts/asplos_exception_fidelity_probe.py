#!/usr/bin/env python3
"""End-to-end: does the CLIENT receive the operator's own exception?

`docs/asplos/compatibility_matrix_v1.json` establishes that after the
exact-dispatch repair the worker-side dispatcher propagates a resolved
operator's exception unchanged. That is necessary and not sufficient. The
application does not call the dispatcher -- it calls PyTorch on the client, the
request crosses a socket, and the failure comes back as a wire error. Worker-level
equivalence does not prove the client sees the native exception class or a usable
diagnostic.

This probe boots the real `DjinnServer` and drives it from a CPU-only client that
deliberately submits shape- and dtype-invalid operations, then records exactly
what the client caught: exception class, message, and whether the message still
names the real cause.

Resource protocol matches the other real-worker harnesses:

    flock -s /tmp/djinn-resource-locks/host-performance.lock \\
    flock -x /tmp/djinn-resource-locks/gpu0.lock \\
    python scripts/asplos_exception_fidelity_probe.py --report <dir>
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

SERVER_CONTROL_PORT = 15970
SERVER_DATA_PORT = 15971
CLIENT_CONTROL_PORT = 15980
CLIENT_DATA_PORT = 15981

MODEL = "distilgpt2"
MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"

SERVER_CODE = r'''
import asyncio, json, os

async def main():
    import torch
    print("SERVER_INFO=" + json.dumps({"cuda": torch.cuda.device_count()}), flush=True)
    from djinn.server.server import DjinnServer, ServerConfig
    server = DjinnServer(ServerConfig(
        node_id="asplos-exception-fidelity",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    await server.start()
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "300")))
    finally:
        await server.stop()

asyncio.run(main())
'''

CLIENT_CODE = r'''
import json, os, sys, traceback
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

results = {"client_cuda_devices": torch.cuda.device_count(), "cases": {}}


def record(name, build):
    """Run one invalid operation locally and remotely, recording both outcomes."""
    entry = {}
    # Native reference in the same process, on CPU tensors.
    try:
        build("native")
        entry["native"] = {"raised": False}
    except Exception as exc:
        entry["native"] = {
            "raised": True, "type": type(exc).__name__, "message": str(exc)[:300],
        }
    # Remote path.
    try:
        build("remote")
        entry["remote"] = {"raised": False}
    except Exception as exc:
        entry["remote"] = {
            "raised": True, "type": type(exc).__name__, "message": str(exc)[:300],
            "chain": [type(e).__name__ for e in _chain(exc)],
        }
    results["cases"][name] = entry


def _chain(exc):
    out, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc)); out.append(exc)
        exc = exc.__cause__ or exc.__context__
    return out


def mk(where, *shapes, dtype=torch.float32):
    dev = "cpu" if where == "native" else "remote_accelerator:0"
    return [torch.randn(*s, dtype=dtype, device=dev) for s in shapes]


def add_mismatch(where):
    a, b = mk(where, (3, 4), (5, 6))
    return (a + b).cpu() if where == "remote" else (a + b)


def matmul_mismatch(where):
    a, b = mk(where, (2, 3), (4, 5))
    return (a @ b).cpu() if where == "remote" else (a @ b)


def mm_dtype_mismatch(where):
    dev = "cpu" if where == "native" else "remote_accelerator:0"
    a = torch.randn(2, 2, device=dev)
    b = torch.randn(2, 2, device=dev).to(torch.float64)
    r = torch.mm(a, b)
    return r.cpu() if where == "remote" else r


def div_mismatch(where):
    a, b = mk(where, (3, 4), (5, 5))
    return (a / b).cpu() if where == "remote" else (a / b)


def div_ok(where):
    """Regression guard: remote division must work at all.

    `LazyTensor.__truediv__` named the operation `truediv`, which exists in no
    torch namespace, so this case failed for every input until 2026-08-18.
    """
    a, b = mk(where, (3, 4), (3, 4))
    r = a / b
    return r.cpu() if where == "remote" else r


# Diagnostics for the dtype case: if the remote tensors are not actually the
# dtypes the client asked for, a "silent success" is a dtype-fidelity defect
# rather than an exception-fidelity one, and the two must not be confused.
try:
    _p = torch.randn(2, 2, device="remote_accelerator:0")
    _q = torch.randn(2, 2, device="remote_accelerator:0").to(torch.float64)
    results["dtype_diagnostics"] = {
        "p_dtype": str(_p.dtype),
        "q_dtype_after_to_float64": str(_q.dtype),
        "p_type": type(_p).__name__,
        "q_type": type(_q).__name__,
    }
except Exception as exc:
    results["dtype_diagnostics"] = {"error": f"{type(exc).__name__}: {exc}"}

for name, fn in (
    ("add.shape_mismatch", add_mismatch),
    ("matmul.shape_mismatch", matmul_mismatch),
    ("mm.dtype_mismatch", mm_dtype_mismatch),
    ("div.shape_mismatch", div_mismatch),
    ("div.ok", div_ok),
):
    try:
        record(name, fn)
    except Exception as exc:  # harness-level failure, not a case outcome
        results["cases"][name] = {"harness_error": f"{type(exc).__name__}: {exc}"}

# Does a remote dtype conversion actually take effect on materialized values?
# A LazyTensor that merely *reports* float64 while the worker computes in float32
# is a metadata lie, and it is what lets a mixed-dtype mm succeed remotely.
to_fidelity = {}
for label, dtype in (("float64", torch.float64), ("float16", torch.float16), ("noop_float32", torch.float32)):
    try:
        r = torch.randn(2, 2, device="remote_accelerator:0")
        converted = r.to(dtype)
        materialized = converted.cpu()
        to_fidelity[label] = {
            "lazy_reports": str(getattr(converted, "dtype", None)),
            "materialized_dtype": str(materialized.dtype),
            "agrees": str(getattr(converted, "dtype", None)) == str(materialized.dtype),
        }
    except Exception as exc:
        to_fidelity[label] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
results["to_fidelity"] = to_fidelity

print("CLIENT_REPORT=" + json.dumps(results), flush=True)
'''


def _classify(entry: dict) -> str:
    native, remote = entry.get("native", {}), entry.get("remote", {})
    if "harness_error" in entry:
        return "harness_error"
    if not native.get("raised"):
        return "native_did_not_raise"
    if not remote.get("raised"):
        return "SILENT_SUCCESS_REMOTE"
    if remote.get("type") == native.get("type"):
        return "exception_type_preserved"
    if native.get("type") in remote.get("chain", []):
        return "type_changed_cause_preserved"
    return "exception_type_and_cause_lost"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--server-cuda", default="0")
    args = parser.parse_args()

    scratch = Path(args.report)
    scratch.mkdir(parents=True, exist_ok=False)

    base = os.environ.copy()
    base.update(_hf_env(MODEL, MODEL_REVISION))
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
        "HOLD_SECONDS": "300",
    })

    server_log_path = scratch / "server.log"
    server, handle = launch_logged_process(
        [sys.executable, "-c", SERVER_CODE], server_log_path, env=server_env, cwd=str(REPO_ROOT)
    )

    summary: dict = {"model": MODEL, "entry_point": "djinn.server.server.DjinnServer"}
    try:
        ready, _ = wait_for_log_marker(server, server_log_path, "SERVER_READY", 180)
        summary["server_ready"] = ready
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
            env=client_env, cwd=str(REPO_ROOT), timeout=900,
        )
        summary["client_returncode"] = client.returncode
        (scratch / "client_stdout.txt").write_text(client.stdout)
        (scratch / "client_stderr.txt").write_text(client.stderr)
        for line in client.stdout.splitlines():
            if line.startswith("CLIENT_REPORT="):
                summary["client_report"] = json.loads(line[len("CLIENT_REPORT="):])
    finally:
        stop_logged_process(server, handle, server_log_path)

    report = summary.get("client_report")
    if not report:
        summary["error"] = "client produced no report; nothing is established"
        (scratch / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 3

    summary["classification"] = {n: _classify(e) for n, e in report["cases"].items()}
    (scratch / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
