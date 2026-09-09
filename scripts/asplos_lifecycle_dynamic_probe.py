#!/usr/bin/env python3
"""Dynamic probe: is inferred lifecycle actually decision-inert on the measured path?

A static audit (``scripts/asplos_inferred_lifecycle_audit.py``) found no direct
call to the SRG lifetime table's only reader. That audit was **too narrow**: it
tracked the attribute name ``optimization_executor`` and therefore missed
``DjinnServer.executor``, which ``djinn/server/server.py:869`` constructs as an
``OptimizationExecutor`` on the real worker startup path and
``djinn/server/server.py:5103`` invokes. A static grep on one handle cannot
establish inertness for the whole system.

This probe answers the question at the actual sealed-A40 entry point instead.
It boots the same ``DjinnServer`` the A40 worker generations boot
(``python -m djinn.server`` -> ``server_main`` -> ``DjinnServer``), drives it
from a CPU-only client over the real socket, and counts every invocation of the
inferred-lifecycle machinery inside the server process.

Each target is classified into exactly one of:

  not_constructed          the object is never built
  constructed_not_invoked  built, but the method never runs
  invoked_output_ignored   runs, but no caller consumes its result
  output_changes_execution its result reaches the executed request
  unknown_dynamic          reached only through dynamic dispatch we cannot bound

Resource protocol: the caller holds the locks, exactly as for
``scripts/asplos_m0_real_worker.py``:

    flock -s /tmp/djinn-resource-locks/host-performance.lock \\
    flock -x /tmp/djinn-resource-locks/gpu0.lock \\
    python scripts/asplos_lifecycle_dynamic_probe.py --report <dir>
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

SERVER_CONTROL_PORT = 15950
SERVER_DATA_PORT = 15951
CLIENT_CONTROL_PORT = 15960
CLIENT_DATA_PORT = 15961

DEFAULT_MODEL = "distilgpt2"
DEFAULT_MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
PROMPT_TOKENS = [15496, 11, 616, 1438, 318]


# The instrumentation runs inside the worker process, installed before
# DjinnServer is constructed, so nothing it measures can be an artifact of the
# probe importing modules the server would not have imported.
SERVER_CODE = r'''
import asyncio, atexit, json, os, sys

COUNTS = {}
EXTRA = {}


def _bump(key):
    COUNTS[key] = COUNTS.get(key, 0) + 1


def _wrap(obj, name, key, post=None):
    """Wrap obj.name to count calls. Returns True if the target existed."""
    original = getattr(obj, name, None)
    if original is None:
        return False

    if asyncio.iscoroutinefunction(original):
        async def wrapper(*args, **kwargs):
            _bump(key)
            result = await original(*args, **kwargs)
            if post is not None:
                post(args, kwargs, result)
            return result
    else:
        def wrapper(*args, **kwargs):
            _bump(key)
            result = original(*args, **kwargs)
            if post is not None:
                post(args, kwargs, result)
            return result

    wrapper.__name__ = getattr(original, "__name__", name)
    setattr(obj, name, wrapper)
    return True


def install():
    installed = {}

    from djinn.server.optimizations import optimization_executor as oe
    installed["OptimizationExecutor.__init__"] = _wrap(
        oe.OptimizationExecutor, "__init__", "optimization_executor_constructed")
    installed["OptimizationExecutor.execute"] = _wrap(
        oe.OptimizationExecutor, "execute", "optimization_executor_execute")

    from djinn.server.optimizations import fusion_compiler as fc
    def _fusion_post(args, kwargs, result):
        # Record what fusion produced, so "invoked" can be separated from
        # "invoked and consumed".
        try:
            EXTRA.setdefault("fuse_subgraph_block_counts", []).append(len(result))
        except TypeError:
            EXTRA.setdefault("fuse_subgraph_block_counts", []).append(None)
    installed["SRGFusionCompiler.__init__"] = _wrap(
        fc.SRGFusionCompiler, "__init__", "fusion_compiler_constructed")
    installed["SRGFusionCompiler.fuse_subgraph"] = _wrap(
        fc.SRGFusionCompiler, "fuse_subgraph", "fuse_subgraph_invoked", _fusion_post)

    from djinn.server import semantic_memory_manager as smm
    installed["LifetimeBasedEvictor.__init__"] = _wrap(
        smm.LifetimeBasedEvictor, "__init__", "lifetime_evictor_constructed")
    installed["LifetimeBasedEvictor.analyze_graph_lifetimes"] = _wrap(
        smm.LifetimeBasedEvictor, "analyze_graph_lifetimes", "analyze_graph_lifetimes_invoked")
    installed["LifetimeBasedEvictor.get_tensors_to_evict_after_node"] = _wrap(
        smm.LifetimeBasedEvictor, "get_tensors_to_evict_after_node", "get_tensors_to_evict_invoked")

    # build_srg_view is imported inside the function body at call time, so
    # patching the defining module is what takes effect.
    from djinn.frontend.core import srg_view as sv
    def _srg_post(args, kwargs, result):
        try:
            EXTRA.setdefault("build_srg_view_node_counts", []).append(len(result))
        except TypeError:
            EXTRA.setdefault("build_srg_view_node_counts", []).append(None)
    installed["build_srg_view"] = _wrap(sv, "build_srg_view", "build_srg_view_invoked", _srg_post)

    # server.py:5103 is the ONLY caller of OptimizationExecutor.execute. Count
    # the handler itself so "never invoked" is distinguishable from "the handler
    # never ran on this workload".
    from djinn.server import server as srv
    installed["DjinnServer._handle_operation_request"] = _wrap(
        srv.DjinnServer, "_handle_operation_request", "handle_operation_request_invoked")

    from djinn.server import subgraph_executor as se
    installed["SubgraphExecutor.execute"] = _wrap(
        se.SubgraphExecutor, "execute", "subgraph_executor_execute")

    from djinn.server import hybrid_executor as he
    installed["HybridExecutor.execute_with_lazy_outputs"] = _wrap(
        he.HybridExecutor, "execute_with_lazy_outputs", "hybrid_executor_execute")

    EXTRA["installed_targets"] = installed


def _dump():
    out = os.environ.get("DJINN_PROBE_OUT")
    if not out:
        return
    payload = {"counts": COUNTS, "extra": EXTRA}
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


atexit.register(_dump)


def _on_sigterm(signum, frame):
    # stop_logged_process terminates us; atexit does not run on SIGTERM, and a
    # silently missing counts file would be indistinguishable from "nothing was
    # invoked". Dump first, then exit.
    _dump()
    os._exit(0)


import signal
signal.signal(signal.SIGTERM, _on_sigterm)
signal.signal(signal.SIGINT, _on_sigterm)


async def main():
    import torch
    info = {"torch_cuda_devices": torch.cuda.device_count()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
    print("SERVER_INFO=" + json.dumps(info), flush=True)

    install()
    print("PROBE_INSTALLED=" + json.dumps(EXTRA["installed_targets"]), flush=True)

    from djinn.server.server import DjinnServer, ServerConfig

    server = DjinnServer(ServerConfig(
        node_id="asplos-lifecycle-probe",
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
        _dump()

asyncio.run(main())
'''


# Two client workloads, because the two measured paths are different handlers:
# EXECUTE_MODEL reaches HybridExecutor, EXECUTE_SUBGRAPH reaches SubgraphExecutor.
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

report = {"client_cuda_devices": torch.cuda.device_count()}

import djinn

init_result = djinn.init(
    server_address=os.environ["DJINN_SERVER_ADDRESS"],
    auto_connect=True,
    intercept_huggingface=True,
)
report["init_status"] = init_result.get("status")

# Path 1: EXECUTE_MODEL -- the registered-model forward the A40 campaigns drive.
import transformers

model = transformers.AutoModelForCausalLM.from_pretrained(
    os.environ["DJINN_MODEL_ID"], revision=os.environ["DJINN_MODEL_REVISION"]
)
input_ids = torch.tensor([json.loads(os.environ["DJINN_PROMPT"])], dtype=torch.long)
out = model(input_ids)
logits = out.logits
report["model_forward_shape"] = list(logits.shape)

# Path 2: EXECUTE_SUBGRAPH -- LazyTensor materialization.
try:
    a = torch.randn(64, 64, device="remote_accelerator:0")
    b = torch.randn(64, 64, device="remote_accelerator:0")
    c = (a @ b).relu().sum()
    value = c.cpu()
    report["subgraph_materialized"] = True
    report["subgraph_value_finite"] = bool(torch.isfinite(value).all())
except Exception as exc:
    report["subgraph_materialized"] = False
    report["subgraph_error"] = "%s: %s" % (type(exc).__name__, exc)

print("CLIENT_REPORT=" + json.dumps(report), flush=True)
'''


def classify(counts: dict, static_fusion_applied: bool) -> dict:
    """Map raw counts onto the five required categories."""

    def cat(constructed_key, invoked_key, *, consumed=None):
        constructed = counts.get(constructed_key, 0)
        invoked = counts.get(invoked_key, 0)
        if constructed == 0 and invoked == 0:
            return "not_constructed"
        if invoked == 0:
            return "constructed_not_invoked"
        if consumed is False:
            return "invoked_output_ignored"
        if consumed is True:
            return "output_changes_execution"
        return "unknown_dynamic"

    return {
        "optimization_executor": cat(
            "optimization_executor_constructed", "optimization_executor_execute"
        ),
        "srg_fusion_compiler": cat(
            "fusion_compiler_constructed",
            "fuse_subgraph_invoked",
            consumed=static_fusion_applied,
        ),
        "lifetime_evictor_analysis": cat(
            "lifetime_evictor_constructed", "analyze_graph_lifetimes_invoked",
            consumed=(counts.get("get_tensors_to_evict_invoked", 0) > 0),
        ),
        "lifetime_table_reader": (
            "invoked_output_ignored"
            if counts.get("get_tensors_to_evict_invoked", 0)
            else "constructed_not_invoked"
        ),
        "srg_view_builder": (
            "invoked_output_ignored"
            if counts.get("build_srg_view_invoked", 0)
            and not counts.get("get_tensors_to_evict_invoked", 0)
            else ("output_changes_execution" if counts.get("build_srg_view_invoked", 0) else "not_constructed")
        ),
    }


def static_fusion_is_applied(repo: Path) -> bool:
    """Does OptimizationExecutor.execute feed fusion blocks into what it runs?

    Read the source rather than trusting the comment: the loop assigns
    ``optimized_request = subgraph_request`` and never rebinds it from
    ``blocks``. If that ever changes, this returns True and the classification
    escalates to output_changes_execution.
    """
    import ast

    src = (repo / "djinn/server/optimizations/optimization_executor.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "optimized_request" not in targets:
                continue
            names = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
            if "blocks" in names:
                return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--server-cuda", default="0")
    parser.add_argument("--client-python", default=None)
    args = parser.parse_args()

    scratch = Path(args.report)
    scratch.mkdir(parents=True, exist_ok=False)
    probe_out = scratch / "server_counts.json"

    base = os.environ.copy()
    base.update(_hf_env(args.model_id, args.model_revision))
    base["PYTHONPATH"] = str(REPO_ROOT)
    base["PYTHONUNBUFFERED"] = "1"
    base["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        base[_var] = "1"

    server_env = dict(base)
    server_env.update({
        "CUDA_VISIBLE_DEVICES": args.server_cuda,
        "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
        "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
        "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
        "HOLD_SECONDS": "300",
        "DJINN_PROBE_OUT": str(probe_out),
    })

    server_log_path = scratch / "server.log"
    server, server_log_handle = launch_logged_process(
        [sys.executable, "-c", SERVER_CODE],
        server_log_path,
        env=server_env,
        cwd=str(REPO_ROOT),
    )

    summary: dict = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "server_cuda_visible_devices": args.server_cuda,
        "entry_point": "djinn.server.server.DjinnServer (same class as `python -m djinn.server`)",
    }

    try:
        ready, server_log_text = wait_for_log_marker(server, server_log_path, "SERVER_READY", 180)
        summary["server_ready"] = ready
        for line in server_log_text.splitlines():
            if line.startswith("PROBE_INSTALLED="):
                summary["installed_targets"] = json.loads(line[len("PROBE_INSTALLED="):])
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
            "DJINN_MODEL_ID": args.model_id,
            "DJINN_MODEL_REVISION": args.model_revision,
            "DJINN_PROMPT": json.dumps(PROMPT_TOKENS),
        })
        client = subprocess.run(
            [args.client_python or sys.executable, "-c", CLIENT_CODE],
            capture_output=True, text=True, env=client_env, cwd=str(REPO_ROOT), timeout=900,
        )
        summary["client_returncode"] = client.returncode
        (scratch / "client_stdout.txt").write_text(client.stdout)
        (scratch / "client_stderr.txt").write_text(client.stderr)
        for line in client.stdout.splitlines():
            if line.startswith("CLIENT_REPORT="):
                summary["client_report"] = json.loads(line[len("CLIENT_REPORT="):])
    finally:
        stop_logged_process(server, server_log_handle, server_log_path)

    if not probe_out.exists():
        summary["error"] = (
            "server counts were never written; the run establishes nothing. "
            "An absent counts file must never be read as 'nothing was invoked'."
        )
        (scratch / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 3
    payload = json.loads(probe_out.read_text())
    counts = payload.get("counts", {})
    summary["server_extra"] = payload.get("extra", {})
    summary["server_counts"] = counts
    if not counts:
        summary["error"] = "counts file is empty; treat as unknown_dynamic, not as inert"
        (scratch / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 3

    fusion_applied = static_fusion_is_applied(REPO_ROOT)
    summary["static_fusion_blocks_feed_executed_request"] = fusion_applied
    summary["classification"] = classify(counts, fusion_applied)

    (scratch / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
