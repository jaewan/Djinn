"""Agent-fleet density hero (Fig.1): N CPU-only ReAct clients over a shared GPU.

The claim (DIRECTION_MEMO v2, the hero): a fleet of N CPU-only agent clients
shares one GPU at more sustained-agents/GPU (and lower $/agent) than a
pinned-resident baseline, because the client holds NO GPU and idle per-session KV
parks transparently off-GPU on IO_WAIT and restores on COMPUTE.

This harness measures that on REAL per-session model KV, driven through the
NATURAL phase-tagged path (a normal ``model(input_ids=...)`` inside
``djinn.session(session_id=...)`` now attaches execution_phase itself -- no hint
injection; see model_loader_interceptor and the kv_park_probe_* gates). It forks
the M0 scaffolds:
  * server boot + monitor + lock protocol + CPU-only client Sentinel from
    asplos_m0_persistent_parking.py;
  * real intercepted-HuggingFace client + HF-cache env from asplos_m0_real_worker.py.

ONE persistent server serves the whole matrix: the model's weights are loaded
once (a 7B fp16 read off the filer is minutes and dominates wall time) and shared
content-addressed across every session. Between cohorts the harness waits for the
GPU to go quiescent (all sessions torn down) so a pinned cohort's resident KV
never contaminates the next cohort's ceiling.

Two arms, ramped over N (a fresh client cohort per (arm, N)):
  * ``djinn``  -- proactive park: each client signals IO_WAIT during tool-call
    think-time (KV parks to the host pool) and COMPUTE on resume (KV restores).
  * ``pinned`` -- pinned-resident baseline: the client never parks; its KV stays
    resident in VRAM across think-time. The structural ceiling is
    (HBM_usable - weights) / KV-per-session.

Metric (NEVER tokens/sec -- continuous batching is conceded to vLLM by design):
per-turn service latency after a tool call (restore + prefill + decode); an arm
"sustains" N if the fleet's p95 per-turn latency <= --slo-ms and no client failed.
Reports the binding constraint (VRAM vs host pool vs MAX_SWAPPED_SESSIONS) so the
ceiling is a real memory bound, not a hardcoded cap masquerade.

Resource protocol (this box is shared): the caller holds the exclusive host lock and
an EXCLUSIVE GPU lock for the whole process tree, e.g.

    flock -x /tmp/djinn-resource-locks/host-performance.lock \\
      flock -x /tmp/djinn-resource-locks/gpu1.lock \\
      python scripts/asplos_fleet_fanout.py --server-cuda 1 --report <dir> [--smoke]

Every client is launched with CUDA hidden.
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

# ASPLOS port band 15000-15999. Server fixed; clients fan out from a base.
SERVER_CONTROL_PORT = 15590
SERVER_DATA_PORT = 15591
CLIENT_PORT_BASE = 15600  # client i uses (BASE + 2i, BASE + 2i + 1)


SERVER_CODE = r'''
import asyncio, json, os, time, logging, sys, uuid
from pathlib import Path

# Route server logs to a file so the fleet harness can diagnose stalls (the
# monitor's STAT= lines stay clean on stdout). Level via DJINN_FLEET_SERVER_LOG.
_lvl = os.environ.get("DJINN_FLEET_SERVER_LOG", "").upper()
if _lvl:
    logging.basicConfig(
        level=getattr(logging, _lvl, logging.INFO),
        stream=open(os.path.join(os.environ["RUN_DIR"], "server_debug.log"), "w"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


async def main():
    import torch
    from djinn.server.server import DjinnServer, ServerConfig

    run_dir = Path(os.environ["RUN_DIR"])
    info = {
        "torch_cuda_devices": torch.cuda.device_count(),
        "worker_pid": os.getpid(),
        "worker_generation_uuid": str(uuid.uuid4()),
        "worker_started_unix": time.time(),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        info["hbm_total_bytes"] = int(total)
        info["hbm_free_at_boot_bytes"] = int(free)
    print("SERVER_INFO=" + json.dumps(info), flush=True)

    server = DjinnServer(ServerConfig(
        node_id="asplos-fleet-fanout",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    started = await server.start()
    print("SERVER_STARTED=" + json.dumps(bool(started)), flush=True)

    def kv_snapshot():
        try:
            from djinn.server.multi_tenant.kv_session_manager import get_kv_session_manager
            kv = get_kv_session_manager()
        except Exception as exc:
            return {"err": repr(exc)}
        sessions = getattr(kv, "_sessions", {})
        n = len(sessions)
        n_has_kv = sum(1 for s in sessions.values() if getattr(s, "kv_cache", None) is not None)
        n_swapped = sum(1 for s in sessions.values() if getattr(s, "is_swapped", False))
        total_bytes = sum(int(getattr(s, "bytes_used", 0) or 0) for s in sessions.values())
        out = {"n": n, "has_kv": n_has_kv, "swapped": n_swapped, "bytes": total_bytes}
        try:
            out["stats"] = kv.get_stats()
        except Exception:
            pass
        return out

    def swap_pool_snapshot():
        try:
            from djinn.server.host_swap_pool_v2 import get_swap_pool
            return dict(get_swap_pool().stats)
        except Exception as exc:
            return {"err": repr(exc)}

    async def monitor():
        previous = None
        while True:
            st = {"t": time.time()}
            if torch.cuda.is_available():
                st["cuda_alloc"] = int(torch.cuda.memory_allocated(0))
                st["cuda_reserved"] = int(torch.cuda.memory_reserved(0))
                free, total = torch.cuda.mem_get_info(0)
                st["hbm_free"] = int(free)
            st["kv"] = kv_snapshot()
            st["swap_pool"] = swap_pool_snapshot()
            try:
                from djinn.server.persistent_state_store import get_persistent_state_store
                st["store"] = get_persistent_state_store().stats()
            except Exception:
                pass
            try:
                from djinn.server.gpu_reservation import get_gpu_reservation_controller
                controller = get_gpu_reservation_controller()
                st["gpu_reservation"] = controller.stats()
                st["gpu_reservation_interval"] = controller.drain_interval_stats()
            except Exception:
                pass
            key = json.dumps({k: v for k, v in st.items() if k != "t"}, sort_keys=True)
            if key != previous:
                print("STAT=" + json.dumps(st, sort_keys=True), flush=True)
                previous = key
            await asyncio.sleep(0.05)

    monitor_task = asyncio.create_task(monitor())
    (run_dir / "worker_ready").write_text("ready\n")
    print("WORKER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "7200")))
    finally:
        monitor_task.cancel()
        await asyncio.gather(monitor_task, return_exceptions=True)
        await server.stop()


asyncio.run(main())
'''


def _supervised_server_code():
    """Build the public-supervisor/private-CUDA-worker experiment command."""
    return f'''
import asyncio, os, sys
from djinn.server.worker_supervisor import WorkerSupervisor

async def main():
    supervisor = WorkerSupervisor(
        public_host="127.0.0.1",
        public_port=int(os.environ["GENIE_DATA_PORT"]),
        child_arguments=[],
        child_command=[sys.executable, "-c", {SERVER_CODE!r}],
        startup_timeout=300.0,
        request_timeout=float(os.environ.get("GENIE_OPERATION_TIMEOUT", "900")),
    )
    await supervisor.start()
    # The private child writes worker_ready. Publish the harness barrier only
    # after the stable public listener is bound, eliminating the startup race.
    from pathlib import Path
    Path(os.environ["RUN_DIR"], "server_ready").write_text("ready\\n")
    print("SERVER_READY", flush=True)
    await supervisor.wait_until_stopped()

asyncio.run(main())
'''


CLIENT_CODE = r'''
import json, os, sys, time, random
from importlib.abc import MetaPathFinder
from pathlib import Path

attempted_server_imports = []


class Sentinel(MetaPathFinder):
    """Client boundary, enforced not assumed: no djinn.server import on a client."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "djinn.server" or fullname.startswith("djinn.server."):
            attempted_server_imports.append(fullname)
            raise ModuleNotFoundError("client boundary forbids " + fullname, name=fullname)
        return None


sys.meta_path.insert(0, Sentinel())

import torch
import djinn
from djinn.backend.runtime.initialization import shutdown as shutdown_runtime

label = os.environ["CLIENT_LABEL"]          # e.g. "c07"
arm = os.environ["ARM"]                      # "djinn" | "pinned"
run_dir = Path(os.environ["RUN_DIR"])
sid = os.environ["SESSION_ID"]
turns = int(os.environ["TURNS"])
reason_tokens = int(os.environ["REASON_TOKENS"])
tool_tokens = int(os.environ["TOOL_TOKENS"])
prompt_tokens = int(os.environ["PROMPT_TOKENS"])
think_min = float(os.environ["THINK_MIN"])
think_max = float(os.environ["THINK_MAX"])
seed = int(os.environ["SEED"])
random.seed(seed)

report = {
    "label": label, "arm": arm, "session_id": sid,
    "seed": seed,
    "client_torch_cuda_devices": torch.cuda.device_count(),
    "client_torch_version_cuda": torch.version.cuda,   # None => CPU-only wheel
    "turn_latencies_ms": [], "resume_latencies_ms": [],
    "restore_acks": [], "errors": [], "error_records": [],
    "queue_latencies_ms": [], "execution_memory_peak_mb": [],
    "think_seconds": [], "output_signatures": {},
}


def wait_for(path, timeout=600):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return True
        time.sleep(0.02)
    return False


def now_ms():
    return time.time() * 1000.0


try:
    init_result = djinn.init(
        server_address=os.environ["DJINN_SERVER_ADDRESS"],
        auto_connect=True,
        intercept_huggingface=True,
    )
    report["init_status"] = init_result.get("status")
    import transformers
    model = transformers.AutoModelForCausalLM.from_pretrained(
        os.environ["DJINN_MODEL_ID"], revision=os.environ["DJINN_MODEL_REVISION"]
    )
    report["is_ghost"] = bool(getattr(model.model, "_djinn_ghost_metadata", {}).get("ghost"))
    report["model_revision_seen"] = getattr(
        model.model, "_djinn_ghost_metadata", {}
    ).get("revision")

    base_tok = 100 + (seed % 4096)

    def prompt_ids(n):
        return torch.tensor([[(base_tok + i) % 20000 + 1 for i in range(n)]], dtype=torch.long)

    def one_token(step):
        return torch.tensor([[(base_tok + step) % 20000 + 1]], dtype=torch.long)

    def invoke(ids, signature_name=None):
        out = model(input_ids=ids)
        try:
            from djinn.core.enhanced_model_manager import get_model_manager
            metrics = get_model_manager().last_execution_metrics
            if "queue_latency_ms" not in metrics or "memory_peak_mb" not in metrics:
                raise RuntimeError("required execution telemetry is missing")
            report["queue_latencies_ms"].append(float(metrics["queue_latency_ms"]))
            report["execution_memory_peak_mb"].append(float(metrics["memory_peak_mb"]))
        except Exception as metrics_exc:
            report.setdefault("metrics_errors", []).append(repr(metrics_exc))
            raise
        if signature_name is not None:
            import hashlib
            logits = out.logits[0, -1].float().contiguous().cpu()
            report["output_signatures"][signature_name] = {
                "shape": list(logits.shape),
                "sha256": hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
                "top5": logits.topk(5).indices.tolist(),
            }
        return out

    # Explicitly register the model without executing a throwaway session. The
    # old one-token preregistration forward left a second KV-manager entry per
    # client, making every N-client cohort a hidden 2N-session experiment.
    #
    # HISTORY (removed 2026-08-06): this used to run under a FLEET-WIDE mutex --
    # fcntl.flock() on a "reg.lock" file in run_dir -- to serialize all N
    # clients' first registration attempt through the server one at a time.
    # That lock caused a full-cohort hang at N=64: run_dir lives on an
    # NFSv3 mount (opts: vers=3, local_lock=none), so flock() was not a local
    # advisory lock but an NFS Lock Manager (NLM) request -- a network
    # round-trip to the NFS server for every acquire/release. Under N=64
    # concurrent lock/unlock churn, one client's NLM lock-grant callback was
    # lost (a documented NLMv3/UDP reliability failure mode, not a Djinn bug)
    # and it hung forever in the kernel's nlmclnt_block state holding the
    # lock, queuing every other client behind it -- confirmed via py-spy +
    # /proc/<pid>/wchan on the stuck clients, while the djinn server itself
    # sat completely idle (empty asyncio event loop, idle registration thread
    # pool) waiting for connections that could never arrive.
    #
    # The lock is unneeded: the server already (a) answers an
    # already-resident fingerprint via an O(1) fast path with no lock at all
    # (server.py _handle_register_model -- true here every time, since the
    # fleet anchor warms the fingerprint before any cohort starts), (b)
    # coalesces genuinely concurrent COLD registrations of one fingerprint on
    # its own in-process asyncio.Lock (self._registration_locks), never
    # touching the filesystem, and (c) serializes actual GPU execution via
    # its own asyncio self._gpu_execution_lock. All three are safe under full
    # N-way concurrency with no client-side gate, so every client now hits
    # this fast path directly and in parallel.
    model.register()
    report["preregistered"] = True

    # Barrier: signal ready, then release.
    (run_dir / ("ready_%s" % label)).write_text("ready\n")
    _barrier_timeout = float(os.environ.get("BARRIER_TIMEOUT_S", "2400"))
    assert wait_for(run_dir / "start_all", timeout=_barrier_timeout), "start barrier timed out"

    # Staggered arrivals: with --arrival-window-s > 0 the clients do NOT all
    # prefill at once. Each client i waits (i/(N-1))*window before its first
    # forward, so their initial-prefill KV allocations spread over the window
    # instead of piling into one N*KV spike. This is the steady-state agentic
    # regime: at any instant only the currently-active sessions hold KV on the
    # GPU. For pinned that still accumulates to N*KV (it never parks); for djinn
    # each session parks right after its prefill (turn-1 IO_WAIT), so resident KV
    # tracks the ACTIVE set, not N -- which is where the parking multiple appears.
    # window=0 keeps the old synchronized-start behaviour.
    arrival_window = float(os.environ.get("ARRIVAL_WINDOW_S", "0") or 0)
    fleet_n = int(os.environ.get("FLEET_N", "1") or 1)
    idx = int(os.environ["CLIENT_INDEX"])
    arrival_delay = 0.0
    if arrival_window > 0 and fleet_n > 1:
        arrival_delay = (idx / (fleet_n - 1)) * arrival_window
        time.sleep(arrival_delay)
    report["arrival_delay_seconds"] = arrival_delay

    if arm == "discard":
        # InferCept-Discard policy simulation (labeled reference, not InferCept's
        # own codebase/kernels -- see DIRECTION_MEMO/ASPLOS_HERO_RESULTS for why):
        # on every pause the KV is freed entirely rather than swapped or preserved,
        # so on resume the model must re-prefill the FULL accumulated context
        # (original prompt + everything generated in every prior turn) from
        # scratch before it can continue. This is exactly what makes Discard
        # increasingly expensive as turns accumulate -- the growing-recompute
        # cost InferCept's own paper uses to motivate Swap/cost-model policies
        # over naive discard. Each turn is its own finalized session; nothing
        # survives the think-time pause by construction.
        context_len = prompt_tokens
        with djinn.session(session_id=sid + "-t0", session_finalize=True):
            _ = invoke(prompt_ids(context_len), signature_name="prefill")
        report["prefill_ok_t"] = now_ms()
        step = 0
        for turn in range(turns):
            think_s = random.uniform(think_min, think_max)
            report["think_seconds"].append(think_s)
            time.sleep(think_s)  # KV already gone: prior turn's session was finalized

            t0 = now_ms()
            r0 = now_ms()
            with djinn.session(session_id=sid + "-t%d" % (turn + 1), session_finalize=True):
                _ = invoke(prompt_ids(context_len))  # full re-prefill (the discard cost)
                _ = invoke(prompt_ids(tool_tokens), signature_name=f"turn{turn}_tool")
                report["resume_latencies_ms"].append(now_ms() - r0)
                for decode_index in range(reason_tokens):
                    step += 1
                    _ = invoke(
                        one_token(step),
                        signature_name=f"turn{turn}_decode{decode_index}",
                    )
            report["turn_latencies_ms"].append(now_ms() - t0)
            context_len += tool_tokens + reason_tokens
        report["finalized"] = True  # each turn's session already finalized itself
        report["completed"] = True
    else:
        with djinn.session(session_id=sid):
            # Initial context prefill (multi-token => prefill on the natural path).
            _ = invoke(prompt_ids(prompt_tokens), signature_name="prefill")
            report["prefill_ok_t"] = now_ms()
            step = 0
            for turn in range(turns):
                # --- Act: tool call / think-time. Djinn parks this session's KV. ---
                if arm == "djinn":
                    io_wait_ack = bool(djinn.signal_phase("IO_WAIT"))
                    report["restore_acks"].append({
                        "turn": turn, "io_wait": io_wait_ack
                    })
                    if not io_wait_ack:
                        raise RuntimeError(f"IO_WAIT was not acknowledged at turn {turn}")
                think_s = random.uniform(think_min, think_max)
                report["think_seconds"].append(think_s)
                time.sleep(think_s)

                # --- Observe: resume + serve one turn. Latency measured here. ---
                t0 = now_ms()
                if arm == "djinn":
                    ack = bool(djinn.signal_phase("COMPUTE"))
                    report["restore_acks"][-1]["compute"] = ack
                    if not ack:
                        raise RuntimeError(f"COMPUTE was not acknowledged at turn {turn}")
                # First forward after resume: prefill the tool result. Its latency is
                # the resume/restore tail proxy.
                r0 = now_ms()
                _ = invoke(prompt_ids(tool_tokens), signature_name=f"turn{turn}_tool")
                report["resume_latencies_ms"].append(now_ms() - r0)
                # Decode the reasoning tokens (single-token => decode on natural path).
                for decode_index in range(reason_tokens):
                    step += 1
                    _ = invoke(
                        one_token(step),
                        signature_name=f"turn{turn}_decode{decode_index}",
                    )
                report["turn_latencies_ms"].append(now_ms() - t0)

        # Produce the final oracle output, then close without another allocation-
        # bearing request. The acknowledged CLOSE_SESSION operation reaches the
        # same idempotent server lifecycle barrier used by lease cleanup.
        try:
            with djinn.session(session_id=sid):
                _ = invoke(one_token(step + 1), signature_name="finalize")
            close_result = djinn.close_session(sid)
            report["close_result"] = close_result
            report["finalized"] = True
        except Exception as fe:
            report["finalized"] = "error: %s" % fe
            raise
        report["completed"] = True
except BaseException as exc:  # capture the failure as the N-ceiling signal
    import traceback
    report["completed"] = False
    report["errors"].append("%s: %s" % (type(exc).__name__, exc))
    report["error_records"].append({
        "type": type(exc).__name__,
        "code": getattr(exc, "code", None),
        "reason": getattr(exc, "reason", None),
        "message": str(exc),
    })
    report["traceback"] = traceback.format_exc()[-2000:]

# A typed boundary is terminal for this prospective client, but it still owns a
# session. Close it without asking the pressured GPU to execute another forward.
if arm != "discard" and report.get("finalized") is not True:
    try:
        report["close_result_after_error"] = djinn.close_session(sid)
    except BaseException as close_exc:
        report["cleanup_error"] = "%s: %s" % (type(close_exc).__name__, close_exc)

report["server_imports"] = attempted_server_imports
try:
    import asyncio
    asyncio.run(shutdown_runtime())
except Exception:
    pass
(run_dir / ("report_%s.json" % label)).write_text(json.dumps(report, indent=2))
print("CLIENT_REPORT=" + json.dumps({k: report[k] for k in
    ("label", "arm", "completed", "init_status", "is_ghost",
     "client_torch_cuda_devices", "server_imports")}), flush=True)
'''


ANCHOR_CODE = r'''
# Long-lived ANCHOR: register the model once and hold ONE session open for the
# whole run so the weights stay resident on the worker. Model residence is
# session-scoped (measured: finalizing a warmup session evicted the 7B weights,
# cuda_alloc -> 0), so without an anchor every cohort would re-pay the ~7 min
# checkpoint read off the filer AND N concurrent first-forward registrations
# dog-pile the server (measured: 8-way concurrent registration hung). With the
# anchor holding the model resident, every cohort client hits the server's
# "already registered" fast path. The anchor's own KV is one tiny forward
# (negligible vs the per-session KV under test).
import os, sys, json, time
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
with djinn.session(session_id="fleet-anchor"):
    _ = model(input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long))  # register + place
    ready_file.write_text("ready\n")
    print("ANCHOR_READY=" + json.dumps({"register_s": round(time.time() - t0, 1)}), flush=True)
    # Hold the session open (lease auto-renews while connected) until told to stop.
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


def _cache_root_for(model_id: str, revision: str):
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
    root = _cache_root_for(model_id, revision)
    if root is None:
        raise SystemExit(
            f"{model_id}@{revision} is not in any known Hugging Face cache root; this harness "
            "never downloads. Populate the cache or set HF_HUB_CACHE."
        )
    expected_json = os.environ.get("DJINN_EXPECTED_MODEL_MANIFEST_JSON")
    if expected_json:
        from asplos_experiment import huggingface_snapshot_facts

        expected = json.loads(expected_json)
        observed = huggingface_snapshot_facts(model_id, revision)
        for field in ("model_id", "revision", "files"):
            if observed.get(field) != expected.get(field):
                raise SystemExit(
                    f"model snapshot changed after provenance capture: {field}"
                )
    elif not os.environ.get("DJINN_ALLOW_UNRECORDED_MODEL_INPUT"):
        raise SystemExit(
            "measured model input requires DJINN_EXPECTED_MODEL_MANIFEST_JSON"
        )
    return {
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_CACHE": str(root),
        "HF_HOME": str(root.parent),
        "TRANSFORMERS_CACHE": str(root),
    }


def _parse_stats(server_log: Path, t0: float = 0.0, t1: float = float("inf")) -> list[dict]:
    out = []
    if not server_log.exists():
        return out
    for line in server_log.read_text(errors="replace").splitlines():
        if line.startswith("STAT="):
            try:
                s = json.loads(line[len("STAT="):])
            except Exception:
                continue
            if t0 <= s.get("t", 0) <= t1:
                out.append(s)
    return out


def _server_info(server_log: Path) -> dict:
    if not server_log.exists():
        return {}
    for line in server_log.read_text(errors="replace").splitlines():
        if line.startswith("SERVER_INFO="):
            try:
                return json.loads(line[len("SERVER_INFO="):])
            except Exception:
                return {}
    return {}


def _latest_kv_n(server_log: Path) -> int:
    """Most recent session count the monitor reported (for quiescence checks)."""
    if not server_log.exists():
        return -1
    last = -1
    for line in server_log.read_text(errors="replace").splitlines():
        if line.startswith("STAT="):
            try:
                s = json.loads(line[len("STAT="):])
                kv = s.get("kv")
                if isinstance(kv, dict) and "n" in kv:
                    last = kv["n"]
            except Exception:
                pass
    return last


def _latest_stat(server_log: Path) -> dict:
    latest = {}
    if not server_log.exists():
        return latest
    for line in server_log.read_text(errors="replace").splitlines():
        if line.startswith("STAT="):
            try:
                latest = json.loads(line[len("STAT="):])
            except Exception:
                pass
    return latest


def _worker_generation_fence_count(server_log: Path) -> int:
    if not server_log.exists():
        return 0
    return server_log.read_text(errors="replace").count("WORKER_GENERATION_FENCED")


def _pct(values, q):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _summarize_client_errors(reports):
    """Count typed capacity boundaries separately from unexpected failures."""
    typed_rejections = 0
    typed_rejection_reasons = set()
    untyped_errors = 0
    for report in reports.values():
        untyped_errors += len(report.get("metrics_errors", []))
        records = report.get("error_records", [])
        for error in records:
            if error.get("code") == "RESOURCE_EXHAUSTED":
                typed_rejections += 1
                typed_rejection_reasons.add(error.get("reason") or "unspecified")
            else:
                untyped_errors += 1
        if not records:
            untyped_errors += len(report.get("errors", []))
    return typed_rejections, typed_rejection_reasons, untyped_errors


def _find_crash_signatures(log_text):
    """Find process/CUDA-fatal signatures, not ordinary caught exceptions.

    Expected typed overload may be logged with a Python traceback by a lower
    layer. A traceback alone is not a process or CUDA-generation crash; worker
    liveness and generation fencing are checked independently.
    """
    patterns = {
        "cuda_device_assert": "device-side assert triggered",
        "segmentation_fault": "Segmentation fault",
        "fatal_python_error": "Fatal Python error",
        "cuda_illegal_access": "an illegal memory access was encountered",
    }
    return {
        name: log_text.count(pattern)
        for name, pattern in patterns.items()
        if pattern in log_text
    }


def _run_cohort(arm: str, n: int, args, base_env: dict, out_root: Path,
                server_info: dict, server_log: Path, server_process,
                baseline_n: int = 0) -> dict:
    """Spawn N ReAct clients of one arm against the already-running server.

    baseline_n is the anchor's ever-present session count, subtracted from the
    monitor's session totals so reported concurrency reflects the cohort only."""
    run_dir = out_root / f"{arm}_n{n}"
    run_dir.mkdir(parents=True, exist_ok=False)

    cohort = {"arm": arm, "n": n, "server_info": server_info, "clients": {}}
    generation_fences_before = _worker_generation_fence_count(server_log)
    procs: dict[str, subprocess.Popen] = {}
    handles = {}
    t_start = time.time()
    hold = float(args.cohort_timeout_s)
    try:
        for i in range(n):
            label = "c%02d" % i
            cp, dp = CLIENT_PORT_BASE + 2 * i, CLIENT_PORT_BASE + 2 * i + 1
            cenv = dict(base_env)
            cenv.update({
                "CUDA_VISIBLE_DEVICES": "",
                "GENIE_CONTROL_PORT": str(cp),
                "GENIE_DATA_PORT": str(dp),
                "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                "DJINN_SESSION_LEASE_RENEW_INTERVAL_SECONDS": "30",
                # A 7B fp16 checkpoint takes minutes to load+place on the first
                # registration; give the client that headroom (only the first
                # client of the whole run pays it -- weights are content-addressed
                # and shared across sessions and cohorts).
                "DJINN_MODEL_REGISTRATION_TIMEOUT_S": str(args.reg_timeout_s),
                "DJINN_MODEL_ID": args.model_id,
                "DJINN_MODEL_REVISION": args.model_revision,
                "CLIENT_LABEL": label, "ARM": arm, "RUN_DIR": str(run_dir),
                "SESSION_ID": f"fleet-{arm}-n{n}-{label}",
                "TURNS": str(args.turns), "REASON_TOKENS": str(args.reason_tokens),
                "TOOL_TOKENS": str(args.tool_tokens), "PROMPT_TOKENS": str(args.prompt_tokens),
                "THINK_MIN": str(args.think_min), "THINK_MAX": str(args.think_max),
                "SEED": str(args.seed_base + i),
                "CLIENT_INDEX": str(i),
                "ARRIVAL_WINDOW_S": str(args.arrival_window_s),
                "FLEET_N": str(n),
            })
            h = (run_dir / f"client_{label}.log").open("w")
            handles[label] = h
            procs[label] = subprocess.Popen([args.client_python, "-c", CLIENT_CODE],
                                             stdout=h, stderr=subprocess.STDOUT, text=True,
                                             env=cenv, cwd=str(REPO_ROOT))

        # Barrier: wait for all clients to report ready (init + model registered),
        # then release together. First cohort pays the one-time weight load, so
        # allow reg_timeout headroom here.
        #
        # BUGFIX (2026-08-09): the exit-code check below only fired for a
        # NONZERO exit code ("a client died during init"). A client that hits
        # a caught, non-fatal error during preregistration -- e.g. the
        # server's tenant concurrency cap (fixed separately, but this harness
        # fix stands on its own for any future cause) -- can print its
        # CLIENT_REPORT and exit 0 without ever writing its ready file. That
        # exit code slipped past this check, so the loop just kept polling
        # until the full reg_timeout_s+120 deadline (confirmed live: ~1020s
        # of silent stall at N=112, 22 of 112 clients affected in one trial).
        # Any process that has ALREADY EXITED (any code) without ever
        # becoming ready will never become ready -- stop waiting for it.
        bdeadline = time.time() + args.reg_timeout_s + 120
        while time.time() < bdeadline:
            if server_process.poll() is not None:
                cohort["worker_exit_during_cohort"] = server_process.returncode
                break
            if all((run_dir / f"ready_{l}").exists() for l in procs):
                break
            if any(
                p.poll() is not None and not (run_dir / f"ready_{l}").exists()
                for l, p in procs.items()
            ):
                break  # a client exited (any code) without ever becoming ready
            time.sleep(0.1)
        prestart_sessions = _latest_kv_n(server_log)
        cohort["prestart_session_count"] = prestart_sessions
        all_ready = all((run_dir / f"ready_{label}").exists() for label in procs)
        if not all_ready:
            cohort["barrier_error"] = "not all clients reached registration barrier"
            for process in procs.values():
                if process.poll() is None:
                    process.terminate()
        elif prestart_sessions > baseline_n:
            cohort["barrier_error"] = (
                f"registration barrier leaked KV sessions: "
                f"{prestart_sessions} > baseline {baseline_n}"
            )
            for process in procs.values():
                if process.poll() is None:
                    process.terminate()
        else:
            (run_dir / "start_all").write_text("go\n")

        rdeadline = time.time() + hold
        while any(p.poll() is None for p in procs.values()):
            if server_process.poll() is not None:
                cohort["worker_exit_during_cohort"] = server_process.returncode
                for p in procs.values():
                    if p.poll() is None:
                        p.terminate()
                break
            if time.time() >= rdeadline:
                for p in procs.values():
                    if p.poll() is None:
                        p.terminate()
                break
            time.sleep(0.2)
        for label, p in procs.items():
            if p.poll() is None:
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=30)
            cohort["clients"][label] = {"returncode": p.returncode}
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
        for p in procs.values():
            if p.poll() is None:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=10)
        for h in handles.values():
            h.close()
    t_end = time.time()
    cohort["window"] = [t_start, t_end]

    # Collect client reports.
    reports = {}
    for label in procs:
        rp = run_dir / f"report_{label}.json"
        if rp.exists():
            reports[label] = json.loads(rp.read_text())
    stats = _parse_stats(server_log, t_start, t_end)

    # --- Aggregate the cohort ---
    all_turn, all_resume, all_queue, all_activation_peak = [], [], [], []
    completed = 0
    isolation_ok = True
    for label, r in reports.items():
        all_turn += r.get("turn_latencies_ms", [])
        all_resume += r.get("resume_latencies_ms", [])
        all_queue += r.get("queue_latencies_ms", [])
        all_activation_peak += r.get("execution_memory_peak_mb", [])
        completed += 1 if r.get("completed") else 0
        if r.get("server_imports"):
            isolation_ok = False
        if r.get("client_torch_cuda_devices") != 0:
            isolation_ok = False
        if r.get("client_torch_version_cuda") is not None:
            isolation_ok = False
        if r.get("model_revision_seen") != args.model_revision:
            isolation_ok = False
    n_failed = n - completed
    rng_provenance_ok = bool(
        len(reports) == n
        and all(
            report.get("seed") == args.seed_base + int(label[1:])
            and isinstance(report.get("think_seconds"), list)
            and len(report.get("think_seconds", [])) <= args.turns
            and report.get("arrival_delay_seconds") is not None
            for label, report in reports.items()
        )
    )
    lifecycle_close_ok = bool(
        len(reports) == n
        and all(
            (
                report.get("finalized") is True
                and (
                    arm == "discard"
                    or report.get("close_result", {}).get("status") == "success"
                )
            )
            or report.get("close_result_after_error", {}).get("status") == "success"
            for report in reports.values()
        )
        and not any(report.get("cleanup_error") for report in reports.values())
    )

    reservation_stats = [
        s.get("gpu_reservation_interval", {}) for s in stats
        if isinstance(s.get("gpu_reservation_interval"), dict)
    ]
    peak_cuda = max(
        (r.get("peak_allocated_bytes", 0) for r in reservation_stats), default=0
    )
    peak_reserved = max(
        (r.get("peak_reserved_bytes", 0) for r in reservation_stats), default=0
    )
    free_boundaries = [
        r.get("minimum_free_bytes_at_boundaries") for r in reservation_stats
        if r.get("minimum_free_bytes_at_boundaries") is not None
    ]
    min_free = min(free_boundaries) if free_boundaries else None
    # Subtract the ever-present anchor session so counts reflect the cohort only.
    sampled_max_sessions = max(
        (max(0, s.get("kv", {}).get("n", 0) - baseline_n) for s in stats
         if isinstance(s.get("kv"), dict)),
        default=0,
    )
    intrinsic_max_sessions = max(
        (max(
            0,
            s.get("kv", {}).get("stats", {}).get("max_concurrent_sessions", 0)
            - baseline_n,
        ) for s in stats if isinstance(s.get("kv"), dict)),
        default=0,
    )
    max_sessions = max(sampled_max_sessions, intrinsic_max_sessions)
    max_swapped = max((s.get("kv", {}).get("swapped", 0) for s in stats
                       if isinstance(s.get("kv"), dict)), default=0)
    max_kv_bytes = max((s.get("kv", {}).get("bytes", 0) for s in stats
                        if isinstance(s.get("kv"), dict)), default=0)
    swap_rej_count = max((s.get("swap_pool", {}).get("swap_rejections_count", 0) for s in stats
                          if isinstance(s.get("swap_pool"), dict)), default=0)
    swap_rej_mem = max((s.get("swap_pool", {}).get("swap_rejections_memory", 0) for s in stats
                        if isinstance(s.get("swap_pool"), dict)), default=0)
    max_parked_host_bytes = int(max(
        (s.get("swap_pool", {}).get("max_concurrent_swapped_mb", 0.0) for s in stats
         if isinstance(s.get("swap_pool"), dict)),
        default=0.0,
    ) * 1024 * 1024)

    p50, p95 = _pct(all_turn, 0.50), _pct(all_turn, 0.95)
    resume_p50, resume_p95 = _pct(all_resume, 0.50), _pct(all_resume, 0.95)
    queue_p50, queue_p95 = _pct(all_queue, 0.50), _pct(all_queue, 0.95)
    sustained = bool(n_failed == 0 and p95 is not None and p95 <= args.slo_ms)
    session_topology_ok = max_sessions <= n

    typed_rejections, typed_rejection_reasons, untyped_errors = (
        _summarize_client_errors(reports)
    )

    binding = None
    hbm_total = server_info.get("hbm_total_bytes", 0) or 0
    if n_failed > 0:
        if typed_rejections == n_failed and typed_rejections > 0:
            reasons = "+".join(sorted(typed_rejection_reasons))
            binding = f"typed_resource_exhausted:{reasons}"
        elif max_sessions == 0 and completed == 0:
            binding = "no_sessions_established"   # setup failure, not a density bound
        elif swap_rej_mem > 0:
            binding = "host_pool_full"            # DJINN_KV_HOST_POOL_GB
        elif swap_rej_count > 0:
            binding = "max_swapped_sessions"      # the cap -- would need raising
        elif hbm_total and min_free is not None and min_free < (0.03 * hbm_total):
            binding = "vram_exhausted"            # HBM ceiling (expected for pinned)
        else:
            binding = "client_error_other"
    elif not sustained:
        binding = "slo_exceeded"

    output_mismatches = {}
    full_output_coverage = True
    expected_registry = getattr(args, "expected_signature_registry", {})
    for label, report in reports.items():
        seed_key = str(report.get("seed"))
        expected = expected_registry.get(seed_key)
        observed = report.get("output_signatures")
        if expected is None:
            output_mismatches[label] = {"reason": "missing_expected", "seed": seed_key}
        else:
            observed = observed or {}
            bad_steps = {
                step: {"expected": expected.get(step), "observed": signature}
                for step, signature in observed.items()
                if expected.get(step) != signature
            }
            if bad_steps:
                output_mismatches[label] = {
                    "reason": "signature_mismatch",
                    "seed": seed_key,
                    "steps": bad_steps,
                }
            if set(observed) != set(expected):
                full_output_coverage = False
    if len(reports) != n:
        full_output_coverage = False
        output_mismatches["__coverage__"] = {
            "reason": "missing_client_reports",
            "expected": n,
            "observed": len(reports),
        }
    # A prospectively typed admission rejection can legitimately stop before
    # later steps. Equivalence therefore means every output that did occur is
    # exact; clean cohorts additionally require complete step coverage.
    output_equivalence = not output_mismatches
    debug_log = out_root / "server_debug.log"
    debug_text = debug_log.read_text(errors="replace") if debug_log.exists() else ""
    hbm_retry_count = max(
        (r.get("retry_count", 0) for r in reservation_stats), default=None
    )
    telemetry_errors = max(
        (r.get("telemetry_errors", 0) for r in reservation_stats), default=None
    )
    server_text = server_log.read_text(errors="replace") if server_log.exists() else ""
    combined_server_text = server_text + "\n" + debug_text
    crash_signatures = _find_crash_signatures(combined_server_text)
    generation_fences = max(
        0,
        _worker_generation_fence_count(server_log) - generation_fences_before,
    )

    common_validity = bool(
        isolation_ok
        and rng_provenance_ok
        and lifecycle_close_ok
        and session_topology_ok
        and output_equivalence
        and untyped_errors == 0
        and telemetry_errors == 0
        and peak_cuda > 0
        and peak_reserved > 0
        and min_free is not None
        and not crash_signatures
        and generation_fences == 0
        and cohort.get("worker_exit_during_cohort") is None
        and cohort.get("barrier_error") is None
    )
    if common_validity and n_failed == 0 and full_output_coverage:
        trial_classification = "clean"
    elif (
        common_validity
        and n_failed > 0
        and typed_rejections == n_failed
        and not full_output_coverage
    ):
        trial_classification = "bounded_resource_rejection"
    else:
        trial_classification = "invalid"

    cohort.update({
        "n_completed": completed, "n_failed": n_failed, "isolation_ok": isolation_ok,
        "rng_provenance_ok": rng_provenance_ok,
        "lifecycle_close_ok": lifecycle_close_ok,
        "session_topology_ok": session_topology_ok,
        "turn_p50_ms": p50, "turn_p95_ms": p95,
        "resume_p50_ms": resume_p50, "resume_p95_ms": resume_p95,
        "queue_p50_ms": queue_p50, "queue_p95_ms": queue_p95,
        "n_turn_samples": len(all_turn),
        "peak_cuda_alloc_bytes": peak_cuda,
        "peak_cuda_reserved_bytes": peak_reserved,
        "min_hbm_free_bytes": min_free,
        "activation_memory_peak_mb": max(all_activation_peak, default=0.0),
        "max_concurrent_sessions": max_sessions, "max_concurrent_swapped": max_swapped,
        "max_kv_bytes": max_kv_bytes,
        "swap_rejections_count": swap_rej_count, "swap_rejections_memory": swap_rej_mem,
        "max_parked_host_bytes": max_parked_host_bytes,
        "hbm_retry_count": hbm_retry_count,
        "reservation_telemetry_errors": telemetry_errors,
        "crash_signatures": crash_signatures,
        "worker_generation_fences": generation_fences,
        "typed_rejection_count": typed_rejections,
        "typed_rejection_reasons": sorted(typed_rejection_reasons),
        "untyped_error_count": untyped_errors,
        "output_mismatches": output_mismatches,
        "output_clients_checked": len(reports),
        "output_equivalence": output_equivalence,
        "full_output_coverage": full_output_coverage,
        "trial_classification": trial_classification,
        "sustained_under_slo": sustained, "binding_constraint": binding,
        "client_errors": {l: r.get("errors") for l, r in reports.items() if r.get("errors")},
    })
    return cohort


def _wait_quiescent(server_log: Path, baseline_n: int = 0, timeout: float = 120.0) -> bool:
    """Wait until live sessions return to the baseline (just the anchor) before the
    next cohort, so a pinned cohort's resident KV cannot contaminate the next
    ceiling. baseline_n is the anchor's session count (typically 1)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        n = _latest_kv_n(server_log)
        if 0 <= n <= baseline_n:
            return True
        time.sleep(0.5)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="djinn,pinned")
    ap.add_argument("--n-list", default="4,8,16,24,32,40,48,64")
    ap.add_argument("--model-id", default="NousResearch/Llama-2-7b-hf")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--expected-signatures", default=None)
    ap.add_argument(
        "--client-python",
        default=str(REPO_ROOT.parent / ".venv-a40-cpu-client-py311/bin/python"),
    )
    ap.add_argument("--server-cuda", default="0")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--reason-tokens", type=int, default=32)    # 32-128 band
    ap.add_argument("--tool-tokens", type=int, default=32)
    ap.add_argument("--prompt-tokens", type=int, default=1024)  # ~0.5 GB KV/session on Llama-2-7B
    ap.add_argument("--think-min", type=float, default=10.0)
    ap.add_argument("--think-max", type=float, default=20.0)
    ap.add_argument("--arrival-window-s", type=float, default=0.0,
                    help="stagger client first-prefill over this window (0=synchronized). "
                         "Reveals steady-state parking: pinned accumulates N*KV, djinn tracks active set.")
    ap.add_argument("--slo-ms", type=float, default=6000.0, help="p95 per-turn SLO")
    ap.add_argument("--host-pool-gb", type=float, default=64.0)
    ap.add_argument("--max-swapped", type=int, default=4096)
    ap.add_argument(
        "--forward-workspace-bytes", type=int, default=None,
        help="A40 resident-reference workspace high-water used for first admission",
    )
    ap.add_argument("--reg-timeout-s", type=float, default=900.0,
                    help="client-side model-registration timeout (7B load is slow)")
    ap.add_argument(
        "--cohort-timeout-s", type=float, default=900.0,
        help="hard post-barrier deadline; worker loss is detected immediately",
    )
    ap.add_argument(
        "--rpc-timeout-s", type=float, default=180.0,
        help="deadline for each model or phase RPC; must be below cohort timeout",
    )
    ap.add_argument("--gpu-price-per-hour", type=float, default=1.10)
    ap.add_argument("--server-hold-s", type=float, default=21600.0,
                    help="server subprocess self-stop timer (HOLD_SECONDS); must exceed the "
                         "full sweep's wall time or the server silently kills itself mid-run "
                         "(measured: 2026-08-04 staggered_v2 died at exactly HOLD_SECONDS=7200, "
                         "orphaning the remaining cohorts as false 'no_sessions_established' "
                         "failures). Size this to len(n_list)*len(arms)*worst-cohort-seconds + slack.")
    ap.add_argument("--report", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="fast mechanics check: distilgpt2, tiny N, sub-second think")
    args = ap.parse_args()

    if args.rpc_timeout_s <= 0 or args.rpc_timeout_s >= args.cohort_timeout_s:
        raise SystemExit("--rpc-timeout-s must be positive and below --cohort-timeout-s")

    if args.smoke:
        args.model_id = "distilgpt2"
        if args.model_revision is None:
            args.model_revision = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
        if args.n_list == ap.get_default("n_list"):
            args.n_list = "2,3"
        args.turns = min(args.turns, 2)
        args.reason_tokens = min(args.reason_tokens, 8)
        args.prompt_tokens = min(args.prompt_tokens, 64)
        args.think_min, args.think_max = 0.4, 0.8
        args.slo_ms = max(args.slo_ms, 60000.0)
        args.reg_timeout_s = min(args.reg_timeout_s, 180.0)

    if args.expected_signatures:
        signature_document = json.loads(Path(args.expected_signatures).read_text())
        expected_shape = {
            "prompt_tokens": args.prompt_tokens,
            "turns": args.turns,
            "tool_tokens": args.tool_tokens,
            "reason_tokens": args.reason_tokens,
            "model_id": args.model_id,
            "model_revision": args.model_revision,
        }
        mismatched_reference = {
            key: {"expected": value, "observed": signature_document.get(key)}
            for key, value in expected_shape.items()
            if signature_document.get(key) != value
        }
        if mismatched_reference:
            raise SystemExit(
                "reference configuration mismatch: "
                + json.dumps(mismatched_reference, sort_keys=True)
            )
        args.expected_signature_registry = signature_document.get("signatures", {})
        if args.forward_workspace_bytes is None:
            args.forward_workspace_bytes = signature_document.get("workspace_peak_bytes")
    else:
        args.expected_signature_registry = {}
    if not args.smoke and not args.expected_signature_registry:
        raise SystemExit("--expected-signatures is required for measured runs")
    if args.forward_workspace_bytes is None:
        if args.smoke:
            args.forward_workspace_bytes = 768 * 1024 * 1024
        else:
            raise SystemExit(
                "measured runs require workspace_peak_bytes in the A40 reference "
                "or --forward-workspace-bytes"
            )
    if args.forward_workspace_bytes <= 0:
        raise SystemExit("--forward-workspace-bytes must be positive")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    n_list = [int(x) for x in args.n_list.split(",") if x.strip()]

    out_root = (
        Path(args.report)
        if args.report
        else Path(os.environ["DJINN_RECORDED_ARTIFACT_DIR"]) / "run"
        if os.environ.get("DJINN_RECORDED_ARTIFACT_DIR")
        else REPO_ROOT / "artifacts/asplos/fleet_fanout_scratch"
    )
    out_root.mkdir(parents=True, exist_ok=False)

    if not args.model_revision:
        raise SystemExit("--model-revision is required for measured runs")
    if not Path(args.client_python).is_file():
        raise SystemExit(f"CPU-only client interpreter is missing: {args.client_python}")

    base_env = os.environ.copy()
    base_env.update(_hf_env(args.model_id, args.model_revision))
    base_env["DJINN_MODEL_REVISION"] = args.model_revision
    base_env["PYTHONPATH"] = str(REPO_ROOT)
    base_env["PYTHONUNBUFFERED"] = "1"
    base_env["GENIE_OPERATION_TIMEOUT"] = str(args.rpc_timeout_s)
    # The N *client* processes do no bulk CPU linear algebra -- a client's own
    # "compute" is meta-shape bookkeeping. Left unset, torch/BLAS default to
    # one OS thread per physical core (32 on this box) PER PROCESS: measured
    # 94 uncontrolled threads for a single client after `import torch; import
    # djinn`. At N=64-96 concurrent clients that is thousands of threads
    # contending for 32 cores -- confirmed root cause of the 2026-08-07
    # machine-choke incident (load average 289-455, near-total RAM+swap
    # exhaustion from thread stacks and glibc's per-thread malloc arena
    # proliferation under heavy contention). Must be set here, before each
    # subprocess's own torch import -- BLAS thread pools are sized at
    # native-library init time and torch.set_num_threads() cannot shrink an
    # already-initialized pool retroactively (verified).
    #
    # CORRECTED 2026-08-07 (same night): this was originally applied via
    # base_env to EVERY subprocess including the server, on the reasoning
    # that "the server's real math runs on GPU via CUDA." That's wrong for
    # one real code path: host_swap_pool_v2.py's move_to_cpu/move_to_gpu do
    # genuine CPU-side bulk tensor copies into/out of pinned host memory for
    # every KV park/restore, and those benefit from more than one thread.
    # Capping the server (a SINGLETON process -- no multiplicity, so no
    # choke risk regardless of its thread count) to 1 thread inflated
    # resume-latency p95 by 3-7x versus the pre-fix Run F measurement at
    # identical N/arm/config (e.g. N=80 djinn: 4.9s -> 35.5s), which then
    # cascaded into far more SLO breaches than the real system produces. See
    # ASPLOS_HERO_RESULTS.md's rigor-campaign note for the full comparison
    # table. Client processes are the only ones with a multiplicity-driven
    # choke risk, so only they are capped below.
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        base_env[_var] = "1"

    # --- Boot ONE persistent server for the whole matrix ---
    # Undo the client-oriented thread cap for the server specifically (see
    # the CORRECTED note above) -- restores its natural BLAS thread pool so
    # host_swap_pool_v2's CPU-side pinned-memory copies aren't starved.
    server_env = dict(base_env)
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        server_env.pop(_var, None)
    # Address CUDA allocator fragmentation at its root (2026-08-09): every
    # OOM message throughout tonight's investigation ("XXX MiB is reserved
    # by PyTorch but unallocated") explicitly recommended this exact
    # setting. expandable_segments lets the caching allocator grow a
    # segment in place instead of hunting for a new contiguous block on
    # every size class change, which is exactly the failure mode behind
    # both the OOMs and (via the device-side-assert crash path) the rare
    # residual server crashes documented in ASPLOS_HERO_RESULTS.md. Set
    # here rather than left as an per-OOM-message suggestion nobody acts on.
    server_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    server_env["DJINN_FLEET_SERVER_LOG"] = "INFO"
    server_env.update({
        "CUDA_VISIBLE_DEVICES": args.server_cuda,
        "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
        "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
        "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
        # No cap masquerade: size the parked-KV host pool and swap-session cap
        # deliberately so the measured ceiling is a real memory bound we report,
        # not the hardcoded 100-session / 32 GB defaults. DJINN_KV_HOST_POOL_GB
        # governs the KV swap pool (host_swap_pool_v2); DJINN_PERSISTENT_HOST_
        # CAPACITY_GB governs djinn.persist (kept aligned).
        "DJINN_KV_HOST_POOL_GB": str(args.host_pool_gb),
        "DJINN_PERSISTENT_HOST_CAPACITY_GB": str(args.host_pool_gb),
        "DJINN_MAX_SWAPPED_SESSIONS": str(args.max_swapped),
        "DJINN_DEFAULT_FORWARD_WORKSPACE_BYTES": str(args.forward_workspace_bytes),
        "HOLD_SECONDS": str(args.server_hold_s),
        "RUN_DIR": str(out_root),
    })
    server_log = out_root / "server.log"
    slh = server_log.open("w")
    server = subprocess.Popen([sys.executable, "-c", _supervised_server_code()],
                              stdout=slh, stderr=subprocess.STDOUT, text=True,
                              env=server_env, cwd=str(REPO_ROOT))

    summary = {"config": vars(args), "arms": arms, "n_list": n_list, "cohorts": [], "fig1": {}}
    sustained_ceiling = {a: 0 for a in arms}
    frontier_open = {a: True for a in arms}
    anchor = None
    baseline_n = 0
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
        server_info = _server_info(server_log)
        summary["server_info"] = server_info
        print(f"[fleet] server ready: {json.dumps(server_info)}", flush=True)

        # Anchor: register the model once and keep it resident for the whole run
        # (avoids per-cohort 7B reloads + N-way concurrent-registration dog-pile).
        anchor_stop = out_root / "anchor_stop"
        anchor_ready = out_root / "anchor_ready"
        for f in (anchor_stop, anchor_ready):
            if f.exists():
                f.unlink()
        print("[fleet] starting anchor (one-time model load, keeps weights resident) ...", flush=True)
        anchor_env = dict(base_env)
        anchor_env.update({
            "CUDA_VISIBLE_DEVICES": "",
            "GENIE_CONTROL_PORT": str(CLIENT_PORT_BASE - 2),
            "GENIE_DATA_PORT": str(CLIENT_PORT_BASE - 1),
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
        anchor = subprocess.Popen([args.client_python, "-c", ANCHOR_CODE],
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
        summary["anchor_load_seconds"] = round(time.time() - at0, 1)
        print(f"[fleet] anchor_ok={anchor_ok} in {summary['anchor_load_seconds']}s", flush=True)
        if not anchor_ok:
            summary["error"] = "model anchor/registration failed"
            (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
            anchor_stop.write_text("stop\n")
            return 3
        # Baseline live-session count with only the anchor present.
        time.sleep(2.0)
        baseline_n = max(0, _latest_kv_n(server_log))
        summary["anchor_baseline_sessions"] = baseline_n
        print(f"[fleet] anchor baseline sessions = {baseline_n}", flush=True)
        hard_stopped_arms = set()

        for n in n_list:
            for arm in arms:
                if arm in hard_stopped_arms:
                    continue
                print(f"[fleet] running arm={arm} N={n} ...", flush=True)
                t0 = time.time()
                cohort = _run_cohort(arm, n, args, base_env, out_root, server_info,
                                     server_log, server, baseline_n)
                cohort["worker_alive_after_cohort"] = server.poll() is None
                cohort["wall_seconds"] = round(time.time() - t0, 1)
                cohort["quiesced_before_next"] = _wait_quiescent(server_log, baseline_n)
                summary["cohorts"].append(cohort)
                row = {k: cohort.get(k) for k in
                       ("arm", "n", "n_failed", "turn_p95_ms", "resume_p95_ms",
                        "sustained_under_slo", "binding_constraint",
                        "max_concurrent_sessions", "max_concurrent_swapped",
                        "max_kv_bytes", "wall_seconds")}
                print("[fleet] " + json.dumps(row), flush=True)
                if frontier_open[arm]:
                    if (
                        cohort.get("trial_classification") == "clean"
                        and cohort.get("sustained_under_slo")
                    ):
                        sustained_ceiling[arm] = n
                    else:
                        frontier_open[arm] = False
                if cohort.get("trial_classification") != "clean":
                    hard_stopped_arms.add(arm)
                    summary.setdefault("hard_stops", {})[arm] = {
                        "n": n,
                        "classification": cohort.get("trial_classification"),
                    }
                (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    finally:
        worker_unexpected_exit = server.poll() is not None
        summary["worker_unexpected_exit"] = worker_unexpected_exit
        # Signal the anchor to release the model, then stop the server.
        try:
            (out_root / "anchor_stop").write_text("stop\n")
        except Exception:
            pass
        try:
            if anchor is not None and anchor.poll() is None:
                anchor.wait(timeout=30)
        except Exception:
            try:
                if anchor is not None:
                    anchor.kill()
            except Exception:
                pass
        try:
            alog.close()
        except Exception:
            pass
        summary["cleanup_quiescent_before_server_stop"] = _wait_quiescent(
            server_log, baseline_n=0, timeout=120.0
        )
        final_stat = _latest_stat(server_log)
        summary["final_state_before_server_stop"] = final_stat
        if server.poll() is None:
            server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=60)
        summary["server_returncode"] = server.returncode
        slh.close()

    price = args.gpu_price_per_hour
    for arm in arms:
        c = sustained_ceiling[arm]
        summary["fig1"][arm] = {
            "sustained_agents_per_gpu": c,
            "dollars_per_agent_hour": round(price / c, 4) if c else None,
        }
    if "djinn" in summary["fig1"] and "pinned" in summary["fig1"]:
        dj = summary["fig1"]["djinn"]["sustained_agents_per_gpu"]
        pin = summary["fig1"]["pinned"]["sustained_agents_per_gpu"]
        summary["fig1"]["headline_multiple"] = round(dj / pin, 2) if pin else None

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n=== Fig.1 ===")
    print(json.dumps(summary["fig1"], indent=2))
    print(f"artifact written to {out_root}")

    final_state = summary.get("final_state_before_server_stop") or {}
    final_kv = final_state.get("kv") if isinstance(final_state.get("kv"), dict) else {}
    final_swap = (
        final_state.get("swap_pool")
        if isinstance(final_state.get("swap_pool"), dict)
        else {}
    )
    summary["final_session_count"] = final_kv.get("n")
    summary["final_parked_host_bytes"] = int(
        float(final_swap.get("current_swapped_mb", 0.0) or 0.0) * 1024 * 1024
    )
    summary["scientific_integrity"] = bool(
        summary["cohorts"]
        and all(
            c.get("trial_classification") in {
                "clean", "bounded_resource_rejection"
            }
            for c in summary["cohorts"]
        )
        and all(c.get("worker_alive_after_cohort", False) for c in summary["cohorts"])
        and all(not c.get("crash_signatures") for c in summary["cohorts"])
        and not summary.get("worker_unexpected_exit")
        and summary.get("cleanup_quiescent_before_server_stop") is True
        and summary.get("final_session_count") == 0
        and summary.get("final_parked_host_bytes") == 0
    )
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return 0 if summary["scientific_integrity"] else 1


if __name__ == "__main__":
    sys.exit(main())
