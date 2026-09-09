"""GPU-less-worker cold-start under concurrent load (Fig.3, cold-start half,
follow-up to Run H): does a new client's join latency degrade when the fleet
it's joining is under Run F's real N-way pressure, not just an idle warm
anchor?

Run H (`asplos_client_cold_start.py`, `ASPLOS_HERO_RESULTS.md` SSRun H)
measured one client joining a fleet with a single, otherwise-idle resident
anchor session: p50 total cold-start 3.55s (~638ms Djinn-specific: connect +
ghost-create + first-op), zero GPU touched by construction. That leaves one
honest gap open: the anchor is idle. A real deployment's fleet is NOT idle --
it is N other clients cycling through IO_WAIT/COMPUTE turns, contending for
the server's registration locks and its process-wide GPU-execution mutex
(server.py's self._gpu_execution_lock / gpu_serialization.py, which
serializes every forward -- see ASPLOS_FLEET_FANOUT_FINDINGS.md root causes
#2/#3). This measures cold-start with that real contention present, at
several background-load levels drawn from Run F's own crossover range
(0 = Run H's idle case re-measured under this exact harness for a clean
in-run control, 16, 64 = the crossover's onset, 128 = deep pressure).

Design:
  1. One persistent server + one warm anchor (same roles as Run F/H).
  2. For each --load-n-list value: spawn that many BACKGROUND clients running
     Run F's own djinn-arm turn loop (IO_WAIT/think-time/COMPUTE/decode), but
     LOOPING CONTINUOUSLY (not a fixed --turns count) until told to stop, so
     the fleet is under real, sustained, N-way pressure -- a natural mix of
     parked and actively-computing sessions -- for the whole trial window.
  3. Once the background cohort is confirmed live (barrier + one warmup
     cycle), fire --trials-per-level FRESH cold-start client processes
     (identical TRIAL_CODE to Run H) sequentially, back-to-back so their
     combined wall time spans roughly one full think-time cycle -- sampling
     both the parked-heavy and compute-heavy phases of the background load's
     duty cycle, not just whichever moment happens to follow the barrier.
  4. Tear the background cohort down, wait for GPU quiescence, move to the
     next load level. Every level shares the same warm anchor/server.

Resource protocol (this box is shared), same as the other ASPLOS harnesses:

    flock -s /tmp/djinn-resource-locks/host-performance.lock \\
      flock -x /tmp/djinn-resource-locks/gpu1.lock \\
      python scripts/asplos_client_cold_start_under_load.py --server-cuda 1 \\
        --report <dir>

Every client (background AND trial) is launched with CUDA hidden.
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

# A distinct port band from both asplos_fleet_fanout.py (15590-15699ish) and
# asplos_client_cold_start.py (15690-15720ish) so all three can coexist.
SERVER_CONTROL_PORT = 15800
SERVER_DATA_PORT = 15801
ANCHOR_CONTROL_PORT = 15802
ANCHOR_DATA_PORT = 15803
LOAD_PORT_BASE = 15810      # background load client i: (BASE + 2i, BASE + 2i + 1)
TRIAL_PORT_BASE = 16100     # clear of LOAD_PORT_BASE even at load_n=128


SERVER_CODE = r'''
import asyncio, json, os, time, logging
from pathlib import Path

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
    info = {"torch_cuda_devices": torch.cuda.device_count()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        info["hbm_total_bytes"] = int(total)
        info["hbm_free_at_boot_bytes"] = int(free)
    print("SERVER_INFO=" + json.dumps(info), flush=True)

    server = DjinnServer(ServerConfig(
        node_id="asplos-cold-start-load",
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
        n_swapped = sum(1 for s in sessions.values() if getattr(s, "is_swapped", False))
        return {"n": n, "swapped": n_swapped}

    async def monitor():
        previous = None
        while True:
            st = {"t": time.time()}
            if torch.cuda.is_available():
                st["cuda_alloc"] = int(torch.cuda.memory_allocated(0))
                free, total = torch.cuda.mem_get_info(0)
                st["hbm_free"] = int(free)
            st["kv"] = kv_snapshot()
            key = json.dumps({k: v for k, v in st.items() if k != "t"}, sort_keys=True)
            if key != previous:
                print("STAT=" + json.dumps(st, sort_keys=True), flush=True)
                previous = key
            await asyncio.sleep(0.1)

    monitor_task = asyncio.create_task(monitor())
    (run_dir / "server_ready").write_text("ready\n")
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "7200")))
    finally:
        monitor_task.cancel()
        await asyncio.gather(monitor_task, return_exceptions=True)
        await server.stop()


asyncio.run(main())
'''


ANCHOR_CODE = r'''
import os, json, time
from pathlib import Path
import torch
import djinn
djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True,
           intercept_huggingface=True)
import transformers
model = transformers.AutoModelForCausalLM.from_pretrained(os.environ["DJINN_MODEL_ID"])
stop_file = Path(os.environ["ANCHOR_STOP_FILE"])
ready_file = Path(os.environ["ANCHOR_READY_FILE"])
t0 = time.time()
with djinn.session(session_id="coldstart-load-anchor"):
    _ = model(input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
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


# Background pressure: Run F's own djinn-arm turn mechanics (signal_phase
# IO_WAIT/COMPUTE, think-time pause, tool-token prefill, reason-token decode),
# but LOOPING CONTINUOUSLY until told to stop instead of a fixed --turns
# count -- this is what makes the fleet genuinely busy for the whole trial
# window, not just for one measured cohort.
LOAD_CLIENT_CODE = r'''
import json, os, sys, time, random
from importlib.abc import MetaPathFinder
from pathlib import Path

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
from djinn.backend.runtime.initialization import shutdown as shutdown_runtime

label = os.environ["CLIENT_LABEL"]
arm = os.environ["LOAD_ARM"]                 # "djinn" | "pinned"
run_dir = Path(os.environ["RUN_DIR"])
sid = os.environ["SESSION_ID"]
reason_tokens = int(os.environ["REASON_TOKENS"])
tool_tokens = int(os.environ["TOOL_TOKENS"])
prompt_tokens = int(os.environ["PROMPT_TOKENS"])
think_min = float(os.environ["THINK_MIN"])
think_max = float(os.environ["THINK_MAX"])
seed = int(os.environ["SEED"])
random.seed(seed)

stop_file = Path(os.environ["LOAD_STOP_FILE"])
ready_file = run_dir / ("load_ready_%s" % label)
start_all_file = Path(os.environ["LOAD_START_ALL_FILE"])

report = {"label": label, "arm": arm, "turns_completed": 0, "errors": [],
          "client_torch_cuda_devices": torch.cuda.device_count()}


def wait_for(path, timeout=600):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return True
        time.sleep(0.02)
    return False


try:
    init_result = djinn.init(
        server_address=os.environ["DJINN_SERVER_ADDRESS"],
        auto_connect=True,
        intercept_huggingface=True,
    )
    report["init_status"] = init_result.get("status")
    import transformers
    model = transformers.AutoModelForCausalLM.from_pretrained(os.environ["DJINN_MODEL_ID"])

    base_tok = 100 + (seed % 4096)

    def prompt_ids(n):
        return torch.tensor([[(base_tok + i) % 20000 + 1 for i in range(n)]], dtype=torch.long)

    def one_token(step):
        return torch.tensor([[(base_tok + step) % 20000 + 1]], dtype=torch.long)

    # Pre-register (throwaway forward, finalized) -- the fingerprint is
    # already warm via the anchor, so this is the O(1) fast path, same as
    # every other ASPLOS harness client.
    with djinn.session(session_id=sid + "-reg", session_finalize=True):
        _ = model(input_ids=one_token(0))

    ready_file.write_text("ready\n")
    assert wait_for(start_all_file, timeout=float(os.environ.get("BARRIER_TIMEOUT_S", "600"))), \
        "start barrier timed out"

    step = 0
    with djinn.session(session_id=sid):
        _ = model(input_ids=prompt_ids(prompt_tokens))  # initial context prefill
        while not stop_file.exists():
            if arm == "djinn":
                djinn.signal_phase("IO_WAIT")
            time.sleep(random.uniform(think_min, think_max))
            if arm == "djinn":
                djinn.signal_phase("COMPUTE")
            _ = model(input_ids=prompt_ids(tool_tokens))
            for _ in range(reason_tokens):
                step += 1
                _ = model(input_ids=one_token(step))
            report["turns_completed"] += 1

    try:
        with djinn.session(session_id=sid, session_finalize=True):
            _ = model(input_ids=one_token(step + 1))
        report["finalized"] = True
    except Exception as fe:
        report["finalized"] = "error: %s" % fe
    report["completed"] = True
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
(run_dir / ("load_report_%s.json" % label)).write_text(json.dumps(report, indent=2))
'''


# Identical to asplos_client_cold_start.py's TRIAL_CODE: one fresh process per
# trial, nothing reused, phased wall-clock timing from process launch to one
# real forward completing.
TRIAL_CODE = r'''
import json, os, sys, time
from importlib.abc import MetaPathFinder
from pathlib import Path

t_proc_start = time.time()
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
from djinn.backend.runtime.initialization import shutdown as shutdown_runtime

t_after_import = time.time()

label = os.environ["TRIAL_LABEL"]
run_dir = Path(os.environ["RUN_DIR"])

report = {
    "label": label,
    "client_torch_cuda_devices": torch.cuda.device_count(),
    "client_torch_version_cuda": torch.version.cuda,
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
    model = transformers.AutoModelForCausalLM.from_pretrained(os.environ["DJINN_MODEL_ID"])
    report["is_ghost"] = bool(getattr(model.model, "_djinn_ghost_metadata", {}).get("ghost"))
    t_after_ghost = time.time()

    with djinn.session(session_id="coldstart-load-" + label, session_finalize=True):
        _ = model(input_ids=torch.tensor([[1]], dtype=torch.long))
    t_after_first_op = time.time()

    report.update({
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
            "never downloads. Populate the cache or set HF_HUB_CACHE."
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


def _parse_stats(server_log: Path, t0: float, t1: float) -> list[dict]:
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


def _latest_kv_n(server_log: Path) -> int:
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


def _wait_quiescent(server_log: Path, baseline_n: int, timeout: float = 180.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        n = _latest_kv_n(server_log)
        if 0 <= n <= baseline_n:
            return True
        time.sleep(0.5)
    return False


def _run_load_level(load_n, args, base_env, out_root, server_log, baseline_n):
    """Spawn load_n background djinn-arm clients looping continuously, wait
    for steady state, run trials-per-level cold-start trials against them,
    then tear the cohort down. Returns (level_result_dict)."""
    level = {"load_n": load_n}
    if load_n == 0:
        print(f"[coldload] load_n=0: idle baseline (Run H re-measured under this harness)", flush=True)
        level["background_ok"] = True
        level["background_reports"] = {}
    else:
        for p in out_root.glob("load_ready_*"):
            p.unlink()
        load_start_all = out_root / "load_start_all"
        load_stop = out_root / "load_stop"
        for f in (load_start_all, load_stop):
            if f.exists():
                f.unlink()

        procs = {}
        handles = {}
        print(f"[coldload] load_n={load_n}: spawning background {args.load_arm}-arm clients ...", flush=True)
        for i in range(load_n):
            label = "L%03d" % i
            cp, dp = LOAD_PORT_BASE + 2 * i, LOAD_PORT_BASE + 2 * i + 1
            cenv = dict(base_env)
            cenv.update({
                "CUDA_VISIBLE_DEVICES": "",
                "GENIE_CONTROL_PORT": str(cp),
                "GENIE_DATA_PORT": str(dp),
                "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                "DJINN_SESSION_LEASE_RENEW_INTERVAL_SECONDS": "30",
                "DJINN_MODEL_REGISTRATION_TIMEOUT_S": str(args.reg_timeout_s),
                "DJINN_MODEL_ID": args.model_id,
                "CLIENT_LABEL": label, "LOAD_ARM": args.load_arm, "RUN_DIR": str(out_root),
                "SESSION_ID": f"coldload-n{load_n}-{label}",
                "REASON_TOKENS": str(args.reason_tokens), "TOOL_TOKENS": str(args.tool_tokens),
                "PROMPT_TOKENS": str(args.prompt_tokens),
                "THINK_MIN": str(args.think_min), "THINK_MAX": str(args.think_max),
                "SEED": str(2000 + i),
                "LOAD_STOP_FILE": str(load_stop), "LOAD_START_ALL_FILE": str(load_start_all),
                # Must be >= the PARENT's own barrier-wait deadline
                # (reg_timeout_s + 180 below). Each client's timeout counts
                # from ITS OWN readiness, not from level-start -- a client
                # that becomes ready early (fast torch/djinn import) and then
                # waits past its OWN timeout will assert before a slower
                # sibling (delayed by real CPU contention spawning many
                # concurrent processes) ever reaches the barrier, even though
                # the parent is still patiently waiting. Found via a
                # cascading-timeout failure at load_n=64/128 (2026-08-07):
                # this used to default to a bare 600s with no override, well
                # under what 64-128 concurrent process spawns need on this
                # box under contention.
                "BARRIER_TIMEOUT_S": str(args.reg_timeout_s + 180),
            })
            h = (out_root / f"load_client_{label}.log").open("w")
            handles[label] = h
            procs[label] = subprocess.Popen([sys.executable, "-c", LOAD_CLIENT_CODE],
                                             stdout=h, stderr=subprocess.STDOUT, text=True,
                                             env=cenv, cwd=str(REPO_ROOT))

        bdeadline = time.time() + args.reg_timeout_s + 180
        while time.time() < bdeadline:
            if all((out_root / f"load_ready_{l}").exists() for l in procs):
                break
            if any(p.poll() not in (None, 0) for p in procs.values()):
                break
            time.sleep(0.2)
        ready_count = sum(1 for l in procs if (out_root / f"load_ready_{l}").exists())
        print(f"[coldload] load_n={load_n}: {ready_count}/{load_n} background clients ready", flush=True)
        load_start_all.write_text("go\n")

        # Warmup: let at least one full think-time cycle elapse so the cohort
        # reaches steady state (a natural mix of parked and active sessions)
        # before trials start sampling it.
        warmup_s = args.think_max * 1.5
        time.sleep(warmup_s)
        level["background_ready"] = ready_count
        level["background_procs"] = procs
        level["background_handles"] = handles

    # --- Fire the cold-start trials against this load level ---
    trial_reports = []
    t_level_start = time.time()
    for i in range(args.trials_per_level):
        label = "n%d_t%02d" % (load_n, i)
        rp = out_root / f"report_{label}.json"
        if rp.exists():
            rp.unlink()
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
            "TRIAL_LABEL": label, "RUN_DIR": str(out_root),
        })
        tlog = (out_root / f"trial_{label}.log").open("w")
        proc = subprocess.Popen([sys.executable, "-c", TRIAL_CODE],
                                stdout=tlog, stderr=subprocess.STDOUT, text=True,
                                env=tenv, cwd=str(REPO_ROOT))
        try:
            proc.wait(timeout=args.reg_timeout_s + 60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
        tlog.close()
        report = json.loads(rp.read_text()) if rp.exists() else {"completed": False, "errors": ["no report written"]}
        report["trial"] = i
        trial_reports.append(report)
        print(f"[coldload] load_n={load_n} trial {i}: completed={report.get('completed')} "
              f"total_cold_start_ms={report.get('total_cold_start_ms')}", flush=True)
    t_level_end = time.time()

    stats_during_trials = _parse_stats(server_log, t_level_start, t_level_end)
    max_sessions_during_trials = max(
        (max(0, s.get("kv", {}).get("n", 0) - baseline_n) for s in stats_during_trials
         if isinstance(s.get("kv"), dict)), default=0)
    max_swapped_during_trials = max(
        (s.get("kv", {}).get("swapped", 0) for s in stats_during_trials
         if isinstance(s.get("kv"), dict)), default=0)

    # --- Tear the background cohort down ---
    if load_n > 0:
        procs = level.pop("background_procs")
        handles = level.pop("background_handles")
        (out_root / "load_stop").write_text("stop\n")
        deadline = time.time() + 120
        while time.time() < deadline and any(p.poll() is None for p in procs.values()):
            time.sleep(0.5)
        for label, p in procs.items():
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
        for h in handles.values():
            h.close()
        bg_reports = {}
        for label in procs:
            rp = out_root / f"load_report_{label}.json"
            if rp.exists():
                bg_reports[label] = json.loads(rp.read_text())
        level["background_reports_summary"] = {
            "n": load_n,
            "n_completed_cleanly": sum(1 for r in bg_reports.values() if r.get("completed")),
            "n_errored": sum(1 for r in bg_reports.values() if r.get("errors")),
            "total_turns_completed": sum(r.get("turns_completed", 0) for r in bg_reports.values()),
        }
        quiesced = _wait_quiescent(server_log, baseline_n)
        level["quiesced_before_next_level"] = quiesced
        print(f"[coldload] load_n={load_n}: background cohort torn down "
              f"({level['background_reports_summary']}), quiesced={quiesced}", flush=True)

    completed = [r for r in trial_reports if r.get("completed")]
    totals = [r["total_cold_start_ms"] for r in completed]
    imports = [r["import_ms"] for r in completed]
    connects = [r["connect_ms"] for r in completed]
    ghosts = [r["ghost_create_ms"] for r in completed]
    first_ops = [r["first_op_ms"] for r in completed]
    isolation_ok = all(
        r.get("client_torch_cuda_devices") == 0 and not r.get("server_imports")
        for r in completed
    )
    level.update({
        "n_trials": args.trials_per_level,
        "n_trials_completed": len(completed),
        "isolation_ok": isolation_ok,
        "max_concurrent_sessions_during_trials": max_sessions_during_trials,
        "max_concurrent_swapped_during_trials": max_swapped_during_trials,
        "total_cold_start_ms_p50": _pct(totals, 0.50),
        "total_cold_start_ms_p95": _pct(totals, 0.95),
        "import_ms_p50": _pct(imports, 0.50),
        "connect_ms_p50": _pct(connects, 0.50),
        "ghost_create_ms_p50": _pct(ghosts, 0.50),
        "first_op_ms_p50": _pct(first_ops, 0.50),
        "trial_reports": trial_reports,
    })
    return level


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="NousResearch/Llama-2-7b-hf")
    ap.add_argument("--server-cuda", default="0")
    ap.add_argument("--load-n-list", default="0,16,64,128",
                     help="background-load levels to test cold-start against; 0 is the "
                          "idle-baseline control (Run H re-measured under this harness)")
    ap.add_argument("--load-arm", default="djinn", choices=["djinn", "pinned"])
    ap.add_argument("--trials-per-level", type=int, default=12,
                     help="back-to-back trials span roughly one full think-time cycle "
                          "at the default think-max, sampling both parked and active phases")
    ap.add_argument("--reason-tokens", type=int, default=32)
    ap.add_argument("--tool-tokens", type=int, default=32)
    ap.add_argument("--prompt-tokens", type=int, default=2048)
    ap.add_argument("--think-min", type=float, default=20.0)
    ap.add_argument("--think-max", type=float, default=40.0)
    ap.add_argument("--host-pool-gb", type=float, default=128.0)
    ap.add_argument("--max-swapped", type=int, default=4096)
    ap.add_argument("--reg-timeout-s", type=float, default=900.0)
    ap.add_argument("--server-hold-s", type=float, default=7200.0)
    ap.add_argument("--report", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.model_id = "distilgpt2"
        args.load_n_list = "0,4"
        args.trials_per_level = 3
        args.think_min, args.think_max = 2.0, 4.0
        args.reg_timeout_s = min(args.reg_timeout_s, 180.0)
        # distilgpt2's n_positions is 1024 -- unlike asplos_fleet_fanout.py's
        # own --smoke clamp, this was missing here and cost real debugging
        # time: a 2048-token prefill against a 1024-context model raises a
        # tensor-size mismatch INSIDE the forward pass, which (like any
        # in-forward exception under CUDA) poisons the shared CUDA context
        # for every other session on the server -- surfacing as a completely
        # unrelated-looking "no coordinator available" on whichever client
        # happens to touch the GPU next. Not a concurrency race, not a
        # coordinator bug -- just an unclamped prompt length for this model.
        args.prompt_tokens = min(args.prompt_tokens, 64)
        args.reason_tokens = min(args.reason_tokens, 8)
        args.tool_tokens = min(args.tool_tokens, 8)

    load_n_list = [int(x) for x in args.load_n_list.split(",") if x.strip()]

    out_root = Path(args.report) if args.report else REPO_ROOT / "artifacts/asplos/client_cold_start_under_load_scratch"
    out_root.mkdir(parents=True, exist_ok=True)
    for name in ("server_ready", "server.log"):
        p = out_root / name
        if p.exists():
            p.unlink()

    base_env = os.environ.copy()
    base_env.update(_hf_env(args.model_id))
    base_env["PYTHONPATH"] = str(REPO_ROOT)
    base_env["PYTHONUNBUFFERED"] = "1"
    # Thread-count hazard fix (2026-08-07, found while investigating the
    # asplos_fleet_fanout.py machine-choke incident -- same root cause
    # applies to every CPU-only-client harness, and this one runs the most
    # concurrent clients of any of them). See that file's identical comment
    # for the full measured account.
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        base_env[_var] = "1"

    server_env = dict(base_env)
    server_env.update({
        "CUDA_VISIBLE_DEVICES": args.server_cuda,
        "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
        "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
        "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
        "DJINN_KV_HOST_POOL_GB": str(args.host_pool_gb),
        "DJINN_PERSISTENT_HOST_CAPACITY_GB": str(args.host_pool_gb),
        "DJINN_MAX_SWAPPED_SESSIONS": str(args.max_swapped),
        "HOLD_SECONDS": str(args.server_hold_s),
        "RUN_DIR": str(out_root),
    })
    server_log = out_root / "server.log"
    slh = server_log.open("w")
    server = subprocess.Popen([sys.executable, "-c", SERVER_CODE],
                              stdout=slh, stderr=subprocess.STDOUT, text=True,
                              env=server_env, cwd=str(REPO_ROOT))

    summary = {"config": vars(args), "load_n_list": load_n_list, "levels": []}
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
            summary["error"] = "server did not become ready"
            (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
            return 2
        print("[coldload] server ready", flush=True)

        anchor_stop = out_root / "anchor_stop"
        anchor_ready = out_root / "anchor_ready"
        for f in (anchor_stop, anchor_ready):
            if f.exists():
                f.unlink()
        print("[coldload] starting anchor ...", flush=True)
        anchor_env = dict(base_env)
        anchor_env.update({
            "CUDA_VISIBLE_DEVICES": "",
            "GENIE_CONTROL_PORT": str(ANCHOR_CONTROL_PORT),
            "GENIE_DATA_PORT": str(ANCHOR_DATA_PORT),
            "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
            "DJINN_SESSION_LEASE_RENEW_INTERVAL_SECONDS": "30",
            "DJINN_MODEL_REGISTRATION_TIMEOUT_S": str(args.reg_timeout_s),
            "DJINN_MODEL_ID": args.model_id,
            "ANCHOR_STOP_FILE": str(anchor_stop),
            "ANCHOR_READY_FILE": str(anchor_ready),
        })
        alog = (out_root / "anchor.log").open("w")
        at0 = time.time()
        anchor = subprocess.Popen([sys.executable, "-c", ANCHOR_CODE],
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
        print(f"[coldload] anchor_ok={anchor_ok} register_seconds={summary.get('anchor_register_seconds')}", flush=True)
        if not anchor_ok:
            summary["error"] = "model anchor/registration failed"
            (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
            anchor_stop.write_text("stop\n")
            return 3
        time.sleep(2.0)
        baseline_n = max(0, _latest_kv_n(server_log))
        summary["anchor_baseline_sessions"] = baseline_n

        for load_n in load_n_list:
            level = _run_load_level(load_n, args, base_env, out_root, server_log, baseline_n)
            summary["levels"].append(level)
            (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))  # incremental

        print("=== Fig.3 cold-start under load ===", flush=True)
        for level in summary["levels"]:
            print(json.dumps({k: level.get(k) for k in
                ("load_n", "n_trials_completed", "isolation_ok",
                 "max_concurrent_sessions_during_trials", "max_concurrent_swapped_during_trials",
                 "total_cold_start_ms_p50", "total_cold_start_ms_p95",
                 "connect_ms_p50", "first_op_ms_p50")}), flush=True)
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
