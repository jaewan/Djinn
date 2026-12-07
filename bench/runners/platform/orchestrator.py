"""Process-per-tenant platform baselines: replay a SPEC trace, write a SPEC result log.

Modes (system names in the result log):
  timeslice        plain processes, default CUDA time-slicing     platform-timeslice
  timeslice --cap  + torch per-process memory fraction (B/N)/total platform-timeslice-cap
  mps              MPS daemon (private pipe dir), no client limits platform-mps
  mps --mps-limits + CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=B/N per client
                   (+ CUDA_MPS_ACTIVE_THREAD_PERCENTAGE if given)  platform-mps-limits
  ckpt             LRU process swapping with cuda-checkpoint        platform-ckpt-lru
  uvm              cudaMallocManaged allocator shim (oversubscribe) platform-uvm
On CUDA every mode runs under a BALLAST that leaves exactly B free (--ballast off to disable).

Sequence: [ballast] -> [MPS daemon] -> [swapper] -> launch one worker per
tenant (pinned to its own cores; ckpt: one at a time under the swapper's
budget) -> wait until all are loaded (failures are recorded, not fatal) ->
barrier: send {"t0","stop"} to every worker's stdin -> monitor exits, unit
timeouts and the run end -> kill what is left -> merge the per-tenant part
files into results.jsonl (missing units become error/oom/refused/unfinished
records) -> stop swapper, MPS daemon (always, in finally) and ballast.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trace_io import READER, load_trace, read_jsonl_tolerant, sha256, unit_index, unit_pause, unit_record  # noqa

GiB = 1 << 30


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trace", required=True)
    p.add_argument("--mode", required=True, choices=["timeslice", "mps", "ckpt", "uvm"])
    p.add_argument("--run-dir", required=True, help="new directory for parts, logs and results.jsonl")
    p.add_argument("--out", default=None, help="result log (default RUN_DIR/results.jsonl)")
    p.add_argument("--budget-gb", type=float, default=None, help="GPU budget B in GiB")
    p.add_argument("--budget-bytes", type=int, default=None)
    p.add_argument("--ballast", default="auto", choices=["auto", "on", "off"], help="auto = on iff CUDA")
    p.add_argument("--total-bytes", type=int, default=None, help="GPU total (default: from ballast/nvidia-smi)")
    p.add_argument("--cap", action="store_true", help="timeslice: per-process memory fraction (B/N)/total")
    p.add_argument("--mps-limits", action="store_true", help="mps: per-client pinned memory limit B/N")
    p.add_argument("--mps-mem-limit-bytes", type=int, default=None, help="mps: explicit per-client limit")
    p.add_argument("--mps-thread-pct", type=int, default=None, help="mps: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
    p.add_argument("--mps-control", default="nvidia-cuda-mps-control")
    p.add_argument("--uvm-so", default=str(HERE / "uvm" / "libuvm_shim.so"))
    p.add_argument("--uvm-prefer-gpu", action="store_true", help="uvm: cuMemAdvise preferred location GPU")
    p.add_argument("--tool", default="cuda-checkpoint", choices=["cuda-checkpoint", "state-fake"],
                   help="state-fake: CPU test double (no GPU, no tool call)")
    p.add_argument("--tool-path", default=None)
    p.add_argument("--fake-toggle-delay-s", type=float, default=0.0)
    p.add_argument("--ctx-overhead-bytes", type=int, default=600 << 20, help="ckpt: charged per process")
    p.add_argument("--default-headroom-bytes", type=int, default=GiB, help="ckpt: growth before first unit")
    p.add_argument("--cores", default="8-71", help="cores handed out to workers")
    p.add_argument("--cores-per-tenant", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--load-parallel", type=int, default=4)
    p.add_argument("--load-timeout-s", type=float, default=900)
    p.add_argument("--unit-timeout-s", type=float, default=None, help="kill a worker whose unit runs longer")
    p.add_argument("--grace-s", type=float, default=30.0, help="after the trace duration, let units finish")
    p.add_argument("--start-delay-s", type=float, default=1.0)
    p.add_argument("--duration-s", type=float, default=None, help="override the trace header's duration_s")
    p.add_argument("--capture-rows", default="all", choices=["all", "last"])
    p.add_argument("--system", default=None, help="override the system name")
    # tests only
    p.add_argument("--model-path", default=None, help="tests: model path for every tenant")
    p.add_argument("--fake-footprint", type=int, default=None)
    p.add_argument("--fault", action="append", default=[], help="tests: TENANT=SPEC (see worker --fault)")
    return p.parse_args(argv)


def system_name(a):
    if a.system:
        return a.system
    return {"timeslice": "platform-timeslice-cap" if a.cap else "platform-timeslice",
            "mps": "platform-mps-limits" if (a.mps_limits or a.mps_mem_limit_bytes or a.mps_thread_pct)
            else "platform-mps",
            "ckpt": "platform-ckpt-lru", "uvm": "platform-uvm"}[a.mode]


def parse_cores(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def assign_cores(tenants, cores, k):
    """k cores per tenant; wraps around (cores shared) when there are too few (recorded)."""
    out = {}
    for i, t in enumerate(tenants):
        out[t] = [cores[(i * k + j) % len(cores)] for j in range(k)]
    return out


def gpu_info():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        name, total, drv = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
        return {"name": name, "total_bytes": int(total) << 20, "driver": drv}
    except Exception as exc:
        return {"error": repr(exc)}


class PartTail:
    """Incremental reader of a worker's part file: in-flight unit, records, fatal/done."""

    def __init__(self, path):
        self.path, self.pos, self.buf = Path(path), 0, ""
        self.begun, self.final, self.fatal, self.done = {}, {}, None, False

    def poll(self):
        if not self.path.exists():
            return
        with open(self.path) as f:
            f.seek(self.pos)
            chunk = f.read()
            self.pos = f.tell()
        self.buf += chunk
        *lines, self.buf = self.buf.split("\n")
        for line in lines:
            if line.strip():
                self._take(json.loads(line))

    def _take(self, r):
        k = r["kind"]
        if k == "_begin":
            self.begun[(r["unit"], r["idx"])] = r["ready"]
        elif k in ("turn", "step"):
            self.final[(k, r[k])] = r
        elif k == "_fatal":
            self.fatal = r
        elif k == "_done":
            self.done = True

    def in_flight(self):
        """(key, ready) of a begun unit without its result, else None."""
        for key, ready in self.begun.items():
            if key not in self.final:
                return key, ready
        return None


class Worker:
    def __init__(self, tid, cmd, env, cores, log_path, part_path, ready_path):
        self.tid, self.cmd, self.env, self.cores = tid, cmd, env, cores
        self.log_path, self.ready_path = log_path, Path(ready_path)
        self.tail = PartTail(part_path)
        self.proc, self.outcome, self.death_t, self.ready_info, self.detail = None, None, None, None, ""

    def start(self):
        cores = set(self.cores)
        self.proc = subprocess.Popen(self.cmd, env=self.env, stdin=subprocess.PIPE,
                                     stdout=open(self.log_path, "w"), stderr=subprocess.STDOUT,
                                     preexec_fn=lambda: os.sched_setaffinity(0, cores), text=True)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def kill(self, outcome, detail=""):
        if self.alive():
            try:
                os.kill(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=60)
            self.outcome, self.detail = outcome, detail
            self.death_t = time.monotonic()


def wait_ready(workers, timeout_s, swapper=None):
    """Wait until every worker wrote READY or died; returns nothing, sets outcomes."""
    deadline = time.monotonic() + timeout_s
    pending = list(workers)
    while pending:
        for w in list(pending):
            if w.ready_path.exists():
                try:
                    w.ready_info = json.loads(w.ready_path.read_text())
                    pending.remove(w)
                    continue
                except json.JSONDecodeError:
                    pass  # being written
            if not w.alive():
                w.tail.poll()
                w.outcome, w.death_t = "load_failed", time.monotonic()
                w.detail = (w.tail.fatal or {}).get("detail", f"exit {w.proc.returncode} before ready")
                pending.remove(w)
                if swapper:
                    swapper.call({"op": "forget", "tenant": w.tid})
        if time.monotonic() > deadline:
            for w in pending:
                w.kill("load_failed", f"load timeout {timeout_s}s")
                if swapper:
                    swapper.call({"op": "forget", "tenant": w.tid})
            return
        time.sleep(0.05)


def merge(system, tenants, units, workers, t0, stop_nominal, run_end):
    """Per-unit records for every unit that became ready before the run ended (SPEC semantics)."""
    out = []
    for tid, us in units.items():
        w = workers[tid]
        w.tail.poll()
        tenant = tenants[tid]
        dead = w.outcome in ("load_failed", "load_refused", "crashed", "fatal", "unit_timeout")
        last_done = None
        nominal = None  # nominal ready chain for units after the worker died (zero service time)
        for i, u in enumerate(us):
            key = (u["kind"], unit_index(u))
            rec = w.tail.final.get(key)
            if rec is not None:
                out.append(rec)
                last_done = rec.get("end") or last_done
                continue
            if key in w.tail.begun:
                ready = w.tail.begun[key]
                if w.outcome == "unit_timeout":
                    st, det = "unfinished", f"hang: unit exceeded the unit timeout; worker killed ({w.detail})"
                elif w.outcome in ("crashed", "fatal"):
                    st, det = "error", f"worker died during the unit: {w.detail}"
                else:
                    st, det = "unfinished", f"in flight at run end ({w.outcome})"
                out.append(unit_record(system, tid, u, ready, status=st, detail=det))
                nominal = max(ready, w.death_t or ready)
                continue
            if not dead:
                break  # alive worker never reached it: it was not ready before the run ended
            # Dead tenant: every remaining unit that would have become ready by the run end is a miss.
            if nominal is None:
                if i == 0:
                    nominal = t0 + float(tenant.get("start_s", 0.0))
                else:
                    nominal = max(w.death_t or 0.0, (last_done or 0.0) + unit_pause(u))
            else:
                nominal += unit_pause(u)
            if nominal > stop_nominal:
                break
            if w.outcome == "load_failed":
                st = (w.tail.fatal or {}).get("status", "error")
            elif w.outcome == "load_refused":
                st = "refused"
            else:
                st = "error"
            out.append(unit_record(system, tid, u, nominal, status=st,
                                   detail=f"tenant process unavailable ({w.outcome}): {w.detail}"[:500]))
    return out


def main(argv=None):
    a = parse(argv)
    header, tenants, units = load_trace(a.trace)
    system = system_name(a)
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "parts").mkdir()
    out_path = Path(a.out) if a.out else run_dir / "results.jsonl"
    cuda = a.device.startswith("cuda")
    B = a.budget_bytes or (int(a.budget_gb * GiB) if a.budget_gb else None)
    if B is None:
        raise SystemExit("--budget-gb or --budget-bytes is required (fairness rule 2)")
    n = len(tenants)
    tids = sorted(tenants, key=lambda t: (float(tenants[t].get("start_s", 0)), t))
    cores = assign_cores(tids, parse_cores(a.cores), a.cores_per_tenant)
    faults = dict(f.split("=", 1) for f in a.fault)
    errors, info = [], {"reader": READER, "cores": cores}
    workers = {}
    t0 = stop_nominal = None
    gpu = None
    with ExitStack() as stack:
        try:
            # ---- ballast ---------------------------------------------------
            ballast_on = a.ballast == "on" or (a.ballast == "auto" and cuda)
            total = a.total_bytes
            if ballast_on:
                bf = run_dir / "ballast.json"
                bproc = subprocess.Popen([a.python, "-B", str(HERE / "ballast.py"), "--budget-bytes", str(B),
                                          "--ready-file", str(bf)],
                                         stdout=open(run_dir / "ballast.log", "w"), stderr=subprocess.STDOUT)
                stack.callback(lambda: (bproc.poll() is None and bproc.kill(), bproc.wait()))
                deadline = time.monotonic() + 300
                while not bf.exists() and bproc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.1)
                time.sleep(0.2)
                binfo = json.loads(bf.read_text()) if bf.exists() else {"error": "ballast did not start"}
                info["ballast"] = binfo
                if "error" in binfo:
                    raise RuntimeError(f"ballast: {binfo}")
                total = total or binfo["total"]
            gpu = gpu_info() if cuda else {"name": "cpu"}
            total = total or gpu.get("total_bytes")
            # ---- per-mode environment --------------------------------------
            base_env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                            OMP_NUM_THREADS=str(a.cores_per_tenant), PYTHONUNBUFFERED="1")
            client_env = dict(base_env)
            mem_fraction = None
            if a.mode == "timeslice" and a.cap:
                if not total:
                    raise RuntimeError("--cap needs the GPU total (ballast, nvidia-smi or --total-bytes)")
                mem_fraction = (B / n) / total
                info["mem_fraction"] = mem_fraction
            swapper = None
            if a.mode == "mps":
                from mps import MpsDaemon, client_env as mps_client_env
                daemon = stack.enter_context(MpsDaemon(run_dir / "mps_log", control=a.mps_control))
                limit = a.mps_mem_limit_bytes or (B // n if a.mps_limits else None)
                client_env = dict(base_env, **mps_client_env(daemon.env(), limit, a.mps_thread_pct))
                info["mps"] = {"pipe_dir": daemon.pipe_dir, "client_mem_limit_bytes": limit,
                               "thread_pct": a.mps_thread_pct}
            if a.mode == "ckpt":
                from swapper import CheckpointTool, StateFileTool, Swapper
                tool = (StateFileTool(run_dir / "fake_ckpt_state", a.fake_toggle_delay_s) if a.tool == "state-fake"
                        else CheckpointTool(a.tool_path) if a.tool_path else CheckpointTool())
                swapper = Swapper(B, tool, run_dir / "swap_log.jsonl", a.ctx_overhead_bytes,
                                  a.default_headroom_bytes)
                stack.callback(swapper.stop)
                sock = swapper.serve()
            if a.mode == "uvm":
                if not Path(a.uvm_so).exists():
                    raise RuntimeError(f"UVM shim missing: run uvm/build.sh ({a.uvm_so})")
                if a.uvm_prefer_gpu:
                    client_env["UVM_SHIM_PREFER_GPU"] = "1"
            # ---- workers ---------------------------------------------------
            for tid in tids:
                part = run_dir / "parts" / f"{tid}.jsonl"
                cmd = [a.python, "-B", str(HERE / "worker.py"), "--trace", str(a.trace), "--tenant", tid,
                       "--system", system, "--part", str(part), "--ready-file", str(run_dir / f"{tid}.ready"),
                       "--device", a.device, "--dtype", a.dtype, "--capture-rows", a.capture_rows]
                if a.model_path:
                    cmd += ["--model-path", a.model_path]
                if mem_fraction is not None:
                    cmd += ["--mem-fraction", repr(mem_fraction)]
                if a.mode == "uvm":
                    cmd += ["--uvm-so", a.uvm_so]
                if a.mode == "ckpt":
                    cmd += ["--swap-sock", sock]
                    if a.tool == "state-fake":
                        cmd += ["--fake-ckpt-dir", str(run_dir / "fake_ckpt_state")]
                if a.fake_footprint is not None:
                    cmd += ["--fake-footprint", str(a.fake_footprint)]
                if tid in faults:
                    cmd += ["--fault", faults[tid]]
                workers[tid] = Worker(tid, cmd, client_env, cores[tid], run_dir / f"{tid}.log", part,
                                      run_dir / f"{tid}.ready")
            stack.callback(lambda: [w.kill(w.outcome or "aborted") for w in workers.values()])
            order = [workers[t] for t in tids]
            if a.mode == "ckpt":  # one at a time, each admitted under the budget (may evict earlier ones)
                from model_exec import estimate_weight_bytes
                for w in order:
                    path = a.model_path or header["models"][tenants[w.tid]["model"]]
                    est = a.fake_footprint if a.fake_footprint is not None else estimate_weight_bytes(path)
                    r = swapper.call({"op": "reserve_load", "tenant": w.tid, "estimate": est})
                    if not r["ok"]:
                        w.outcome, w.detail, w.death_t = "load_refused", r["detail"], time.monotonic()
                        continue
                    w.start()
                    wait_ready([w], a.load_timeout_s, swapper)
            else:
                for i in range(0, len(order), max(1, a.load_parallel)):
                    wave = order[i:i + a.load_parallel]
                    for w in wave:
                        w.start()
                    wait_ready(wave, a.load_timeout_s)
            # ---- barrier + run ---------------------------------------------
            duration = a.duration_s if a.duration_s is not None else float(header["duration_s"])
            t0 = time.monotonic() + a.start_delay_s
            stop_nominal = t0 + duration
            line = json.dumps({"t0": t0, "stop": stop_nominal}) + "\n"
            live = [w for w in order if w.outcome is None and w.alive()]
            for w in live:
                try:
                    w.proc.stdin.write(line)
                    w.proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
            while True:
                now = time.monotonic()
                running = False
                for w in live:
                    if w.outcome is not None:
                        continue
                    w.tail.poll()
                    if not w.alive():
                        w.tail.poll()
                        rc = w.proc.returncode
                        if w.tail.done and rc == 0:
                            w.outcome = "done"
                        elif w.tail.fatal:
                            w.outcome, w.detail = "fatal", w.tail.fatal.get("detail", "")
                        else:
                            w.outcome, w.detail = "crashed", f"exit code {rc}"
                        w.death_t = (w.tail.fatal or {}).get("t", now)
                        if swapper:
                            swapper.call({"op": "forget", "tenant": w.tid})
                        continue
                    fl = w.tail.in_flight()
                    if a.unit_timeout_s and fl and now - fl[1] > a.unit_timeout_s:
                        w.kill("unit_timeout", f"{fl[0]} ran > {a.unit_timeout_s}s")
                        if swapper:
                            swapper.call({"op": "forget", "tenant": w.tid})
                        continue
                    if now > stop_nominal + 0.5 and not fl:
                        w.kill("stopped_idle")  # its next unit is not ready before the run end
                        continue
                    if now > stop_nominal + a.grace_s:
                        w.kill("killed_at_run_end")
                        continue
                    running = True
                if not running:
                    break
                time.sleep(0.02)
        except Exception as exc:
            errors.append(f"orchestrator: {exc!r}")
        finally:
            run_end_t = time.monotonic()
            for tid in tids:  # failed before the worker was even created: still one record per unit
                if tid not in workers:
                    workers[tid] = Worker(tid, None, None, cores[tid], os.devnull,
                                          run_dir / "parts" / f"{tid}.jsonl", run_dir / f"{tid}.ready")
            for w in workers.values():
                if w.outcome is None and w.proc is None:
                    w.outcome, w.detail, w.death_t = "load_failed", "not started (orchestrator error)", run_end_t
            if swapper:
                info["swapper"] = swapper.summary()
                errors += [f"swapper: {e}" for e in swapper.errors]
    # (ExitStack closed: workers killed, swapper stopped, MPS daemon quit, ballast killed.)
    if "mps" in info:
        info["mps"]["stopped"] = True
    for w in workers.values():
        w.kill(w.outcome or "aborted")
    if t0 is None:  # failed before the barrier: units are recorded against a nominal start
        t0 = run_end_t
        stop_nominal = t0 + float(header["duration_s"])
        for w in workers.values():
            if w.outcome in (None, "aborted"):
                w.outcome, w.death_t = "load_failed", run_end_t
                w.detail = w.detail or "run aborted before start"
    records = merge(system, tenants, units, workers, t0, stop_nominal, run_end_t)
    config = {k: v for k, v in vars(a).items() if k not in ("fault",)}
    config.update(n_tenants=n, faults=faults, nominal_stop=stop_nominal, **info)
    with open(out_path, "w") as f:
        f.write(json.dumps({"kind": "run", "system": system, "trace": str(Path(a.trace).resolve()),
                            "trace_sha256": sha256(a.trace), "gpu": gpu,
                            "budget_bytes": B, "start": t0, "stop": run_end_t, "config": config}) + "\n")
        for r in records:
            f.write(json.dumps(r) + "\n")
        f.write(json.dumps({"kind": "run_end", "system": system, "stop": run_end_t, "errors": errors,
                            "workers": {t: {"outcome": w.outcome, "detail": w.detail,
                                            "ready": w.ready_info, "cores": w.cores}
                                        for t, w in workers.items()},
                            "units_logged": len(records)}) + "\n")
    print(json.dumps({"results": str(out_path), "units": len(records), "errors": errors}))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
