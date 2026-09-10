"""One-owner A40 functional guard, with sampled GPU/RSS caps and full logs.

Sampling is not a hard reservation and cannot prove absence of sub-sample peaks.
Foreign GPU activity invalidates acquisition; only our created process group is
ever terminated. Limits/inputs are bound to the frozen actual-roster scope.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from . import protocol as p
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.shared_guard import (
    classify, group_members, stop_owned_group)

SCHEMA = "r9ai-exclusive-functional-guard/2"
MODULE = "OSDI_Evaluation.resubmission_replay.actual_roster.service"
ROLES = {"reference", "baseline", "public", "p128-reference", "p128-public"}


def gpu_snapshot(query_timeout_s, *, previous_completed_ns=None, active_deadline_ns=None):
    """Two complete, finite local queries with their actual observation latency.

    This profile does not change the H100-owned shared guard. Queries are
    sequential, not an atomic device/process snapshot. A failed or timed-out
    query never produces an accepted observation; partial successful timing is
    attached to its exception for the failed acquisition record.
    """
    if type(query_timeout_s) is not int or query_timeout_s != 30:
        raise ValueError("actual-roster monitor requires the frozen 30-second query timeout")
    if previous_completed_ns is not None and (type(previous_completed_ns) is not int or previous_completed_ns <= 0):
        raise ValueError("previous completed observation must be a positive monotonic timestamp")
    if active_deadline_ns is not None and (type(active_deadline_ns) is not int or active_deadline_ns <= 0):
        raise ValueError("active monitor deadline must be a positive monotonic timestamp")
    timing = {"monitor_query_timeout_s": query_timeout_s, "snapshot_start_ns": time.monotonic_ns(),
              "snapshot_active_deadline_ns": active_deadline_ns}
    stage = "gpu_summary"

    def duration(prefix, start, end):
        if type(start) is not int or type(end) is not int or not 0 < start <= end:
            raise RuntimeError("invalid monotonic monitor query timestamps")
        elapsed = (end - start) / 1e9
        if not math.isfinite(elapsed):
            raise RuntimeError("non-finite monitor query duration")
        timing[prefix + "_duration_s"] = elapsed
        return elapsed

    def query(label, fields):
        timing[label + "_start_ns"] = time.monotonic_ns()
        effective = float(query_timeout_s)
        if active_deadline_ns is not None:
            remaining = (active_deadline_ns - timing[label + "_start_ns"]) / 1e9
            if remaining <= 0:
                raise TimeoutError("active acquisition deadline before monitor query")
            effective = min(effective, remaining)
        timing[label + "_effective_timeout_s"] = effective
        text = subprocess.check_output(["nvidia-smi", fields, "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.PIPE, timeout=effective)
        timing[label + "_end_ns"] = time.monotonic_ns()
        elapsed = duration(label, timing[label + "_start_ns"], timing[label + "_end_ns"])
        if elapsed > effective:
            # subprocess timeout is not a promise about Python scheduling.
            # Observe and enforce the actual successful-query wall interval.
            raise RuntimeError("monitor query exceeded its declared elapsed-time budget")
        return list(csv.reader(text.strip().splitlines(), skipinitialspace=True))

    try:
        device = query("gpu_summary",
            "--query-gpu=uuid,name,driver_version,memory.total,memory.free,utilization.gpu")
        stage = "gpu_processes"
        processes = query("gpu_processes", "--query-compute-apps=pid,used_gpu_memory")
        stage = "parse"
        if len(device) != 1 or len(device[0]) != 6:
            raise RuntimeError("actual-roster profile requires one complete unambiguous GPU summary")
        uuid, name, driver, total, free, util = [value.strip() for value in device[0]]
        if any(not value or value in {"N/A", "[N/A]", "[Not Supported]"} for value in (uuid, name, driver)):
            raise RuntimeError("GPU identity fields are unavailable")
        total, free, util = int(total), int(free), int(util)
        if not 0 <= free <= total or total <= 0 or not 0 <= util <= 100:
            raise RuntimeError("invalid GPU memory/utilization summary")
        rows, seen = [], set()
        for raw in processes:
            if len(raw) != 2:
                raise RuntimeError("incomplete GPU process query row")
            pid, memory = (int(value.strip()) for value in raw)
            if pid <= 0 or memory < 0 or pid in seen:
                raise RuntimeError("invalid or duplicate GPU process query row")
            seen.add(pid)
            rows.append({"pid": pid, "memory_bytes": memory * 1024**2})
        timing["snapshot_end_ns"] = time.monotonic_ns()
        duration("snapshot", timing["snapshot_start_ns"], timing["snapshot_end_ns"])
        timing["monotonic_ns"] = timing["snapshot_end_ns"]
        if previous_completed_ns is not None and previous_completed_ns > timing["snapshot_start_ns"]:
            raise RuntimeError("completed monitor observations are out of order")
        timing["interval_since_previous_completed_sample_s"] = (None if previous_completed_ns is None else
            (timing["snapshot_end_ns"] - previous_completed_ns) / 1e9)
        return {"uuid": uuid, "name": name, "driver": driver, "total_bytes": total * 1024**2,
            "free_bytes": free * 1024**2, "utilization_percent": util, "processes": rows, **timing}
    except BaseException as exc:
        timing["failed_stage"] = stage
        timing["failure_observed_ns"] = time.monotonic_ns()
        timing["failure"] = type(exc).__name__ + ": " + str(exc)
        exc.r9ai_monitor_record = timing
        raise


def validate_launch(scope_path, command):
    scope_path = Path(scope_path).resolve()
    spec = p.load_scope(scope_path)
    if (len(command) != 10 or os.path.abspath(command[0]) != os.path.abspath(sys.executable)
            or command[1:4] != ["-B", "-m", MODULE] or command[4] not in ROLES
            or command[5] != "--scope" or command[7] != "--out"
            or command[9] != "--i-have-gpu-approval"):
        raise ValueError("only the known same-interpreter role runner with explicit flags is allowed")
    out = Path(command[8])
    if Path(command[6]).resolve() != scope_path or not out.is_absolute() or out.exists():
        raise ValueError("same scope and fresh absolute output directory required")
    return spec, dict(scope_path=str(scope_path), scope_sha256=p.fingerprint(spec),
        scope_file_sha256=p.file_sha(scope_path), profile=spec["profile"],
        role=command[4], out=str(out))


def host_snapshot(pgid=None, *, proc=Path("/proc")):
    info = {}
    for line in (proc / "meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemTotal", "MemAvailable"}:
            info[key] = int(value.strip().split()[0]) * 1024
    if set(info) != {"MemTotal", "MemAvailable"}:
        raise RuntimeError("host availability unknown")
    rows = []
    if pgid is not None:
        for member in group_members(pgid):
            try:
                resident = int((proc / str(member["pid"]) / "statm").read_text().split()[1])
            except (FileNotFoundError, ProcessLookupError):
                continue
            rows.append({**member, "rss_bytes": resident * os.sysconf("SC_PAGE_SIZE")})
    return dict(host_total_bytes=info["MemTotal"], host_available_bytes=info["MemAvailable"],
        host_processes=rows, own_host_rss_bytes=sum(r["rss_bytes"] for r in rows))


def check_limits(spec, gpu, groups, host, *, initial=False):
    if groups["peers"]:
        raise RuntimeError("foreign CUDA process observed; acquisition invalid")
    if gpu["name"] != "NVIDIA A40":
        raise RuntimeError("actual_roster_a40 requires the selected local A40")
    if groups["own_gpu_bytes"] > spec["device_limit_bytes"]:
        raise RuntimeError("sampled owned GPU allocation exceeds declared cap")
    need = spec["device_headroom_bytes"] + (spec["device_limit_bytes"] if initial else 0)
    if gpu["free_bytes"] < need:
        raise RuntimeError("insufficient declared GPU headroom")
    if host["own_host_rss_bytes"] > spec["host_budget_bytes"]:
        raise RuntimeError("sampled aggregate process-group RSS exceeds declared cap")
    need = spec["host_headroom_bytes"] + (spec["host_budget_bytes"] if initial else 0)
    if host["host_available_bytes"] < need:
        raise RuntimeError("insufficient declared host headroom")


def ports_available(spec):
    with ExitStack() as stack:
        for port in spec["ports"].values():
            sock = stack.enter_context(socket.socket())
            sock.bind(("127.0.0.1", port))


def child_environment(spec):
    env = dict(os.environ)
    for name in ("HUGGINGFACE_API_KEY", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN",
                 "HF_TOKEN_PATH", "R9AI_GUARD"):
        env.pop(name, None)
    env.update(CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        HF_HUB_CACHE=p.cache_root(spec), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
        R9AI_GUARD=p.fingerprint(spec))
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


def execute(spec, binding, command, log_path):
    if (type(spec["monitor_query_timeout_s"]) is not int or spec["monitor_query_timeout_s"] != 30
            or type(spec["monitor_nominal_period_s"]) is not float or spec["monitor_nominal_period_s"] != 1.0):
        raise ValueError("monitor timing must match the frozen actual-roster profile")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    status_path = log_path.with_suffix(".status.json")
    census_path = log_path.with_suffix(".census.jsonl")
    if any(q.exists() for q in (log_path, status_path, census_path)):
        raise FileExistsError("fresh guard artifacts required")
    child = None
    first = final = groups = cleanup = first_host = final_host = None
    failure = None
    previous_completed_ns = None
    monitor_failures = []
    active_start_ns = active_deadline_ns = active_end_ns = None
    started = time.monotonic()

    def observed_snapshot(phase, deadline_ns=None):
        nonlocal previous_completed_ns
        try:
            value = gpu_snapshot(spec["monitor_query_timeout_s"], previous_completed_ns=previous_completed_ns,
                                 active_deadline_ns=deadline_ns)
        except BaseException as exc:
            monitor_failures.append({"phase": phase, "error": type(exc).__name__ + ": " + str(exc),
                "previous_completed_ns": previous_completed_ns,
                "query_record": getattr(exc, "r9ai_monitor_record", None)})
            raise
        previous_completed_ns = value["snapshot_end_ns"]
        return value

    try:
        with log_path.open("x") as log, census_path.open("x") as census:
            try:
                first, first_host = observed_snapshot("initial"), host_snapshot()
                groups = dict(own=[], peers=first["processes"], own_gpu_bytes=0)
                check_limits(spec, first, groups, first_host, initial=True)
                ports_available(spec)
                active_start_ns = time.monotonic_ns()
                active_deadline_ns = active_start_ns + spec["deadline_s"] * 1_000_000_000
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                    env=child_environment(spec), start_new_session=True)
                while True:
                    current = observed_snapshot("sample", active_deadline_ns)
                    groups = classify(current, child.pid)
                    host = host_snapshot(child.pid)
                    if current["uuid"] != first["uuid"]:
                        raise RuntimeError("GPU UUID changed")
                    census.write(json.dumps(dict(elapsed_s=time.monotonic()-started,
                        **current, **groups, **host)) + "\n")
                    census.flush()
                    check_limits(spec, current, groups, host)
                    if time.monotonic_ns() >= active_deadline_ns:
                        raise TimeoutError("declared active acquisition deadline")
                    if child.poll() is not None:
                        break
                    remaining_s = (active_deadline_ns - time.monotonic_ns()) / 1e9
                    if remaining_s <= 0:
                        raise TimeoutError("declared active acquisition deadline")
                    time.sleep(min(spec["monitor_nominal_period_s"], remaining_s))
            except BaseException as exc:
                failure = type(exc).__name__ + ": " + str(exc)
            finally:
                if active_start_ns is not None:
                    active_end_ns = time.monotonic_ns()
                    if active_end_ns > active_deadline_ns:
                        failure = failure or "observed active acquisition exceeded its declared deadline"
                if child is not None:
                    cleanup = stop_owned_group(child)
                    if not cleanup["cleanup_complete"]:
                        failure = failure or "owned group cleanup incomplete"
                try:
                    final, final_host = observed_snapshot("final"), host_snapshot(child.pid if child else None)
                    groups = classify(final, child.pid) if child else dict(own=[], peers=final["processes"], own_gpu_bytes=0)
                    check_limits(spec, final, groups, final_host)
                    if groups["own"] or (child is not None and final_host["host_processes"]):
                        failure = failure or "owned process survived cleanup"
                    if first and final["uuid"] != first["uuid"]:
                        failure = failure or "final device identity differs"
                except BaseException as exc:
                    failure = failure or "final resource census failed: " + str(exc)
    finally:
        try:
            source_unchanged = (p.file_sha(binding["scope_path"]) == binding["scope_file_sha256"]
                and p.fingerprint(p.load_scope(binding["scope_path"])) == binding["scope_sha256"])
            if not source_unchanged:
                failure = failure or "scope or checkpoint changed during acquisition"
        except Exception as exc:
            source_unchanged = False
            failure = failure or "scope/checkpoint final verification failed: " + str(exc)
        status = dict(schema=SCHEMA, scope_binding=binding, command=command,
            execution_profile="exclusive_functional", performance_comparison=False,
            returncode=child.returncode if child else None, failure=failure,
            elapsed_s=time.monotonic()-started, owned_process_group=child.pid if child else None,
            initial=first, final=final, initial_host=first_host, final_host=final_host,
            final_own=groups["own"] if groups else None, group_cleanup=cleanup,
            peer_termination_attempts=0, own_limit_bytes=spec["device_limit_bytes"],
            headroom_bytes=spec["device_headroom_bytes"], host_limit_bytes=spec["host_budget_bytes"],
            host_headroom_bytes=spec["host_headroom_bytes"], sampled_not_enforced=True,
            monitor_query_timeout_s=spec["monitor_query_timeout_s"],
            monitor_nominal_period_s=spec["monitor_nominal_period_s"], monitor_failures=monitor_failures,
            active_start_ns=active_start_ns, active_deadline_ns=active_deadline_ns, active_end_ns=active_end_ns,
            monitor_deadline_scope="active role starts before Popen; each active query is capped by remaining time; initial/final queries and cleanup/hash verification are outside this deadline",
            monitor_observation_scope="sequential summary/process queries; gaps and successful query latency measured, not a guaranteed 1Hz census",
            scope_and_checkpoints_unchanged=source_unchanged,
            census_file=census_path.name, census_sha256=p.file_sha(census_path) if census_path.exists() else None,
            log_file=log_path.name, log_sha256=p.file_sha(log_path) if log_path.exists() else None)
        with status_path.open("x") as stream:
            json.dump(status, stream, indent=2, allow_nan=False)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--lock-dir", type=Path, default=Path("/tmp/djinn-resource-locks"))
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    spec, binding = validate_launch(args.scope, command)
    args.lock_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for name in ("host-performance.lock", "gpu0.lock", "gpu0-a40.lock"):
            lock = stack.enter_context((args.lock_dir / name).open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = execute(spec, binding, command, args.log)
    print(json.dumps({k: status[k] for k in ("returncode", "failure", "elapsed_s", "final_own")}))
    return 0 if status["returncode"] == 0 and status["failure"] is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
