"""Real-worker oracle for explicit persistent-state parking.

This boots the production ``DjinnServer`` on one GPU and two independent
CPU-only client processes.  Client A persists a worker-resident tensor, enters
``IO_WAIT``, and does not resume until client B has materialized several remote
tensor programs.  The worker process samples its production state store so the
artifact can distinguish completed residency changes from phase messages that
were merely acknowledged.

The oracle establishes mechanism correctness, not a performance advantage over
application-managed offload: the workload is loopback, state originates at the
client, and the worker is not driven to HBM pressure.

The caller must hold the shared host lock and exclusive GPU lock for the whole
process tree, for example:

    flock -s /tmp/djinn-resource-locks/host-performance.lock \
      flock -x /tmp/djinn-resource-locks/gpu0.lock \
      python scripts/asplos_m0_persistent_parking.py --report <dir>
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
SERVER_CONTROL_PORT = 15960
SERVER_DATA_PORT = 15961
CLIENT_PORTS = {"a": (15962, 15963), "b": (15964, 15965)}


SERVER_CODE = r'''
import asyncio, json, os
from pathlib import Path


async def main():
    import torch
    from djinn.server.persistent_state_store import get_persistent_state_store
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.session_manager import get_session_manager

    run_dir = Path(os.environ["RUN_DIR"])
    info = {"torch_cuda_devices": torch.cuda.device_count()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
    print("SERVER_INFO=" + json.dumps(info), flush=True)

    server = DjinnServer(ServerConfig(
        node_id="asplos-m0-persistent-parking",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    started = await server.start()
    print("SERVER_STARTED=" + json.dumps(bool(started)), flush=True)

    async def monitor():
        previous = None
        manager = get_session_manager()
        while True:
            stats = get_persistent_state_store().stats()
            stats["t"] = time.time()
            stats["lease_a"] = manager.get_session_info("parking-tenant-a")
            if torch.cuda.is_available():
                stats["cuda_memory_allocated"] = torch.cuda.memory_allocated(0)
                stats["cuda_memory_reserved"] = torch.cuda.memory_reserved(0)
            comparable = {k: v for k, v in stats.items() if k != "t"}
            if comparable != previous:
                print("STORE_STATS=" + json.dumps(stats, sort_keys=True), flush=True)
                previous = comparable
            await asyncio.sleep(0.02)

    import time
    monitor_task = asyncio.create_task(monitor())
    (run_dir / "server_ready").write_text("ready\n")
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "600")))
    finally:
        monitor_task.cancel()
        await asyncio.gather(monitor_task, return_exceptions=True)
        await server.stop()


asyncio.run(main())
'''


CLIENT_CODE = r'''
import asyncio, json, os, sys, time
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
run_dir = Path(os.environ["RUN_DIR"])
report = {
    "label": label,
    "client_torch_cuda_devices": torch.cuda.device_count(),
    "timeline": [],
}


def mark(event):
    report["timeline"].append({"event": event, "t": time.time()})


def wait_for(path, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return True
        time.sleep(0.02)
    return False


init_result = djinn.init(
    server_address=os.environ["DJINN_SERVER_ADDRESS"],
    auto_connect=True,
)
report["init_status"] = init_result.get("status")
mark("init")

if label == "a":
    state_mib = int(os.environ["STATE_MIB"])
    elements = state_mib * 1024 * 1024 // 4
    expected = torch.arange(elements, dtype=torch.float32)
    report["state_bytes"] = expected.numel() * expected.element_size()

    with djinn.session(session_id="parking-tenant-a"):
        handle = djinn.persist(expected, name="parking-oracle-state")
        mark("persisted")
        # Let the worker monitor capture a quiescent resident sample; otherwise
        # a fast phase signal can move the value before the 20 ms sampler runs.
        time.sleep(0.2)
        assert wait_for(run_dir / "b_ready")

        report["park_ack"] = djinn.signal_phase("IO_WAIT")
        mark("park_completed")
        assert report["park_ack"] is True
        # Give the worker monitor a quiescent parked sample before B starts.
        time.sleep(0.2)
        (run_dir / "a_parked").write_text("parked\n")

        assert wait_for(run_dir / "b_done")
        minimum_resume_time = (
            report["timeline"][-1]["t"]
            + float(os.environ.get("PARK_HOLD_SECONDS", "0"))
        )
        while time.time() < minimum_resume_time:
            time.sleep(min(0.1, minimum_resume_time - time.time()))
        mark("resume_requested")
        report["restore_ack"] = djinn.signal_phase("COMPUTE")
        mark("restore_completed")
        assert report["restore_ack"] is True
        time.sleep(0.2)

        restored = handle.read()
        mark("read_completed")
        sample_indices = [0, elements // 2, elements - 1]
        report["restored_samples"] = [float(restored[index]) for index in sample_indices]
        report["expected_samples"] = [float(expected[index]) for index in sample_indices]
        report["restored_exact"] = bool(torch.equal(restored, expected))
        handle.close()
        mark("closed")
else:
    rounds = int(os.environ["ROUNDS"])
    (run_dir / "b_ready").write_text("ready\n")
    assert wait_for(run_dir / "a_parked")
    mark("observed_a_parked")
    results = []
    for round_index in range(rounds):
        captured = torch.ones(512, 512, device="remote_accelerator:0")
        materialized = (captured * 2 + round_index).materialize()
        observed = float(materialized.sum())
        expected = float((2 + round_index) * 512 * 512)
        results.append({"round": round_index, "observed": observed, "expected": expected})
        mark("remote_compute_%d" % round_index)
    report["remote_results"] = results
    (run_dir / "b_done").write_text("done\n")
    mark("done")

report["server_imports"] = attempted_server_imports
asyncio.run(shutdown_runtime())
(run_dir / ("report_%s.json" % label)).write_text(json.dumps(report, indent=2))
print("CLIENT_REPORT=" + json.dumps(report), flush=True)
'''


def _wait_for_ready(path: Path, process: subprocess.Popen, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return True
        if process.poll() is not None:
            return False
        time.sleep(0.05)
    return False


def _parse_store_stats(server_log: Path) -> list[dict]:
    stats = []
    if not server_log.exists():
        return stats
    for line in server_log.read_text(errors="replace").splitlines():
        if line.startswith("STORE_STATS="):
            stats.append(json.loads(line[len("STORE_STATS=") :]))
    return stats


def _event_time(report: dict, event: str) -> float:
    return next(entry["t"] for entry in report["timeline"] if entry["event"] == event)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-cuda", default="0")
    # The current production flow controller caps a non-binary request at 25
    # MiB-equivalent credits per TCP client.  Keep this correctness oracle below
    # that independent protocol limit; the 64 MiB negative artifact documents
    # the larger-state rejection separately.
    parser.add_argument("--state-mib", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--park-hold-seconds", type=float, default=0.0)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    runtime_timeout_seconds = max(600.0, args.park_hold_seconds + 300.0)

    run_dir = (
        Path(args.report)
        if args.report
        else REPO_ROOT / "artifacts/asplos/m0_persistent_parking_scratch"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in (
        "server_ready",
        "a_parked",
        "b_ready",
        "b_done",
        "report_a.json",
        "report_b.json",
    ):
        path = run_dir / name
        if path.exists():
            path.unlink()

    base = os.environ.copy()
    base["PYTHONPATH"] = str(REPO_ROOT)
    base["PYTHONUNBUFFERED"] = "1"
    # Thread-count hazard fix (2026-08-07) -- see asplos_fleet_fanout.py's
    # identical comment for the full measured account.
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        base[_var] = "1"
    server_env = dict(base)
    server_env.update(
        {
            "CUDA_VISIBLE_DEVICES": args.server_cuda,
            "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
            "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
            "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
            "DJINN_PERSISTENT_HOST_CAPACITY_GB": "1",
            "HOLD_SECONDS": str(runtime_timeout_seconds),
            "RUN_DIR": str(run_dir),
        }
    )

    server_log_path = run_dir / "server.log"
    server_log_handle = server_log_path.open("w")
    server = subprocess.Popen(
        [sys.executable, "-c", SERVER_CODE],
        stdout=server_log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=server_env,
        cwd=str(REPO_ROOT),
    )

    summary: dict = {
        "server_cuda_visible_devices": args.server_cuda,
        "server_control_port": SERVER_CONTROL_PORT,
        "server_data_port": SERVER_DATA_PORT,
        "state_mib": args.state_mib,
        "rounds": args.rounds,
        "park_hold_seconds": args.park_hold_seconds,
    }
    procs: dict[str, subprocess.Popen] = {}
    client_handles = {}
    try:
        ready = _wait_for_ready(run_dir / "server_ready", server, timeout=180)
        summary["server_ready"] = ready
        if not ready:
            summary["error"] = "production worker did not become ready"
            return 2

        # Bring up B first and let it finish initialization before A submits the
        # large state payload.  The production server deliberately bounds
        # concurrent accepted connections; racing both handshakes with a large
        # PERSIST request tests overload rejection rather than parking.
        for label in ("b", "a"):
            control_port, data_port = CLIENT_PORTS[label]
            client_env = dict(base)
            client_env.update(
                {
                    "CUDA_VISIBLE_DEVICES": "",
                    "GENIE_CONTROL_PORT": str(control_port),
                    "GENIE_DATA_PORT": str(data_port),
                    "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                    "DJINN_SESSION_LEASE_RENEW_INTERVAL_SECONDS": "30",
                    "CLIENT_LABEL": label,
                    "RUN_DIR": str(run_dir),
                    "STATE_MIB": str(args.state_mib),
                    "ROUNDS": str(args.rounds),
                    "PARK_HOLD_SECONDS": str(args.park_hold_seconds),
                }
            )
            stdout_path = run_dir / f"client_{label}.log"
            handle = stdout_path.open("w")
            client_handles[label] = handle
            procs[label] = subprocess.Popen(
                [sys.executable, "-c", CLIENT_CODE],
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                env=client_env,
                cwd=str(REPO_ROOT),
            )

            if label == "b" and not _wait_for_ready(
                run_dir / "b_ready",
                procs[label],
                timeout=180,
            ):
                summary["error"] = "client B did not finish initialization"
                break

        # Leave setup/teardown headroom beyond the requested parked interval.
        # A fixed 600 s deadline makes a >10-minute oracle impossible by
        # construction, even when the worker and both clients are healthy.
        deadline = time.time() + runtime_timeout_seconds
        while any(proc.poll() is None for proc in procs.values()):
            failed = [
                label
                for label, proc in procs.items()
                if proc.poll() not in (None, 0)
            ]
            if failed or time.time() >= deadline:
                for proc in procs.values():
                    if proc.poll() is None:
                        proc.terminate()
                break
            time.sleep(0.05)

        for label, proc in procs.items():
            if proc.poll() is None:
                proc.wait(timeout=30)
            summary[f"client_{label}_returncode"] = proc.returncode
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                proc.terminate()
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=30)
        for handle in client_handles.values():
            handle.close()
        server_log_handle.close()

    reports = {}
    for label in ("a", "b"):
        path = run_dir / f"report_{label}.json"
        if path.exists():
            reports[label] = json.loads(path.read_text())
    stats = _parse_store_stats(server_log_path)
    summary["reports"] = reports
    summary["store_stats"] = stats

    park_completed = None
    resume_requested = None
    restore_completed = None
    closed = None
    persisted = None
    if "a" in reports and "b" in reports:
        persisted = _event_time(reports["a"], "persisted")
        park_completed = _event_time(reports["a"], "park_completed")
        resume_requested = _event_time(reports["a"], "resume_requested")
        restore_completed = _event_time(reports["a"], "restore_completed")
        closed = _event_time(reports["a"], "closed")
        b_compute_times = [
            entry["t"]
            for entry in reports["b"]["timeline"]
            if entry["event"].startswith("remote_compute_")
        ]
        summary["b_compute_events_while_a_parked"] = sum(
            park_completed < event_time < resume_requested
            for event_time in b_compute_times
        )
        summary["observed_parked_interval_seconds"] = (
            resume_requested - park_completed
        )
        lease_heartbeats = {
            item["lease_a"]["last_heartbeat"]
            for item in stats
            if park_completed <= item["t"] <= resume_requested
            and item.get("lease_a")
            and item["lease_a"]["state"] == "active"
        }
        summary["observed_lease_heartbeat_values"] = len(lease_heartbeats)

    parked_samples = [
        item
        for item in stats
        if item.get("parked_states") == 1 and item.get("resident_states") == 0
        and (park_completed is None or item["t"] >= park_completed)
        and (resume_requested is None or item["t"] <= resume_requested)
    ]
    restored_samples = [
        item
        for item in stats
        if item.get("parked_states") == 0 and item.get("resident_states") == 1
        and (restore_completed is None or item["t"] >= restore_completed)
        and (closed is None or item["t"] <= closed)
    ]
    resident_samples = [
        item
        for item in stats
        if item.get("resident_states") == 1 and item.get("parked_states") == 0
        and (persisted is None or item["t"] >= persisted)
        and (park_completed is None or item["t"] <= park_completed)
    ]
    summary["parked_sample_count"] = len(parked_samples)
    summary["restored_sample_count"] = len(restored_samples)
    summary["max_parked_bytes"] = max(
        (item.get("parked_bytes", 0) for item in stats),
        default=0,
    )
    summary["max_pinned_parked_bytes"] = max(
        (item.get("pinned_parked_bytes", 0) for item in stats),
        default=0,
    )
    resident_cuda_allocated = [
        item["cuda_memory_allocated"]
        for item in resident_samples
        if "cuda_memory_allocated" in item
    ]
    parked_cuda_allocated = [
        item["cuda_memory_allocated"]
        for item in parked_samples
        if "cuda_memory_allocated" in item
    ]
    if resident_cuda_allocated and parked_cuda_allocated:
        summary["cuda_allocated_drop_bytes"] = (
            max(resident_cuda_allocated) - min(parked_cuda_allocated)
        )

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in {"reports", "store_stats"}}, indent=2))
    print(f"artifact written to {run_dir}")

    report_a = reports.get("a", {})
    report_b = reports.get("b", {})
    state_bytes = report_a.get("state_bytes")
    remote_results = report_b.get("remote_results", [])
    ok = (
        summary.get("server_ready") is True
        and summary.get("client_a_returncode") == 0
        and summary.get("client_b_returncode") == 0
        and report_a.get("client_torch_cuda_devices") == 0
        and report_b.get("client_torch_cuda_devices") == 0
        and report_a.get("server_imports") == []
        and report_b.get("server_imports") == []
        and report_a.get("park_ack") is True
        and report_a.get("restore_ack") is True
        and report_a.get("restored_exact") is True
        and remote_results
        and all(item["observed"] == item["expected"] for item in remote_results)
        and summary.get("b_compute_events_while_a_parked") == args.rounds
        and summary.get("parked_sample_count", 0) > 0
        and summary.get("restored_sample_count", 0) > 0
        and state_bytes is not None
        and summary.get("max_parked_bytes") == state_bytes
        and summary.get("max_pinned_parked_bytes") == state_bytes
        and summary.get("cuda_allocated_drop_bytes", 0) >= state_bytes
        and (
            args.park_hold_seconds < 60
            or summary.get("observed_lease_heartbeat_values", 0) >= 2
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
