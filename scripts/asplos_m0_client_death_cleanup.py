"""Production-worker oracle for lease renewal and client-death cleanup.

The worker uses a deliberately short lease for this mechanism test. Tenant A
parks explicit state and remains idle for multiple lease periods while its
client-side renewer keeps the state alive. The harness then SIGKILLs A, requires
bounded worker cleanup, and verifies that independent tenant B retains exact
state and continues remote tensor execution throughout.

The caller must hold the shared host lock and exclusive GPU lock for the entire
process tree.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_CONTROL_PORT = 15970
SERVER_DATA_PORT = 15971
CLIENT_PORTS = {"a": (15972, 15973), "b": (15974, 15975)}
SESSION_A = "cleanup-tenant-a"
SESSION_B = "cleanup-tenant-b"


SERVER_CODE = r'''
import asyncio, json, os, time
from pathlib import Path


async def main():
    import torch
    from djinn.server.persistent_state_store import get_persistent_state_store
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.session_manager import get_session_manager

    run_dir = Path(os.environ["RUN_DIR"])
    server = DjinnServer(ServerConfig(
        node_id="asplos-m0-client-death-cleanup",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    started = await server.start()
    print("SERVER_STARTED=" + json.dumps(bool(started)), flush=True)

    store = get_persistent_state_store()
    manager = get_session_manager()

    async def monitor():
        previous = None
        while True:
            sample = {
                "t": time.time(),
                "store": store.stats(),
                "a": store.session_stats("cleanup-tenant-a"),
                "b": store.session_stats("cleanup-tenant-b"),
                "lease_a": manager.get_session_info("cleanup-tenant-a"),
                "lease_b": manager.get_session_info("cleanup-tenant-b"),
                "manager": manager.get_stats(),
                "cuda_memory_allocated": torch.cuda.memory_allocated(0),
                "cuda_memory_reserved": torch.cuda.memory_reserved(0),
            }
            comparable = {key: value for key, value in sample.items() if key != "t"}
            if comparable != previous:
                print("LIFETIME_SAMPLE=" + json.dumps(sample, sort_keys=True), flush=True)
                previous = comparable
            await asyncio.sleep(0.02)

    monitor_task = asyncio.create_task(monitor())
    (run_dir / "server_ready").write_text("ready\n")
    try:
        await asyncio.sleep(float(os.environ["SERVER_HOLD_SECONDS"]))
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
session_id = "cleanup-tenant-" + label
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


report["init_status"] = djinn.init(
    server_address=os.environ["DJINN_SERVER_ADDRESS"],
    auto_connect=True,
).get("status")
mark("init")

if label == "a":
    state_mib = int(os.environ["STATE_MIB"])
    elements = state_mib * 1024 * 1024 // 4
    expected = torch.arange(elements, dtype=torch.float32)
    with djinn.session(session_id=session_id):
        handle = djinn.persist(expected, name="killed-client-state")
        mark("persisted")
        report["state_id"] = handle.state_id
        report["state_bytes"] = expected.numel() * expected.element_size()
        report["park_ack"] = djinn.signal_phase("IO_WAIT")
        mark("park_completed")
        assert report["park_ack"] is True
        report["server_imports"] = list(attempted_server_imports)
        (run_dir / "report_a_live.json").write_text(json.dumps(report, indent=2))
        (run_dir / "a_parked").write_text("parked\n")
        while True:
            time.sleep(1)
else:
    expected = torch.tensor([901.0, 902.0, 903.0])
    with djinn.session(session_id=session_id):
        handle = djinn.persist(expected, name="surviving-client-state")
        mark("persisted")
        (run_dir / "b_ready").write_text("ready\n")
        assert wait_for(run_dir / "a_parked")

        a_report = json.loads((run_dir / "report_a_live.json").read_text())
        foreign = djinn.PersistentTensor(
            state_id=a_report["state_id"],
            session_id=session_id,
            name="foreign-a-state",
            shape=torch.Size([1]),
            dtype=torch.float32,
        )
        try:
            foreign.read()
        except Exception as exc:
            report["cross_read_refused"] = type(exc).__name__ + ": " + str(exc)
        else:
            report["cross_read_refused"] = None

        remote_results = []
        round_index = 0
        while not (run_dir / "a_cleaned").exists():
            captured = torch.ones(256, 256, device="remote_accelerator:0")
            materialized = (captured * 2 + (round_index % 5)).materialize()
            observed = float(materialized.sum())
            expected_sum = float((2 + (round_index % 5)) * 256 * 256)
            remote_results.append({
                "round": round_index,
                "observed": observed,
                "expected": expected_sum,
                "t": time.time(),
            })
            round_index += 1
            time.sleep(0.05)
        mark("observed_a_cleaned")

        restored = handle.read()
        report["state_exact_after_a_cleanup"] = bool(torch.equal(restored, expected))
        report["state_observed"] = restored.tolist()
        report["remote_results"] = remote_results
        handle.close()
        mark("closed")

report["server_imports"] = attempted_server_imports
asyncio.run(shutdown_runtime())
(run_dir / ("report_" + label + ".json")).write_text(json.dumps(report, indent=2))
print("CLIENT_REPORT=" + json.dumps(report), flush=True)
'''


def _wait_for(path: Path, process: subprocess.Popen, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return True
        if process.poll() is not None:
            return False
        time.sleep(0.02)
    return False


def _samples(server_log: Path) -> list[dict]:
    if not server_log.exists():
        return []
    result = []
    for line in server_log.read_text(errors="replace").splitlines():
        if line.startswith("LIFETIME_SAMPLE="):
            result.append(json.loads(line[len("LIFETIME_SAMPLE=") :]))
    return result


def _event_time(report: dict, event: str) -> float:
    return next(item["t"] for item in report["timeline"] if item["event"] == event)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-cuda", default="0")
    parser.add_argument("--state-mib", type=int, default=4)
    parser.add_argument("--lease-timeout-seconds", type=float, default=1.5)
    parser.add_argument("--monitor-interval-seconds", type=float, default=0.05)
    parser.add_argument("--renew-interval-seconds", type=float, default=0.2)
    parser.add_argument("--live-hold-seconds", type=float, default=4.0)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    if args.live_hold_seconds <= 2 * args.lease_timeout_seconds:
        parser.error("--live-hold-seconds must exceed two lease periods")
    if args.renew_interval_seconds >= args.lease_timeout_seconds / 2:
        parser.error("renew interval must be less than half the lease timeout")

    run_dir = Path(args.report)
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in (
        "server_ready",
        "a_parked",
        "a_cleaned",
        "b_ready",
        "report_a_live.json",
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
    runtime_timeout = args.live_hold_seconds + args.lease_timeout_seconds + 120
    server_env = dict(base)
    server_env.update(
        {
            "CUDA_VISIBLE_DEVICES": args.server_cuda,
            "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
            "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
            "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
            "DJINN_PERSISTENT_HOST_CAPACITY_GB": "1",
            "DJINN_SESSION_LEASE_TIMEOUT_SECONDS": str(args.lease_timeout_seconds),
            "DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS": str(
                args.monitor_interval_seconds
            ),
            "SERVER_HOLD_SECONDS": str(runtime_timeout),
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
    clients: dict[str, subprocess.Popen] = {}
    handles = {}
    summary = vars(args).copy()
    summary["server_control_port"] = SERVER_CONTROL_PORT
    summary["server_data_port"] = SERVER_DATA_PORT
    try:
        summary["server_ready"] = _wait_for(
            run_dir / "server_ready",
            server,
            180,
        )
        if not summary["server_ready"]:
            summary["error"] = "production worker did not become ready"
            return 2

        for label in ("b", "a"):
            control_port, data_port = CLIENT_PORTS[label]
            client_env = dict(base)
            client_env.update(
                {
                    "CUDA_VISIBLE_DEVICES": "",
                    "GENIE_CONTROL_PORT": str(control_port),
                    "GENIE_DATA_PORT": str(data_port),
                    "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                    "DJINN_SESSION_LEASE_RENEW_INTERVAL_SECONDS": str(
                        args.renew_interval_seconds
                    ),
                    "DJINN_SESSION_LEASE_RPC_TIMEOUT_SECONDS": "1",
                    "CLIENT_LABEL": label,
                    "STATE_MIB": str(args.state_mib),
                    "RUN_DIR": str(run_dir),
                }
            )
            handle = (run_dir / f"client_{label}.log").open("w")
            handles[label] = handle
            clients[label] = subprocess.Popen(
                [sys.executable, "-c", CLIENT_CODE],
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                env=client_env,
                cwd=str(REPO_ROOT),
            )
            ready_file = run_dir / ("b_ready" if label == "b" else "a_parked")
            if not _wait_for(ready_file, clients[label], 180):
                summary["error"] = f"client {label} did not reach {ready_file.name}"
                break

        if "error" not in summary:
            a_live = json.loads((run_dir / "report_a_live.json").read_text())
            park_completed = _event_time(a_live, "park_completed")
            live_deadline = park_completed + args.live_hold_seconds
            while time.time() < live_deadline:
                if any(proc.poll() not in (None, 0) for proc in clients.values()):
                    summary["error"] = "a client exited during the live-idle control"
                    break
                time.sleep(0.02)

        if "error" not in summary:
            pre_kill_samples = _samples(server_log_path)
            summary["pre_kill_sample"] = pre_kill_samples[-1]
            summary["kill_time"] = time.time()
            clients["a"].kill()
            clients["a"].wait(timeout=30)
            summary["client_a_returncode"] = clients["a"].returncode

            cleanup_deadline = (
                summary["kill_time"]
                + args.lease_timeout_seconds
                + args.monitor_interval_seconds
                + 5
            )
            cleanup_sample = None
            while time.time() < cleanup_deadline:
                samples = _samples(server_log_path)
                cleanup_sample = next(
                    (
                        sample
                        for sample in samples
                        if sample["t"] >= summary["kill_time"]
                        and sample["a"]["entries"] == 0
                    ),
                    None,
                )
                if cleanup_sample is not None:
                    break
                time.sleep(0.02)
            summary["cleanup_sample"] = cleanup_sample
            if cleanup_sample is not None:
                summary["cleanup_latency_seconds"] = (
                    cleanup_sample["t"] - summary["kill_time"]
                )
                (run_dir / "a_cleaned").write_text("cleaned\n")
            else:
                summary["error"] = "tenant A was not reclaimed within the lease bound"

        if "b" in clients:
            try:
                clients["b"].wait(timeout=180)
            except subprocess.TimeoutExpired:
                clients["b"].terminate()
                clients["b"].wait(timeout=30)
            summary["client_b_returncode"] = clients["b"].returncode
    finally:
        for proc in clients.values():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=30)
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=30)
        for handle in handles.values():
            handle.close()
        server_log_handle.close()

    reports = {}
    for label, filename in (("a_live", "report_a_live.json"), ("b", "report_b.json")):
        path = run_dir / filename
        if path.exists():
            reports[label] = json.loads(path.read_text())
    samples = _samples(server_log_path)
    summary["reports"] = reports
    summary["lifetime_samples"] = samples

    a_live = reports.get("a_live", {})
    report_b = reports.get("b", {})
    park_completed = (
        _event_time(a_live, "park_completed") if a_live.get("timeline") else None
    )
    kill_time = summary.get("kill_time")
    cleanup_sample = summary.get("cleanup_sample")
    if park_completed is not None and kill_time is not None:
        summary["live_parked_before_kill_seconds"] = kill_time - park_completed
        heartbeat_values = {
            sample["lease_a"]["last_heartbeat"]
            for sample in samples
            if park_completed <= sample["t"] <= kill_time
            and sample.get("lease_a")
            and sample["lease_a"]["state"] == "active"
        }
        summary["observed_a_heartbeat_values"] = len(heartbeat_values)

    remote_results = report_b.get("remote_results", [])
    if kill_time is not None:
        summary["b_compute_events_before_a_kill"] = sum(
            item["t"] < kill_time for item in remote_results
        )
        summary["b_compute_events_after_a_kill"] = sum(
            item["t"] > kill_time for item in remote_results
        )

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key not in {"reports", "lifetime_samples"}},
            indent=2,
        )
    )

    pre_kill = summary.get("pre_kill_sample") or {}
    cleaned = cleanup_sample or {}
    state_bytes = a_live.get("state_bytes")
    ok = (
        summary.get("server_ready") is True
        and summary.get("client_a_returncode") == -signal.SIGKILL
        and summary.get("client_b_returncode") == 0
        and a_live.get("client_torch_cuda_devices") == 0
        and report_b.get("client_torch_cuda_devices") == 0
        and a_live.get("server_imports") == []
        and report_b.get("server_imports") == []
        and a_live.get("park_ack") is True
        and state_bytes is not None
        and pre_kill.get("a", {}).get("parked_bytes") == state_bytes
        and pre_kill.get("lease_a", {}).get("state") == "active"
        and pre_kill.get("cuda_memory_allocated", float("inf")) < 1024**3
        and summary.get("live_parked_before_kill_seconds", 0)
        >= args.live_hold_seconds
        and summary.get("observed_a_heartbeat_values", 0) >= 2
        and cleaned.get("a", {}).get("entries") == 0
        and cleaned.get("store", {}).get("host_reserved_bytes") == 0
        and cleaned.get("b", {}).get("entries") == 1
        and cleaned.get("lease_b", {}).get("state") == "active"
        and summary.get("cleanup_latency_seconds", float("inf"))
        <= args.lease_timeout_seconds + args.monitor_interval_seconds + 1
        and report_b.get("cross_read_refused")
        and report_b.get("state_exact_after_a_cleanup") is True
        and remote_results
        and all(item["observed"] == item["expected"] for item in remote_results)
        and summary.get("b_compute_events_before_a_kill", 0) > 0
        and summary.get("b_compute_events_after_a_kill", 0) > 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
