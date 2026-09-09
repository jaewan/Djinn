"""Two independently owned clients interleaving on one worker.

Everything else in the ASPLOS M0 evidence runs a single client, and the
multi-tenant oracles that predate this ran both "tenants" inside one process.
This boots the production `DjinnServer` once and drives it from two separate
client processes, each with its own session and its own designated state.

What it decides:

- both clients make progress against one worker, genuinely interleaved rather
  than run back to back (checked by timestamp, see `_interleaving_report`);
- neither client can read the other's state even though the harness hands it the
  other's state id, so isolation is enforced by the worker rather than by not
  knowing the identifier;
- each client's final value is its own arithmetic, so no cross-talk corrupted
  either tenant's data.

What it does NOT decide, and must not be read as: **nothing parks**. The M0
requirement is that while one session is parked another makes useful progress,
and the worker keeps designated state resident, so this shows concurrency and
isolation, not the capacity claim that parking exists to support.

Resource protocol: the caller holds the locks. Run as

    flock -s /tmp/djinn-resource-locks/host-performance.lock \\
    flock -x /tmp/djinn-resource-locks/gpu0.lock \\
    python scripts/asplos_m0_two_client_interleave.py --report <dir>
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

# A distinct in-band block from scripts/asplos_m0_real_worker.py. Sharing ports
# made these two harnesses collide when run back to back: the server's port
# selection silently falls back to another port, so the client then dialled a
# port nothing was listening on.
SERVER_CONTROL_PORT = 15934
SERVER_DATA_PORT = 15935
# Each client owns its own in-band control/data ports.
CLIENT_PORTS = {"a": (15942, 15943), "b": (15952, 15953)}
ROUNDS = 6


SERVER_CODE = r'''
import asyncio, json, os

async def main():
    import torch
    print("SERVER_INFO=" + json.dumps({"torch_cuda_devices": torch.cuda.device_count()}), flush=True)
    from djinn.server.server import DjinnServer, ServerConfig
    server = DjinnServer(ServerConfig(
        node_id="asplos-m0-interleave",
        control_port=int(os.environ["GENIE_CONTROL_PORT"]),
        data_port=int(os.environ["GENIE_DATA_PORT"]),
    ))
    await server.start()
    print("SERVER_READY", flush=True)
    try:
        await asyncio.sleep(float(os.environ.get("HOLD_SECONDS", "600")))
    finally:
        await server.stop()

asyncio.run(main())
'''


CLIENT_CODE = r'''
import json, os, sys, time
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

label = os.environ["CLIENT_LABEL"]
run_dir = os.environ["RUN_DIR"]
rounds = int(os.environ["ROUNDS"])
seed = float(os.environ["CLIENT_SEED"])

report = {"label": label, "timeline": [], "cross_reads": []}


def mark(event):
    report["timeline"].append({"event": event, "t": time.time()})


djinn.init(server_address=os.environ["DJINN_SERVER_ADDRESS"], auto_connect=True)
mark("init")

# Each tenant's state starts from a value only it uses, so any cross-talk shows
# up as an arithmetic mismatch rather than needing to be inferred.
handle = djinn.persist(torch.tensor([seed]), name="tenant-" + label)
mark("persist")

identity = {"state_id": handle.state_id, "session_id": handle.session_id}
with open(os.path.join(run_dir, "id_%s.json" % label), "w") as fh:
    json.dump(identity, fh)

# Rendezvous: wait until the peer has published its state id, so the rounds
# below actually overlap instead of one client finishing before the other starts.
peer_label = "b" if label == "a" else "a"
peer_path = os.path.join(run_dir, "id_%s.json" % peer_label)
deadline = time.time() + 120
peer = None
while time.time() < deadline:
    try:
        with open(peer_path) as fh:
            peer = json.load(fh)
        break
    except (FileNotFoundError, json.JSONDecodeError):
        time.sleep(0.05)
report["peer_found"] = peer is not None
mark("rendezvous")

expected = seed
for round_index in range(rounds):
    value = handle.read()
    assert value.tolist() == [expected], (label, round_index, value.tolist(), expected)
    mark("read_%d" % round_index)

    expected = expected + 1.0
    handle.write(torch.tensor([expected]))
    mark("write_%d" % round_index)

    # Try to read the peer's state using OUR session. The client-side owner check
    # passes, so this genuinely reaches the worker and tests its enforcement.
    if peer is not None:
        foreign = djinn.PersistentTensor(
            state_id=peer["state_id"],
            session_id=handle.session_id,
            name="peer",
            shape=handle.shape,
            dtype=handle.dtype,
        )
        try:
            stolen = foreign.read()
            report["cross_reads"].append({"round": round_index, "served": stolen.tolist()})
        except djinn.DjinnError as exc:
            report["cross_reads"].append({"round": round_index, "refused": type(exc).__name__})
    # Yield so the two clients actually interleave rather than each running a
    # tight uninterrupted burst.
    time.sleep(0.02)

report["final_value"] = handle.read().tolist()
report["expected_final"] = [seed + rounds]
handle.close()
mark("close")

report["server_imports"] = attempted_server_imports
with open(os.path.join(run_dir, "report_%s.json" % label), "w") as fh:
    json.dump(report, fh, indent=2)
print("CLIENT_DONE=" + label, flush=True)
'''


def _interleaving_report(report_a: dict, report_b: dict) -> dict:
    """Decide whether the two clients actually overlapped in time.

    Sequential execution would satisfy every other assertion here, so this is
    what makes the word "interleaved" mean something: at least one peer event
    must fall strictly between two consecutive events of the other client.
    """

    def window(report):
        times = [entry["t"] for entry in report["timeline"]]
        return min(times), max(times)

    a_start, a_end = window(report_a)
    b_start, b_end = window(report_b)
    overlap = min(a_end, b_end) - max(a_start, b_start)

    def interleavings(primary, other):
        other_times = [entry["t"] for entry in other["timeline"]]
        primary_times = sorted(entry["t"] for entry in primary["timeline"])
        count = 0
        for earlier, later in zip(primary_times, primary_times[1:]):
            if any(earlier < t < later for t in other_times):
                count += 1
        return count

    return {
        "overlap_seconds": round(overlap, 4),
        "b_events_inside_a": interleavings(report_a, report_b),
        "a_events_inside_b": interleavings(report_b, report_a),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-cuda", default="0")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    run_dir = Path(args.report) if args.report else REPO_ROOT / "artifacts/asplos/m0_interleave_scratch"
    run_dir.mkdir(parents=True, exist_ok=False)
    for stale in run_dir.glob("id_*.json"):
        stale.unlink()
    for stale in run_dir.glob("report_*.json"):
        stale.unlink()

    base = os.environ.copy()
    base["PYTHONPATH"] = str(REPO_ROOT)
    base["PYTHONUNBUFFERED"] = "1"
    # Thread-count hazard fix (2026-08-07) -- see asplos_fleet_fanout.py's
    # identical comment for the full measured account (94 uncontrolled OS
    # threads per unconstrained CPU-only client; the root cause of a
    # machine-choke incident under high concurrency).
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        base[_var] = "1"

    server_env = dict(base)
    server_env.update(
        {
            "CUDA_VISIBLE_DEVICES": args.server_cuda,
            "GENIE_CONTROL_PORT": str(SERVER_CONTROL_PORT),
            "GENIE_DATA_PORT": str(SERVER_DATA_PORT),
            "GENIE_DIAGNOSTICS_HOST": "127.0.0.1",
            "HOLD_SECONDS": "600",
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

    summary: dict = {"rounds": args.rounds, "server_cuda_visible_devices": args.server_cuda}
    try:
        deadline = time.time() + 180
        ready = False
        while time.time() < deadline:
            line = server.stdout.readline()
            if not line:
                break
            if line.startswith("SERVER_INFO="):
                summary["server_info"] = json.loads(line[len("SERVER_INFO="):])
            if "SERVER_READY" in line:
                ready = True
                break
        summary["server_ready"] = ready
        if not ready:
            summary["error"] = "server did not become ready"
            return 2

        procs = {}
        for label, seed in (("a", 100.0), ("b", 900.0)):
            control_port, data_port = CLIENT_PORTS[label]
            client_env = dict(base)
            client_env.update(
                {
                    # Both tenants are CPU-only; only the worker has a GPU.
                    "CUDA_VISIBLE_DEVICES": "",
                    "GENIE_CONTROL_PORT": str(control_port),
                    "GENIE_DATA_PORT": str(data_port),
                    "DJINN_SERVER_ADDRESS": f"127.0.0.1:{SERVER_DATA_PORT}",
                    "CLIENT_LABEL": label,
                    "CLIENT_SEED": str(seed),
                    "RUN_DIR": str(run_dir),
                    "ROUNDS": str(args.rounds),
                }
            )
            procs[label] = subprocess.Popen(
                [sys.executable, "-c", CLIENT_CODE],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=client_env,
                cwd=str(REPO_ROOT),
            )

        for label, proc in procs.items():
            out, err = proc.communicate(timeout=600)
            summary[f"client_{label}_returncode"] = proc.returncode
            if proc.returncode != 0:
                summary[f"client_{label}_stderr_tail"] = err[-3000:]
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()

    reports = {}
    for label in ("a", "b"):
        path = run_dir / f"report_{label}.json"
        if path.exists():
            reports[label] = json.loads(path.read_text())
    summary["reports"] = reports

    if len(reports) == 2:
        summary["interleaving"] = _interleaving_report(reports["a"], reports["b"])
        summary["isolation"] = {
            "cross_read_attempts": sum(len(r["cross_reads"]) for r in reports.values()),
            "cross_reads_served": [
                entry
                for report in reports.values()
                for entry in report["cross_reads"]
                if "served" in entry
            ],
        }

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "reports"}, indent=2))
    for label, report in reports.items():
        print(
            f"client {label}: final={report['final_value']} "
            f"expected={report['expected_final']} "
            f"peer_found={report['peer_found']} "
            f"server_imports={report['server_imports']}"
        )
    print(f"artifact written to {run_dir}")

    interleaving = summary.get("interleaving") or {}
    isolation = summary.get("isolation") or {}
    ok = (
        len(reports) == 2
        and all(summary.get(f"client_{label}_returncode") == 0 for label in ("a", "b"))
        and all(r["final_value"] == r["expected_final"] for r in reports.values())
        and all(r["peer_found"] for r in reports.values())
        and all(r["server_imports"] == [] for r in reports.values())
        # Isolation: every attempt reached the worker and none was served.
        and isolation.get("cross_read_attempts", 0) >= 2 * args.rounds
        and isolation.get("cross_reads_served") == []
        # Concurrency: the two clients genuinely overlapped.
        and interleaving.get("overlap_seconds", 0) > 0
        and interleaving.get("b_events_inside_a", 0) > 0
        and interleaving.get("a_events_inside_b", 0) > 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
