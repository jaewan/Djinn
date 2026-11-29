"""Frozen payload-pressure matrix; caller owns the A40 performance locks."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def matrix():
    return [
        dict(name="n4_resident_64m_b1024", clients=4, size=4096, budget=1024,
             regime="resident"),
        dict(name="n4_burst_64m_b1024", clients=4, size=4096, budget=1024,
             regime="burst"),
        dict(name="n4_sparse_64m_b1024", clients=4, size=4096, budget=1024,
             regime="sparse"),
        dict(name="n4_sparse_128m_b1536", clients=4, size=5792, budget=1536,
             regime="sparse", lease=10),
        dict(name="n4_sparse_128m_shortlease_b1536", clients=4, size=5792, budget=1536,
             regime="sparse", lease=2),
        dict(name="n8_resident_128m_b1536", clients=8, size=5792, budget=1536,
             regime="resident", lease=10),
        dict(name="n8_burst_128m_b1536", clients=8, size=5792, budget=1536,
             regime="burst", lease=10),
        dict(name="n8_sparse_128m_b1536", clients=8, size=5792, budget=1536,
             regime="sparse", lease=10),
    ]


def classify(error):
    lowered = error.lower()
    if "request buffer budget exhausted" in lowered or "supervisor_admission_refused" in lowered:
        return "response_or_ingress_admission"
    if "host_payload_limit" in lowered:
        return "host_payload_admission"
    if "lease renewal is uncertain or invalid" in lowered:
        return "lease_expired_or_uncertain"
    if any(value in lowered for value in (
            "resource_exhausted", "out of memory", "outofmemory",
            "cublas_status_alloc_failed")):
        return "device_memory"
    return "unclassified_failure"


def sparse_timing(clients):
    """Return a non-aliasing period and stagger for two sparse turns.

    A fixed 12-second period aliases client 0's second turn with client 4's
    first turn once a cohort exceeds four clients.  Span the entire cohort so
    the sparse cell contains one active client at each scheduled instant.
    """
    stagger = 3
    return max(12, clients * stagger), stagger


def reduce(root):
    rows = []
    specification = json.loads((root / "campaign.json").read_text())
    for cell in specification["cells"]:
        path = root / cell["name"]
        if not (path / "plan.json").exists():
            continue
        config = json.loads((path / "plan.json").read_text())["config"]
        status = json.loads((path / "status.json").read_text()) if (path / "status.json").exists() else {}
        for arm in ("djinn", "central", "independent"):
            folder = path / arm
            report_path = folder / "startup_failure.json"
            if not report_path.exists():
                report_path = folder / "report.json"
            if not report_path.exists():
                continue
            report = json.loads(report_path.read_text())
            pressure_path = folder / "pressure.json"
            pressure = json.loads(pressure_path.read_text()) if pressure_path.exists() else {}
            summary = report["summary"]
            error = report.get("error", "")
            rows.append(dict(
                cell=cell["name"], regime=cell["regime"], arm=arm,
                clients=config["clients"], tensor_bytes=config["size"]**2*4,
                budget_mib=config["gpu_budget_mib"], passed=report["passed"],
                failure_type=None if report["passed"] else classify(error),
                error=error, pressure_held=pressure.get("ballast_held", False),
                calibrated_free_bytes=pressure.get("calibrated_free_bytes"),
                minimum_sampled_free_bytes=pressure.get("min_sampled_free_bytes"),
                source_unchanged=status.get("source_unchanged"), **summary,
            ))
    (root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = [
        "| Cell | Arm | Exact/offered | SLO | p50 / p99 ms | Outcome |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        latency = ("—" if row["p50_seconds"] is None else
                   f'{1000*row["p50_seconds"]:.1f} / {1000*row["p99_seconds"]:.1f}')
        lines.append(
            f'| {row["cell"]} | {row["arm"]} | '
            f'{row["exact_completed"]}/{row["offered"]} | {row["slo_completed"]} | '
            f'{latency} | {row["failure_type"] or "pass"} |'
        )
    (root / "TABLE.md").write_text("\n".join(lines) + "\n")
    return rows


def command(root, cell, order):
    size = cell["size"]
    large = size > 4096
    session_bytes = (512 if large else 256) * 1024**2
    worker_bytes = (2 if large else 1) * 1024**3
    host_bytes = (2 if large else 1) * 1024**3
    idle = cell["clients"] if cell["regime"] != "resident" else 0
    sparse = cell["regime"] == "sparse"
    period, stagger = sparse_timing(cell["clients"]) if sparse else (.5, 0)
    values = [
        sys.executable, "-B", "-m", "OSDI_Evaluation.shared_tensor.run",
        "--output", str(root / cell["name"]), "--arms", *order,
        "--clients", str(cell["clients"]), "--idle-clients", str(idle),
        "--turns", "2", "--size", str(size), "--kind", "inplace_add",
        "--period", ".5", "--idle-period", str(period),
        "--stagger", str(stagger), "--initial-idle", "3",
        "--session-bytes", str(session_bytes), "--worker-bytes", str(worker_bytes),
        "--host-bytes", str(host_bytes), "--timeout", "900", "--rpc-timeout", "180",
        "--slo", "10" if large else "5", "--survivor-check",
        "--gpu-budget-mib", str(cell["budget"]),
    ]
    if cell["regime"] != "resident":
        values.append("--sequential-admission")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reduce-only", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    if args.reduce_only:
        reduce(root)
        return
    root.mkdir(parents=True, exist_ok=False)
    cells = matrix()
    (root / "campaign.json").write_text(json.dumps(dict(
        cells=cells, turns=2, reserve_mib=64, full_output=True,
        program="grouped private add_ from shared immutable backing",
    ), indent=2) + "\n")
    orders = [
        ("djinn", "central", "independent"),
        ("central", "independent", "djinn"),
        ("independent", "djinn", "central"),
    ]
    for index, cell in enumerate(cells):
        values = command(root, cell, orders[index % len(orders)])
        environment = dict(
            os.environ, PYTHONDONTWRITEBYTECODE="1",
            DJINN_SESSION_LEASE_TIMEOUT_SECONDS=str(cell.get("lease", 2)),
            DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS=".2",
        )
        print("START", cell["name"], flush=True)
        with (root / (cell["name"] + ".log")).open("w") as stream:
            process = subprocess.Popen(
                values, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=1800)
            except BaseException:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=60)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait(timeout=10)
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=10)
                raise
        (root / (cell["name"] + "_command.json")).write_text(json.dumps(dict(
            command=values, returncode=returncode), indent=2) + "\n")
        rows = [row for row in reduce(root) if row["cell"] == cell["name"]]
        print("DONE", cell["name"], [
            (row["arm"], row["exact_completed"], row["failure_type"])
            for row in rows
        ], flush=True)
        if len(rows) != 3 or any(
                not row["pressure_held"] or not row["source_unchanged"] for row in rows):
            raise RuntimeError("invalid/incomplete payload acquisition; preserve and inspect")


if __name__ == "__main__":
    main()
