"""Frozen physical-pressure matrix and auditable reduction; caller holds GPU locks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import signal


def matrix():
    cells = []
    for clients in (1, 2, 4, 8):
        for policy in ("resident", "idle"):
            cells.append(dict(name=f"n{clients}_{policy}_1024", clients=clients,
                              idle=clients if policy == "idle" else 0, budget=1024))
    cells.extend([
        dict(name="n4_mixed_1024", clients=4, idle=2, budget=1024),
        dict(name="n4_private_idle_1024", clients=4, idle=4, budget=1024, private=True),
        dict(name="n4_resident_2048", clients=4, idle=0, budget=2048),
        dict(name="n8_resident_2048", clients=8, idle=0, budget=2048),
        dict(name="n2_resident_1024_repeat", clients=2, idle=0, budget=1024),
        dict(name="n4_resident_1024_repeat", clients=4, idle=0, budget=1024),
        dict(name="n3_resident_1024", clients=3, idle=0, budget=1024),
        dict(name="n3_idle_1024", clients=3, idle=3, budget=1024),
        dict(name="n1_resident_256_negative", clients=1, idle=0, budget=256),
    ])
    return cells


def reduce(root):
    rows = []
    for cell in json.loads((root / "campaign.json").read_text())["cells"]:
        path = root / cell["name"]
        if not (path / "plan.json").exists():
            continue
        cfg = json.loads((path / "plan.json").read_text())["config"]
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
            failure = report.get("error", "")
            row = dict(cell=cell["name"], arm=arm, clients=cfg["clients"],
                       idle_clients=cfg["idle_clients"], budget_mib=cfg["gpu_budget_mib"],
                       private_weights=cfg["private_weights"], passed=report["passed"],
                       **report["summary"])
            row["pressure_held"] = pressure.get("ballast_held", False)
            row["calibrated_free_bytes"] = pressure.get("calibrated_free_bytes")
            row["minimum_sampled_free_bytes"] = pressure.get("min_sampled_free_bytes")
            row["failure_type"] = (None if report["passed"] else
                "device_memory" if any(term in failure.lower() for term in
                    ("out of memory", "outofmemory", "cublas_status_alloc_failed", "resource_exhausted"))
                else "unclassified_failure")
            row["error"] = failure
            row["source_unchanged"] = json.loads((path / "status.json").read_text()).get("source_unchanged") if (path / "status.json").exists() else None
            rows.append(row)
    (root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = ["| Cell | Arm | Exact/offered | Within SLO | p50 / p99 ms | Outcome |",
             "|---|---|---:|---:|---:|---|"]
    for r in rows:
        latency = "—" if r["p50_seconds"] is None else f'{1000*r["p50_seconds"]:.2f} / {1000*r["p99_seconds"]:.2f}'
        lines.append(f'| {r["cell"]} | {r["arm"]} | {r["exact_completed"]}/{r["offered"]} | {r["slo_completed"]} | {latency} | {r["failure_type"] or "pass"} |')
    (root / "TABLE.md").write_text("\n".join(lines) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reduce-only", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    if args.reduce_only:
        reduce(root)
        return
    root.mkdir(parents=True, exist_ok=False)
    cells = matrix()
    specification = dict(cells=cells, turns=6, size=512, period=.15, idle_period=.25,
                         initial_idle=3, slo=1, reserve_mib=64)
    (root / "campaign.json").write_text(json.dumps(specification, indent=2) + "\n")
    # Acquire in rotated arm order; never silently overwrite or skip a cell.
    orders = [("djinn", "central", "independent"), ("central", "independent", "djinn"),
              ("independent", "djinn", "central")]
    env = dict(os.environ, DJINN_SESSION_LEASE_TIMEOUT_SECONDS="2",
               DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS=".2", PYTHONDONTWRITEBYTECODE="1")
    for index, cell in enumerate(cells):
        command = [sys.executable, "-B", "-m", "OSDI_Evaluation.shared_tensor.run",
                   "--output", str(root / cell["name"]), "--clients", str(cell["clients"]),
                   "--turns", "6", "--size", "512", "--kind", "mm", "--period", ".15",
                   "--idle-clients", str(cell["idle"]), "--idle-period", ".25", "--initial-idle", "3",
                   "--slo", "1", "--survivor-check", "--gpu-budget-mib", str(cell["budget"]),
                   "--arms", *orders[index % len(orders)]]
        if cell.get("private"):
            command.append("--private-weights")
        print("START", cell["name"], flush=True)
        with (root / (cell["name"] + ".log")).open("w") as stream:
            process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                returncode = process.wait(timeout=900)
            except BaseException:
                # Let the runner unwind its owned worker/fixture contexts first.
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
                raise
        (root / (cell["name"] + "_command.json")).write_text(json.dumps(dict(
            command=command, returncode=returncode), indent=2))
        rows = [r for r in reduce(root) if r["cell"] == cell["name"]]
        print("DONE", cell["name"], [(r["arm"], r["exact_completed"], r["failure_type"]) for r in rows], flush=True)
        # Capacity failures are outcomes; an invalid fixture is not a data point.
        if len(rows) != 3 or any(not r["pressure_held"] or not r["source_unchanged"] for r in rows):
            raise RuntimeError("invalid or incomplete acquisition; inspect retained cell")


if __name__ == "__main__":
    main()
