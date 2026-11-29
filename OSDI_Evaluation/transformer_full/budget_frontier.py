"""One prospectively specified budget-policy frontier; no adaptive tuning loop."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

from .audit_qualification import audit_campaign
from .qualify import PYTHON, ROOT, seal, verify, write_json


BATCHES = (6, 12, 144)
TEMPORARY_BYTES = 512 * 1024**2
TARGETS = dict(warm_ratio_max=1.25, throughput_ratio_min=0.8, lifecycle_ratio_max=1.5)


def paired_cells(report, arm, count, batch):
    cells = [cell for cell in report["cells"]
             if cell.get("arm") == arm and cell.get("clients") == count]
    names = [f"r{repeat}-n{count}-{arm}" for repeat in range(2)]
    if (report.get("passed") is not True or len(cells) != 2
            or {cell.get("cell") for cell in cells} != set(names)
            or any(cell.get("passed") is not True or cell.get("batch_heads") != batch for cell in cells)):
        raise ValueError("comparison contains failed, duplicate, missing or changed cells")
    by_name = {cell["cell"]:cell for cell in cells}
    return [by_name[name] for name in names]


def select_batches(campaigns):
    """Use all repeats; a failed or missing cell never becomes a fast point."""
    if set(campaigns) != set(BATCHES):
        raise ValueError("frontier batch matrix is incomplete")
    choices = {}
    for arm in ("djinn", "central"):
        points = []
        for batch in BATCHES:
            report = campaigns[batch]
            cells = paired_cells(report, arm, 1, batch)
            points.append((statistics.mean(cell["median_ms"] for cell in cells), batch))
        choices[arm] = min(points)[1]
    return choices


def evaluate(campaigns, selected, choices):
    if choices != select_batches(campaigns):
        raise ValueError("selected batch differs from predeclared rule")
    if selected.get("passed") is not True:
        raise ValueError("selected-batch acquisition failed")
    results = []
    for count in (1, 2, 4):
        arms = {}
        for arm in ("djinn", "central"):
            source = campaigns[choices[arm]] if count == 1 else selected
            cells = paired_cells(source, arm, count, choices[arm])
            arms[arm] = dict(batch_heads=choices[arm],
                median_ms=statistics.mean(cell["median_ms"] for cell in cells),
                medians_ms=[cell["median_ms"] for cell in cells],
                turns_per_second=statistics.mean(cell["useful_turns_per_second"] for cell in cells),
                lifecycle_ms=statistics.mean(cell["lifecycle_to_last_close_ms"] for cell in cells))
        djinn, central = arms["djinn"], arms["central"]
        warm = djinn["median_ms"] / central["median_ms"]
        throughput = djinn["turns_per_second"] / central["turns_per_second"]
        life = djinn["lifecycle_ms"] / central["lifecycle_ms"]
        results.append(dict(clients=count, arms=arms, warm_ratio=warm,
            per_order_warm_ratios=[left/right for left,right in zip(djinn["medians_ms"],central["medians_ms"])],
            throughput_ratio=throughput, lifecycle_ratio=life,
            warm_target_pass=warm <= TARGETS["warm_ratio_max"],
            throughput_target_pass=(throughput >= TARGETS["throughput_ratio_min"] if count > 1 else None),
            lifecycle_target_pass=life <= TARGETS["lifecycle_ratio_max"]))
    return dict(targets=TARGETS, selected_batches=choices, comparisons=results,
                safety_pass=True,
                all_engineering_targets_pass=all(row["warm_target_pass"] and row["lifecycle_target_pass"]
                    and row["throughput_target_pass"] is not False for row in results),
                application_benefit_established=False,
                scope="Provisional engineering targets; 16-turn sessions; best tested batching, not global optimum or deployment SLO")


def acquire(output, counts, batch, central_batch):
    command = [PYTHON, "-B", "-m", "OSDI_Evaluation.transformer_full.qualify", "campaign",
               "--output", str(output), "--counts", *map(str, counts), "--iterations", "16",
               "--repeats", "2", "--gpu-budget-mib", "2048", "--batch-heads", str(batch),
               "--central-batch-heads", str(central_batch),
               "--region-temporary-bytes", str(TEMPORARY_BYTES)]
    write_json(output.with_suffix(".command.json"), dict(command=command))
    with output.with_suffix(".log").open("w") as log:
        process = subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)),
                                 stdout=log, stderr=subprocess.STDOUT)
    report = audit_campaign(output)
    write_json(output / "AUDIT.json", report)
    if process.returncode or not report["passed"]:
        raise RuntimeError(f"failed acquisition: {output}; preserve logs and incomplete matrix")
    return report


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    manifest = seal(output)
    protocol = ROOT / "docs/REGION_BUDGET_EXPERIMENT_20260922.md"
    protocol_bytes = protocol.read_bytes()
    (output / "PROTOCOL.md").write_bytes(protocol_bytes)
    write_json(output / "STUDY.json", dict(
        batches=BATCHES, frontier_counts=[1], selected_counts=[2,4],
        repeats=2, turns_per_client=16, temporary_bytes=TEMPORARY_BYTES,
        gpu_budget_mib=2048, common_reserve_mib=64,
        targets=TARGETS, selection="mean of two per-cell medians; smallest batch breaks ties",
        protocol_sha256=hashlib.sha256(protocol_bytes).hexdigest(),
        application_gate="independent; no positive claim follows from passing engineering targets",
    ))
    try:
        campaigns = {}
        for batch in BATCHES:
            verify(manifest)
            campaigns[batch] = acquire(output / f"n1_b{batch}", [1], batch, batch)
            verify(manifest)
        choices = select_batches(campaigns)
        write_json(output / "SELECTION.json", choices)
        selected = acquire(output / "selected_n2_n4", [2,4], choices["djinn"], choices["central"])
        verify(manifest)
        write_json(output / "DECISION.json", evaluate(campaigns, selected, choices))
    except BaseException as error:
        write_json(output / "FAILED.json", dict(error=repr(error), scope="study incomplete; no engineering pass"))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output.resolve())


if __name__ == "__main__":
    main()
