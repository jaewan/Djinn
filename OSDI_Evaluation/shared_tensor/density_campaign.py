"""Prospective fixed-memory client/state density campaign and reducer."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import sys

from OSDI_Evaluation.shared_tensor.cross_host_campaign import (
    client_command, quantile, server_command,
)
from OSDI_Evaluation.shared_tensor.run import freeze_source, source_manifest_sha256


SCHEMA = "djinn.shared-tensor-density-campaign/1"
SUMMARY_SCHEMA = "djinn.shared-tensor-density-summary/1"
MIB = 1024**2


def aggregate_median(values):
    """Return the conventional median across repeated acquisitions."""
    values = list(values)
    return statistics.median(values) if values else None


def cells():
    """Return the prospectively selected matrix, including its capacity controls."""
    result = []
    # Four active owners hold one shared immutable tensor and four private
    # tensors resident. Remaining owners retain private state in host memory.
    for size, label, counts in (
        (1024, "4m", (8, 32, 64)),
        (2048, "16m", (8, 32, 56, 64, 72)),
    ):
        for clients in counts:
            result.append(dict(
                name=f"state_{label}_n{clients}", clients=clients, turns=1,
                size=size, kind="inplace_add", period=0.0, stagger=.002,
                slo=60.0, timeout=600.0, rpc_timeout=120.0,
                session_bytes=64*MIB, worker_bytes=2*1024*MIB,
                host_bytes=1024*MIB, device="cuda:0", private_weights=False,
                idle_clients=clients-4, dormant_clients=clients-4,
                idle_period=.1, initial_idle=.5,
                survivor_check=True, survivor_count=1,
                sequential_admission=True,
                atomic_phase=False, gpu_budget_mib=1026, gpu_reserve_mib=64,
                lazy_vmu_text=True, profile=False, lease_seconds=120.0,
                lease_monitor_seconds=5.0,
            ))
    return result


def make_plan(source_manifest, repetitions=3, *, matrix=None,
              include_controls=True, design=None):
    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError("repetitions must be a positive integer")
    matrix = cells() if matrix is None else matrix
    acquisitions, sequence = [], 0
    for repeat in range(repetitions):
        for index, cell in enumerate(matrix):
            order = ("djinn", "central_tcp")
            if (repeat + index) % 2:
                order = tuple(reversed(order))
            for position, arm in enumerate(order):
                acquisitions.append(dict(
                    id=f"r{repeat:02d}_{cell['name']}_{arm}", sequence=sequence,
                    repeat=repeat, order_position=position,
                    workload=cell["name"], arm=arm, deployment="cross_host",
                    config={key: value for key, value in cell.items() if key != "name"},
                ))
                sequence += 1
    # Separate processes are a capacity/context-floor control. Their local pipe
    # latency is not compared with either cross-host arm.
    for size, label in (((1024, "4m"), (2048, "16m")) if include_controls else ()):
        for clients in (2, 3, 4):
            config = dict(
                clients=clients, turns=1, size=size, kind="inplace_add",
                period=0.0, stagger=.002, slo=60.0, timeout=240.0,
                rpc_timeout=120.0, session_bytes=64*MIB,
                worker_bytes=2*1024*MIB, host_bytes=1024*MIB,
                device="cuda:0", private_weights=False,
                idle_clients=clients-1, dormant_clients=clients-1,
                idle_period=.1, initial_idle=.5,
                survivor_check=False, survivor_count=0,
                sequential_admission=True,
                atomic_phase=False, gpu_budget_mib=1026, gpu_reserve_mib=64,
                lazy_vmu_text=True, profile=False, lease_seconds=120.0,
                lease_monitor_seconds=5.0,
            )
            acquisitions.append(dict(
                id=f"control_state_{label}_n{clients}_independent",
                sequence=sequence, repeat=0, order_position=None,
                workload=f"state_{label}_n{clients}", arm="independent",
                deployment="local_capacity_control", config=config,
            ))
            sequence += 1
    return dict(
        schema=SCHEMA, source_manifest_sha256=source_manifest,
        repetitions=repetitions, acquisitions=acquisitions,
        design=(design or dict(
            gpu_budget_mib=1026, gpu_reserve_mib=64, active_clients=4,
            admission="one owner at a time; park selected idle owner before next",
            primary_endpoint="exact full output and terminal placement",
            capacity_outcome="pass or classified memory/admission refusal",
            comparison=(
                "Djinn versus capable centralized executor is cross-host and paired; "
                "independent native processes are a local context-capacity control only"
            ),
        )),
    )


def _load_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan.get("schema") != SCHEMA:
        raise ValueError("density campaign schema mismatch")
    identifiers = [item["id"] for item in plan["acquisitions"]]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate acquisition identifier")
    return plan


def _item(plan, identifier):
    found = [item for item in plan["acquisitions"] if item["id"] == identifier]
    if len(found) != 1:
        raise ValueError(f"unknown acquisition: {identifier}")
    return found[0]


def _validate_source(plan_path, plan):
    source = Path(plan_path).resolve().parent / "source.json"
    expected = json.loads(source.read_text())
    root = Path(__file__).resolve().parents[2]
    bad = [name for name, digest in expected.items()
           if not (root/name).is_file()
           or hashlib.sha256((root/name).read_bytes()).hexdigest() != digest]
    if hashlib.sha256(source.read_bytes()).hexdigest() != plan["source_manifest_sha256"] or bad:
        raise RuntimeError(f"campaign source differs: {bad}")


def local_command(item, output):
    cfg = item["config"]
    command = [sys.executable, "-B", "-m", "OSDI_Evaluation.shared_tensor.run",
               "--output", str(output), "--arms", "independent"]
    flags = (
        ("--clients", "clients"), ("--turns", "turns"), ("--size", "size"),
        ("--kind", "kind"), ("--period", "period"), ("--stagger", "stagger"),
        ("--slo", "slo"), ("--timeout", "timeout"),
        ("--rpc-timeout", "rpc_timeout"), ("--session-bytes", "session_bytes"),
        ("--worker-bytes", "worker_bytes"), ("--host-bytes", "host_bytes"),
        ("--device", "device"), ("--private-weights", "private_weights"),
        ("--idle-clients", "idle_clients"),
        ("--dormant-clients", "dormant_clients"),
        ("--idle-period", "idle_period"),
        ("--initial-idle", "initial_idle"), ("--survivor-check", "survivor_check"),
        ("--survivor-count", "survivor_count"),
        ("--sequential-admission", "sequential_admission"),
        ("--atomic-phase", "atomic_phase"),
        ("--idle-atomic-phase", "idle_atomic_phase"),
        ("--gpu-budget-mib", "gpu_budget_mib"),
        ("--gpu-reserve-mib", "gpu_reserve_mib"),
        ("--lazy-vmu-text", "lazy_vmu_text"), ("--profile", "profile"),
        ("--matched-onboarding", "matched_onboarding"),
        ("--shared-capability-onboarding", "shared_capability_onboarding"),
        ("--lease-seconds", "lease_seconds"),
        ("--lease-monitor-seconds", "lease_monitor_seconds"),
    )
    for flag, key in flags:
        if key not in cfg:
            continue
        value = cfg[key]
        if isinstance(value, bool):
            if value:
                command.append(flag)
        else:
            command.extend((flag, str(value)))
    return command


CAPACITY_TERMS = (
    "out of memory", "outofmemory", "resource_exhausted", "resource exhausted",
    "quota_exceeded", "quota exceeded", "admission refused", "capacity refused",
    "host memory", "host_payload_limit", "native pinned host quota",
    "cuda_error_out_of_memory", "cublas_status_alloc_failed",
)

LEASE_TERMS = (
    "remote lease renewal is uncertain or invalid",
    "lease renewal refused",
    "session is closed or expired",
)


def classify_outcome(passed, failure_text):
    if passed:
        return "pass"
    lowered = failure_text.lower()
    if any(term in lowered for term in LEASE_TERMS):
        return "lease_failure"
    if any(term in lowered for term in CAPACITY_TERMS):
        return "capacity_refusal"
    return "unclassified_failure"


def _failure_text(base, report):
    # Classify the observed failure, not configuration vocabulary.  Scanning
    # every JSON file made a lease failure look like a capacity refusal merely
    # because worker_config.json named its host_payload_limit setting.
    chunks = [json.dumps(report, sort_keys=True)]
    for path in base.rglob("*.stderr"):
        if path.stat().st_size <= 4*MIB:
            chunks.append(path.read_text(errors="replace"))
    return "\n".join(chunks).lower()


def _manifest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def reduce_campaign(plan_path, root, output):
    plan, root, output = _load_plan(plan_path), Path(root), Path(output)
    expected_source = plan["source_manifest_sha256"]
    rows, problems = [], []
    for item in plan["acquisitions"]:
        base = root/item["id"]
        client = base/"client"
        report_path = client/item["arm"]/"report.json"
        if not report_path.exists():
            startup = client/item["arm"]/"startup_failure.json"
            report_path = startup if startup.exists() else report_path
        required = [client/"status.json", client/"plan.json", client/"source.json",
                    report_path]
        server = base/"server"
        if item["deployment"] == "cross_host":
            required += [server/"status.json", server/"source.json",
                         server/("worker_config.json" if item["arm"] == "djinn"
                                else "server_config.json"),
                         server/"pressure_initial.json", server/"pressure.json"]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            problems.append(dict(acquisition=item["id"], missing=missing))
            continue
        report = json.loads(report_path.read_text())
        client_status = json.loads((client/"status.json").read_text())
        client_plan = json.loads((client/"plan.json").read_text())
        passed = report.get("passed") is True
        text = _failure_text(base, report)
        outcome = classify_outcome(passed, text)
        valid = (client_status.get("source_unchanged") is True
                 and client_plan.get("config") == item["config"]
                 and client_plan.get("arms") == [item["arm"]]
                 and _manifest(client/"source.json") == expected_source
                 and outcome != "unclassified_failure")
        pressure = {}
        if item["deployment"] == "cross_host":
            server_status = json.loads((server/"status.json").read_text())
            config_path = server/("worker_config.json" if item["arm"] == "djinn"
                                  else "server_config.json")
            server_config = json.loads(config_path.read_text())
            pressure = json.loads((server/"pressure.json").read_text())
            valid = (valid and server_status.get("ready") is True
                     and server_status.get("source_unchanged") is True
                     and _manifest(server/"source.json") == expected_source
                     and server_config.get("source_manifest_sha256") == expected_source
                     and pressure.get("ballast_held") is True)
            if passed and item["arm"] == "central_tcp":
                valid = valid and server_status.get("completed") is True
        else:
            pressure_path = client/item["arm"]/"pressure.json"
            pressure = json.loads(pressure_path.read_text()) if pressure_path.exists() else {}
            valid = valid and pressure.get("ballast_held") is True
        summary = report.get("summary", {})
        row = dict(
            acquisition=item["id"], workload=item["workload"], arm=item["arm"],
            deployment=item["deployment"], repeat=item["repeat"],
            clients=item["config"]["clients"], size=item["config"]["size"],
            tensor_bytes=item["config"]["size"]**2*4,
            active_clients=item["config"]["clients"]-item["config"]["idle_clients"],
            participating_clients=(item["config"]["clients"]
                                   - item["config"].get("dormant_clients", 0)),
            diagnostic=bool(item.get("diagnostic", False)),
            outcome=outcome, valid=valid,
            calibrated_free_bytes=pressure.get("calibrated_free_bytes"),
            minimum_sampled_free_bytes=pressure.get("min_sampled_free_bytes"),
            **summary,
        )
        ready_events = [event for event in report.get("events", [])
                        if event.get("event") == "ready"
                        and type(event.get("onboarding")) is dict]
        onboarding = [event["onboarding"] for event in ready_events]
        durations = [value.get("total_seconds") for value in onboarding
                     if type(value.get("total_seconds")) in (int, float)]
        row.update(
            onboarding_clients=len(onboarding),
            onboarding_total_seconds=sum(durations) if durations else None,
            onboarding_p50_seconds=quantile(durations, .5),
            onboarding_p99_seconds=quantile(durations, .99),
            onboarding_bytes_sent=sum(value.get("bytes_sent", 0) for value in onboarding)
                                  if len(onboarding) == item["config"]["clients"] else None,
            onboarding_bytes_received=sum(value.get("bytes_received", 0) for value in onboarding)
                                      if len(onboarding) == item["config"]["clients"] else None,
            onboarding_logical_tensor_bytes=sum(
                value.get("logical_tensor_bytes", 0) for value in onboarding
            ) if len(onboarding) == item["config"]["clients"] else None,
        )
        rss_path = server/"rss.json"
        if rss_path.exists():
            rss = json.loads(rss_path.read_text())
            row["server_peak_rss_bytes"] = rss.get("peak_rss_bytes")
            row["server_minimum_host_available_bytes"] = rss.get(
                "minimum_host_available_bytes"
            )
        rows.append(row)
        if not valid:
            problems.append(dict(acquisition=item["id"], outcome=outcome,
                                 report_passed=passed, invalid=True))

    aggregates = []
    remote = [row for row in rows if row["deployment"] == "cross_host"
              and row["valid"] and not row["diagnostic"]]
    keys = sorted({(row["workload"], row["arm"]) for row in remote})
    for workload, arm in keys:
        selected = [row for row in remote
                    if row["workload"] == workload and row["arm"] == arm]
        if len(selected) != plan["repetitions"]:
            problems.append(dict(workload=workload, arm=arm,
                                 repetitions=len(selected), expected=plan["repetitions"]))
        successes = [row for row in selected if row["outcome"] == "pass"]
        aggregates.append(dict(
            workload=workload, arm=arm, clients=selected[0]["clients"],
            tensor_bytes=selected[0]["tensor_bytes"], repetitions=len(selected),
            passes=len(successes), capacity_refusals=sum(
                row["outcome"] == "capacity_refusal" for row in selected),
            lease_failures=sum(
                row["outcome"] == "lease_failure" for row in selected),
            exact_completed=sum(row.get("exact_completed", 0) for row in selected),
            offered=sum(row.get("offered", 0) for row in selected),
            p99_median_seconds=aggregate_median(
                [row["p99_seconds"] for row in successes
                 if row.get("p99_seconds") is not None]),
            onboarding_total_median_seconds=aggregate_median(
                [row["onboarding_total_seconds"] for row in successes
                 if row.get("onboarding_total_seconds") is not None]),
            onboarding_bytes_sent_median=aggregate_median(
                [row["onboarding_bytes_sent"] for row in successes
                 if row.get("onboarding_bytes_sent") is not None]),
            server_peak_rss_median_bytes=aggregate_median(
                [row["server_peak_rss_bytes"] for row in successes
                 if row.get("server_peak_rss_bytes") is not None]),
            minimum_free_bytes=min(
                (row["minimum_sampled_free_bytes"] for row in selected
                 if row["minimum_sampled_free_bytes"] is not None), default=None),
        ))
    output.mkdir(parents=True, exist_ok=True)
    result = dict(schema=SUMMARY_SCHEMA, complete=not problems, problems=problems,
                  source_manifest_sha256=expected_source, rows=rows,
                  aggregate=aggregates)
    (output/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    lines = [
        "| State | Clients | Arm | Passes | Capacity refusals | Lease failures | Exact/offered | median p99 | minimum free |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        latency = ("—" if row["p99_median_seconds"] is None
                   else f'{row["p99_median_seconds"]:.3f} s')
        free = ("—" if row["minimum_free_bytes"] is None
                else f'{row["minimum_free_bytes"]/MIB:.1f} MiB')
        lines.append(
            f'| {row["tensor_bytes"]/MIB:.0f} MiB | {row["clients"]} | {row["arm"]} | '
            f'{row["passes"]}/{row["repetitions"]} | {row["capacity_refusals"]} | '
            f'{row["lease_failures"]} | {row["exact_completed"]}/{row["offered"]} | '
            f'{latency} | {free} |'
        )
    controls = [row for row in rows if row["deployment"] == "local_capacity_control"]
    if controls:
        lines += ["", "Independent native processes are a local capacity control; their latency is not comparable.", "",
                  "| State | Clients | Outcome | Exact/offered |", "|---:|---:|---|---:|"]
        for row in controls:
            lines.append(f'| {row["tensor_bytes"]/MIB:.0f} MiB | {row["clients"]} | '
                         f'{row["outcome"]} | {row.get("exact_completed", 0)}/{row.get("offered", 0)} |')
    (output/"TABLE.md").write_text("\n".join(lines)+"\n")
    if problems:
        raise RuntimeError(f"density reduction has invalid acquisitions: {output/'summary.json'}")
    return result


def write_runbook(plan, plan_path, output):
    lines = ["# Fixed-memory density campaign", "",
             f"Source manifest: `{plan['source_manifest_sha256']}`", "",
             "Cross-host cells compare Djinn and the centralized TCP control. Independent controls run on the A40 host and are capacity-only.", "",
             "| Sequence | Acquisition | Deployment | Arm |", "|---:|---|---|---|"]
    for item in plan["acquisitions"]:
        lines.append(f'| {item["sequence"]} | `{item["id"]}` | {item["deployment"]} | {item["arm"]} |')
    lines += ["", "Commands:", "", "```bash",
              f"python -m OSDI_Evaluation.shared_tensor.density_campaign server --plan {shlex.quote(str(plan_path))} --acquisition ID --output SERVER --host 127.0.0.1 --port PORT",
              f"python -m OSDI_Evaluation.shared_tensor.density_campaign client --plan {shlex.quote(str(plan_path))} --acquisition ID --output CLIENT --address HOST:PORT --ready-json READY",
              f"python -m OSDI_Evaluation.shared_tensor.density_campaign local --plan {shlex.quote(str(plan_path))} --acquisition ID --output CLIENT",
              f"python -m OSDI_Evaluation.shared_tensor.density_campaign reduce --plan {shlex.quote(str(plan_path))} --root ROOT --output REDUCED", "```", ""]
    Path(output).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    create = subs.add_parser("create")
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--repetitions", type=int, default=3)
    for name in ("server", "client", "local"):
        sub = subs.add_parser(name)
        sub.add_argument("--plan", type=Path, required=True)
        sub.add_argument("--acquisition", required=True)
        sub.add_argument("--output", type=Path, required=True)
        if name == "server":
            sub.add_argument("--host", default="127.0.0.1")
            sub.add_argument("--port", type=int, required=True)
        if name == "client":
            sub.add_argument("--address", required=True)
            sub.add_argument("--ready-json", type=Path, required=True)
    reduce = subs.add_parser("reduce")
    reduce.add_argument("--plan", type=Path, required=True)
    reduce.add_argument("--root", type=Path, required=True)
    reduce.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "create":
        args.output.mkdir(parents=True, exist_ok=False)
        root = Path(__file__).resolve().parents[2]
        freeze_source(root, args.output)
        manifest = source_manifest_sha256(args.output)
        plan = make_plan(manifest, args.repetitions)
        path = args.output/"campaign.json"
        path.write_text(json.dumps(plan, indent=2)+"\n")
        (args.output/"campaign.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest()+"\n")
        write_runbook(plan, path, args.output/"RUNBOOK.md")
        print(json.dumps(dict(plan=str(path), manifest=manifest,
                              acquisitions=len(plan["acquisitions"]))))
        return
    plan = _load_plan(args.plan)
    if args.command in {"server", "client", "local"}:
        _validate_source(args.plan, plan)
        item = _item(plan, args.acquisition)
        if args.command == "local":
            if item["deployment"] != "local_capacity_control":
                raise ValueError("local requires a capacity-control acquisition")
            command = local_command(item, args.output)
        else:
            if item["deployment"] != "cross_host":
                raise ValueError("server/client require a cross-host acquisition")
            if args.command == "server":
                command = server_command(item, args.output, args.host, args.port)
            else:
                ready = json.loads(args.ready_json.read_text().splitlines()[0])
                if ready.get("source_manifest_sha256") != plan["source_manifest_sha256"]:
                    raise RuntimeError("server ready record differs from frozen source")
                command = client_command(item, args.output, args.address, ready)
        print(json.dumps(dict(exec=command)), file=sys.stderr, flush=True)
        os.execvpe(command[0], command, dict(
            os.environ, PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        ))
    result = reduce_campaign(args.plan, args.root, args.output)
    print(json.dumps(dict(complete=result["complete"], rows=len(result["rows"]))))


if __name__ == "__main__":
    main()
