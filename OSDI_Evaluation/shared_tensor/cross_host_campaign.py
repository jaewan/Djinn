"""Frozen split-host campaign, launch wrappers, and auditable reduction."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sys

from OSDI_Evaluation.shared_tensor.reduce_profile import reduce_profiles
from OSDI_Evaluation.shared_tensor.run import freeze_source, source_manifest_sha256


SCHEMA = "djinn.shared-tensor-cross-host-campaign/1"


def workloads():
    mib = 1024**2
    common = dict(
        clients=8, device="cuda:0", private_weights=False, stagger=0.0,
        timeout=180, rpc_timeout=60, idle_clients=0, idle_period=.5,
        initial_idle=1.0, survivor_check=False, sequential_admission=False,
        atomic_phase=False, gpu_budget_mib=0, gpu_reserve_mib=64,
        lazy_vmu_text=True, profile=False,
        lease_seconds=30.0, lease_monitor_seconds=5.0,
        dormant_clients=0, survivor_count=0, idle_atomic_phase=False,
        retain_phase=False,
        matched_onboarding=False, shared_capability_onboarding=False,
        deployment_profile="managed-tensor-v1",
    )
    return [
        dict(common, name="fine_16k", turns=16, size=64, kind="elementwise",
             period=0.0, slo=2.0, session_bytes=16*mib,
             worker_bytes=64*mib, host_bytes=64*mib),
        dict(common, name="compute_4m", turns=8, size=1024, kind="mm",
             period=0.0, slo=5.0, session_bytes=64*mib,
             worker_bytes=512*mib, host_bytes=512*mib),
        dict(common, name="compute_16m", turns=4, size=2048, kind="mm",
             # x, w, mm, bias-add, and relu are simultaneously live until the
             # grouped result is materialized; 5 * 16 MiB exceeds 64 MiB.
             period=0.0, slo=5.0, session_bytes=128*mib,
             # Concurrent group admission can reserve each client's x plus
             # three intermediates before serialized execution drains them.
             worker_bytes=768*mib, host_bytes=512*mib),
        dict(common, name="mixed_16m", turns=4, size=2048, kind="inplace_add",
             period=.05, stagger=.02, slo=5.0, session_bytes=64*mib,
             worker_bytes=512*mib, host_bytes=512*mib, idle_clients=4,
             idle_period=.3, survivor_check=True),
        dict(common, name="mixed_16m_pressure", turns=4, size=2048,
             kind="inplace_add", period=.05, stagger=.02, slo=5.0,
             session_bytes=64*mib, worker_bytes=512*mib,
             host_bytes=512*mib, idle_clients=4, idle_period=.3,
             survivor_check=True, gpu_budget_mib=1026),
    ]


def make_plan(source_manifest, repetitions=5):
    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError("repetitions must be a positive integer")
    cells = workloads()
    acquisitions = []
    sequence = 0
    for repeat in range(repetitions):
        for index, cell in enumerate(cells):
            order = ("djinn", "central_tcp")
            if (repeat + index) % 2:
                order = tuple(reversed(order))
            for position, arm in enumerate(order):
                acquisitions.append(dict(
                    id=f"r{repeat:02d}_{cell['name']}_{arm}", sequence=sequence,
                    repeat=repeat, order_position=position, workload=cell["name"],
                    arm=arm, diagnostic=False,
                    config={key: value for key, value in cell.items() if key != "name"},
                ))
                sequence += 1
    by_name = {cell["name"]: cell for cell in cells}
    for name in ("fine_16k", "compute_16m", "mixed_16m_pressure"):
        cell = dict(by_name[name], profile=True)
        acquisitions.append(dict(
            id=f"diagnostic_{name}_djinn", sequence=sequence, repeat=None,
            order_position=None, workload=name, arm="djinn", diagnostic=True,
            config={key: value for key, value in cell.items() if key != "name"},
        ))
        sequence += 1
    return dict(
        schema=SCHEMA, source_manifest_sha256=source_manifest,
        repetitions=repetitions, workload_order=[cell["name"] for cell in cells],
        primary_arms=["djinn", "central_tcp"], acquisitions=acquisitions,
        endpoints=dict(
            primary="client dispatch through cleanup and terminal placement",
            output_receipt="full output receipt from intended arrival (secondary)",
            lifecycle="cleanup and terminal placement from intended arrival",
            client_dispatch_lag="dispatch minus intended arrival; not worker queue time",
            client_rpc="response receipt minus dispatch; not worker service time",
            traffic="framed application bytes during measured interval",
        ),
        interpretation=dict(
            fine="negative boundary-cost control",
            compute="locate useful execution-region scale",
            mixed="state sharing, parking, and survivor semantics",
            pressure="common server-owned physical VRAM envelope",
            profile="separate diagnostic acquisition; never primary latency",
        ),
        required_external_records=[
            "bidirectional iperf3", "RTT", "NIC/offload configuration",
            "CPU model and governor", "GPU model/driver", "both network.json files",
        ],
        post_primary_faults=dict(
            automated_modes=["orphan_expiry", "ambiguous_group", "slow_consumer"],
            operator_mode="worker_shutdown",
            lease_seconds=2, expected_max_bytes=64 * 1024**2,
            require_delivery=True, delay_seconds=3, receipt_timeout_seconds=30,
            control_timeout_seconds=2, teardown_timeout_seconds=10,
            interpretation="exact slow-consumer receipt, correctness and independent control-plane liveness; exclude from latency aggregates",
            worker_shutdown="run separately; terminate the owned worker after the client prints READY_FOR_WORKER_SHUTDOWN",
        ),
    )


def _require_delivery(plan):
    """Validate fixed strict timings without changing legacy plan semantics."""
    policy = plan.get("post_primary_faults", {})
    strict = policy.get("require_delivery", False)
    if type(strict) is not bool:
        raise ValueError("require_delivery must be boolean")
    if strict:
        for field, fixed in (("delay_seconds", 3), ("receipt_timeout_seconds", 30),
                             ("control_timeout_seconds", 2), ("teardown_timeout_seconds", 10)):
            value = policy.get(field, fixed)
            if type(value) not in (int, float) or value != fixed:
                raise ValueError(f"strict delivery requires {field}={fixed}")
    return strict


def fault_command(plan, output, address):
    """Make the frozen campaign's receipt policy explicit, including old plans."""
    policy = plan.get("post_primary_faults", {})
    strict = _require_delivery(plan)
    command = [sys.executable, "-B", "-m", "OSDI_Evaluation.shared_tensor.cross_host_faults",
               "--output", str(output), "--address", address,
               "--worker-source-sha256", plan["source_manifest_sha256"],
               "--expected-profile", "managed-tensor-v1",
               "--expected-max-bytes", str(policy["expected_max_bytes"]),
               "--lease-seconds", str(policy["lease_seconds"]),
               "--delay-seconds", str(policy.get("delay_seconds", 3)),
               "--require-delivery" if strict else "--no-require-delivery",
               "--modes", *policy["automated_modes"]]
    return command


def _load_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan.get("schema") != SCHEMA:
        raise ValueError("cross-host campaign schema mismatch")
    _require_delivery(plan)
    identifiers = [item["id"] for item in plan["acquisitions"]]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate acquisition identifier")
    return plan


def _acquisition(plan, identifier):
    matches = [item for item in plan["acquisitions"] if item["id"] == identifier]
    if len(matches) != 1:
        raise ValueError(f"unknown acquisition: {identifier}")
    return matches[0]


def _validate_current_source(plan_path, plan):
    source = Path(plan_path).resolve().parent / "source.json"
    expected = json.loads(source.read_text())
    root = Path(__file__).resolve().parents[2]
    mismatches = [name for name, digest in expected.items()
                  if not (root / name).is_file()
                  or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]
    manifest = hashlib.sha256(source.read_bytes()).hexdigest()
    if manifest != plan["source_manifest_sha256"] or mismatches:
        raise RuntimeError(f"campaign source differs: manifest={manifest}, files={mismatches}")


def _flag(command, name, value):
    if isinstance(value, bool):
        if value:
            command.append(name)
    else:
        command.extend((name, str(value)))


def server_command(item, output, host, port):
    cfg = item["config"]
    if item["arm"] == "djinn":
        command = [sys.executable, "-B", "-m", "OSDI_Evaluation.shared_tensor.serve",
                   "--output", str(output), "--host", host, "--port", str(port)]
        for flag, key in (("--session-bytes", "session_bytes"),
                          ("--worker-bytes", "worker_bytes"),
                          ("--host-bytes", "host_bytes"),
                          ("--gpu-budget-mib", "gpu_budget_mib"),
                          ("--gpu-reserve-mib", "gpu_reserve_mib"),
                          ("--lazy-vmu-text", "lazy_vmu_text"),
                          ("--profile", "profile"),
                          ("--lease-seconds", "lease_seconds"),
                          ("--lease-monitor-seconds", "lease_monitor_seconds")):
            _flag(command, flag, cfg[key])
        return command
    command = [sys.executable, "-B", "-m", "OSDI_Evaluation.shared_tensor.central_serve",
               "--output", str(output), "--host", host, "--port", str(port)]
    for flag, key in (("--clients", "clients"), ("--size", "size"),
                      ("--kind", "kind"), ("--device", "device"),
                      ("--host-bytes", "host_bytes"),
                      ("--private-weights", "private_weights"),
                      ("--matched-onboarding", "matched_onboarding"),
                      ("--shared-capability-onboarding", "shared_capability_onboarding"),
                      ("--gpu-budget-mib", "gpu_budget_mib"),
                      ("--gpu-reserve-mib", "gpu_reserve_mib")):
        if key in cfg:
            _flag(command, flag, cfg[key])
    return command


def client_command(item, output, address, ready):
    cfg = item["config"]
    command = [sys.executable, "-B", "-m", "OSDI_Evaluation.shared_tensor.run",
               "--output", str(output), "--arms", item["arm"]]
    for flag, key in (
        ("--clients", "clients"), ("--turns", "turns"), ("--size", "size"),
        ("--kind", "kind"), ("--period", "period"), ("--stagger", "stagger"),
        ("--slo", "slo"), ("--timeout", "timeout"),
        ("--rpc-timeout", "rpc_timeout"), ("--session-bytes", "session_bytes"),
        ("--worker-bytes", "worker_bytes"), ("--host-bytes", "host_bytes"),
        ("--device", "device"), ("--private-weights", "private_weights"),
        ("--idle-clients", "idle_clients"), ("--idle-period", "idle_period"),
        ("--dormant-clients", "dormant_clients"),
        ("--initial-idle", "initial_idle"), ("--survivor-check", "survivor_check"),
        ("--survivor-count", "survivor_count"),
        ("--sequential-admission", "sequential_admission"),
        ("--atomic-phase", "atomic_phase"),
        ("--idle-atomic-phase", "idle_atomic_phase"),
        ("--retain-phase", "retain_phase"),
        ("--gpu-budget-mib", "gpu_budget_mib"),
        ("--gpu-reserve-mib", "gpu_reserve_mib"),
        ("--lazy-vmu-text", "lazy_vmu_text"), ("--profile", "profile"),
        ("--matched-onboarding", "matched_onboarding"),
        ("--shared-capability-onboarding", "shared_capability_onboarding"),
        ("--lease-seconds", "lease_seconds"),
        ("--lease-monitor-seconds", "lease_monitor_seconds"),
        ("--deployment-profile", "deployment_profile"),
    ):
        if key in cfg:
            _flag(command, flag, cfg[key])
    command.extend(("--worker-source-sha256", ready["source_manifest_sha256"]))
    if item["arm"] == "djinn":
        command.extend(("--djinn-address", address,
                        "--worker-contract-sha256", ready["contract_sha256"]))
    else:
        command.extend(("--central-address", address,
                        "--central-contract-sha256", ready["contract_sha256"]))
    return command


def quantile(values, fraction):
    values = sorted(values)
    return values[max(0, math.ceil(fraction * len(values)) - 1)] if values else None


def reduce_campaign(plan_path, root, output, *, allow_incomplete=False):
    plan = _load_plan(plan_path)
    root, output = Path(root), Path(output)
    rows, problems = [], []
    expected_source = plan["source_manifest_sha256"]
    for item in plan["acquisitions"]:
        base = root / item["id"]
        client, server = base / "client", base / "server"
        actual_arm = "djinn" if item["arm"] == "djinn" else "central_tcp"
        report_path = client / actual_arm / "report.json"
        server_config_path = server / ("worker_config.json" if item["arm"] == "djinn"
                                       else "server_config.json")
        required = [client / "status.json", server / "status.json", report_path,
                    client / "plan.json", server_config_path,
                    client / "source.json", server / "source.json",
                    client / "network.json", server / "network.json"]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            problems.append(dict(acquisition=item["id"], missing=missing))
            continue
        client_status = json.loads((client / "status.json").read_text())
        server_status = json.loads((server / "status.json").read_text())
        report = json.loads(report_path.read_text())
        client_plan = json.loads((client / "plan.json").read_text())
        server_config = json.loads(server_config_path.read_text())
        manifests = [hashlib.sha256((side / "source.json").read_bytes()).hexdigest()
                     for side in (client, server)]
        valid = (client_status.get("passed") is True
                 and client_status.get("source_unchanged") is True
                 and server_status.get("ready") is True
                 and server_status.get("source_unchanged") is True
                 and report.get("passed") is True
                 and client_plan.get("config") == item["config"]
                 and client_plan.get("arms") == [item["arm"]]
                 and server_config.get("source_manifest_sha256") == expected_source
                 and client_plan.get("deployment", {}).get("contract_sha256")
                     == server_config.get("contract_sha256")
                 and manifests == [expected_source, expected_source])
        if item["arm"] == "central_tcp":
            valid = valid and server_status.get("completed") is True
        if item["config"]["gpu_budget_mib"]:
            for name in ("pressure_initial.json", "pressure.json"):
                if not (server / name).exists():
                    problems.append(dict(acquisition=item["id"], missing=[str(server / name)]))
                    valid = False
        summary = report["summary"]
        rows.append(dict(
            acquisition=item["id"], workload=item["workload"],
            arm=("djinn_retain" if item["arm"] == "djinn" and item["config"].get("retain_phase")
                 else item["arm"]),
            protocol_arm=item["arm"],
            repeat=item["repeat"], sequence=item["sequence"],
            diagnostic=item["diagnostic"], valid=valid, **summary,
        ))
        if not valid:
            problems.append(dict(acquisition=item["id"], invalid_status=True,
                                 client_status=client_status, server_status=server_status,
                                 manifests=manifests, report_passed=report.get("passed")))
        if item["diagnostic"] and valid:
            profile = reduce_profiles([client / actual_arm / "profile", server / "profile"])
            expected_rpcs = sum(profile["component_events"].values()) // 3
            if (set(profile["component_events"]) != {"client", "supervisor", "worker"}
                    or expected_rpcs <= 0 or profile["incomplete_requests"]
                    or profile["complete_requests"] != expected_rpcs):
                problems.append(dict(acquisition=item["id"], incomplete_profile=True))
            profile_dir = output / "profiles"
            profile_dir.mkdir(parents=True, exist_ok=True)
            (profile_dir / f"{item['id']}.json").write_text(json.dumps(profile, indent=2)+"\n")

    primary = [row for row in rows if not row["diagnostic"] and row["valid"]]
    aggregate = []
    for key in sorted({(row["workload"], row["arm"]) for row in primary}):
        selected = [row for row in primary if (row["workload"], row["arm"]) == key]
        expected = plan["repetitions"]
        if len(selected) != expected:
            problems.append(dict(workload=key[0], arm=key[1],
                                 valid_repetitions=len(selected), expected=expected))
        aggregate.append(dict(
            workload=key[0], arm=key[1], repetitions=len(selected),
            offered=sum(row["offered"] for row in selected),
            exact_completed=sum(row["exact_completed"] for row in selected),
            slo_completed=sum(row["slo_completed"] for row in selected),
            phase_recorded=sum(row.get("phase_recorded", 0) for row in selected),
            phase_slo_completed=sum(row.get("phase_slo_completed", 0) for row in selected),
            minimum_client_exact=min(
                (value for row in selected for value in row.get("per_client", [])),
                default=None),
            minimum_client_slo=min(
                (value for row in selected for value in row.get("per_client_slo", [])),
                default=None),
            maximum_client_p99_seconds=max(
                (value for row in selected
                 for value in row.get("per_client_p99_seconds", [])
                 if value is not None), default=None),
            run_response_p50_median_seconds=quantile(
                [row["p50_seconds"] for row in selected if row["p50_seconds"] is not None], .5),
            run_response_p99_median_seconds=quantile(
                [row["p99_seconds"] for row in selected if row["p99_seconds"] is not None], .5),
            run_response_p99_min_seconds=min(
                (row["p99_seconds"] for row in selected if row["p99_seconds"] is not None),
                default=None),
            run_response_p99_max_seconds=max(
                (row["p99_seconds"] for row in selected if row["p99_seconds"] is not None),
                default=None),
            run_client_rpc_p50_median_seconds=quantile([
                row["client_observed_rpc_p50_seconds"] for row in selected
                if row.get("client_observed_rpc_p50_seconds") is not None], .5),
            run_complete_turn_p50_median_seconds=quantile([
                row["client_complete_turn_p50_seconds"] for row in selected
                if row.get("client_complete_turn_p50_seconds") is not None], .5),
            run_complete_turn_p50_min_seconds=min([
                row["client_complete_turn_p50_seconds"] for row in selected
                if row.get("client_complete_turn_p50_seconds") is not None], default=None),
            run_complete_turn_p50_max_seconds=max([
                row["client_complete_turn_p50_seconds"] for row in selected
                if row.get("client_complete_turn_p50_seconds") is not None], default=None),
            run_complete_turn_p99_min_seconds=min([
                row["client_complete_turn_p99_seconds"] for row in selected
                if row.get("client_complete_turn_p99_seconds") is not None], default=None),
            run_complete_turn_p99_max_seconds=max([
                row["client_complete_turn_p99_seconds"] for row in selected
                if row.get("client_complete_turn_p99_seconds") is not None], default=None),
            measured_bytes_sent=sum(row.get("measured_bytes_sent") for row in selected
                                    if row.get("measured_bytes_sent") is not None),
            measured_bytes_received=sum(row.get("measured_bytes_received") for row in selected
                                        if row.get("measured_bytes_received") is not None),
            measured_bytes_per_useful_completion=(
                sum((row.get("measured_bytes_sent") or 0)
                    + (row.get("measured_bytes_received") or 0)
                    for row in selected) / sum(row["exact_completed"] for row in selected)
                if selected and all(row.get("measured_bytes_sent") is not None and
                                    row.get("measured_bytes_received") is not None
                                    for row in selected)
                and sum(row["exact_completed"] for row in selected) else None),
        ))
    output.mkdir(parents=True, exist_ok=True)
    result = dict(schema="djinn.shared-tensor-cross-host-summary/1",
                  plan_source_manifest_sha256=expected_source,
                  complete=not problems, problems=problems,
                  acquisitions=rows, aggregate=aggregate)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "| Workload | Arm | Exact/offered | Complete-turn p50 range (primary) | Complete-turn sample-tail range | Response SLO | Terminal SLO | Worst client exact/SLO | output arrival p50 / p99 | output arrival p99 range | bytes/useful |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        fmt = lambda value: "—" if value is None else f"{1000*value:.2f} ms"
        byte_value = row["measured_bytes_per_useful_completion"]
        lines.append(
            f"| {row['workload']} | {row['arm']} | {row['exact_completed']}/{row['offered']} | "
            f"{fmt(row['run_complete_turn_p50_min_seconds'])}–{fmt(row['run_complete_turn_p50_max_seconds'])} | "
            f"{fmt(row['run_complete_turn_p99_min_seconds'])}–{fmt(row['run_complete_turn_p99_max_seconds'])} | "
            f"{row['slo_completed']} | {row['phase_slo_completed']}/{row['phase_recorded']} | "
            f"{row['minimum_client_exact']}/{row['minimum_client_slo']} | "
            f"{fmt(row['run_response_p50_median_seconds'])} / "
            f"{fmt(row['run_response_p99_median_seconds'])} | "
            f"{fmt(row['run_response_p99_min_seconds'])}–{fmt(row['run_response_p99_max_seconds'])} | "
            f"{'—' if byte_value is None else f'{byte_value:.1f}'} |"
        )
    (output / "TABLE.md").write_text("\n".join(lines) + "\n")
    if problems and not allow_incomplete:
        raise RuntimeError(
            f"campaign reduction failed; audit retained in {output / 'summary.json'}: "
            + json.dumps(problems, indent=2)
        )
    return result


def write_runbook(plan, plan_path, output):
    plan_path = Path(plan_path)
    lines = [
        "# Frozen cross-host acquisition runbook", "",
        f"Source manifest: `{plan['source_manifest_sha256']}`", "",
        "Copy this complete campaign packet to both hosts. On each host, start from the same compatible base checkout, extract `source.tar.gz` at the repository root, and run every command from that root. The archive is an overlay of the measured Python implementation; it is not a standalone environment or dependency bundle.", "",
        "Create `READY_ROOT` before launching servers. Preserve the Python/PyTorch/CUDA and host configuration records from both machines.", "",
        "Use an SSH tunnel or isolated private network. Hold the worker GPU and host-performance locks.",
        "For each acquisition below, start the server and capture its single stdout JSON line as the ready record, then run the client.",
        "Gather artifacts into `ROOT/ACQUISITION/{server,client}` and reduce once at the end.", "",
        "Generic server:", "", "```bash",
        f"python -m OSDI_Evaluation.shared_tensor.cross_host_campaign server --plan {shlex.quote(str(plan_path))} --acquisition ID --output SERVER_ROOT/ID/server --host 127.0.0.1 --port PORT | tee READY_ROOT/ID.ready.json",
        "```", "", "Generic client:", "", "```bash",
        f"python -m OSDI_Evaluation.shared_tensor.cross_host_campaign client --plan {shlex.quote(str(plan_path))} --acquisition ID --output CLIENT_ROOT/ID/client --address 127.0.0.1:FORWARDED_PORT --ready-json READY_ROOT/ID.ready.json",
        "```", "", "Post-primary fault qualification (one owned Djinn worker; policy explicit):", "", "```bash",
        shlex.join(fault_command(plan, "FAULT_ROOT", "127.0.0.1:FORWARDED_PORT")),
        "```", "", "Final reduction:", "", "```bash",
        f"python -m OSDI_Evaluation.shared_tensor.cross_host_campaign reduce --plan {shlex.quote(str(plan_path))} --root GATHERED_ROOT --output REDUCED_ROOT",
        "```", "", "## Frozen order", "",
        "| Sequence | Acquisition | Workload | Arm | Repeat | Diagnostic |", "|---:|---|---|---|---:|---|",
    ]
    for item in plan["acquisitions"]:
        lines.append(f"| {item['sequence']} | `{item['id']}` | {item['workload']} | {item['arm']} | "
                     f"{item['repeat'] if item['repeat'] is not None else '—'} | {item['diagnostic']} |")
    Path(output).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--repetitions", type=int, default=5)
    launch_server = sub.add_parser("server")
    launch_server.add_argument("--plan", type=Path, required=True)
    launch_server.add_argument("--acquisition", required=True)
    launch_server.add_argument("--output", type=Path, required=True)
    launch_server.add_argument("--host", default="127.0.0.1")
    launch_server.add_argument("--port", type=int, required=True)
    launch_client = sub.add_parser("client")
    launch_client.add_argument("--plan", type=Path, required=True)
    launch_client.add_argument("--acquisition", required=True)
    launch_client.add_argument("--output", type=Path, required=True)
    launch_client.add_argument("--address", required=True)
    launch_client.add_argument("--ready-json", type=Path, required=True)
    reduce_parser = sub.add_parser("reduce")
    reduce_parser.add_argument("--plan", type=Path, required=True)
    reduce_parser.add_argument("--root", type=Path, required=True)
    reduce_parser.add_argument("--output", type=Path, required=True)
    reduce_parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()

    if args.command == "create":
        args.output.mkdir(parents=True, exist_ok=False)
        root = Path(__file__).resolve().parents[2]
        freeze_source(root, args.output)
        manifest = source_manifest_sha256(args.output)
        plan = make_plan(manifest, args.repetitions)
        plan_path = args.output / "campaign.json"
        plan_path.write_text(json.dumps(plan, indent=2) + "\n")
        (args.output / "campaign.sha256").write_text(
            hashlib.sha256(plan_path.read_bytes()).hexdigest() + "\n"
        )
        write_runbook(plan, plan_path, args.output / "RUNBOOK.md")
        print(json.dumps(dict(plan=str(plan_path), manifest=manifest,
                              acquisitions=len(plan["acquisitions"]))))
        return

    plan = _load_plan(args.plan)
    if args.command in {"server", "client"}:
        _validate_current_source(args.plan, plan)
        item = _acquisition(plan, args.acquisition)
        if args.command == "server":
            command = server_command(item, args.output, args.host, args.port)
        else:
            ready = json.loads(args.ready_json.read_text().splitlines()[0])
            if ready.get("source_manifest_sha256") != plan["source_manifest_sha256"]:
                raise RuntimeError("server ready record does not match frozen campaign source")
            command = client_command(item, args.output, args.address, ready)
        print(json.dumps(dict(exec=command)), file=sys.stderr, flush=True)
        os.execvpe(command[0], command, dict(
            os.environ, PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        ))
    result = reduce_campaign(args.plan, args.root, args.output,
                             allow_incomplete=args.allow_incomplete)
    print(json.dumps(dict(complete=result["complete"],
                          acquisitions=len(result["acquisitions"]),
                          aggregate=len(result["aggregate"]))))


if __name__ == "__main__":
    main()
