"""Prospective matched-onboarding and sustained mixed-activity campaign."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

from OSDI_Evaluation.shared_tensor import density_campaign as density
from OSDI_Evaluation.shared_tensor.cross_host_campaign import (
    client_command, quantile, server_command,
)
from OSDI_Evaluation.shared_tensor.reduce_profile import reduce_profiles
from OSDI_Evaluation.shared_tensor.run import freeze_source, source_manifest_sha256


MIB = 1024**2


def cells():
    """Keep retained state fixed while increasing clients that issue work."""
    result = []
    for participants, dormant in ((4, 60), (16, 48), (32, 32)):
        result.append(dict(
            name=f"mixed16m_p{participants}", clients=64, turns=6,
            size=2048, kind="inplace_add", period=.5, stagger=.01,
            slo=60.0, timeout=900.0, rpc_timeout=180.0,
            session_bytes=64*MIB, worker_bytes=2*1024*MIB,
            host_bytes=1024*MIB, device="cuda:0", private_weights=False,
            # Sixty owners are normally parked. A subset periodically restores,
            # executes and reparks; four remain resident throughout.
            idle_clients=60, dormant_clients=dormant,
            idle_period=1.5, initial_idle=1.0,
            survivor_check=True, survivor_count=1,
            sequential_admission=True, atomic_phase=False,
            idle_atomic_phase=True,
            gpu_budget_mib=1026, gpu_reserve_mib=64,
            lazy_vmu_text=True, profile=False,
            lease_seconds=5.0, lease_monitor_seconds=.5,
            matched_onboarding=True, shared_capability_onboarding=True,
        ))
    return result


def make_plan(source_manifest, repetitions=2):
    plan = density.make_plan(
        source_manifest, repetitions, matrix=cells(), include_controls=False,
        design=dict(
            experiment="matched onboarding and sustained mixed activity",
            gpu_budget_mib=1026, gpu_reserve_mib=64,
            retained_clients=64, resident_clients=4,
            participating_clients=[4, 16, 32],
            turns=6, state_bytes=16*MIB,
            managed_host_payload_bytes=1024*MIB,
            onboarding=("both remote arms receive the shared immutable bytes once; "
                        "later owners attach explicitly and upload only private state"),
            response_accounting="same conservative two-copy plus queued-write formula",
            rss="observed process-tree RSS; not a hard physical-memory cap",
            primary_endpoint="exact full outputs through cleanup and terminal placement",
        ),
    )
    for item in plan["acquisitions"]:
        item["diagnostic"] = False
    diagnostic = dict(cells()[1], profile=True)
    plan["acquisitions"].append(dict(
        id="diagnostic_mixed16m_p16_djinn", sequence=len(plan["acquisitions"]),
        repeat=None, order_position=None, workload=diagnostic.pop("name"),
        arm="djinn", deployment="cross_host", config=diagnostic,
        diagnostic=True,
    ))
    plan["mixed_activity_schema"] = "djinn.mixed-activity-campaign/1"
    return plan


def write_runbook(plan, plan_path, output):
    lines = [
        "# Matched-onboarding sustained mixed-activity campaign", "",
        f"Source manifest: `{plan['source_manifest_sha256']}`", "",
        "| Sequence | Acquisition | Arm | Diagnostic |",
        "|---:|---|---|---|",
    ]
    for item in plan["acquisitions"]:
        lines.append(
            f'| {item["sequence"]} | `{item["id"]}` | {item["arm"]} | '
            f'{item.get("diagnostic", False)} |'
        )
    module = "OSDI_Evaluation.shared_tensor.mixed_activity_campaign"
    lines += ["", "Commands:", "", "```bash",
              f"python -m {module} server --plan {shlex.quote(str(plan_path))} --acquisition ID --output SERVER --host 127.0.0.1 --port PORT",
              f"python -m {module} client --plan {shlex.quote(str(plan_path))} --acquisition ID --output CLIENT --address HOST:PORT --ready-json READY",
              f"python -m {module} reduce --plan {shlex.quote(str(plan_path))} --root ROOT --output REDUCED",
              "```", ""]
    Path(output).write_text("\n".join(lines))


def reduce_campaign(plan_path, root, output):
    result = density.reduce_campaign(plan_path, root, output)
    plan, root, output = density._load_plan(plan_path), Path(root), Path(output)
    diagnostics = [item for item in plan["acquisitions"] if item.get("diagnostic")]
    profile_results = {}
    problems = list(result["problems"])
    for item in diagnostics:
        base = root/item["id"]
        try:
            profile = reduce_profiles([
                base/"client"/item["arm"]/"profile", base/"server"/"profile"
            ], tag="measured")
            expected = sum(profile["component_events"].values()) // 3
            if (set(profile["component_events"]) != {"client", "supervisor", "worker"}
                    or expected <= 0 or profile["incomplete_requests"]
                    or profile["complete_requests"] != expected):
                raise RuntimeError("incomplete three-component diagnostic profile")
            profile_results[item["id"]] = profile
        except Exception as error:
            problems.append(dict(acquisition=item["id"], profile_error=repr(error)))
    result["problems"] = problems
    result["complete"] = not problems
    result["diagnostic_profiles"] = profile_results
    (output/"summary.json").write_text(json.dumps(result, indent=2)+"\n")

    lines = [
        "| Participants | Arm | Passes | Capacity failures | Lease failures | Exact/offered | median p99 | onboarding sum | upload bytes | median peak RSS |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_name = {cell["name"]: 64-cell["dormant_clients"] for cell in cells()}
    for row in result["aggregate"]:
        latency = "—" if row["p99_median_seconds"] is None else f'{row["p99_median_seconds"]:.3f} s'
        setup = ("—" if row["onboarding_total_median_seconds"] is None else
                 f'{row["onboarding_total_median_seconds"]:.1f} s')
        sent = ("—" if row["onboarding_bytes_sent_median"] is None else
                f'{row["onboarding_bytes_sent_median"]/1024**3:.2f} GiB')
        rss = ("—" if row["server_peak_rss_median_bytes"] is None else
               f'{row["server_peak_rss_median_bytes"]/1024**3:.2f} GiB')
        lines.append(
            f'| {by_name[row["workload"]]} | {row["arm"]} | '
            f'{row["passes"]}/{row["repetitions"]} | '
            f'{row["capacity_refusals"]} | {row["lease_failures"]} | '
            f'{row["exact_completed"]}/{row["offered"]} | {latency} | {setup} | {sent} | {rss} |'
        )
    (output/"ACTIVITY_TABLE.md").write_text("\n".join(lines)+"\n")
    if problems:
        raise RuntimeError(f"mixed-activity reduction has invalid evidence: {output/'summary.json'}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    create = subs.add_parser("create")
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--repetitions", type=int, default=2)
    for name in ("server", "client"):
        sub = subs.add_parser(name)
        sub.add_argument("--plan", type=Path, required=True)
        sub.add_argument("--acquisition", required=True)
        sub.add_argument("--output", type=Path, required=True)
        if name == "server":
            sub.add_argument("--host", default="127.0.0.1")
            sub.add_argument("--port", type=int, required=True)
        else:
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
        (args.output/"campaign.sha256").write_text(
            hashlib.sha256(path.read_bytes()).hexdigest()+"\n"
        )
        write_runbook(plan, path, args.output/"RUNBOOK.md")
        print(json.dumps(dict(plan=str(path), manifest=manifest,
                              acquisitions=len(plan["acquisitions"]))))
        return

    plan = density._load_plan(args.plan)
    if args.command in {"server", "client"}:
        density._validate_source(args.plan, plan)
        item = density._item(plan, args.acquisition)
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
