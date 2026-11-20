"""Bounded, source-frozen capable-client control; no production runtime changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from .audit_qualification import audit_campaign

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = (
    ("0_replace", "replace", ["djinn", "central"]),
    ("1_reuse", "reuse_unchanged", ["central", "djinn"]),
    ("2_reuse", "reuse_unchanged", ["djinn", "central"]),
    ("3_replace", "replace", ["central", "djinn"]),
)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_bindings(client, policy):
    require(policy in ("replace", "reuse_unchanged"), "unknown policy")
    require(client["binding_policy"] == policy, "client binding policy drift")
    previous = None
    replacements = 0
    for row in client["rows"]:
        key = tuple(tuple(site) for site in row["selection"])
        expected = policy == "replace" or previous is None or key != previous
        require(type(row["binding_replaced"]) is bool and row["binding_replaced"] == expected,
                "binding decision disagrees with newly observed selection")
        replacements += expected
        previous = key
    turns = len(client["rows"])
    expected_calls = (dict(observe_many=turns, observe=turns) if client["arm"] == "djinn"
                      else dict(invoke=2*turns))
    expected_calls.update(upload=replacements, release=replacements)
    require(all(type(count) is int and count >= 0 for count in client["measured_rpc_calls"].values()),
            "invalid RPC count type")
    require(client["measured_rpc_calls"] == expected_calls, "actual RPC counts differ")
    return dict(replacements=replacements, reuses=turns-replacements,
                measured_rpcs=sum(expected_calls.values()))


def summarize(rows):
    require(bool(rows), "empty turn set")
    elapsed = (max(row["received_ns"] for row in rows)
               - min(row["started_ns"] for row in rows))/1e9
    return dict(count=len(rows), useful_turns_per_second=len(rows)/elapsed,
                phases={key:dict(mean_ms=statistics.mean(row[key] for row in rows),
                                 median_ms=statistics.median(row[key] for row in rows))
                        for key in ("turn_ms", "exploration_ms", "decision_and_binding_ms", "composite_ms")})


def audit(output):
    require({p.name for p in output.glob("[0-9]_*") if p.is_dir()}
            == {name for name, _, _ in CAMPAIGNS}, "missing/extra campaign")
    references, campaigns = {}, {}
    offered = survivors = 0
    for name, policy, order in CAMPAIGNS:
        directory = output/name
        checked = audit_campaign(directory)
        require(checked["passed"], f"{name}: existing qualification audit failed: {checked['errors']}")
        require(checked["validated_cells"] == 2 and checked["validated_completions"] == 128,
                "unexpected campaign size")
        write(directory/"AUDIT.json", checked)
        for filename in ("SOURCE_MANIFEST.json", "INPUT_MANIFEST.json", "ENVIRONMENT.json"):
            data = read(directory/filename)
            require(data == references.setdefault(filename, data), f"{filename} differs")
        oracle = read(directory/"oracle.json")
        oracle.pop("native_reference_ms", None)
        require(oracle == references.setdefault("oracle", oracle), "oracle identity drift")
        contract = read(directory/"CONTRACT.json")
        require(contract["binding_policy"] == policy and contract["arms"] == order,
                "contract treatment/order mismatch")
        require(contract["counts"] == [4] and contract["iterations"] == 16
                and contract["repeats"] == 1
                and contract["batch_heads_by_arm"] == dict(djinn=144, central=144), "matrix changed")
        command = read(output/f"{name}_command.json")
        require(command[command.index("--arms")+1:] == order, "recorded command order changed")
        require(command[command.index("--binding-policy")+1] == policy, "command policy changed")
        normalized = {key:value for key,value in contract.items() if key not in ("arms", "binding_policy")}
        require(normalized == references.setdefault("contract", normalized), "resource/work contract drift")
        cells = {}
        for arm in order:
            cell = directory/f"r0-n4-{arm}"
            config = read(cell/"config.json")
            require(config["binding_policy"] == policy, "cell policy drift")
            require(not any(k.startswith("DJINN_REMOTE_TENSOR_PROFILE_") for k in config["worker_environment"]),
                    "profiling unexpectedly enabled")
            clients = [read(cell/f"client-{i}.json") for i in range(4)]
            require({p.name for p in cell.glob("client-*.json")} == {f"client-{i}.json" for i in range(4)},
                    "client set differs")
            decisions = [validate_bindings(client, policy) for client in clients]
            rows = [row for client in clients for row in client["rows"]]
            raw = read(cell/"RESULT.json")
            cells[arm] = dict(
                complete=summarize(rows), after_first=summarize([row for row in rows if row["iteration"] > 0]),
                binding_totals={key:sum(d[key] for d in decisions) for key in decisions[0]},
                lifecycle_ms=raw["lifecycle_to_last_close_ms"],
                worker_model_onboarding_ms=raw["worker_and_model_onboarding_ms"],
                traffic={key:sum(client["traffic"][key] for client in clients)
                         for key in ("bytes_sent", "bytes_received")},
            )
            survivors += len(clients)
        offered += checked["validated_completions"]
        campaigns[name] = dict(policy=policy, order=order, cells=cells)
    require(offered == 512 and survivors == 32, "incomplete study")
    comparisons = {}
    for arm in ("djinn", "central"):
        pairs = []
        for control, treatment in (("0_replace", "2_reuse"), ("3_replace", "1_reuse")):
            a, b = (campaigns[x]["cells"][arm]["complete"] for x in (control, treatment))
            pairs.append(dict(control=control, treatment=treatment,
                              median_ratio=b["phases"]["turn_ms"]["median_ms"]/a["phases"]["turn_ms"]["median_ms"],
                              throughput_ratio=b["useful_turns_per_second"]/a["useful_turns_per_second"]))
        a, b = (campaigns[x]["cells"][arm]["complete"] for x in ("0_replace", "3_replace"))
        comparisons[arm] = dict(matched_order_pairs=pairs,
                                median_reduction_at_least_10_percent_both_orders=all(p["median_ratio"] <= .9 for p in pairs),
                                replace_median_drift=b["phases"]["turn_ms"]["median_ms"]/a["phases"]["turn_ms"]["median_ms"]-1)
    return dict(passed=True, measured_turns=offered, survivor_checks=survivors,
                campaigns=campaigns, comparisons=comparisons,
                limitations=["Two acquisitions per policy, not a confidence interval or tail/fairness study.",
                             "After-first subset windows may overlap other clients' first turns; not isolated steady-state service.",
                             "Reduced lifetime exercise is not equivalent stress coverage; every exploration/composite output remains checked.",
                             "Traffic includes setup and cleanup; it is not measured-turn-only traffic."])


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    for key in tuple(environment):
        if key.startswith("DJINN_REMOTE_TENSOR_PROFILE_"):
            environment.pop(key)
    first = None
    for name, policy, order in CAMPAIGNS:
        command = [sys.executable, "-B", "-m", "OSDI_Evaluation.transformer_full.qualify", "campaign",
                   "--output", str(output/name), "--counts", "4", "--iterations", "16", "--repeats", "1",
                   "--gpu-budget-mib", "2048", "--batch-heads", "144", "--central-batch-heads", "144",
                   "--region-temporary-bytes", str(512*1024**2), "--binding-policy", policy, "--arms", *order]
        write(output/f"{name}_command.json", command)
        print(f"START {name}: {order}", flush=True)
        with (output/f"{name}.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=1800)
        checked = audit_campaign(output/name)
        write(output/name/"AUDIT.json", checked)
        require(checked["passed"], f"qualification failed: {checked['errors']}")
        manifest = read(output/name/"SOURCE_MANIFEST.json")
        require(first is None or first == manifest, "source drift between campaigns")
        first = manifest
        print(f"PASS {name}", flush=True)
    result = audit(output)
    write(output/"REDUCED.json", result)
    write(output/"COMPLETE.json", dict(complete=True, turns=result["measured_turns"],
                                      driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "audit"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.output.resolve())
    else:
        result = audit(args.output.resolve())
        write(args.output/"REDUCED.json", result)
        print(json.dumps({key:result[key] for key in ("passed", "measured_turns", "survivor_checks")}))
