"""Independent exact-history reader for the instrumented actual switching pilot.

Imports only readers, pure protocols, policy and evidence helpers. Copy API
issuance intervals are not DMA times; whole retirement operations include
fences, host allocation, rebinding and retirement work.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path
import os
import shutil
import sys
from unittest.mock import patch

from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, verify, write_json
from OSDI_Evaluation.resubmission_replay.actual_roster import reduce as actual
from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger
from OSDI_Evaluation.resubmission_replay.switching_policy import policy
from . import protocol as p

SCHEMA = "r9aj-actual-switching-reduction/1"
MODULE = "OSDI_Evaluation.resubmission_replay.campaign_readiness.switching.service"
GUARD = "OSDI_Evaluation.resubmission_replay.campaign_readiness.guard"
require, read, integer = actual.require, actual.read, actual.integer
COPY_KEYS = actual.COPY_KEYS


def validate_scope(spec, *, files=False):
    p.validate_scope(spec, files=files)
    for key, model in spec["models"].items():
        geometry = actual.geometry(key, model["config"])
        require(model["expected_weight_bytes"] == geometry["weight_bytes"]
                and model["expected_aux_bytes"] == geometry["aux_bytes"], "independent actual geometry differs")
    return spec


@contextmanager
def reader_profile():
    # This changes the reader's declared exact scope only. It does not rewrite
    # any old reference, loaded artifact, input, numerical or placement check.
    with patch.object(actual, "validate_scope", validate_scope), patch.object(actual, "SCOPE_SCHEMA", p.SCHEMA):
        yield


def owners_complete(spec, baseline, public, worker):
    expected = p.expected_owners(spec["trace"])
    require(len(baseline["requests"]) == len(public["requests"]) == len(worker["forwards"]) == len(expected),
            "declared exact request/forward count differs")
    require([row["owner"] for row in public["requests"]] == [row["owner"] for row in worker["forwards"]] == expected,
            "exact owner vector missing, repeated or reordered")
    require(set(public["final"]["sessions"]) == set(expected)
            and public["final"]["forward_count"] == len(expected), "exact terminal owners/forward count differs")
    require(dict(Counter(row["model"] for row in public["requests"])) == spec["trace_recipe"]["counts"],
            "declared exact model counts differ")
    return {"worker_execute_calls": len(expected), "counts": spec["trace_recipe"]["counts"]}


def observations(public):
    yield public["initial"]
    for row in public["setup"]:
        for name in ("before", "registered", "after"):
            yield row[name]
    yield public["warm_start"]
    for row in public["requests"]:
        yield row["before"]
        yield row["after"]
    yield public["trace_end"]
    yield public["final"]


def observed_host_storage(obs, spec):
    sizes = {}
    def add(identity, size):
        require(integer(identity, minimum=1) and integer(size, minimum=1), "unknown host storage identity/bytes")
        require(identity not in sizes or sizes[identity] == size, "contradictory host storage census")
        sizes[identity] = size
    for model in obs["models"].values():
        for part in model["parameters"] + model["buffers"]:
            if part["device"] == "cpu":
                add(part["storage"], part["storage_bytes"])
    for reg in obs["registrations"].values():
        for part in reg["host_weights"] + reg["block_host_buffers"]:
            require(part["device"] == "cpu" and part["pinned"] is True, "registration host backing not pinned CPU")
            add(part["storage"], part["storage_bytes"])
    require(integer(obs["known_model_host_storage_bytes"])
            and obs["known_model_host_storage_bytes"] == sum(sizes.values()) <= spec["host_budget_bytes"],
            "known model host storage accounting differs/exceeds budget")
    return sum(sizes.values())


def copy_history(spec, public, worker):
    events = worker["copies"]
    require(isinstance(events, list), "complete worker copy history missing")
    totals, prefixes = dict.fromkeys(COPY_KEYS, 0), {0: dict.fromkeys(COPY_KEYS, 0)}
    previous = -1
    for index, event in enumerate(events, 1):
        ledger.signature(event)
        require(event["start_ns"] >= previous, "copy history order differs")
        previous = event["start_ns"]
        source, target = event["source_device"], event["target_device"]
        require((source == "cpu" and target.startswith("cuda")) if event["direction"] == "h2d"
                else (source.startswith("cuda") and target == "cpu"), "copy direction contradicts devices")
        totals[event["role"] + "_" + event["direction"] + "_bytes"] += event["bytes"]
        prefixes[index] = dict(totals)
    last_count, last_clock, host_peak = 0, 0, 0
    for obs in observations(public):
        count = obs["copy_count"]
        require(integer(count) and last_count <= count <= len(events) and count == len(obs["copy_events"])
                and list(obs["copy_events"]) == events[:count] and obs["copy_totals"] == prefixes[count],
                "missing/replayed/rewritten prefix or unknown counters")
        require(integer(obs["monotonic_ns"], minimum=1) and obs["monotonic_ns"] >= last_clock,
                "observation order differs")
        if count:
            require(events[count - 1]["end_ns"] <= obs["monotonic_ns"], "prefix observes a future copy")
        require(count == len(events) or events[count]["end_ns"] > obs["monotonic_ns"],
                "snapshot replays a stale prefix that omits an already-issued copy")
        last_count, last_clock = count, obs["monotonic_ns"]
        host_peak = max(host_peak, observed_host_storage(obs, spec))
    require(public["initial"]["copy_count"] == 0 and public["final"]["copy_count"] == len(events),
            "initial or terminal model copy history incomplete")
    windows = []
    def window(phase, action, key, start, end):
        require(integer(start, minimum=1) and integer(end, minimum=1) and start < end, "invalid lifecycle interval")
        windows.append({"phase": phase, "action": action, "model": key, "start_ns": start, "end_ns": end})
    for row in public["setup"]:
        window("setup", "register", row["model"], row["start_ns"], row["registration_end_ns"])
        op = row["retirement"]
        require(op["kind"] == "retire" and op["role"] == "setup" and op["model"] == row["model"], "setup action differs")
        window("setup", "retire", row["model"], op["start_ns"], op["end_ns"])
    for row in public["requests"]:
        for op in row["operations"]:
            if op["kind"] in {"retire", "reactivate", "forward"}:
                window("trace", op["kind"], op.get("model", row["model"]), op["start_ns"], op["end_ns"])
    terminal = public["final_retirements"]
    require(len(terminal) == len(public["requests"][-1]["resident_lru_order"])
            and set(op["model"] for op in terminal) == set(public["requests"][-1]["resident_lru_order"]),
            "terminal retirement roster missing/duplicate")
    for op in terminal:
        require(op["kind"] == "retire" and op["role"] == "terminal_cleanup", "terminal lifecycle phase differs")
        window("final_retirement", "retire", op["model"], op["start_ns"], op["end_ns"])
    require(all(a["end_ns"] <= b["start_ns"] for a, b in zip(windows, windows[1:])), "lifecycle phases overlap or reorder")
    phases = {name: {"copy_api_bytes": dict.fromkeys(COPY_KEYS, 0), "copy_api_issuance_ns": 0,
                     "whole_operation_ns": 0, "operations": 0} for name in ("setup", "trace", "final_retirement")}
    cursor = 0
    for win in windows:
        group = []
        while cursor < len(events) and events[cursor]["start_ns"] < win["end_ns"]:
            event = events[cursor]
            require(win["start_ns"] <= event["start_ns"] < event["end_ns"] <= win["end_ns"],
                    "copy lacks exactly one complete declared operation")
            group.append(event)
            cursor += 1
        observed = dict.fromkeys(COPY_KEYS, 0)
        for event in group:
            observed[event["role"] + "_" + event["direction"] + "_bytes"] += event["bytes"]
        expected, model = dict.fromkeys(COPY_KEYS, 0), spec["models"][win["model"]]
        if win["action"] in {"register", "reactivate"}:
            expected["weight_h2d_bytes"] = model["expected_weight_bytes"]
            expected["buffer_h2d_bytes"] = model["expected_aux_bytes"] if win["action"] == "reactivate" else 0
        elif win["action"] == "retire":
            expected["weight_d2h_bytes"] = model["expected_weight_bytes"]
            expected["buffer_d2h_bytes"] = 0 if win["phase"] == "setup" else model["expected_aux_bytes"]
        require(observed == expected, "setup/trace/final operation model movement differs")
        phase = phases[win["phase"]]
        phase["copy_api_issuance_ns"] += sum(event["end_ns"] - event["start_ns"] for event in group)
        phase["whole_operation_ns"] += win["end_ns"] - win["start_ns"]
        phase["operations"] += 1
        for key in COPY_KEYS:
            phase["copy_api_bytes"][key] += observed[key]
    require(cursor == len(events), "terminal copy events not accounted for")
    return {"phases": phases, "all_copy_api_bytes": totals, "events": len(events),
            "known_model_host_storage_peak_bytes": host_peak,
            "meaning": "API byte/issuance observations; operation intervals are enclosing work, not a causal decomposition"}


def baseline_lifecycle(spec, baseline, recorded):
    require(recorded["schema"] == "r9aj-native-image-lifecycle/1" and recorded["adapters_restored"] is True,
            "native lifecycle telemetry/restoration missing")
    expected = []
    for row in baseline["requests"]:
        for op in row["operations"]:
            if op["kind"] in {"retire", "h2d"}:
                expected.append(({**op, "transfers": row["transfers"]}, "retire" if op["kind"] == "retire" else "activate", "trace"))
    final = baseline["final"]
    for key in baseline["requests"][-1]["resident_lru_order"]:
        expected.append(({**final, "model": key}, "retire", "final_retirement"))
    require(len(recorded["events"]) == len(expected), "native lifecycle events missing/extra")
    summaries = {name: {"operations": 0, "whole_operation_ns": 0, "copy_api_bytes": dict.fromkeys(COPY_KEYS, 0)}
                 for name in ("setup", "trace", "final_retirement")}
    for event, (op, action, phase) in zip(recorded["events"], expected):
        model = spec["models"][op["model"]]
        require(event["action"] == action and event["success"] is True and event["name"] == model["model_id"]
                and event["revision"] == model["revision"] and event["weight_bytes"] == model["expected_weight_bytes"]
                and event["buffer_bytes"] == model["expected_aux_bytes"]
                and op["start_ns"] <= event["start_ns"] < event["end_ns"] <= op["end_ns"], "native actual lifecycle differs")
        require(event["resident_before"] is (action == "retire") and event["resident_after"] is (action == "activate"),
                "native lifecycle did not change residency")
        if action == "retire":
            require(event["result"] == {"weight_d2h_bytes": 0, "buffer_d2h_bytes": 0}, "immutable native retirement incurred unexpected movement")
        else:
            require(event["result"] == op["transfers"], "native lifecycle copy list contradicts request transfers")
            for kind, field in (("weight", "expected_weight_bytes"), ("buffer", "expected_aux_bytes")):
                count = sum(copy["bytes"] for copy in event["result"] if copy["kind"] == kind)
                require(count == model[field], "native activation telemetry differs")
                summaries[phase]["copy_api_bytes"][kind + "_h2d_bytes"] += count
        summaries[phase]["operations"] += 1
        summaries[phase]["whole_operation_ns"] += event["end_ns"] - event["start_ns"]
    return {"phases": summaries, "meaning": "native immutable host authority; setup is CPU image preparation with no model H2D"}


def timings(spec, arm, *, public=False):
    rows, outputs = arm["requests"], []
    for row in rows:
        close = [op for op in row["operations"] if op["role"] == "session_close"]
        require(len(close) == 1, "one explicit close interval required")
        outputs.append({"ordinal": row["ordinal"], "model": row["model"], "hit": row["hit"],
            "response_ns": row["output_received_ns"] - row["request_start_ns"],
            "close_ns": close[0]["end_ns"] - close[0]["start_ns"],
            "response_to_close_ack_ns": row["close_ack_ns"] - row["output_received_ns"],
            "service_cycle_ns": row["service_cycle_end_ns"] - row["request_start_ns"],
            "generation_operation_ns": sum(op["end_ns"] - op["start_ns"] for op in row["operations"] if op["kind"] == "forward"),
            "victim_retirement_operation_ns": sum(op["end_ns"] - op["start_ns"] for op in row["operations"] if op["kind"] == "retire"),
            "activation_operation_ns": sum(op["end_ns"] - op["start_ns"] for op in row["operations"] if op["kind"] == ("reactivate" if public else "h2d"))})
    span = rows[-1]["service_cycle_end_ns"] - rows[0]["request_start_ns"]
    cycles = sum(row["service_cycle_ns"] for row in outputs)
    require(span >= cycles > 0, "invalid whole trace timing")
    final_end = arm["final"]["monotonic_ns"] if public else arm["final"]["end_ns"]
    return {"endpoint": spec["public_endpoint" if public else "baseline_endpoint"], "requests": outputs,
        "totals_ns": {key: sum(row[key] for row in outputs) for key in outputs[0] if key.endswith("_ns")},
        "setup_ns": arm["setup_finished_ns"] - arm["setup_start_ns"], "trace_episode_ns": span,
        "between_request_observation_and_capture_ns": span - cycles,
        "post_last_cycle_to_final_observation_ns": final_end - rows[-1]["service_cycle_end_ns"],
        "setup_through_final_observation_ns": final_end - arm["setup_start_ns"],
        "first_request_by_model": {key: spec["trace"].index(key) for key in p.KEYS},
        "interpretation": "instrumented endpoints and enclosing intervals; no RPC-equivalence or causal subtraction"}


def outcome(checks, *, histories=None, summaries=None):
    qualified = bool(checks.rows) and all(row["passed"] is True for row in checks.rows)
    return {"schema": SCHEMA, "qualified": qualified, "checks": checks.rows,
        "policy_histories": histories or {}, "summaries": summaries or {},
        "publication_statistics": False, "performance_qualified": False,
        "scope": "one instrumented actual A40 trace; public complete wire vs native retained-worker CPU endpoint"}


def audit(spec, native, baseline, public, worker, load, *, native_lifecycle):
    checks = actual.Checks()
    with reader_profile():
        body = actual.audit(spec, native, baseline, public, worker, load)
    for row in body["checks"]:
        if row["name"] == "setup_custody_and_actual_worker_lifecycle" and row["passed"]:
            row["detail"]["worker_execute_calls"] = len(spec["trace"])
    checks.rows.extend(body["checks"])
    checks("exact_declared_owners_and_counts", lambda: owners_complete(spec, baseline, public, worker))
    movement = checks("complete_setup_trace_terminal_copy_history", lambda: copy_history(spec, public, worker))
    native_movement = checks("native_image_lifecycle_including_terminal_release", lambda: baseline_lifecycle(spec, baseline, native_lifecycle))
    summaries = {}
    for name, arm in (("baseline", baseline), ("public", public)):
        summaries[name] = checks(name + ".separate_response_close_cycle_setup_episode", lambda arm=arm, name=name:
                                timings(spec, arm, public=name == "public"))
    if summaries.get("public"):
        summaries["public"]["movement"] = movement
        summaries["public"]["worker_execution_total_ns"] = sum(event["end_ns"] - event["start_ns"] for event in worker["forwards"])
    if summaries.get("baseline"):
        summaries["baseline"]["movement"] = native_movement
    return outcome(checks, histories=body["policy_histories"], summaries=summaries)


def guard_check(path, capture, spec, role):
    """Independent new module/guard binding; reuse only pure monitor math."""
    path, capture = Path(path), Path(capture).resolve()
    status = read(path)
    require(status["schema"] == "r9ai-exclusive-functional-guard/2" and status["returncode"] == 0
            and status["failure"] is None and status["execution_profile"] == "exclusive_functional"
            and status["performance_comparison"] is False and status["scope_and_checkpoints_unchanged"] is True
            and status["monitor_failures"] == [], "guard failed, missing or unqualified")
    binding = status["scope_binding"]
    require(binding["lane"] == "switching" and binding["guard_adapter"] == GUARD
            and binding["role"] == role and binding["out"] == str(capture)
            and binding["profile"] == spec["profile"] and binding["scope_sha256"] == p.fingerprint(spec),
            "guard lane/scope/role/capture binding differs")
    scope_path = Path(binding["scope_path"])
    require(read(scope_path) == spec and digest(scope_path) == binding["scope_file_sha256"], "guard scope changed")
    command = status["command"]
    require(len(command) == 10 and command[1:] == ["-B", "-m", MODULE, role, "--scope", str(scope_path),
            "--out", str(capture), "--i-have-gpu-approval"]
            and command[0] == read(capture / "status.json")["environment"]["executable"], "guard runner/interpreter differs")
    cleanup = status["group_cleanup"]
    require(cleanup["cleanup_complete"] is True and cleanup["active_remaining"] == []
            and cleanup["observation_error"] is None and integer(status["owned_process_group"], minimum=1)
            and cleanup["created_pgid"] == status["owned_process_group"] and all(s in {9, 15} for s in cleanup["signals"])
            and status["final_own"] == [] and status["peer_termination_attempts"] == 0, "owned group cleanup incomplete")
    require(status["sampled_not_enforced"] is True and all(status[a] == spec[b] and type(status[a]) is type(spec[b]) for a, b in
        (("own_limit_bytes", "device_limit_bytes"), ("headroom_bytes", "device_headroom_bytes"),
         ("host_limit_bytes", "host_budget_bytes"), ("host_headroom_bytes", "host_headroom_bytes"),
         ("monitor_query_timeout_s", "monitor_query_timeout_s"), ("monitor_nominal_period_s", "monitor_nominal_period_s"))),
        "guard resource/monitor budget differs")
    require(type(status["elapsed_s"]) in (int, float) and math.isfinite(status["elapsed_s"])
            and status["elapsed_s"] > 0, "whole guard elapsed time unknown/nonfinite")
    first, final = status["initial"], status["final"]
    start, deadline, end = (status[name] for name in ("active_start_ns", "active_deadline_ns", "active_end_ns"))
    require(all(integer(value, minimum=1) for value in (start, deadline, end))
            and deadline == start + spec["deadline_s"] * 10**9
            and first["snapshot_end_ns"] <= start <= end <= deadline and end <= final["snapshot_start_ns"],
            "active acquisition deadline/window differs")
    require(first["name"] == final["name"] == "NVIDIA A40" and first["uuid"] == final["uuid"]
            and first["driver"] == final["driver"] and first["processes"] == final["processes"] == []
            and first["free_bytes"] >= spec["device_limit_bytes"] + spec["device_headroom_bytes"]
            and final["free_bytes"] >= spec["device_headroom_bytes"], "GPU identity/headroom differs")
    require(status["initial_host"]["host_available_bytes"] >= spec["host_budget_bytes"] + spec["host_headroom_bytes"]
            and status["final_host"]["host_available_bytes"] >= spec["host_headroom_bytes"]
            and status["final_host"]["host_processes"] == [] and status["final_host"]["own_host_rss_bytes"] == 0,
            "host initial/final budget differs")
    sidecars = {}
    for kind in ("census", "log"):
        extra = path.parent / status[kind + "_file"]
        require(extra.resolve().is_relative_to(path.parent.resolve()) and digest(extra) == status[kind + "_sha256"],
                "guard sidecar missing/escaping/changed")
        sidecars[kind] = extra
    samples = [json.loads(line) for line in sidecars["census"].read_text().splitlines()]
    require(samples, "no guard samples")
    timings = [actual.monitor_snapshot(first, spec)]
    previous = first["snapshot_end_ns"]
    for row in samples:
        require(start <= row["snapshot_start_ns"] <= row["snapshot_end_ns"] <= end, "sample outside active role")
        timings.append(actual.monitor_snapshot(row, spec, previous, active_deadline_ns=deadline))
        previous = row["snapshot_end_ns"]
        raw, own, peers = (actual.named(row[name], "pid") for name in ("processes", "own", "peers"))
        require(set(own).isdisjoint(peers) and raw == {**own, **peers} and not peers, "foreign/unclassified GPU process")
        require(row["name"] == first["name"] and row["uuid"] == first["uuid"] and row["driver"] == first["driver"]
                and row["free_bytes"] >= spec["device_headroom_bytes"]
                and row["own_gpu_bytes"] == sum(v["memory_bytes"] for v in own.values()) <= spec["device_limit_bytes"],
                "sampled GPU budget/identity differs")
        require(all(integer(v["memory_bytes"]) for v in own.values())
                and all(integer(v["rss_bytes"]) and integer(v["pid"], minimum=1)
                        and integer(v["start_ticks"], minimum=1) for v in row["host_processes"])
                and row["own_host_rss_bytes"] == sum(v["rss_bytes"] for v in row["host_processes"]) <= spec["host_budget_bytes"]
                and row["host_available_bytes"] >= spec["host_headroom_bytes"], "unknown/over-budget sampled owned host memory")
    timings.append(actual.monitor_snapshot(final, spec, previous))
    return {"status_sha256": digest(path), "samples": len(samples), "uuid": first["uuid"], "driver": first["driver"],
        "start_ns": start, "end_ns": end, "whole_guard_elapsed_s": status["elapsed_s"],
        "max_observation_gap_s": max(row["interval_since_previous_completed_sample_s"] or 0 for row in timings),
        "sampled_not_enforced": True}


def seal_source(root, role):
    result = actual.seal_source(root, role)
    rows = read(root / "source_manifest.json")["files"]
    required = {"executed_source/OSDI_Evaluation/resubmission_replay/campaign_readiness/" + name
                for name in ("__init__.py", "guard.py", "switching/protocol.py", "switching/service.py")}
    require(required <= {row["file"] for row in rows}, "new switching/guard execution source missing")
    require(read(root / "spec.json") == read(root / "protocol.json"), "duplicate captured scope disagrees")
    spec, preflight = read(root / "protocol.json"), read(root / "driver_preflight.json")
    require(preflight["schema"] == "r9aj-switching-preflight/1" and preflight["scope_sha256"] == p.fingerprint(spec)
            and preflight["out"] == str(root.resolve())
            and preflight["required_disk_free_bytes"] == spec["output_disk_free_required_bytes"]
            and integer(preflight["disk_free_bytes"]) and preflight["disk_free_bytes"] >= spec["output_disk_free_required_bytes"],
            "disk admission observation missing/changed/insufficient")
    return result


def public_children_check(root, spec):
    row = read(root / "child_lifecycle.json")
    require(row["schema"] == "r9aj-switching-child-lifecycle/1" and row["completed"] is True
            and row["worker_returncode"] == row["client_returncode"] == 0, "public children incomplete")
    require(row["budgets"] == {key: spec[key] for key in
        ("registration_timeout_s", "worker_startup_timeout_s", "public_client_timeout_s", "worker_exit_timeout_s")}, "child deadlines differ")
    clocks = [row[name] for name in ("start_ns", "worker_start_ns", "worker_ready_ns", "client_start_ns", "client_end_ns", "worker_end_ns", "end_ns")]
    require(all(integer(value, minimum=1) for value in clocks) and all(a <= b for a, b in zip(clocks, clocks[1:])), "child lifecycle clocks differ")
    for start, end, budget in (("worker_start_ns", "worker_ready_ns", "worker_startup_timeout_s"),
                              ("client_start_ns", "client_end_ns", "public_client_timeout_s"),
                              ("client_end_ns", "worker_end_ns", "worker_exit_timeout_s")):
        require(row[end] - row[start] <= spec[budget] * 10**9, "observed child elapsed interval exceeded its finite deadline")
    for role in ("worker", "client"):
        boundary = read(root / f"adapter_boundary_{role}.json")
        require(boundary["schema"] == "r9aj-adapter-boundary/1" and boundary["role"] == role
                and boundary["restored"] is True and boundary["failure"] is None, "public adapters failed or not restored")
    return row


def evaluate(reference, baseline, public, *, guard_paths):
    paths = {key: Path(value).resolve() for key, value in (("reference", reference), ("baseline", baseline), ("public", public))}
    checks, guards = actual.Checks(), {}
    def inputs():
        spec = validate_scope(read(paths["reference"] / "protocol.json"), files=True)
        identities = []
        for role, root in paths.items():
            require(read(root / "protocol.json") == spec, "native reuse disabled; all new scopes must match exactly")
            source = seal_source(root, role)
            identities.append(source["runtime_source_identity"])
            guards[role] = checks(role + ".source_and_guard", lambda role=role, root=root:
                                 {**source, **guard_check(guard_paths[role], root, spec, role)})
            status = read(root / "status.json")
            require(status["scope_sha256"] == p.fingerprint(spec)
                    and integer(status["start_ns"], minimum=1) and status["start_ns"] < status["end_ns"], "service scope/time differs")
        require(len(set(identities)) == 1, "runtime/acquisition source differs across roles")
        require(all(guards.values()) and len({(row["uuid"], row["driver"]) for row in guards.values()}) == 1,
                "all compared roles require the same observed GPU/driver")
        windows = sorted((row["start_ns"], row["end_ns"]) for row in guards.values())
        require(all(a[1] <= b[0] for a, b in zip(windows, windows[1:])), "acquisition roles overlap")
        return spec
    spec = checks("sealed_same_scope_source_device_inputs", inputs, summarize=lambda value: {"scope_sha256": p.fingerprint(value)})
    if spec is None:
        return outcome(checks)
    decoded = checks("lossless_copy_ledger_sender_receiver_worker", lambda: actual.decoded_public(paths["public"]),
                     summarize=lambda value: {"worker_copy_events": len(value[1]["copies"])})
    if decoded is None:
        return outcome(checks)
    public_data, worker = decoded
    def tail():
        row = read(paths["public"] / "client_tail.json")
        actual.client_memory(row["memory"], spec)
        require(row["failure"] is None and row["monotonic_ns"] > public_data["final"]["monotonic_ns"], "client capture tail failed")
        return row
    checks("public_complete_serialization_tail", tail)
    checks("public_finite_children_and_adapter_restoration", lambda: public_children_check(paths["public"], spec))
    body = audit(spec, read(paths["reference"] / "reference.json"), read(paths["baseline"] / "result.json"), public_data, worker,
        lambda role, name: actual.load_output(paths[role], name), native_lifecycle=read(paths["baseline"] / "baseline_lifecycle.json"))
    checks.rows.extend(body["checks"])
    for role, summary in body["summaries"].items():
        if summary is not None:
            status = read(paths[role] / "status.json")
            summary.update(service_acquisition_ns=status["end_ns"] - status["start_ns"], guard=guards[role])
    return outcome(checks, histories=body["policy_histories"], summaries=body["summaries"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "baseline", "public", "reference-guard", "baseline-guard", "public-guard", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.dont_write_bytecode, "reader requires CUDA hidden and Python -B")
    args.out.mkdir(parents=True, exist_ok=False)
    roots = [args.reference, args.baseline, args.public]
    guards = {name: getattr(args, name + "_guard") for name in ("reference", "baseline", "public")}
    sources = {Path(__file__), Path(__file__).with_name("test_reduce.py"), Path(p.__file__),
               Path(actual.__file__), Path(ledger.__file__), Path(policy.__file__), Path(p.actual.__file__),
               Path(p.actual.original.__file__), Path(p.recipe.__file__), Path(p.recipe.contract.__file__),
               Path(sys.modules[actual.memory.__module__].__file__), Path(sys.modules[verify.__module__].__file__)}
    source_rows, input_hashes = [], {}
    for index, original in enumerate(sorted(sources)):
        target = args.out / "executed_source" / f"{index:02d}_{original.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        before = digest(original)
        shutil.copyfile(original, target)
        require(digest(target) == before == digest(original), "reader source changed during capture")
        source_rows.append({"original": str(original), "file": str(target.relative_to(args.out)), "sha256": before})
    try:
        input_hashes = {str(root / "manifest.json"): digest(root / "manifest.json") for root in roots}
        for path in guards.values():
            input_hashes[str(path)] = digest(path)
            status = read(path)
            for name in ("census_file", "log_file"):
                extra = path.parent / status[name]
                require(extra.resolve().is_relative_to(path.parent.resolve()), "guard sidecar escapes")
                input_hashes[str(extra)] = digest(extra)
            scope = Path(status["scope_binding"]["scope_path"])
            input_hashes[str(scope)] = digest(scope)
        result = evaluate(args.reference, args.baseline, args.public, guard_paths=guards)
    except Exception as exc:
        failed = actual.Checks()
        failed("reader_failed_closed", lambda: require(False, repr(exc)))
        result = outcome(failed)
    source_ok = all(digest(row["original"]) == row["sha256"] for row in source_rows)
    inputs_ok = all(Path(path).is_file() and digest(path) == value for path, value in input_hashes.items())
    try:
        for root in roots:
            verify(root)
    except Exception:
        inputs_ok = False
    result["checks"].append({"name": "reader_source_and_input_boundaries", "passed": source_ok and inputs_ok,
        "status": "PASS" if source_ok and inputs_ok else "FAIL",
        "detail": {"reader_source_unchanged": source_ok, "sealed_inputs_unchanged": inputs_ok}})
    result["qualified"] &= source_ok and inputs_ok
    write_json(args.out / "source_manifest.json", {"files": source_rows, "invocation": sys.argv})
    write_json(args.out / "inputs.json", input_hashes)
    write_json(args.out / "reduction.json", result)
    seal(args.out)
    print(json.dumps({"qualified": result["qualified"], "checks": len(result["checks"]),
                      "failures": [row for row in result["checks"] if not row["passed"]]}))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
