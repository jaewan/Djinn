"""Independent full-output, aligned normal-service diagnostic reader.

This explicitly instrumented two-episode observation is not a clean R9-AG
pilot, a five-cut result, a kernel profile, or a statistical speedup claim.
Socket read waits overlap server work; nested codec spans remain inclusive.
"""
from __future__ import annotations

import json
from pathlib import Path

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as af
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import reduce as ag
from . import reduce as component

require, same, integer = component.require, component.same, component.integer
STAGES = ag.STAGES
MODULE = "OSDI_Evaluation.resubmission_replay.response_attribution.service_run"
STDLIB = {"stdlib:" + name for name in (
    "StreamReader.readexactly", "StreamReader.feed_data", "StreamReader._wait_for_data",
    "StreamWriter.write", "StreamWriter.drain", "StreamWriter.close", "StreamWriter.wait_closed",
    "_SelectorSocketTransport.write", "_SelectorSocketTransport._read_ready__data_received",
    "_SelectorSocketTransport._write_ready")}
SERVICE = {
    "open_connection": ("asyncio.open_connection", "asyncio.streams", "open_connection", "/asyncio/streams.py"),
    "executor_cpu_completed": ("djinn.server.hybrid_executor.HybridExecutor.execute_with_lazy_outputs",
        "djinn.server.hybrid_executor", "HybridExecutor.execute_with_lazy_outputs", "/djinn/server/hybrid_executor.py"),
    "server_message": ("djinn.server.server.DjinnServer._handle_message_type_protocol",
        "djinn.server.server", "DjinnServer._handle_message_type_protocol", "/djinn/server/server.py"),
}


def specification(report, *, actual=False):
    spec = report["diagnostic_spec"]
    require(set(spec) == {"schema", "variant", "ag_spec", "selected_cuts", "warmup_cuts",
        "qualification_capture", "qualification_manifest_sha256", "reference_capture", "reference_manifest_sha256"}
        and spec["schema"] == "r9ah-service/1" and spec["variant"] in {"legacy", "single_join"}
        and spec["selected_cuts"] == spec["warmup_cuts"] == [39], "one selected cut39 warmup and case required")
    require(report["schema"] == "r9ag-client-report/1" and report["diagnostic_schema"] == "r9ah-service-report/1"
        and report["diagnostic_instrumented"] is True and report["completed"] is True
        and "failure" not in report and report["arm"] == "djinn" and same(report["spec"], spec["ag_spec"])
        and report["scope_sha256"] == ag.fingerprint(report["spec"])
        and report["spec"]["mode"] == "pilot" and report["qualification"] == {"controls": []},
        "diagnostic role/scope/completion differs")
    geom = ag.scope_geometry(report["spec"])
    for role in ("qualification", "reference"):
        require(Path(spec[role + "_capture"]).is_absolute()
            and component.HEX.fullmatch(spec[role + "_manifest_sha256"]), "prospective evidence identity missing")
    ref = report["spec"]["reference_identity"]
    require(spec["reference_capture"] == ref["native_capture"]
        and spec["reference_manifest_sha256"] == ref["native_manifest_sha256"], "reference identity differs")
    if actual:
        require(not geom["small"] and geom["shape"] == [1, 2048, 32000]
            and geom["output_bytes"] == 262144000, "actual complete 13B output required")
    return geom


def trace_tree(trace, role):
    require(trace["schema"] == "r9ah-service-trace/1" and trace["role"] == role
        and trace["completed"] is True, "trace role/completion differs")
    events = trace["events"]
    require(type(events) is list and 0 < len(events) <= 4096, "trace empty or truncated at unsupported bound")
    allowed = set(component.WRAPPED) | {role + "_" + suffix for suffix in ("write", "drain", "close", "wait_closed")}
    allowed |= {"open_connection", "client_readexactly", "application_execute"} if role == "client" else {
        "server_message", "executor_cpu_completed"}
    by_id = {}
    for row in events:
        require(integer(row["id"], 1) and row["id"] not in by_id and row["role"] == role and row["name"] in allowed
            and integer(row["start_ns"], 1) and integer(row["end_ns"], 1) and row["start_ns"] < row["end_ns"]
            and "error" not in row, "invalid/duplicate/exception trace event")
        require("bytes" not in row or integer(row["bytes"]), "trace byte count is unknown or malformed")
        by_id[row["id"]] = row
    require(set(by_id) == set(range(1, len(events)+1)), "trace event sequence missing or duplicated")
    require([r["end_ns"] for r in events] == sorted(r["end_ns"] for r in events)
        and [by_id[i]["start_ns"] for i in sorted(by_id)] == sorted(r["start_ns"] for r in events),
        "trace completed/start order differs")
    for row in events:
        parent = row["parent_id"]
        if parent is not None:
            require(integer(parent, 1) and parent < row["id"] and parent in by_id
                and by_id[parent]["start_ns"] <= row["start_ns"] < row["end_ns"] <= by_id[parent]["end_ns"],
                "trace parent absent or span escapes parent")
    return by_id


def trace_callables(trace):
    sources, restored, role = trace["sources"], trace["restoration"], trace["role"]
    require(type(sources) is list and len({r["name"] for r in sources}) == len(sources), "duplicate callable sources")
    passive = [r for r in sources if r.get("instrumentation") == "source_only"]
    require(len(passive) == 10 and {r["name"] for r in passive} == STDLIB, "complete stdlib provenance missing")
    for row in passive:
        require(Path(row["source_file"]).is_absolute() and component.HEX.fullmatch(row["source_file_sha256"])
            and integer(row["first_line"], 1) and all(integer(row["before_" + f], 1)
                for f in ("descriptor_id", "callable_id", "code_id")), "stdlib provenance incomplete")
    wrapped = [r for r in sources if r.get("instrumentation") != "source_only"]
    expected = {"open_connection"} if role == "client" else {"executor_cpu_completed", "server_message"}
    require(len(wrapped) == len(expected)+5 and {r["name"] for r in wrapped} == set(component.WRAPPED)|expected
        and [r["name"] for r in restored] == [r["name"] for r in reversed(wrapped)], "wrapper restoration inventory differs")
    component.callables([r for r in wrapped if r["name"] in component.WRAPPED],
        [r for r in restored if r["name"] in component.WRAPPED])
    for row in wrapped:
        if row["name"] not in expected:
            continue
        target, module, qualname, suffix = SERVICE[row["name"]]
        require(row.get("instrumentation") == "service_wrapper" and row["target"] == target
            and row["module"] == module and row["qualname"] == qualname
            and Path(row["source_file"]).is_absolute() and row["source_file"].endswith(suffix)
            and component.HEX.fullmatch(row["source_file_sha256"]) and integer(row["first_line"], 1),
            "traced original service callable differs")
        end = next(r for r in restored if r["name"] == row["name"])
        require(end["target"] == target and end["foreign_change"] is False and end["exact_original_restored"] is True,
            "service callable foreign mutation or failed restoration")
        for field in ("descriptor_id", "callable_id", "code_id"):
            a, b = row["before_"+field], row["installed_"+field]
            require(integer(a, 1) and integer(b, 1) and a != b and end["before_"+field] == end["restored_"+field] == a
                and end["installed_"+field] == end["observed_exit_"+field] == b, "service callable identity changed")
    return {r["name"]: r for r in sources}


def descendants(by_id, root):
    found = {root["id"]}
    for key in sorted(by_id):
        if by_id[key]["parent_id"] in found:
            found.add(key)
    return [by_id[key] for key in sorted(found) if key != root["id"]]


def one(rows, name, predicate=lambda row: True):
    selected = [r for r in rows if r["name"] == name and predicate(r)]
    require(len(selected) == 1, "missing/extra selected event: " + name)
    return selected[0]


def socket(row):
    require(integer(row["connection"], 1) and all(integer(row[k], 1) and row[k] <= 65535
        for k in ("local_port", "peer_port")) and all(type(row[k]) is str and row[k]
        for k in ("local_host", "peer_host")), "socket identity incomplete")
    return row["local_host"], row["local_port"], row["peer_host"], row["peer_port"]


def span_union(rows):
    total, start, end = 0, None, None
    for row in sorted(rows, key=lambda r: r["start_ns"]):
        a, b = row["start_ns"], row["end_ns"]
        if end is None:
            start, end = a, b
        elif a <= end:
            end = max(end, b)
        else:
            total += end-start
            start, end = a, b
    return total + (0 if end is None else end-start)


def paired_return(app, execute, client_events, worker_events, payload_bytes):
    """Align by owner/order AND reversed actual socket fourtuple, never PID-local ordinal."""
    require(app["parent_id"] is None and execute["owner"] == app["owner"]
        and execute.get("original_return_completed") is True, "application/complete executor owner differs")
    parent = worker_events[execute["parent_id"]]
    require(parent["name"] == "server_message" and same(parent["message_type"], 6), "executor not in normal EXECUTE message")
    cr, wr = descendants(client_events, app), descendants(worker_events, parent)
    require(one(wr, "executor_cpu_completed") is execute, "multiple executions in one response")
    reads = sorted((r for r in cr if r["name"] == "client_readexactly"), key=lambda r: r["start_ns"])
    require(len(reads) == 3 and [r["requested_bytes"] for r in reads[:2]] == [1, 8]
        and integer(reads[2]["requested_bytes"], payload_bytes+1)
        and all(same(r["bytes"], r["requested_bytes"]) for r in reads)
        and all(a["end_ns"] <= b["start_ns"] for a,b in zip(reads, reads[1:])), "complete framed response read differs")
    body = reads[2]; frame_bytes = body["bytes"]
    hashed = one(cr, "frame_payload_sha256", lambda r: r.get("bytes") == frame_bytes and r["start_ns"] >= body["end_ns"])
    require(same(hashed.get("chunks"), 1), "response hash did not consume exactly one complete payload")
    decoded = one(cr, "deserialize_execute_response")
    tensor_decoded = one(descendants(client_events, decoded), "deserialize_tensor")
    encoded = one(wr, "serialize_execute_response")
    tensor_encoded = one(descendants(worker_events, encoded), "serialize_tensor")
    write = one(wr, "worker_write", lambda r: r.get("bytes") == frame_bytes+9)
    drain = one(wr, "worker_drain", lambda r: r["start_ns"] >= write["end_ns"])
    require(encoded["bytes"] == decoded["bytes"] == frame_bytes
        and tensor_encoded["bytes"] == tensor_decoded["bytes"] == payload_bytes, "response/codec byte scope differs")
    client_socket = socket(body)
    require(all(socket(r) == client_socket for r in reads)
        and socket(parent) == client_socket[2:]+client_socket[:2]
        and socket(write) == socket(drain) == socket(parent), "client/server response socket mismatch")
    require(app["start_ns"] <= parent["start_ns"] <= execute["start_ns"] < execute["end_ns"]
        <= encoded["start_ns"] < encoded["end_ns"] <= write["start_ns"]
        and body["end_ns"] >= write["start_ns"] and hashed["end_ns"] <= decoded["start_ns"]
        and decoded["end_ns"] <= app["end_ns"], "aligned response clocks violate observed execution order")
    server_hash = [r for r in wr if r["name"] == "frame_payload_sha256" and r.get("bytes") == frame_bytes]
    require(len(server_hash) <= 1 and all(r.get("chunks") == 1 and encoded["end_ns"] <= r["start_ns"]
        < r["end_ns"] <= write["start_ns"] for r in server_hash), "optional server payload hash clock differs")
    ms = lambda r: (r["end_ns"]-r["start_ns"])/1e6
    top = [execute, encoded, write, drain, *server_hash]
    return {"owner": app["owner"], "stage": app["stage"], "ordinal": app["ordinal"],
        "client_event_id": app["id"], "worker_event_id": execute["id"], "worker_message_id": parent["id"],
        "frame_payload_bytes": frame_bytes, "tensor_bytes": payload_bytes,
        "application_ms": ms(app), "executor_cpu_completed_ms": ms(execute),
        "serialize_ms": ms(encoded), "serialize_tensor_inclusive_ms": ms(tensor_encoded),
        "serialize_end_to_write_start_ms": (write["start_ns"]-encoded["end_ns"])/1e6,
        "worker_write_enqueue_ms": ms(write), "worker_drain_backpressure_ms": ms(drain),
        "optional_worker_payload_hash_ms": None if not server_hash else ms(server_hash[0]),
        "client_header_wait_ms": ms(reads[0])+ms(reads[1]), "client_body_read_wait_ms": ms(body),
        "client_response_hash_ms": ms(hashed), "client_decode_ms": ms(decoded),
        "client_tensor_decode_inclusive_ms": ms(tensor_decoded),
        "worker_selected_span_union_ms": span_union(top)/1e6,
        "client_selected_span_union_ms": span_union([*reads, hashed, decoded])/1e6,
        "post_executor_to_application_return_ms": (app["end_ns"]-execute["end_ns"])/1e6,
        "worker_write_buffer_after_bytes": write.get("write_buffer_after"),
        "timeline_ns": {name: [row["start_ns"], row["end_ns"]] for name, row in
            (("application", app), ("executor", execute), ("serialize", encoded), ("write", write),
             ("drain", drain), ("body_read", body), ("response_hash", hashed), ("decode", decoded))},
        "interpretation": "per-process unions only; read waits overlap server work; codec spans included in serde; untraced gaps not causally assigned"}


def mode_observation(value, worker_trace):
    value = ag.actual_mode(value)
    original = ag.callable_observation(value, mode="timing", arm="instrumented_diagnostic")
    source = next(r for r in worker_trace["sources"] if r["name"] == "executor_cpu_completed")
    require(original["process_object_id"] == source["installed_callable_id"]
        and original["source_file"].endswith("/response_attribution/service_tracing.py")
        and value["qualification_event_count"] == 0, "actual executor is not the selected tracing wrapper")
    return value


def final_observations(report, worker_trace):
    final, base = report["final"], report["spec"]["base_scope"]
    for name in ("client_before_disconnect", "client_after_disconnect"):
        ag.observed_client_resources(final[name], base)
    ag.empty_public_owner(final["closed_state"], "no-owner")
    require(final["closed_state"]["authoritative_host_members"] == []
        and same(final["closed_state"]["all_owned_unique_host_bytes"], 0), "closed public owner retains authoritative host backing")
    stats = final["closed_state"]["store_stats"]
    require(all(same(stats[k], 0) for k in ("entries", "sessions", "resident_states", "parked_states",
        "resident_bytes", "parked_bytes", "pinned_parked_bytes", "host_reserved_bytes"))
        and same(stats["host_capacity_bytes"], base["resources"]["host_state_capacity_bytes"]), "global owner backing retained")
    require(final["events"]["events"] == [], "qualification model instrumentation ran in diagnostic timing episode")
    af.resources(final["worker_resources"]["resources"], base)
    mode_observation(final["worker_resources"]["instrumentation"], worker_trace)


def reduce_report(report, client_trace, worker_trace, load_reference, load_output):
    checks, summaries, geom, client, worker, refs = [], [], None, None, None, None
    def check(name, function):
        try:
            detail = function(); checks.append({"name": name, "passed": True, "detail": detail}); return True
        except Exception as exc:
            checks.append({"name": name, "passed": False, "detail": str(exc)}); return False
    def header():
        nonlocal geom
        geom = specification(report)
        require(len(report["episodes"]) == 2, "one warmup and one observed episode required")
        require(report["episodes"][0]["durable_after_close_ns"] <= report["episodes"][1]["start_ns"],
            "warmup evidence or episode overlaps observed case")
    check("scope_and_history", header)
    def trees():
        nonlocal client, worker
        client, worker = trace_tree(client_trace, "client"), trace_tree(worker_trace, "worker")
        trace_callables(client_trace); trace_callables(worker_trace)
        require(sum(r["name"] == "application_execute" for r in client.values()) == 10
            and sum(r["name"] == "executor_cpu_completed" for r in worker.values()) == 10
            and sum(r["name"] == "server_message" and r.get("message_type") == 6 for r in worker.values()) == 10,
            "complete ten-return client/server history missing or extra")
    check("trace_and_original_restoration", trees)
    if geom is not None:
        check("observed_model_and_placement", lambda: ag.setup_observations(report, geom))
        def references():
            nonlocal refs
            refs = ag.native_references(load_reference, 39, geom["shape"])
        check("complete_native_repetitions_and_intervention", references)
        filenames, claimed = [], []
        for index, ep in enumerate(report.get("episodes", [])[:2]):
            label = "warmup" if index == 0 else "case"
            owner = "r9ag-pilot-"+label+"-cut-39"
            def episode():
                ag.episode_identity(ep, (39, index == 0, owner))
                require(ep["states"] == {}, "timed episode contains intrusive state inventory")
                before, after = mode_observation(ep["mode_before"], worker_trace), mode_observation(ep["mode_after"], worker_trace)
                require(same(before["actual_callable"], after["actual_callable"])
                    and ep["mode_before"]["begin_ns"] <= ep["start_ns"] < ep["close_completed_ns"] <= ep["mode_after"]["end_ns"],
                    "actual tracing mode boundaries do not enclose episode")
                require(all(value["open_episode"] is None or value["open_episode"]["owner"] == owner
                    for value in (before, after)), "mode boundary belongs to another owner")
                summary = {"owner": owner, "cut_count": 39, "warmup": index == 0,
                    **ag.episode_clocks(ep), **ag.episode_resources(ep, report["spec"]["base_scope"], geom), "returns": []}
                summaries.append(summary)
            check(label+".episode_clocks_resources_modes", episode)
            for ordinal, stage in enumerate(STAGES):
                def output():
                    meta = ep["outputs"][stage]
                    ag.output_metadata(meta, ep, stage, geom)
                    require(refs is not None, "independent reference unavailable")
                    ag.compare_output(load_output(meta), stage, refs, geom["shape"])
                    filenames.append(meta["tensor_file"])
                check(label+"."+stage+".complete_output", output)
                def alignment():
                    require(client is not None and worker is not None, "complete event tree unavailable")
                    app = one(list(client.values()), "application_execute", lambda r: r.get("owner") == owner and r.get("stage") == stage)
                    require(same(app["ordinal"], ordinal), "application output order differs")
                    calls = [r for r in ep["calls"] if r["operation"] == stage]
                    require(len(calls) == 1 and calls[0]["start_ns"] <= app["start_ns"] < app["end_ns"] <= calls[0]["end_ns"],
                        "application trace not enclosed by actual completed request")
                    executes = sorted((r for r in worker.values() if r["name"] == "executor_cpu_completed" and r.get("owner") == owner), key=lambda r:r["start_ns"])
                    require(len(executes) == 5, "owned worker forward count differs")
                    result = paired_return(app, executes[ordinal], client, worker, geom["output_bytes"])
                    claimed.append((app["id"], executes[ordinal]["id"]))
                    if summaries and summaries[-1]["owner"] == owner:
                        summaries[-1]["returns"].append(result)
                    return result
                check(label+"."+stage+".aligned_response", alignment)
        check("all_complete_outputs_and_aligned_returns", lambda: require(len(filenames) == len(set(filenames)) == 10
            and len(claimed) == len({a for a,b in claimed}) == len({b for a,b in claimed}) == 10,
            "last/duplicate/unmatched output or execution"))
        check("global_closed_resources", lambda: final_observations(report, worker_trace))
    accepted = bool(checks) and all(r["passed"] for r in checks)
    return {"schema": "r9ah-service-reduction/1", "accepted": accepted,
        "variant": report.get("diagnostic_spec", {}).get("variant"), "checks": checks, "episodes": summaries,
        "capture_custody_qualified": False, "full_output_qualified": accepted,
        "serialized_frame_digest_independently_qualified": False,
        "instrumented_diagnostic": True, "five_cut_matrix": False, "statistical_significance": False,
        "scope": "one cut39 warmup plus one case; aligned observed service spans, not a causal additive decomposition"}


def sealed_file(root, manifest, name):
    path = component.contained(root, name)
    rows = [r for r in manifest["files"] if r["file"] == name]
    require(len(rows) == 1 and path.stat().st_size == rows[0]["bytes"]
        and component.digest(path) == rows[0]["sha256"], "sealed selected evidence differs: "+name)
    return path


def worker_custody(root, report, worker_trace, receipt):
    ready, worker = component.read_json(root/"ready.json"), component.read_json(root/"worker_final.json")
    spec = report["spec"]; base = spec["base_scope"]
    require(ready["scope_sha256"] == worker["scope_sha256"] == ag.fingerprint(spec)
        and ready["arm"] == worker["arm"] == "djinn" and ready["receipt_sha256"] == ag.fingerprint(receipt)
        and integer(ready["pid"], 1) and worker["pid"] == ready["pid"], "saved worker receipt/identity differs")
    mode = mode_observation(worker["instrumentation"], worker_trace)
    require(mode["open_episode"] is None and worker["events"] == report["final"]["events"]["events"] == []
        and worker["resource_failures"] == [] and worker["live_sessions"] == [], "worker instrumentation/resource history failed")
    owners = {ep["owner"] for ep in report["episodes"]}
    require(set(worker["sessions"]) == set(worker["session_leases"]) <= owners, "unexpected/unobserved session lease")
    for owner, lease in worker["session_leases"].items():
        af.closed_lease(lease, owner, present=True)
    require(same(worker["store"], report["final"]["closed_state"]["store_stats"])
        and same(worker["registrations"], report["setup"]["registered"]["registrations"])
        and len(worker["loads"]) == 1 and worker["loads"][0]["success"] is True
        and all(same(worker["loads"][0][k], base["model"][k]) for k in ("model_id", "revision")), "saved model/backing inventory differs")
    af.resources(worker["resources"], base)
    require(len(worker["episodes"]) == len(report["episodes"]) == 2, "saved worker episode missing")
    for observed, ep in zip(worker["episodes"], report["episodes"]):
        require(observed["owner"] == ep["owner"] and observed["begin_ns"] <= ep["start_ns"]
            < ep["close_completed_ns"] <= observed["end_ns"], "worker episode clock/owner differs")
        mode_observation(observed["begin_actual"], worker_trace); mode_observation(observed["end_actual"], worker_trace)
    return ready["pid"]


def guard_custody(path, root, report, source, receipt, actor):
    path = Path(path).resolve(); status = component.read_json(path)
    census_path = path.with_name(path.name.removesuffix(".status.json")+".census.jsonl")
    census = [component.json_value(line) for line in census_path.read_text().splitlines()]
    command = status["command"]
    def resolved_argument(flag):
        value = Path(command[command.index(flag)+1])
        return (value if value.is_absolute() else Path(source["root"])/value).resolve()
    require(command[:4] == [source["environment"]["python_executable"], "-B", "-m", MODULE]
        and command[4:] == source["invocation"][1:]
        and command.count("--out") == command.count("--spec") == 1
        and resolved_argument("--out") == Path(receipt["capture"]).resolve() == root.resolve()
        and "--i-have-gpu-approval" in command, "guard did not execute selected service diagnostic")
    # The driver copies the prospective --spec before acquisition. Resolve a
    # relative invocation against the recorded source root, never audit cwd.
    require(same(component.read_json(resolved_argument("--spec")), report["diagnostic_spec"]),
        "guard prospective diagnostic specification differs")
    require("schema" not in status and status["exclusive_host"] is True and status["returncode"] == 0
        and status["failure"] is None and status["final_gpu_census"] == [] and census
        and 0 < status["elapsed_s"] <= report["spec"]["launch"]["deadline_s"]+30
        and all(r["foreign"] == [] and 0 <= r["elapsed_s"] <= status["elapsed_s"] for r in census)
        and [r["elapsed_s"] for r in census] == sorted(r["elapsed_s"] for r in census)
        and actor in {p["pid"] for r in census for p in r["processes"]}, "guard contamination, missing worker, or cleanup failed")
    return {"status_sha256": component.digest(path), "census_sha256": component.digest(census_path), "samples": len(census)}


def evaluate(capture, *, guard):
    """CPU-only saved-data gate; the separately sealed audit preserves this reader."""
    import torch
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    root = Path(capture).resolve(); manifest = verify(root)
    report = component.read_json(root/"report.json"); specification(report, actual=True)
    client_trace, worker_trace = (component.read_json(root/(role+"_trace.json")) for role in ("client", "worker"))
    spec, diag = report["spec"], report["diagnostic_spec"]
    ref_id = spec["reference_identity"]; ref = Path(ref_id["native_capture"])
    require(component.digest(ref/"manifest.json") == ref_id["native_manifest_sha256"], "reference manifest differs")
    ref_manifest = component.read_json(ref/"manifest.json")
    ref_report = component.read_json(sealed_file(ref, ref_manifest, "result.json")); ag.compatible_reference(report, ref_report)
    old_audit = Path(ref_id["audit_capture"]); verify(old_audit)
    require(component.digest(old_audit/"manifest.json") == ref_id["audit_manifest_sha256"], "reference audit identity differs")
    qualified = component.read_json(old_audit/"reduction.json")
    summary_files = [p for p in (old_audit/"summary.json", old_audit/"raw_summary.json") if p.is_file()]
    require(len(summary_files) == 1 and qualified["accepted"] is True and qualified["full_matrix_qualified"] is True
        and qualified["capture_custody_qualified"] is True, "native full-matrix reference not independently qualified")
    old_summary = component.read_json(summary_files[0])
    require(old_summary["native_manifest_sha256"] == ref_id["native_manifest_sha256"]
        and old_summary["scope_sha256"] == ref_id["base_scope_sha256"], "reference audit/capture binding differs")
    def reference(cut, stage):
        rows = [r for r in ref_report["rows"] if r["cut_count"] == cut]
        require(len(rows) == 1, "reference cut absent or duplicated")
        return af.load_sealed_output(ref, "native_retained", rows[0]["outputs"][stage], ref_manifest)
    def output(meta):
        path = sealed_file(root, manifest, meta["tensor_file"])
        require(path.stat().st_size == meta["file_bytes"] and component.digest(path) == meta["sha256"], "returned output metadata digest differs")
        return torch.load(path, map_location="cpu", weights_only=True)
    result = reduce_report(report, client_trace, worker_trace, reference, output)
    try:
        require(same(component.read_json(root/"diagnostic_spec.json"), diag)
            and same(component.read_json(root/"scope.json"), spec), "saved diagnostic scope differs")
        source = ag.source_custody(root, report)
        hashes = {r["original"]: r["sha256"] for r in source["files"]}
        for trace in (client_trace, worker_trace):
            require(all(hashes.get(r["source_file"]) == r["source_file_sha256"] for r in trace["sources"]),
                "actual trace callable/stdlib source not preserved")
        old_root = Path(diag["qualification_capture"])
        require(component.digest(old_root/"manifest.json") == diag["qualification_manifest_sha256"], "prior functional qualification identity differs")
        old_manifest = component.read_json(old_root/"manifest.json")
        old_report = component.read_json(sealed_file(old_root, old_manifest, "report.json"))
        require(old_report["completed"] is True and old_report["arm"] == "djinn" and old_report["spec"]["mode"] == "qualify"
            and same(old_report["spec"]["base_scope"], spec["base_scope"]), "prior qualification model/input/resources differ")
        old_source = component.read_json(sealed_file(old_root, old_manifest, "source_manifest.json"))
        runtime = lambda value: {r["file"]: r for r in value["files"] if r["file"].startswith("executed_source/djinn/")}
        old_runtime, current_runtime = runtime(old_source), runtime(source)
        require(len(old_runtime) == len(current_runtime) == 287 and set(old_runtime) == set(current_runtime), "complete runtime roster differs")
        changed = []
        for name in old_runtime:
            sealed_file(old_root, old_manifest, name)
            if old_runtime[name]["sha256"] != current_runtime[name]["sha256"]:
                changed.append(name)
        expected = [] if diag["variant"] == "legacy" else ["executed_source/djinn/core/model_execution_serializer.py"]
        require(sorted(changed) == expected, "runtime changed beyond selected Tensor-response assembly intervention")
        receipt = component.read_json(root/"validation_receipt.json")
        require(receipt["schema"] == "r9ag-acquisition-validation/1" and receipt["scope_sha256"] == ag.fingerprint(spec)
            and receipt["checkpoint_manifest_sha256"] == ag.fingerprint(spec["base_scope"]["checkpoint_manifest"])
            and component.HEX.fullmatch(receipt["nonce"]) and integer(receipt["parent_pid"], 1), "full-validation acquisition receipt differs")
        require(set(receipt["files"]) == set(spec["base_scope"]["checkpoint_manifest"])
            and all(same(row["size"], spec["base_scope"]["checkpoint_manifest"][name]["size"])
                and all(integer(row[k]) for k in ("device", "inode", "mtime_ns", "ctime_ns"))
                for name,row in receipt["files"].items()), "checkpoint receipt inventory incomplete")
        require(component.read_json(root/"checkpoint_boundary.json")["unchanged"] is True, "checkpoint changed")
        closure, size = component.read_json(root/"summary.json"), component.read_json(root/"capture_bytes.json")
        require(closure["completed"] is True and closure["acquisition_completed"] is True and closure["failure"] is None
            and closure["client_returncode"] == closure["worker_returncode"] == 0 and closure["source_unchanged"] is True
            and closure["checkpoint_unchanged"] is True, "client/worker acquisition failed")
        require(size["within_limit"] is True and size["limit_bytes"] == spec["base_scope"]["resources"]["evidence_limit_bytes"]
            and 0 < size["observed_before_manifest_bytes"] <= size["limit_bytes"], "evidence cap failed")
        actor = worker_custody(root, report, worker_trace, receipt)
        detail = guard_custody(guard, root, report, source, receipt, actor)
        declared = {m["tensor_file"] for e in report["episodes"] for m in e["outputs"].values()}
        require(len(declared) == 10 and declared == {r["file"] for r in manifest["files"] if r["file"].endswith(".pt")}, "complete output-file inventory differs")
        result["checks"].append({"name": "capture_source_reference_guard_custody", "passed": True,
            "detail": {**detail, "runtime_changed_files": changed, "capture_manifest_sha256": component.digest(root/"manifest.json")}})
        result["capture_custody_qualified"] = True
    except Exception as exc:
        result["checks"].append({"name": "capture_source_reference_guard_custody", "passed": False, "detail": str(exc)})
        result["accepted"] = result["full_output_qualified"] = False
    return result
