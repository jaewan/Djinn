"""Independent saved-data acceptance for the instrumented H100 diagnostic.

This reader does not change the frozen five-cut AG contract or manufacture
missing episodes. Numerical acceptance is separate from inclusive host-span
attribution. Read waits, nested spans and process CPU clocks are not additive.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from OSDI_Evaluation.resubmission_continuation import evidence
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as af
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import reduce as ag, support
from OSDI_Evaluation.resubmission_replay.response_attribution import service_reduce as service

require, same = ag.require, ag.same
MODULE = "OSDI_Evaluation.resubmission_replay.h100_profile.run"
EXPECTED = [(10, True, "r9ag-pilot-warmup-cut-10"),
            (1, False, "r9ag-pilot-case-cut-01"), (39, False, "r9ag-pilot-case-cut-39")]
BASE_METHODS = {"baseline_execute_cpu_completed": "Service._execute_timing",
                "baseline_model_host_return": "Service._core",
                "retained_capture_host_return": "RetainedLlama.capture",
                "retained_resume_fp32_host_return": "RetainedLlama.resume",
                "recompute_forward_fp32_host_return": "RecomputeLlama._forward"}


def specification(report, *, actual=False):
    diag, spec = report["diagnostic_spec"], report["spec"]
    require(set(diag) == {"schema", "arm", "ag_spec", "selected_cuts", "warmup_cuts",
        "qualification_capture", "qualification_manifest_sha256", "qualification_audit",
        "qualification_audit_manifest_sha256", "reference_capture", "reference_manifest_sha256", "diagnostic_mode"}
        and diag["schema"] == "h100-comparative-profile/1" and diag["diagnostic_mode"] in {"spans", "kineto"}
        and same(diag["selected_cuts"], [1, 39]) and same(diag["warmup_cuts"], [10]),
        "prospective diagnostic schema/mode/cuts differ")
    require(report["schema"] == "r9ag-client-report/1" and report["diagnostic_schema"] == "h100-profile-report/1"
        and report["diagnostic_instrumented"] is True and report["completed"] is True
        and not report.get("failure") and report["arm"] == diag["arm"] and report["arm"] in ag.ARMS
        and same(spec, diag["ag_spec"]) and report["scope_sha256"] == ag.fingerprint(spec)
        and spec["mode"] == "pilot" and report["qualification"] == {"controls": []},
        "diagnostic role/scope/completion differs")
    geom = ag.scope_geometry(spec)
    for path, sha in (("qualification_capture", "qualification_manifest_sha256"),
                      ("qualification_audit", "qualification_audit_manifest_sha256"),
                      ("reference_capture", "reference_manifest_sha256")):
        require(Path(diag[path]).is_absolute() and ag.HEX.fullmatch(diag[sha]), "prospective evidence identity absent")
    ref = spec["reference_identity"]
    require(diag["reference_capture"] == ref["native_capture"]
        and diag["reference_manifest_sha256"] == ref["native_manifest_sha256"], "native identity differs")
    if actual:
        require(not geom["small"] and geom["shape"] == [1, 2048, 32000]
            and geom["output_bytes"] == 262144000, "complete actual 13B endpoint required")
    return geom


def baseline_sources(trace):
    role = trace["role"]
    expected = {role+"_wire_"+name for name in ("send_packet", "recv_packet", "read_into")}
    if role == "worker": expected |= set(BASE_METHODS)
    sources, restored = trace["sources"], trace["restoration"]
    require(len(sources) == len(expected) and {r["name"] for r in sources} == expected
        and [r["name"] for r in restored] == [r["name"] for r in reversed(sources)], "baseline tracer roster differs")
    for source, end in zip(sources, reversed(restored)):
        name = source["name"]
        require(source["instrumentation"] == "delegating_profile_wrapper"
            and Path(source["source_file"]).is_absolute() and ag.HEX.fullmatch(source["source_file_sha256"])
            and ag.integer(source["first_line"], minimum=1), "baseline original source absent")
        if name in BASE_METHODS:
            require(source["qualname"] == BASE_METHODS[name], "baseline original method differs")
        else:
            attribute = name.removeprefix(role+"_wire_")
            if attribute == "read_into": attribute = "_read_into"
            require(source["qualname"] == attribute and source["source_file"].endswith("/whitebox_13b_timing/wire.py"),
                "baseline wire method differs")
        require(end["name"] == name and end["target"] == source["target"] and end["foreign_change"] is False
            and end["exact_original_restored"] is True, "baseline wrapper was not restored")
        for field in ("descriptor_id", "callable_id", "code_id"):
            before, installed = source["before_"+field], source["installed_"+field]
            require(ag.integer(before, minimum=1) and ag.integer(installed, minimum=1) and before != installed
                and end["before_"+field] == end["restored_"+field] == before
                and end["installed_"+field] == end["observed_exit_"+field] == installed,
                "baseline wrapper identity/restoration differs")


def trace_tree(trace, role, arm):
    require(trace["schema"] == "h100-profile-trace/1" and trace["role"] == role
        and trace["arm"] == arm and trace["completed"] is True, "trace schema/role/completion differs")
    events = trace["events"]
    require(type(events) is list and 0 < len(events) <= 16384, "trace empty or exceeds bound")
    if arm == "djinn":
        service.trace_callables(trace)
        allowed = set(service.component.WRAPPED) | {role+"_"+name for name in ("write", "drain", "close", "wait_closed")}
        allowed |= {"application_execute", "open_connection", "client_readexactly"} if role == "client" else {
            "server_message", "executor_cpu_completed"}
    else:
        baseline_sources(trace)
        allowed = {role+"_wire_"+name for name in ("send_packet", "recv_packet", "read_into")}
        allowed |= {role+"_socket_sendall", role+"_socket_recv_into"}
        allowed |= {"application_execute"} if role == "client" else set(BASE_METHODS)
    by_id = {}
    for row in events:
        require(ag.integer(row["id"], minimum=1) and row["id"] not in by_id
            and row["role"] == role and row["name"] in allowed and "error" not in row
            and ag.integer(row["start_ns"], minimum=1) and ag.integer(row["end_ns"], minimum=1)
            and row["start_ns"] < row["end_ns"], "invalid/duplicate/failed trace event")
        for clock in ("process_cpu", "thread_cpu"):
            require(ag.integer(row[clock+"_start_ns"]) and ag.integer(row[clock+"_end_ns"])
                and row[clock+"_start_ns"] <= row[clock+"_end_ns"], "CPU trace clock missing/reversed")
        require(ag.integer(row["thread_id"], minimum=1) and row["thread_id"] == row["thread_id_end"],
            "thread CPU span changed OS thread")
        require("bytes" not in row or ag.integer(row["bytes"]), "trace byte count malformed")
        if row["name"].endswith("_wire_read_into"):
            require(all(ag.integer(row[k]) for k in ("requested_bytes", "recv_calls", "recv_bytes",
                "recv_wall_ns", "recv_process_cpu_ns", "recv_thread_cpu_ns"))
                and row["recv_bytes"] == row["requested_bytes"] and row["recv_calls"] > 0,
                "bounded receive counters do not cover complete payload")
        by_id[row["id"]] = row
    require(set(by_id) == set(range(1, len(events)+1))
        and [r["end_ns"] for r in events] == sorted(r["end_ns"] for r in events)
        and [by_id[i]["start_ns"] for i in sorted(by_id)] == sorted(r["start_ns"] for r in events),
        "trace start/completion order differs")
    for row in events:
        parent = row["parent_id"]
        if parent is not None:
            require(ag.integer(parent, minimum=1) and parent < row["id"] and parent in by_id
                and by_id[parent]["start_ns"] <= row["start_ns"] < row["end_ns"] <= by_id[parent]["end_ns"],
                "trace parent absent or escaped")
    return by_id


def mode_observation(value, trace):
    observed = ag.actual_mode(value)
    current = ag.callable_observation(observed, mode="timing", arm="instrumented_diagnostic")
    name = "executor_cpu_completed" if trace["arm"] == "djinn" else "baseline_execute_cpu_completed"
    source = next(r for r in trace["sources"] if r["name"] == name)
    suffix = "/response_attribution/service_tracing.py" if trace["arm"] == "djinn" else "/h100_profile/tracing.py"
    require(current["source_file"].endswith(suffix) and observed["qualification_event_count"] == 0,
        "actual callable is not the declared tracing wrapper")
    if trace["arm"] == "djinn":
        require(current["process_object_id"] == source["installed_callable_id"], "Djinn tracing object differs")
    else:
        # Service records id(bound_method), while descriptor provenance records
        # id(function). Its observed __wrapped__ chain identifies that function.
        body = current["unwrapped_body"]
        require(body["process_object_id"] == source["before_callable_id"]
            and body["source_file"] == source["source_file"] and body["source_sha256"] == source["source_file_sha256"]
            and body["first_line"] == source["first_line"], "baseline wrapped original differs")
    return observed


def episode_mode(ep, trace):
    before, after = (mode_observation(ep[name], trace) for name in ("mode_before", "mode_after"))
    require(same(before["actual_callable"], after["actual_callable"])
        and ep["mode_before"]["begin_ns"] <= ep["start_ns"] < ep["close_completed_ns"] <= ep["mode_after"]["end_ns"]
        and all(v["open_episode"] is None or v["open_episode"]["owner"] == ep["owner"] for v in (before, after)),
        "tracing mode boundary differs from owned episode")


def reduce_report(report, client_trace, worker_trace, load_reference, load_output):
    checks, summaries, geom, client, worker = [], [], None, None, None
    def check(name, operation):
        try:
            detail = operation()
            checks.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:
            checks.append({"name": name, "passed": False, "detail": str(exc)})
    def scope():
        nonlocal geom
        geom = specification(report)
        require(len(report["episodes"]) == len(EXPECTED), "exact three-episode history required")
    check("scope_and_history", scope)
    def trees():
        nonlocal client, worker
        client = trace_tree(client_trace, "client", report["arm"])
        worker = trace_tree(worker_trace, "worker", report["arm"])
        worker_name = "executor_cpu_completed" if report["arm"] == "djinn" else "baseline_execute_cpu_completed"
        require(sum(r["name"] == "application_execute" for r in client.values()) == 15
            and sum(r["name"] == worker_name for r in worker.values()) == 15, "exact fifteen client/worker returns required")
    check("trace_clocks_sources_restoration", trees)
    if geom is not None:
        check("setup_model_cpu_client_and_resources", lambda: ag.setup_observations(report, geom))
        filenames, paired, previous_end = [], [], None
        for index, expected in enumerate(EXPECTED):
            cut, warmup, owner = expected
            ep = report["episodes"][index] if index < len(report["episodes"]) else {}
            prefix = ("warmup" if warmup else "case")+f".cut-{cut:02d}."
            check(prefix+"identity", lambda: ag.episode_identity(ep, expected))
            def episode():
                require(ep["completed"] is True and not ep.get("error") and ep["states"] == {}, "episode incomplete/intrusive")
                require(previous_end is None or previous_end <= ep["start_ns"], "episodes/evidence overlap")
                episode_mode(ep, worker_trace)
                value = {"owner": owner, "cut_count": cut, "warmup": warmup,
                         **ag.episode_clocks(ep), **ag.episode_resources(ep, report["spec"]["base_scope"], geom), "returns": []}
                summaries.append(value)
            check(prefix+"clocks_resources_modes", episode)
            previous_end = ep.get("durable_after_close_ns", previous_end)
            refs = None
            def references():
                nonlocal refs
                refs = ag.native_references(load_reference, cut, geom["shape"])
            check(prefix+"independent_repeated_native_references", references)
            for ordinal, stage in enumerate(ag.STAGES):
                def output():
                    meta = ep["outputs"][stage]
                    ag.output_metadata(meta, ep, stage, geom)
                    require(refs is not None, "independent reference unavailable")
                    ag.compare_output(load_output(meta), stage, refs, geom["shape"])
                    filenames.append(meta["tensor_file"])
                check(prefix+"output."+stage, output)
                def alignment():
                    require(client is not None and worker is not None, "trace unavailable")
                    app = service.one(list(client.values()), "application_execute",
                        lambda r: r.get("owner") == owner and r.get("stage") == stage)
                    call = next(r for r in ep["calls"] if r["operation"] == stage)
                    require(app["ordinal"] == ordinal and call["start_ns"] <= app["start_ns"] < app["end_ns"] <= call["end_ns"],
                        "application span not aligned to completed request")
                    name = "executor_cpu_completed" if report["arm"] == "djinn" else "baseline_execute_cpu_completed"
                    candidates = [r for r in worker.values() if r["name"] == name
                        and app["start_ns"] <= r["start_ns"] < r["end_ns"] <= app["end_ns"]]
                    require(len(candidates) == 1, "missing/ambiguous worker return within client request")
                    execute = candidates[0]
                    if report["arm"] == "djinn":
                        require(execute.get("owner") == owner, "Djinn executed another owner")
                        result = service.paired_return(app, execute, client, worker, geom["output_bytes"])
                    else:
                        require(execute["owner"] == owner, "baseline executed another owner")
                        clocks = [execute[k] for k in ("worker_start_ns", "model_returned_ns", "cpu_materialized_ns")]
                        require(execute["start_ns"] <= clocks[0] <= clocks[1] <= clocks[2] <= execute["end_ns"],
                            "baseline original host/materialization clocks differ")
                        require(execute["output_d2h_payload_bytes"] == geom["output_bytes"]
                            and execute["raw_output_dtype"] == "torch.float32"
                            and execute["output_materialization"] == "blocking_cpu_contiguous_no_dtype_cast"
                            and execute["model_returned_boundary"] == "host_return_not_kernel_completion",
                            "baseline full output materialization differs")
                        for key in ("worker_start_ns", "model_returned_ns", "cpu_materialized_ns", "output_d2h_payload_bytes"):
                            require(ep["outputs"][stage]["metrics"][key] == execute[key], "worker trace differs from returned metadata")
                        children = service.descendants(worker, execute)
                        core = service.one(children, "baseline_model_host_return")
                        algorithm = "recompute_forward_fp32_host_return" if report["arm"] == "recompute" else (
                            "retained_capture_host_return" if stage in {"capture", "donor_capture"} else "retained_resume_fp32_host_return")
                        service.one(children, algorithm)
                        require(core["end_ns"] <= clocks[1], "model span exceeds original host-return boundary")
                        reads = [r for r in service.descendants(client, app) if r["name"] == "client_wire_read_into"
                                 and r["requested_bytes"] == geom["output_bytes"]]
                        require(len(reads) == 1 and reads[0]["recv_bytes"] == geom["output_bytes"], "complete socket payload read unobserved")
                        result = {"application_ms": (app["end_ns"]-app["start_ns"])/1e6,
                            "model_host_return_ms": (clocks[1]-clocks[0])/1e6,
                            "cpu_materialization_ms": (clocks[2]-clocks[1])/1e6,
                            "interpretation": "inclusive host boundaries; model host return is not completed GPU compute"}
                    result["stage"] = stage
                    result["application_process_cpu_ms"] = (app["process_cpu_end_ns"]-app["process_cpu_start_ns"])/1e6
                    result["worker_process_cpu_ms"] = (execute["process_cpu_end_ns"]-execute["process_cpu_start_ns"])/1e6
                    paired.append((app["id"], execute["id"]))
                    if summaries and summaries[-1]["owner"] == owner: summaries[-1]["returns"].append(result)
                check(prefix+"trace_alignment."+stage, alignment)
        check("distinct_full_outputs", lambda: require(len(filenames) == len(set(filenames)) == 15, "missing/aliased full outputs"))
        check("all_returns_aligned", lambda: require(len(paired) == len({a for a,b in paired}) == len({b for a,b in paired}) == 15,
            "missing/duplicate return alignment"))
        def final():
            if report["arm"] == "djinn": service.final_observations(report, worker_trace)
            else: ag.final_observations(report)
            mode_observation(report["final"]["worker_resources"], worker_trace)
        check("final_resources_cleanup_and_mode", final)
    numerical = [r for r in checks if ".output." in r["name"] or r["name"].endswith("independent_repeated_native_references")]
    accepted = bool(checks) and all(r["passed"] for r in checks)
    return {"schema": "h100-profile-reduction/1", "accepted": accepted, "arm": report.get("arm"),
        "checks": checks, "episodes": summaries, "numerical_full_output_qualified": len(numerical) == 18 and all(r["passed"] for r in numerical),
        "capture_custody_qualified": False, "instrumented_diagnostic": True, "five_cut_matrix": False,
        "comparative_pilot_qualified": False, "statistical_significance": False,
        "scope": "cut10 warmup then cut1/cut39; full-output instrumented diagnostic; inclusive spans are not additive causal attribution"}


def worker_custody(root, report, worker_trace, receipt):
    arm, spec = report["arm"], report["spec"]
    if arm != "djinn":
        actor = ag.saved_worker_custody(root, report, None, receipt)
        saved = support.read_json(root / "worker_result.json")
        mode_observation(saved["instrumentation"], worker_trace)
        for ep in saved["episodes"]:
            mode_observation(ep["begin_actual"], worker_trace)
            mode_observation(ep["end_actual"], worker_trace)
        return actor
    ready, worker = (support.read_json(root / name) for name in ("ready.json", "worker_final.json"))
    require(ready["scope_sha256"] == worker["scope_sha256"] == ag.fingerprint(spec)
        and ready["arm"] == worker["arm"] == arm and ready["receipt_sha256"] == ag.fingerprint(receipt)
        and ag.integer(ready["pid"], minimum=1) and worker["pid"] == ready["pid"], "worker receipt/identity differs")
    actual = mode_observation(worker["instrumentation"], worker_trace)
    require(actual["open_episode"] is None and worker["events"] == report["final"]["events"]["events"] == []
        and worker["resource_failures"] == [] and worker["live_sessions"] == [], "worker state/event cleanup failed")
    owners = {ep["owner"] for ep in report["episodes"]}
    require(set(worker["sessions"]) == set(worker["session_leases"]) <= owners, "unexpected session lease")
    for owner, lease in worker["session_leases"].items(): af.closed_lease(lease, owner, present=True)
    require(same(worker["store"], report["final"]["closed_state"]["store_stats"])
        and same(worker["registrations"], report["setup"]["registered"]["registrations"])
        and len(worker["loads"]) == 1 and worker["loads"][0]["success"] is True
        and all(same(worker["loads"][0][k], spec["base_scope"]["model"][k]) for k in ("model_id", "revision")),
        "saved model/backing inventory differs")
    af.resources(worker["resources"], spec["base_scope"])
    require(len(worker["episodes"]) == len(report["episodes"]) == 3, "worker episode inventory differs")
    for observed, ep in zip(worker["episodes"], report["episodes"]):
        require(observed["owner"] == ep["owner"] and observed["begin_ns"] <= ep["start_ns"]
            < ep["close_completed_ns"] <= observed["end_ns"], "worker episode owner/clocks differ")
        mode_observation(observed["begin_actual"], worker_trace)
        mode_observation(observed["end_actual"], worker_trace)
    return ready["pid"]


def guard_custody(path, root, report, source, receipt, actor):
    path = Path(path).resolve()
    status = support.read_json(path)
    census_path = path.with_name(path.name.removesuffix(".status.json")+".census.jsonl")
    census = [json.loads(line) for line in census_path.read_text().splitlines()]
    command = status["command"]
    require(len(command) == 9 and command[:4] == [source["environment"]["python_executable"], "-B", "-m", MODULE]
        and command[4:] == source["invocation"][1:] and command[4] == "--spec" and command[6] == "--out"
        and command[8] == "--i-have-gpu-approval" and command[7] == str(root) == receipt["capture"]
        and Path(command[5]).is_absolute(), "guard did not directly execute this scoped diagnostic")
    matches = [r for r in source["files"] if r["original"] == command[5]]
    require(len(matches) == 1 and same(support.read_json(root / matches[0]["file"]), report["diagnostic_spec"]),
        "guard scope missing/different in executed source snapshot")
    require("schema" not in status and status["exclusive_host"] is True and status["returncode"] == 0
        and status["failure"] is None and status["final_gpu_census"] == [] and census
        and 0 < status["elapsed_s"] <= report["spec"]["launch"]["deadline_s"]+30
        and all(r["foreign"] == [] and 0 <= r["elapsed_s"] <= status["elapsed_s"] for r in census)
        and [r["elapsed_s"] for r in census] == sorted(r["elapsed_s"] for r in census)
        and actor in {p["pid"] for r in census for p in r["processes"]}, "guard exclusion/cleanup/census failed")
    return {"status_sha256": evidence.digest(path), "census_sha256": evidence.digest(census_path), "samples": len(census)}


def reference_binding(spec):
    ref_id = spec["reference_identity"]
    root = Path(ref_id["native_capture"])
    require(evidence.digest(root / "manifest.json") == ref_id["native_manifest_sha256"], "native manifest differs")
    manifest = support.read_json(root / "manifest.json")
    report = support.read_json(service.sealed_file(root, manifest, "result.json"))
    old = Path(ref_id["audit_capture"])
    evidence.verify(old)
    require(evidence.digest(old / "manifest.json") == ref_id["audit_manifest_sha256"], "native audit identity differs")
    result = support.read_json(old / "reduction.json")
    files = [p for p in (old / "summary.json", old / "raw_summary.json") if p.is_file()]
    require(len(files) == 1 and result["accepted"] is True and result["full_matrix_qualified"] is True
        and result["capture_custody_qualified"] is True, "native full matrix not qualified")
    summary = support.read_json(files[0])
    require(summary["native_manifest_sha256"] == ref_id["native_manifest_sha256"]
        and summary["scope_sha256"] == ref_id["base_scope_sha256"], "native audit binding differs")
    return root, manifest, report


def qualification_binding(diag, source):
    old, audit = Path(diag["qualification_capture"]), Path(diag["qualification_audit"])
    require(evidence.digest(old / "manifest.json") == diag["qualification_manifest_sha256"], "qualification manifest differs")
    manifest = support.read_json(old / "manifest.json")
    report = support.read_json(service.sealed_file(old, manifest, "report.json"))
    require(report["completed"] is True and report["arm"] == diag["arm"] and report["spec"]["mode"] == "qualify"
        and same(report["spec"]["base_scope"], diag["ag_spec"]["base_scope"]), "qualified arm/config differs")
    evidence.verify(audit)
    require(evidence.digest(audit / "manifest.json") == diag["qualification_audit_manifest_sha256"], "qualification audit changed")
    done, reduced = (support.read_json(audit / name) for name in ("completion.json", "reduction.json"))
    require(done["accepted"] is True and done["arm"] == diag["arm"] and done["mode"] == "qualify"
        and done["capture"] == str(old) and done["capture_manifest_sha256"] == diag["qualification_manifest_sha256"]
        and reduced["accepted"] is True and reduced["capture_custody_qualified"] is True
        and reduced["checks"] and all(r["passed"] is True for r in reduced["checks"]), "qualification audit did not accept this capture")
    previous = support.read_json(service.sealed_file(old, manifest, "source_manifest.json"))
    prefixes = ("executed_source/djinn/", "executed_source/OSDI_Evaluation/resubmission_replay/whitebox_13b_timing/",
                "executed_source/OSDI_Evaluation/resubmission_replay/whitebox_13b_actual/")
    def selected(packet):
        return {r["file"]: r["sha256"] for r in packet["files"] if r["file"].startswith(prefixes)}
    require(selected(previous) and selected(previous) == selected(source), "qualified runtime/algorithms changed")


def evaluate(capture, *, guard):
    import torch
    root = Path(capture).resolve()
    manifest = evidence.verify(root)
    report = support.read_json(root / "report.json")
    specification(report, actual=True)
    client, worker = (support.read_json(root / (role+"_trace.json")) for role in ("client", "worker"))
    spec, diag = report["spec"], report["diagnostic_spec"]
    ref, ref_manifest, ref_report = reference_binding(spec)
    ag.compatible_reference(report, ref_report)
    def reference(cut, stage):
        rows = [r for r in ref_report["rows"] if r["cut_count"] == cut]
        require(len(rows) == 1, "native cut missing/duplicate")
        return af.load_sealed_output(ref, "native_retained", rows[0]["outputs"][stage], ref_manifest)
    def output(meta):
        path = service.sealed_file(root, manifest, meta["tensor_file"])
        require(path.stat().st_size == meta["file_bytes"] and evidence.digest(path) == meta["sha256"], "full output metadata differs")
        return torch.load(path, map_location="cpu", weights_only=True)
    result = reduce_report(report, client, worker, reference, output)
    try:
        require(same(support.read_json(root / "diagnostic_spec.json"), diag)
            and same(support.read_json(root / "scope.json"), spec), "saved diagnostic/base specification differs")
        source = ag.source_custody(root, report)
        hashes = {r["original"]: r["sha256"] for r in source["files"]}
        for trace in (client, worker):
            require(all(hashes.get(r["source_file"]) == r["source_file_sha256"] for r in trace["sources"]),
                "traced source/stdlib provenance not captured")
        require(all(any(r["file"].endswith("/h100_profile/"+name) for r in source["files"])
            for name in ("run.py", "tracing.py", "audit.py")), "new diagnostic sources absent")
        qualification_binding(diag, source)
        receipt = support.read_json(root / "validation_receipt.json")
        require(receipt["schema"] == "r9ag-acquisition-validation/1" and receipt["scope_sha256"] == ag.fingerprint(spec)
            and receipt["checkpoint_manifest_sha256"] == ag.fingerprint(spec["base_scope"]["checkpoint_manifest"])
            and ag.HEX.fullmatch(receipt["nonce"]) and ag.integer(receipt["parent_pid"], minimum=1)
            and set(receipt["files"]) == set(spec["base_scope"]["checkpoint_manifest"]), "checkpoint validation receipt differs")
        for name, row in receipt["files"].items():
            require(same(row["size"], spec["base_scope"]["checkpoint_manifest"][name]["size"])
                and all(ag.integer(row[k]) for k in ("device", "inode", "mtime_ns", "ctime_ns")), "checkpoint file identity incomplete")
        require(support.read_json(root / "checkpoint_boundary.json")["unchanged"] is True, "checkpoint changed")
        closure, size = (support.read_json(root / name) for name in ("summary.json", "capture_bytes.json"))
        require(closure["completed"] is True and closure["acquisition_completed"] is True and closure["failure"] is None
            and closure["client_returncode"] == closure["worker_returncode"] == 0 and closure["source_unchanged"] is True
            and closure["checkpoint_unchanged"] is True, "client/worker closure failed")
        require(size["within_limit"] is True and size["limit_bytes"] == spec["base_scope"]["resources"]["evidence_limit_bytes"]
            and 0 < size["observed_before_manifest_bytes"] <= size["limit_bytes"], "capture size budget failed")
        actor = worker_custody(root, report, worker, receipt)
        detail = guard_custody(guard, root, report, source, receipt, actor)
        declared = {m["tensor_file"] for ep in report["episodes"] for m in ep["outputs"].values()}
        require(len(declared) == 15 and declared == {r["file"] for r in manifest["files"] if r["file"].endswith(".pt")},
            "saved tensor inventory differs from fifteen complete returns")
        if diag["diagnostic_mode"] == "kineto":
            kernel = support.read_json(service.sealed_file(root, manifest, "kernel_profile.json"))
            trace_path = service.sealed_file(root, manifest, "kernel_trace.json")
            expected_span = "executor_cpu_completed" if report["arm"] == "djinn" else "baseline_execute_cpu_completed"
            require(kernel["schema"] == "h100-kernel-profile/1" and kernel["completed"] is True
                and kernel["role"] == "worker" and kernel["selection"] == {
                    "owner": "r9ag-pilot-case-cut-39", "ordinal": 2, "ordinal_base": 0, "stage": "identity", "span": expected_span}
                and kernel["heavy_diagnostic"] is True and kernel["performance_comparison"] is False
                and kernel["activities_requested"] == ["CPU", "CUDA"]
                and all(kernel[k] is False for k in ("record_shapes", "profile_memory", "with_stack", "with_flops", "with_modules"))
                and trace_path.stat().st_size > 0 and kernel["trace_file"] == "kernel_trace.json"
                and any("CUDA" in name.upper() and count > 0 for name, count in kernel["devices_observed"].items()),
                "selected heavy profile missing or CUDA activity unobserved")
            result["heavy_diagnostic"] = True
            result["wall_time_comparable_to_light_or_pilot"] = False
        result["checks"].append({"name": "capture_source_checkpoint_reference_guard_custody", "passed": True, "detail": detail})
        result["capture_custody_qualified"] = True
    except Exception as exc:
        result["checks"].append({"name": "capture_source_checkpoint_reference_guard_custody", "passed": False, "detail": str(exc)})
        result["accepted"] = False
    return result


def audit(capture, guard, out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("saved-data audit requires hidden CUDA and -B")
    import torch
    torch.set_num_threads(1)
    capture, guard, out = (Path(p).resolve() for p in (capture, guard, out))
    census = guard.with_name(guard.name.removesuffix(".status.json")+".census.jsonl")
    support.snapshot(out, extra=[*Path(__file__).parent.glob("*.py"), Path(service.__file__),
        Path(service.component.__file__), guard, census, capture / "manifest.json"])
    try:
        result = evaluate(capture, guard=guard)
    except BaseException as exc:
        result = {"schema": "h100-profile-reduction/1", "accepted": False,
                  "failure": repr(exc), "traceback": traceback.format_exc()}
    boundary = support.source_boundary(out)
    support.write_json(out / "source_boundary.json", boundary)
    result["accepted"] &= boundary["unchanged"]
    support.write_json(out / "reduction.json", result)
    done = {"schema": "h100-profile-audit/1", "accepted": result["accepted"], "capture": str(capture),
            "capture_manifest_sha256": evidence.digest(capture / "manifest.json"), "gpu_executed": False,
            "source_unchanged": boundary["unchanged"], "arm": result.get("arm")}
    support.write_json(out / "completion.json", done)
    evidence.seal(out)
    print(json.dumps({**done, "failed_checks": [r for r in result.get("checks", []) if not r["passed"]],
                      "failure": result.get("failure")}), flush=True)
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "guard", "out"): parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(audit(args.capture, args.guard, args.out))
