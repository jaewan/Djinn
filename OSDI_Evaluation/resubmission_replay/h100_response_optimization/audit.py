"""Independent saved-data reader for the versioned H100 response experiment.

The original and bounded response paths have distinct, mandatory trace
contracts. Both retain the same full-output numerical, lifetime, resource,
source-identity, checkpoint and exclusive-launch gates. These three diagnostic
episodes do not substitute for the separately admitted five-cut qualification.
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
from OSDI_Evaluation.resubmission_replay.h100_profile import audit as prior

require, same = ag.require, ag.same
MODULE = "OSDI_Evaluation.resubmission_replay.h100_response_optimization.run"
EXPECTED = prior.EXPECTED
CHUNK_BYTES = 1024 * 1024
HIGH_WATER_BYTES = CHUNK_BYTES
QUEUE_BOUND_BYTES = HIGH_WATER_BYTES + CHUNK_BYTES + 9
trace_tree = prior.trace_tree
mode_observation = prior.mode_observation
episode_mode = prior.episode_mode
worker_custody = prior.worker_custody
reference_binding = prior.reference_binding
qualification_binding = prior.qualification_binding


def specification(report, *, actual=False):
    diag, spec = report["diagnostic_spec"], report["spec"]
    require(set(diag) == {"schema", "arm", "variant", "ag_spec", "selected_cuts", "warmup_cuts",
        "qualification_capture", "qualification_manifest_sha256", "qualification_audit",
        "qualification_audit_manifest_sha256", "reference_capture", "reference_manifest_sha256", "diagnostic_mode"}
        and diag["schema"] == "h100-response-optimization/1" and diag["diagnostic_mode"] == "spans"
        and diag["variant"] in {"original", "bounded_response"}
        and same(diag["selected_cuts"], [1, 39]) and same(diag["warmup_cuts"], [10]),
        "prospective response schema/variant/mode/cuts differ")
    require(report["schema"] == "r9ag-client-report/1"
        and report["diagnostic_schema"] == "h100-response-optimization-report/1"
        and report["diagnostic_instrumented"] is True and report["completed"] is True
        and not report.get("failure") and report["arm"] == diag["arm"] == "djinn"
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


def paired_return(app, execute, client_events, worker_events, payload_bytes, variant):
    """Account complete framed returns without adding overlapping socket waits.

    Passive spans observe lengths and queue sizes, not tensor bytes or Python
    buffer types. Qualified source identity and complete saved-output equality
    supply those distinct obligations; a timestamp is not proof of ownership.
    """
    require(variant in {"original", "bounded_response"}, "unknown response variant")
    require(app["parent_id"] is None and execute["owner"] == app["owner"]
        and execute.get("original_return_completed") is True, "application/complete executor owner differs")
    parent = worker_events[execute["parent_id"]]
    require(parent["parent_id"] is None and parent["name"] == "server_message"
        and same(parent["message_type"], 6), "executor not in one root normal EXECUTE message")
    cr, wr = service.descendants(client_events, app), service.descendants(worker_events, parent)
    require(service.one(wr, "executor_cpu_completed") is execute, "multiple executions in one response")
    reads = sorted((r for r in cr if r["name"] == "client_readexactly"), key=lambda r: r["start_ns"])
    require(len(reads) == 3 and [r["requested_bytes"] for r in reads[:2]] == [1, 8]
        and ag.integer(reads[2]["requested_bytes"], minimum=payload_bytes+1)
        and all(same(r["bytes"], r["requested_bytes"]) for r in reads)
        and all(a["end_ns"] <= b["start_ns"] for a, b in zip(reads, reads[1:])),
        "complete framed response read differs")
    body = reads[2]
    frame_bytes = body["bytes"]
    decoded = service.one(cr, "deserialize_execute_response")
    tensor_decoded = service.one(service.descendants(client_events, decoded), "deserialize_tensor")
    encoded = service.one(wr, "serialize_execute_response")
    tensor_encoded = service.one(service.descendants(worker_events, encoded), "serialize_tensor")
    require(encoded["bytes"] == decoded["bytes"] == frame_bytes
        and tensor_encoded["bytes"] == tensor_decoded["bytes"] == payload_bytes, "response/codec byte scope differs")
    writes = sorted((r for r in wr if r["name"] == "worker_write"), key=lambda r: r["start_ns"])
    drains = sorted((r for r in wr if r["name"] == "worker_drain"), key=lambda r: r["start_ns"])
    require(writes and drains, "response writes/drains absent")
    client_socket = service.socket(body)
    worker_socket = service.socket(parent)
    require(all(service.socket(r) == client_socket for r in reads)
        and worker_socket == client_socket[2:]+client_socket[:2]
        and all(service.socket(r) == worker_socket and r["connection"] == parent["connection"]
            and r["parent_id"] == parent["id"] for r in [*writes, *drains]),
        "client/server response socket or direct parent mismatch")
    require(all(r["connection"] == body["connection"] for r in reads), "client response connection changed")
    response_hashes = [r for r in cr if r["name"] == "frame_payload_sha256"
        and (r.get("bytes") == frame_bytes or r["start_ns"] >= body["end_ns"])]
    if variant == "original":
        require(len(writes) == len(drains) == 1 and writes[0]["bytes"] == frame_bytes+9
            and writes[0]["end_ns"] <= drains[0]["start_ns"], "original combined write/drain contract differs")
        require(len(response_hashes) == 1 and response_hashes[0].get("bytes") == frame_bytes
            and response_hashes[0].get("chunks") == 1
            and body["end_ns"] <= response_hashes[0]["start_ns"] < response_hashes[0]["end_ns"] <= decoded["start_ns"],
            "original response requires exactly one complete post-receive payload hash")
    else:
        require(response_hashes == [], "disabled receipt policy performed a response payload hash")
        quotient, remainder = divmod(frame_bytes, CHUNK_BYTES)
        expected_sizes = [9] + [CHUNK_BYTES] * quotient + ([remainder] if remainder else [])
        require([r["bytes"] for r in writes] == expected_sizes,
            "bounded header/chunk count, size or remainder order differs")
        # The helper settles prior writes, then drains each header/body write,
        # restores the previous watermarks, and drains that final boundary.
        sequence = sorted([*writes, *drains], key=lambda r: r["start_ns"])
        expected_names = ["worker_drain"] + [name for _ in writes for name in ("worker_write", "worker_drain")] + ["worker_drain"]
        require(len(drains) == len(writes)+2 and [r["name"] for r in sequence] == expected_names
            and all(a["end_ns"] <= b["start_ns"] for a, b in zip(sequence, sequence[1:])),
            "bounded initial/per-write/final drain schedule differs")
        require(all(ag.integer(r.get(key)) and r[key] <= QUEUE_BOUND_BYTES
            for r in sequence for key in ("write_buffer_before", "write_buffer_after")),
            "observed write queue exceeds bounded high-water plus one chunk")
        require(all(r["write_buffer_after"] <= HIGH_WATER_BYTES for r in drains),
            "drain did not restore the bounded producer watermark")
    require(sum(r["bytes"] for r in writes) == frame_bytes+9, "complete framed send byte count differs")
    first, last = writes[0], writes[-1]
    require(app["start_ns"] <= parent["start_ns"] <= execute["start_ns"] < execute["end_ns"]
        <= encoded["start_ns"] < encoded["end_ns"] <= min(first["start_ns"], drains[0]["start_ns"])
        and body["end_ns"] >= last["start_ns"] and body["end_ns"] <= decoded["start_ns"]
        and decoded["end_ns"] <= app["end_ns"], "aligned response clocks violate completed execution/send/receive order")
    server_hash = [r for r in wr if r["name"] == "frame_payload_sha256" and r.get("bytes") == frame_bytes]
    require(server_hash == [], "disabled server receipt policy performed a response payload hash")
    ms = lambda r: (r["end_ns"]-r["start_ns"])/1e6
    timeline = {name: [row["start_ns"], row["end_ns"]] for name, row in
        (("application", app), ("executor", execute), ("serialize", encoded), ("body_read", body), ("decode", decoded))}
    timeline.update(write=[first["start_ns"], last["end_ns"]],
        drain=[drains[0]["start_ns"], drains[-1]["end_ns"]],
        response_hash=None if not response_hashes else [response_hashes[0]["start_ns"], response_hashes[0]["end_ns"]])
    return {"owner": app["owner"], "stage": app["stage"], "ordinal": app["ordinal"], "variant": variant,
        "client_event_id": app["id"], "worker_event_id": execute["id"], "worker_message_id": parent["id"],
        "frame_payload_bytes": frame_bytes, "tensor_bytes": payload_bytes,
        "application_ms": ms(app), "executor_cpu_completed_ms": ms(execute),
        "serialize_ms": ms(encoded), "serialize_tensor_inclusive_ms": ms(tensor_encoded),
        "serialize_end_to_write_start_ms": (first["start_ns"]-encoded["end_ns"])/1e6,
        "worker_write_enqueue_ms": sum(ms(r) for r in writes),
        "worker_drain_backpressure_ms": sum(ms(r) for r in drains),
        "worker_write_count": len(writes), "worker_drain_count": len(drains),
        "optional_worker_payload_hash_ms": None,
        "client_header_wait_ms": ms(reads[0])+ms(reads[1]), "client_body_read_wait_ms": ms(body),
        "client_response_hash_ms": sum(ms(r) for r in response_hashes), "client_response_hash_count": len(response_hashes),
        "client_decode_ms": ms(decoded), "client_tensor_decode_inclusive_ms": ms(tensor_decoded),
        "worker_selected_span_union_ms": service.span_union([execute, encoded, *writes, *drains])/1e6,
        "client_selected_span_union_ms": service.span_union([*reads, *response_hashes, decoded])/1e6,
        "post_executor_to_application_return_ms": (app["end_ns"]-execute["end_ns"])/1e6,
        "worker_write_buffer_after_bytes": max(r["write_buffer_after"] for r in writes),
        "timeline_ns": timeline,
        "write_segments_ns": [[r["start_ns"], r["end_ns"]] for r in writes],
        "drain_segments_ns": [[r["start_ns"], r["end_ns"]] for r in drains],
        "interpretation": "inclusive host spans; read waits overlap server work; write envelope includes interleaved drains; no additive CPU/socket causal attribution"}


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
        client = trace_tree(client_trace, "client", "djinn")
        worker = trace_tree(worker_trace, "worker", "djinn")
        require(sum(r["name"] == "application_execute" for r in client.values()) == 15
            and sum(r["name"] == "executor_cpu_completed" for r in worker.values()) == 15
            and sum(r["name"] == "server_message" and r.get("message_type") == 6 for r in worker.values()) == 15,
            "exact fifteen client/worker returns required")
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
                    execute = service.one(list(worker.values()), "executor_cpu_completed",
                        lambda r: app["start_ns"] <= r["start_ns"] < r["end_ns"] <= app["end_ns"])
                    result = paired_return(app, execute, client, worker, geom["output_bytes"], report["diagnostic_spec"]["variant"])
                    result["application_process_cpu_ms"] = (app["process_cpu_end_ns"]-app["process_cpu_start_ns"])/1e6
                    result["worker_process_cpu_ms"] = (execute["process_cpu_end_ns"]-execute["process_cpu_start_ns"])/1e6
                    paired.append((app["id"], execute["id"]))
                    if summaries and summaries[-1]["owner"] == owner: summaries[-1]["returns"].append(result)
                check(prefix+"trace_alignment."+stage, alignment)
        check("distinct_full_outputs", lambda: require(len(filenames) == len(set(filenames)) == 15, "missing/aliased full outputs"))
        check("all_returns_aligned", lambda: require(len(paired) == len({a for a,b in paired}) == len({b for a,b in paired}) == 15,
            "missing/duplicate return alignment"))
        def final():
            service.final_observations(report, worker_trace)
            mode_observation(report["final"]["worker_resources"], worker_trace)
        check("final_resources_cleanup_and_mode", final)
    numerical = [r for r in checks if ".output." in r["name"] or r["name"].endswith("independent_repeated_native_references")]
    return {"schema": "h100-response-optimization-reduction/1", "accepted": bool(checks) and all(r["passed"] for r in checks),
        "arm": report.get("arm"), "variant": report.get("diagnostic_spec", {}).get("variant"),
        "checks": checks, "episodes": summaries, "numerical_full_output_qualified": len(numerical) == 18 and all(r["passed"] for r in numerical),
        "capture_custody_qualified": False, "instrumented_diagnostic": True, "five_cut_matrix": False,
        "comparative_pilot_qualified": False, "statistical_significance": False,
        "scope": "cut10 warmup then cut1/cut39; full-output response diagnostic; inclusive spans are not additive causal attribution"}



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
            for name in ("tracing.py", "audit.py")), "shared diagnostic sources absent")
        require(all(any(r["file"].endswith("/h100_response_optimization/"+name) for r in source["files"])
            for name in ("run.py", "prepare.py", "audit.py", "WORK_ORDER.md")), "versioned response diagnostic sources absent")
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
    support.snapshot(out, extra=[*Path(__file__).parent.glob("*.py"), Path(prior.__file__), Path(service.__file__),
        Path(service.component.__file__), guard, census, capture / "manifest.json"])
    try:
        result = evaluate(capture, guard=guard)
    except BaseException as exc:
        result = {"schema": "h100-response-optimization-reduction/1", "accepted": False,
                  "failure": repr(exc), "traceback": traceback.format_exc()}
    boundary = support.source_boundary(out)
    support.write_json(out / "source_boundary.json", boundary)
    result["accepted"] &= boundary["unchanged"]
    support.write_json(out / "reduction.json", result)
    done = {"schema": "h100-response-optimization-audit/1", "accepted": result["accepted"], "capture": str(capture),
            "capture_manifest_sha256": evidence.digest(capture / "manifest.json"), "gpu_executed": False,
            "source_unchanged": boundary["unchanged"], "arm": result.get("arm"), "variant": result.get("variant")}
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
