"""Synthetic reader adversaries; passing these does not qualify H100 execution."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from OSDI_Evaluation.resubmission_replay.h100_response_optimization import audit


def normalize(trace):
    """Rebuild valid trace IDs so an adversary reaches its intended semantic gate."""
    prior = {r["id"]: r for r in trace["events"]}
    parents = {id(r): prior.get(r["parent_id"]) for r in trace["events"]}
    for i, row in enumerate(sorted(trace["events"], key=lambda r: r["start_ns"])):
        row["id"] = i+1
    for row in trace["events"]:
        parent = parents[id(row)]
        row["parent_id"] = None if parent is None else parent["id"]
    trace["events"].sort(key=lambda r: r["end_ns"])


def fixture(variant="original", *, exact_chunks=False):
    from OSDI_Evaluation.resubmission_replay.response_attribution.test_service_reduce import fixture as old_fixture
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.test_reduce import rewrite
    old_report, old_client, old_worker, reference, old_arrays = old_fixture()
    report = deepcopy(old_report)
    ref = report["spec"]["reference_identity"]
    report.update(diagnostic_schema="h100-response-optimization-report/1", diagnostic_instrumented=True,
        diagnostic_spec={"schema": "h100-response-optimization/1", "arm": "djinn", "variant": variant,
            "ag_spec": deepcopy(report["spec"]), "selected_cuts": [1, 39], "warmup_cuts": [10], "diagnostic_mode": "spans",
            "qualification_capture": "/fixture/qualify", "qualification_manifest_sha256": "a"*64,
            "qualification_audit": "/fixture/audit", "qualification_audit_manifest_sha256": "b"*64,
            "reference_capture": ref["native_capture"], "reference_manifest_sha256": ref["native_manifest_sha256"]})
    original = old_report["episodes"][0]
    old_owner = original["owner"]
    report["episodes"] = []
    traces = [deepcopy(old_client), deepcopy(old_worker)]
    for trace in traces:
        trace.update(schema="h100-profile-trace/1", arm="djinn", events=[])
    arrays = {}
    def shift(value, delta):
        if isinstance(value, dict):
            return {k: (v+delta if k.endswith("_ns") and type(v) is int else shift(v, delta)) for k, v in value.items()}
        if isinstance(value, list): return [shift(v, delta) for v in value]
        return value
    for index, (cut, warmup, owner) in enumerate(audit.EXPECTED):
        delta = index*1000000
        ep = shift(rewrite(deepcopy(original), old_owner, owner), delta)
        ep.update(cut_count=cut, warmup=warmup)
        report["episodes"].append(ep)
        for stage, meta in ep["outputs"].items():
            arrays[meta["tensor_file"]] = old_arrays[original["outputs"][stage]["tensor_file"]].clone()
        for old_trace, trace in zip((old_client, old_worker), traces):
            selected = [r for r in old_trace["events"] if r["start_ns"] < 1100000]
            offset = len(trace["events"])
            rows = [shift(rewrite(deepcopy(old), old_owner, owner), delta) for old in selected]
            by_id = {r["id"]: r for r in rows}
            additions, remove = [], []
            for ordinal, stage in enumerate(audit.ag.STAGES):
                call = next(r for r in ep["calls"] if r["operation"] == stage)
                start = call["start_ns"]
                old_size = 65536+1000+ordinal
                frame_size = 2*audit.CHUNK_BYTES+(0 if exact_chunks else 1000+ordinal)
                for row in rows:
                    if start <= row["start_ns"] < call["end_ns"]:
                        for field in ("bytes", "requested_bytes"):
                            if row.get(field) == old_size: row[field] = frame_size
                            elif row.get(field) == old_size+9: row[field] = frame_size+9
                if variant == "bounded_response":
                    if trace["role"] == "client":
                        remove += [r for r in rows if start <= r["start_ns"] < call["end_ns"]
                                   and r["name"] == "frame_payload_sha256" and r["bytes"] == frame_size]
                    else:
                        old_write = next(r for r in rows if r["name"] == "worker_write"
                                         and start <= r["start_ns"] < call["end_ns"])
                        remove += [r for r in rows if start <= r["start_ns"] < call["end_ns"]
                                   and r["name"] in {"worker_write", "worker_drain"}]
                        sizes = [9, audit.CHUNK_BYTES, audit.CHUNK_BYTES] + ([] if exact_chunks else [1000+ordinal])
                        schedule = [("worker_drain", None)]
                        for size in sizes: schedule.extend([("worker_write", size), ("worker_drain", None)])
                        schedule.append(("worker_drain", None))
                        for n, (name, size) in enumerate(schedule):
                            row = deepcopy(old_write)
                            row.update(name=name, start_ns=start+3500+n*150, end_ns=start+3550+n*150,
                                write_buffer_before=0, write_buffer_after=0)
                            row.pop("bytes", None)
                            if size is not None: row["bytes"] = size
                            row["id"] = len(by_id)+len(additions)+1
                            additions.append(row)
            rows = [r for r in rows if all(r is not deleted for deleted in remove)] + additions
            for row in rows:
                row["_parent"] = None if row["parent_id"] is None else by_id[row["parent_id"]]
                row["id"] += offset
                row.update(process_cpu_start_ns=row["start_ns"], process_cpu_end_ns=row["end_ns"],
                    thread_cpu_start_ns=row["start_ns"], thread_cpu_end_ns=row["end_ns"], thread_id=1, thread_id_end=1)
            trace["events"].extend(rows)
    for trace in traces:
        for i, row in enumerate(sorted(trace["events"], key=lambda r: r["start_ns"])): row["id"] = i+1
        for row in trace["events"]:
            parent = row.pop("_parent")
            row["parent_id"] = None if parent is None else parent["id"]
        trace["events"].sort(key=lambda r: r["end_ns"])
    return report, *traces, reference, arrays


def reduce(args):
    report, client, worker, reference, arrays = args
    return audit.reduce_report(report, client, worker, reference, lambda meta: arrays[meta["tensor_file"]])


@pytest.mark.parametrize("variant", ["original", "bounded_response"])
@pytest.mark.parametrize("exact_chunks", [False, True])
def test_complete_output_history_and_variant_trace_contract(variant, exact_chunks):
    result = reduce(fixture(variant, exact_chunks=exact_chunks))
    assert result["accepted"], [r for r in result["checks"] if not r["passed"]]
    assert result["numerical_full_output_qualified"] and len(result["checks"]) == 45
    assert not result["capture_custody_qualified"] and not result["five_cut_matrix"]
    assert not result["comparative_pilot_qualified"] and not result["statistical_significance"]
    assert [(r["cut_count"], r["warmup"]) for r in result["episodes"]] == [(10, True), (1, False), (39, False)]
    row = result["episodes"][-1]["returns"][-1]
    assert row["client_response_hash_count"] == (1 if variant == "original" else 0)
    if variant == "bounded_response":
        assert row["worker_write_count"] == (3 if exact_chunks else 4)
        assert row["worker_drain_count"] == row["worker_write_count"]+2


def selected(trace, name):
    return max((r for r in trace["events"] if r["name"] == name), key=lambda r: r["start_ns"])


def last_response(trace):
    root = selected(trace, "server_message")
    return root, [r for r in trace["events"] if r["parent_id"] == root["id"]]


@pytest.mark.parametrize("mutation", ["missing_hash", "wrong_policy", "extra_write", "wrong_hash_bytes", "hash_two_chunks"])
def test_original_contract_is_mandatory(mutation):
    args = fixture("original")
    report, client, worker, _reference, _arrays = args
    hashed = selected(client, "frame_payload_sha256")
    if mutation == "missing_hash":
        client["events"].remove(hashed); normalize(client)
    elif mutation == "wrong_policy": report["diagnostic_spec"]["variant"] = "bounded_response"
    elif mutation == "extra_write":
        row = deepcopy(selected(worker, "worker_write"))
        row.update(id=999999, start_ns=row["end_ns"]+1, end_ns=row["end_ns"]+2, bytes=1)
        worker["events"].append(row); normalize(worker)
    elif mutation == "wrong_hash_bytes": hashed["bytes"] -= 1
    elif mutation == "hash_two_chunks": hashed["chunks"] = 2
    result = reduce(args)
    assert not result["accepted"] and result["numerical_full_output_qualified"]
    assert not next(r for r in result["checks"] if r["name"] == "case.cut-39.trace_alignment.identity_after")["passed"]


@pytest.mark.parametrize("mutation", ["response_hash", "wrong_policy", "missing_chunk", "extra_chunk", "reordered_remainder",
    "wrong_header", "different_socket", "different_connection", "different_parent", "too_many_bytes", "early_body",
    "early_cpu_completion", "missing_drain", "extra_drain", "drain_before_write", "unbounded_queue", "ineffective_drain"])
def test_bounded_contract_rejects_incomplete_unbounded_or_misordered_delivery(mutation):
    args = fixture("bounded_response")
    report, client, worker, _reference, _arrays = args
    root, children = last_response(worker)
    writes = sorted((r for r in children if r["name"] == "worker_write"), key=lambda r: r["start_ns"])
    drains = sorted((r for r in children if r["name"] == "worker_drain"), key=lambda r: r["start_ns"])
    if mutation == "response_hash":
        decode = selected(client, "deserialize_execute_response")
        row = deepcopy(selected(client, "frame_payload_sha256"))
        row.update(id=999999, parent_id=decode["parent_id"], bytes=decode["bytes"],
            start_ns=decode["start_ns"]-20, end_ns=decode["start_ns"]-10)
        client["events"].append(row); normalize(client)
    elif mutation == "wrong_policy": report["diagnostic_spec"]["variant"] = "original"
    elif mutation == "missing_chunk": worker["events"].remove(writes[1]); normalize(worker)
    elif mutation == "extra_chunk":
        row = deepcopy(writes[-1]); row.update(id=999999, start_ns=row["end_ns"]+1, end_ns=row["end_ns"]+2)
        worker["events"].append(row); normalize(worker)
    elif mutation == "reordered_remainder": writes[1]["bytes"], writes[-1]["bytes"] = writes[-1]["bytes"], writes[1]["bytes"]
    elif mutation == "wrong_header": writes[0]["bytes"] = 8
    elif mutation == "different_socket": writes[-1]["peer_port"] -= 1
    elif mutation == "different_connection": writes[-1]["connection"] += 1
    elif mutation == "different_parent": writes[-1]["parent_id"] = None
    elif mutation == "too_many_bytes": writes[-1]["bytes"] += 1
    elif mutation == "early_body":
        body = selected(client, "client_readexactly")
        body["end_ns"] = writes[-1]["start_ns"]-1
        normalize(client)
    elif mutation == "early_cpu_completion":
        selected(worker, "executor_cpu_completed")["original_return_completed"] = False
    elif mutation == "missing_drain": worker["events"].remove(drains[0]); normalize(worker)
    elif mutation == "extra_drain":
        row = deepcopy(drains[-1]); row.update(id=999999, start_ns=row["end_ns"]+1, end_ns=row["end_ns"]+2)
        worker["events"].append(row); normalize(worker)
    elif mutation == "drain_before_write":
        drains[1]["start_ns"], drains[1]["end_ns"] = writes[0]["start_ns"]-60, writes[0]["start_ns"]-10
        normalize(worker)
    elif mutation == "unbounded_queue": writes[1]["write_buffer_after"] = audit.QUEUE_BOUND_BYTES+1
    elif mutation == "ineffective_drain": drains[1]["write_buffer_after"] = audit.HIGH_WATER_BYTES+1
    result = reduce(args)
    assert not result["accepted"] and result["numerical_full_output_qualified"]
    assert not next(r for r in result["checks"] if r["name"] == "case.cut-39.trace_alignment.identity_after")["passed"]


@pytest.mark.parametrize("mutation", ["missing_episode", "wrong_cut", "missing_output", "sampled_output", "wrong_dtype",
    "changed_identity_after", "changed_reference", "duplicate_output", "failed_restoration", "bad_cpu_clock", "wrong_mode", "live_backing"])
def test_existing_numerical_lifetime_and_observer_gates_remain_mandatory(mutation):
    args = list(fixture("bounded_response"))
    report, client, worker, reference, arrays = args
    ep = report["episodes"][-1]
    filename = ep["outputs"]["identity_after"]["tensor_file"]
    if mutation == "missing_episode": report["episodes"].pop()
    elif mutation == "wrong_cut": ep["cut_count"] = 30
    elif mutation == "missing_output": ep["outputs"].pop("identity_after")
    elif mutation == "sampled_output": arrays[filename] = arrays[filename][:, :1, :]
    elif mutation == "wrong_dtype": arrays[filename] = arrays[filename].half()
    elif mutation == "changed_identity_after": arrays[filename].flatten()[-1] += 1
    elif mutation == "changed_reference":
        args[3] = lambda cut, stage: reference(cut, stage)+1 if stage == "native_identity_2" else reference(cut, stage)
    elif mutation == "duplicate_output": ep["outputs"]["identity_after"]["tensor_file"] = ep["outputs"]["identity"]["tensor_file"]
    elif mutation == "failed_restoration": worker["restoration"][0]["exact_original_restored"] = False
    elif mutation == "bad_cpu_clock": client["events"][0]["thread_cpu_end_ns"] = 0
    elif mutation == "wrong_mode": audit.ag.actual_mode(ep["mode_after"])["requested_mode"] = "qualification"
    elif mutation == "live_backing": report["final"]["closed_state"]["all_owned_unique_host_bytes"] = 64
    assert not reduce(args)["accepted"]


def test_actual_entrypoint_refuses_small_cpu_fixture():
    with pytest.raises(ValueError, match="actual 13B"):
        audit.specification(fixture()[0], actual=True)


@pytest.mark.parametrize("change", [None, "wrong_module", "wrong_scope", "foreign", "missing_worker"])
def test_guard_binds_exact_new_module_and_exclusive_capture(tmp_path, change):
    report = fixture()[0]
    scope = tmp_path / "prospective.json"
    scope.write_text(json.dumps(report["diagnostic_spec"]))
    root = tmp_path / "capture"; root.mkdir()
    copied = root / "scope-copy.json"; copied.write_bytes(scope.read_bytes())
    command = ["/fixture/python", "-B", "-m", audit.MODULE, "--spec", str(scope), "--out", str(root), "--i-have-gpu-approval"]
    status = {"command": command, "exclusive_host": True, "returncode": 0, "failure": None,
              "final_gpu_census": [], "elapsed_s": 10}
    census = {"elapsed_s": 5, "processes": [{"pid": 123}], "foreign": []}
    source = {"environment": {"python_executable": command[0]}, "invocation": ["module.py", *command[4:]],
              "files": [{"original": str(scope), "file": copied.name}]}
    if change == "wrong_module": command[3] = "OSDI_Evaluation.resubmission_replay.h100_profile.run"
    if change == "wrong_scope": copied.write_text("{}")
    if change == "foreign": census["foreign"] = [{"pid": 456}]
    if change == "missing_worker": census["processes"] = []
    path = tmp_path / "guard.status.json"
    path.write_text(json.dumps(status))
    Path(str(path).replace(".status.json", ".census.jsonl")).write_text(json.dumps(census)+"\n")
    if change is None:
        assert audit.guard_custody(path, root, report, source, {"capture": str(root)}, 123)["samples"] == 1
    else:
        with pytest.raises(ValueError):
            audit.guard_custody(path, root, report, source, {"capture": str(root)}, 123)


@pytest.mark.parametrize("variant", ["original", "bounded_response"])
@pytest.mark.parametrize("change", [None, "changed_runtime", "missing_runtime", "extra_runtime", "unaccepted_audit", "other_capture"])
def test_admission_requires_exact_accepted_per_variant_qualified_runtime(tmp_path, variant, change):
    """A passing trace cannot bypass qualification or borrow another runtime."""
    report = fixture(variant)[0]
    diag = report["diagnostic_spec"]
    original = tmp_path / "qualification"; original.mkdir()
    accepted = tmp_path / "qualification-audit"; accepted.mkdir()
    qualified_spec = deepcopy(report["spec"])
    qualified_spec["mode"] = "qualify"
    (original / "report.json").write_text(json.dumps({"completed": True, "arm": "djinn", "spec": qualified_spec}))
    files = [{"file": "executed_source/"+name, "sha256": digest} for name, digest in (
        ("djinn/core/coordinator.py", "1"*64), ("djinn/server/server.py", "2"*64),
        ("OSDI_Evaluation/resubmission_replay/whitebox_13b_timing/djinn_arm.py", "3"*64),
        ("OSDI_Evaluation/resubmission_replay/whitebox_13b_actual/native.py", "4"*64))]
    if variant == "bounded_response":
        files.append({"file": "executed_source/djinn/wire/bounded_response.py", "sha256": "5"*64})
    previous = {"files": files}
    (original / "source_manifest.json").write_text(json.dumps(previous))
    audit.evidence.seal(original)
    source = deepcopy(previous)
    digest = audit.evidence.digest(original / "manifest.json")
    done = {"accepted": change != "unaccepted_audit", "arm": "djinn", "mode": "qualify",
        "capture": str(original) if change != "other_capture" else str(tmp_path / "different-capture"),
        "capture_manifest_sha256": digest}
    reduction = {"accepted": True, "capture_custody_qualified": True, "checks": [{"passed": True}]}
    (accepted / "completion.json").write_text(json.dumps(done))
    (accepted / "reduction.json").write_text(json.dumps(reduction))
    audit.evidence.seal(accepted)
    diag.update(qualification_capture=str(original), qualification_manifest_sha256=digest,
        qualification_audit=str(accepted), qualification_audit_manifest_sha256=audit.evidence.digest(accepted / "manifest.json"))
    if change == "changed_runtime": source["files"][0]["sha256"] = "9"*64
    elif change == "missing_runtime": source["files"].pop()
    elif change == "extra_runtime": source["files"].append({"file": "executed_source/djinn/foreign.py", "sha256": "6"*64})
    if change is None:
        audit.qualification_binding(diag, source)
    else:
        with pytest.raises(ValueError):
            audit.qualification_binding(diag, source)
