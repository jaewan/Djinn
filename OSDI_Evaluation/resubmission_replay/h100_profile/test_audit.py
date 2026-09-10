"""Synthetic saved-output/trace adversaries; these never qualify a GPU."""
from copy import deepcopy
import pytest

from OSDI_Evaluation.resubmission_replay.h100_profile import audit
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.test_reduce import fixture as ag_fixture


def diagnostic(report):
    ref = report["spec"]["reference_identity"]
    report.update(diagnostic_schema="h100-profile-report/1", diagnostic_instrumented=True,
        diagnostic_spec={"schema": "h100-comparative-profile/1", "arm": report["arm"], "ag_spec": deepcopy(report["spec"]),
            "selected_cuts": [1,39], "warmup_cuts": [10], "diagnostic_mode": "spans",
            "qualification_capture": "/fixture/qualify", "qualification_manifest_sha256": "a"*64,
            "qualification_audit": "/fixture/audit", "qualification_audit_manifest_sha256": "b"*64,
            "reference_capture": ref["native_capture"], "reference_manifest_sha256": ref["native_manifest_sha256"]})


def baseline_fixture(arm="retained"):
    report, references, arrays = ag_fixture(arm, "pilot")
    report["episodes"] = [report["episodes"][i] for i in (0,1,5)]
    diagnostic(report)
    traces = {}
    for role in ("client", "worker"):
        sources = []
        names = [role+"_wire_"+n for n in ("send_packet", "recv_packet", "read_into")]
        if role == "worker": names += list(audit.BASE_METHODS)
        for i, name in enumerate(names):
            wire = "_wire_" in name
            qualname = name.removeprefix(role+"_wire_") if wire else audit.BASE_METHODS[name]
            if qualname == "read_into": qualname = "_read_into"
            source = {"name": name, "target": "fixture."+qualname, "qualname": qualname,
                "source_file": "/fixture/whitebox_13b_timing/"+("wire.py" if wire else "retained.py"),
                "source_file_sha256": "c"*64, "first_line": 10, "instrumentation": "delegating_profile_wrapper"}
            for field in ("descriptor_id", "callable_id", "code_id"):
                source["before_"+field] = 100+i
                source["installed_"+field] = 200+i
            sources.append(source)
        restoration = []
        for source in reversed(sources):
            end = {"name": source["name"], "target": source["target"], "foreign_change": False, "exact_original_restored": True}
            for field in ("descriptor_id", "callable_id", "code_id"):
                for prefix in ("before", "restored"): end[prefix+"_"+field] = source["before_"+field]
                for prefix in ("installed", "observed_exit"): end[prefix+"_"+field] = source["installed_"+field]
            restoration.append(end)
        traces[role] = {"schema": "h100-profile-trace/1", "arm": arm, "role": role, "completed": True,
                        "events": [], "sources": sources, "restoration": restoration}
    original = next(r for r in traces["worker"]["sources"] if r["name"] == "baseline_execute_cpu_completed")
    def mode(value):
        observed = audit.ag.actual_mode(value)
        for key in ("actual_callable", "original_callable"):
            row = observed[key]
            row.update(source_file="/fixture/h100_profile/tracing.py", source_sha256="d"*64,
                unwrapped_body={"process_object_id": original["before_callable_id"], "first_line": original["first_line"],
                    "source_file": original["source_file"], "source_sha256": original["source_file_sha256"]})
    mode(report["final"]["worker_resources"])
    def add(role, name, start, end, parent=None, **fields):
        row = {"role": role, "name": name, "start_ns": start, "end_ns": end, "_parent": parent,
               "process_cpu_start_ns": start, "process_cpu_end_ns": end, "thread_cpu_start_ns": start,
               "thread_cpu_end_ns": end, "thread_id": 1, "thread_id_end": 1, **fields}
        traces[role]["events"].append(row)
        return row
    for ep in report["episodes"]:
        mode(ep["mode_before"]); mode(ep["mode_after"])
        for ordinal, stage in enumerate(audit.ag.STAGES):
            call = next(r for r in ep["calls"] if r["operation"] == stage)
            start = call["start_ns"]
            app = add("client", "application_execute", start, start+8, owner=ep["owner"], stage=stage, ordinal=ordinal)
            clocks = {"worker_start_ns": start+1, "model_returned_ns": start+4, "cpu_materialized_ns": start+6,
                      "output_d2h_payload_bytes": 65536, "raw_output_dtype": "torch.float32",
                      "output_materialization": "blocking_cpu_contiguous_no_dtype_cast",
                      "model_returned_boundary": "host_return_not_kernel_completion"}
            ep["outputs"][stage]["metrics"].update(clocks)
            outer = add("worker", "baseline_execute_cpu_completed", start+1, start+7, owner=ep["owner"], **clocks)
            core = add("worker", "baseline_model_host_return", start+2, start+4, outer)
            name = "recompute_forward_fp32_host_return" if arm == "recompute" else (
                "retained_capture_host_return" if stage in {"capture", "donor_capture"} else "retained_resume_fp32_host_return")
            add("worker", name, start+2, start+3, core)
            add("client", "client_wire_read_into", start+6, start+7, app, requested_bytes=65536,
                recv_calls=2, recv_bytes=65536, recv_wall_ns=1, recv_process_cpu_ns=0, recv_thread_cpu_ns=0)
    for trace in traces.values():
        for i, row in enumerate(sorted(trace["events"], key=lambda r:r["start_ns"])): row["id"] = i+1
        for row in trace["events"]:
            parent = row.pop("_parent"); row["parent_id"] = None if parent is None else parent["id"]
        trace["events"].sort(key=lambda r:r["end_ns"])
    return report, traces["client"], traces["worker"], references, arrays


@pytest.mark.parametrize("arm", ["retained", "recompute"])
def test_complete_baseline_full_outputs_and_trace(arm):
    report, client, worker, reference, arrays = baseline_fixture(arm)
    result = audit.reduce_report(report, client, worker, reference, lambda meta: arrays[meta["tensor_file"]])
    assert result["accepted"], [r for r in result["checks"] if not r["passed"]]
    assert result["numerical_full_output_qualified"]
    assert not result["comparative_pilot_qualified"] and not result["capture_custody_qualified"]
    assert [(r["cut_count"], r["warmup"]) for r in result["episodes"]] == [(10,True),(1,False),(39,False)]


@pytest.mark.parametrize("mutation", ["missing_episode", "wrong_cut", "wrong_warmup", "missing_output", "sampled_output",
    "wrong_dtype", "changed_identity_after", "changed_reference", "duplicate_file", "failed_restore", "missing_return",
    "bad_cpu_clock", "different_owner", "truncated_recv", "wrong_mode"])
def test_adversarial_full_output_trace_and_mode_refusal(mutation):
    report, client, worker, reference, arrays = baseline_fixture()
    ep = report["episodes"][-1]
    filename = ep["outputs"]["identity_after"]["tensor_file"]
    if mutation == "missing_episode": report["episodes"].pop()
    elif mutation == "wrong_cut": ep["cut_count"] = 30
    elif mutation == "wrong_warmup": ep["warmup"] = True
    elif mutation == "missing_output": ep["outputs"].pop("identity_after")
    elif mutation == "sampled_output": arrays[filename] = arrays[filename][:, :1, :]
    elif mutation == "wrong_dtype": arrays[filename] = arrays[filename].half()
    elif mutation == "changed_identity_after": arrays[filename].flatten()[-1] += 1
    elif mutation == "changed_reference":
        old = reference
        reference = lambda cut, stage: old(cut, stage)+1 if stage == "native_identity_2" else old(cut, stage)
    elif mutation == "duplicate_file": ep["outputs"]["identity_after"]["tensor_file"] = ep["outputs"]["identity"]["tensor_file"]
    elif mutation == "failed_restore": worker["restoration"][0]["exact_original_restored"] = False
    elif mutation == "missing_return": worker["events"].pop()
    elif mutation == "bad_cpu_clock": client["events"][0]["thread_cpu_end_ns"] = 0
    elif mutation == "different_owner": next(r for r in worker["events"] if r["name"] == "baseline_execute_cpu_completed")["owner"] = "foreign"
    elif mutation == "truncated_recv": next(r for r in client["events"] if r["name"] == "client_wire_read_into")["recv_bytes"] -= 1
    elif mutation == "wrong_mode": audit.ag.actual_mode(ep["mode_after"])["requested_mode"] = "qualification"
    result = audit.reduce_report(report, client, worker, reference, lambda meta: arrays[meta["tensor_file"]])
    assert not result["accepted"]


def test_trace_failure_does_not_mislabel_numerical_equality():
    report, client, worker, reference, arrays = baseline_fixture()
    worker["restoration"][0]["foreign_change"] = True
    result = audit.reduce_report(report, client, worker, reference, lambda meta: arrays[meta["tensor_file"]])
    assert not result["accepted"] and result["numerical_full_output_qualified"]


def test_actual_entrypoint_refuses_small_cpu_fixture():
    with pytest.raises(ValueError, match="actual 13B"):
        audit.specification(baseline_fixture()[0], actual=True)


@pytest.mark.parametrize("arm", ["retained", "recompute"])
@pytest.mark.parametrize("foreign_wrapper", [False, True])
def test_baseline_saved_worker_uses_real_actual_key(tmp_path, monkeypatch, arm, foreign_wrapper):
    """Baseline worker_result has actual; instrumentation belongs to Djinn."""
    import json
    report, _client, worker_trace, _references, _arrays = baseline_fixture(arm)
    saved = {"actual": deepcopy(audit.ag.actual_mode(report["final"]["worker_resources"])),
             "episodes": [{"begin_actual": deepcopy(audit.ag.actual_mode(ep["mode_before"])),
                           "end_actual": deepcopy(audit.ag.actual_mode(ep["mode_after"]))}
                          for ep in report["episodes"]]}
    if foreign_wrapper:
        saved["actual"]["actual_callable"]["source_file"] = "/fixture/foreign_wrapper.py"
    (tmp_path / "worker_result.json").write_text(json.dumps(saved))
    prior_calls = []
    def prior_gate(root, selected_report, source, receipt):
        prior_calls.append((root, selected_report, source, receipt))
        return 123
    monkeypatch.setattr(audit.ag, "saved_worker_custody", prior_gate)
    if foreign_wrapper:
        with pytest.raises(ValueError):
            audit.worker_custody(tmp_path, report, worker_trace, {"fixture_receipt": True})
    else:
        assert audit.worker_custody(tmp_path, report, worker_trace, {"fixture_receipt": True}) == 123
    assert len(prior_calls) == 1
    assert prior_calls[0] == (tmp_path, report, None, {"fixture_receipt": True})


def test_djinn_complete_diagnostic_uses_real_service_alignment_helpers():
    from OSDI_Evaluation.resubmission_replay.response_attribution.test_service_reduce import fixture
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.test_reduce import rewrite
    old_report, old_client, old_worker, reference, old_arrays = fixture()
    report = deepcopy(old_report)
    diagnostic(report)
    original = old_report["episodes"][0]
    old_owner = original["owner"]
    report["episodes"] = []
    traces = [deepcopy(old_client), deepcopy(old_worker)]
    for trace in traces:
        trace.update(schema="h100-profile-trace/1", arm="djinn", events=[])
    arrays = {}
    def shift(value, delta):
        if isinstance(value, dict):
            return {k: (v+delta if k.endswith("_ns") and type(v) is int else shift(v, delta)) for k,v in value.items()}
        if isinstance(value, list): return [shift(v, delta) for v in value]
        return value
    for index, (cut, warmup, owner) in enumerate(audit.EXPECTED):
        ep = shift(rewrite(deepcopy(original), old_owner, owner), index*1000000)
        ep.update(cut_count=cut, warmup=warmup)
        report["episodes"].append(ep)
        for stage, meta in ep["outputs"].items():
            arrays[meta["tensor_file"]] = old_arrays[original["outputs"][stage]["tensor_file"]].clone()
        for old_trace, trace in zip((old_client, old_worker), traces):
            selected = [r for r in old_trace["events"] if r["start_ns"] < 1100000]
            offset = len(trace["events"])
            for old in selected:
                row = shift(rewrite(deepcopy(old), old_owner, owner), index*1000000)
                row["id"] += offset
                if row["parent_id"] is not None: row["parent_id"] += offset
                row.update(process_cpu_start_ns=row["start_ns"], process_cpu_end_ns=row["end_ns"],
                    thread_cpu_start_ns=row["start_ns"], thread_cpu_end_ns=row["end_ns"], thread_id=1, thread_id_end=1)
                trace["events"].append(row)
    result = audit.reduce_report(report, *traces, reference, lambda meta: arrays[meta["tensor_file"]])
    assert result["accepted"], [r for r in result["checks"] if not r["passed"]]
    assert result["numerical_full_output_qualified"] and len(result["episodes"]) == 3


@pytest.mark.parametrize("change", ["wrong_module", "wrong_scope", "foreign", "missing_worker"])
def test_guard_rejects_different_launch_or_contamination(tmp_path, change):
    import json
    from pathlib import Path
    report = baseline_fixture()[0]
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
    if change == "wrong_module": command[3] = "unqualified.run"
    if change == "wrong_scope": copied.write_text("{}")
    if change == "foreign": census["foreign"] = [{"pid": 456}]
    if change == "missing_worker": census["processes"] = []
    path = tmp_path / "guard.status.json"
    path.write_text(json.dumps(status))
    Path(str(path).replace(".status.json", ".census.jsonl")).write_text(json.dumps(census)+"\n")
    with pytest.raises(ValueError):
        audit.guard_custody(path, root, report, source, {"capture": str(root)}, 123)
