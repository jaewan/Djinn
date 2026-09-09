"""Independent common-endpoint timing audit, not an acquisition implementation.

No model loader, service producer, or Djinn runtime is imported.  Full CPU
outputs, operation histories, resource observations, and capture custody are
separate acceptance requirements.  A selected stepwise execution-policy pilot
does not establish an advantage over legal output memoization or bundling.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re


CUTS = (1, 10, 20, 30, 39)
ARMS = ("recompute", "retained", "djinn")
STAGES = ("capture", "donor_capture", "identity", "donor", "identity_after")
OPERATIONS = ("capture", "donor_capture", "park", "restore", "identity", "donor", "identity_after", "close")
REFERENCE_STAGES = ("native_identity_1", "native_identity_2", "native_donor_capture", "native_donor_1", "native_donor_2")
GIB = 1024**3
HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def same(left, right):
    return fingerprint(left) == fingerprint(right)


def integer(value, *, minimum=0):
    return type(value) is int and value >= minimum


def finite_output(value, shape):
    """Never replace complete-logit equality with a sample or producer verdict."""
    import torch
    require(torch.is_tensor(value) and list(value.shape) == list(shape)
        and value.dtype == torch.float32 and value.device.type == "cpu"
        and value.numel() == math.prod(shape)
        and bool(torch.isfinite(value).all().item()), "complete finite FP32 CPU output required")
    return value


def native_references(load, cut_count, shape):
    """One independent implementation repeated; not two reference backends.

    The loader takes (cut_count, native_stage).  Only one cut's references are
    retained at a time.  Recompute's donor-input shortcut additionally requires
    numerical equality with the independently intervened full forward.
    """
    import torch
    refs = {stage: finite_output(load(cut_count, stage), shape) for stage in REFERENCE_STAGES}
    require(torch.equal(refs["native_identity_1"], refs["native_identity_2"])
        and torch.equal(refs["native_donor_1"], refs["native_donor_2"]), "independent native repetitions differ")
    require(not torch.equal(refs["native_identity_1"], refs["native_donor_1"]), "selected intervention has no observed effect")
    require(torch.equal(refs["native_donor_capture"], refs["native_donor_1"]),
        "donor-input recompute shortcut differs from independent intervention oracle")
    return refs


def expected_reference(stage):
    require(stage in STAGES, "unknown output stage")
    return "native_donor_capture" if stage == "donor_capture" else "native_donor_1" if stage == "donor" else "native_identity_1"


def compare_output(value, stage, refs, shape):
    import torch
    value = finite_output(value, shape)
    require(torch.equal(value, refs[expected_reference(stage)]),
        "complete output differs from independent stage oracle: " + stage)


def ordered_interval(start, end, *, name):
    require(integer(start, minimum=1) and integer(end, minimum=1) and start < end,
        "invalid or zero-width interval: " + name)
    return end - start


def scope_geometry(spec):
    """Re-derive model/output requirements using the prior independent reader."""
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.reduce import geometry
    require(spec["schema"] == "whitebox13b-timing/1", "unknown timing scope")
    base = spec["base_scope"]
    geom = geometry(base)
    require(spec["mode"] in {"qualify", "pilot"}, "unknown measurement mode")
    require(same(spec["selected_cuts"], list(CUTS)), "complete five-cut timing profile required")
    require(same(base["launch"]["selected_cuts"], list(CUTS)), "base qualification cut profile differs")
    require(type(spec["arms"]) is list and len(spec["arms"]) == 3 and set(spec["arms"]) == set(ARMS)
        and same(spec["arm_order"], list(ARMS)), "three prospective comparison policies/order differ")
    require(same(spec["warmup_cuts"], [] if spec["mode"] == "qualify" else [10]), "warmup history changed")
    require(same(spec["history"], list(OPERATIONS)) and same(spec["output_stages"], list(STAGES)), "operation/output history changed")
    require(spec["mode"] != "pilot" or base["launch"]["execution_profile"] == "exclusive_functional",
        "shared GPU acquisition is not a comparative timing pilot")
    inputs = base["inputs"]
    require(inputs["recipient_ids"][:-1] == inputs["donor_ids"][:-1]
        and inputs["recipient_ids"][-1] != inputs["donor_ids"][-1],
        "fixture does not support donor-input recompute shortcut")
    require(same(spec["endpoint"], {"kind": "complete_cpu_fp32_tensor_received_over_socket",
        "shape": geom["shape"], "evidence_outside_episode": True, "kv_returned": False}), "common endpoint differs")
    require(same(spec["semantics"], {"output_memoization": False, "capture": "full_forward_then_publish",
        "recompute_policy": "donor_input_equivalent_full_recompute", "whole_program_optimality": False,
        "application_necessity": False, "block_count": 1, "statistical_significance": False}), "microbenchmark limitations/semantics changed")
    require(same(spec["launch"], {"baseline_port": 15994, "deadline_s": base["launch"]["deadline_s"]}), "launch contract changed")
    reference = spec["reference_identity"]
    require(set(reference) == {"native_capture", "native_manifest_sha256", "base_scope_sha256", "audit_capture", "audit_manifest_sha256"},
        "reference/audit identity incomplete")
    require(all(type(reference[key]) is str and Path(reference[key]).is_absolute() for key in ("native_capture", "audit_capture"))
        and all(type(reference[key]) is str and HEX.fullmatch(reference[key]) for key in
            ("native_manifest_sha256", "base_scope_sha256", "audit_manifest_sha256")), "reference/audit identity malformed")
    return geom


def episode_clocks(episode):
    """Observed wall and request sums; their difference is not a causal cost."""
    calls = episode["calls"]
    require(type(calls) is list and [row["operation"] for row in calls] == list(OPERATIONS),
        "complete ordered eight-request episode required")
    durations = {}
    for index, row in enumerate(calls):
        durations[row["operation"]] = ordered_interval(row["start_ns"], row["end_ns"], name=row["operation"])
        if index:
            require(calls[index-1]["end_ns"] <= row["start_ns"], "serialized requests overlap/reorder")
    duration = ordered_interval(episode["start_ns"], episode["close_completed_ns"], name="complete episode")
    require(episode["start_ns"] <= calls[0]["start_ns"] and episode["close_completed_ns"] == calls[-1]["end_ns"],
        "episode excludes a required request or does not end at completed close")
    require(integer(episode["durable_after_close_ns"], minimum=1)
        and episode["durable_after_close_ns"] > episode["close_completed_ns"], "durable evidence is not after closed episode")
    request_sum = sum(durations.values())
    require(request_sum <= duration, "request intervals exceed enclosing episode")
    return {"episode_ms": duration / 1e6, "request_sum_ms": request_sum / 1e6,
        "operation_ms": {name: value / 1e6 for name, value in durations.items()},
        "restore_inclusive_first_ms": (calls[4]["end_ns"] - calls[3]["start_ns"]) / 1e6,
        "timing_scope": "observed client intervals; no causal attribution from their arithmetic partition"}


def output_metadata(metadata, episode, stage, geom):
    """The endpoint is full decoded client memory, not server completion."""
    require(stage in STAGES and metadata["stage"] == stage and metadata["owner"] == episode["owner"],
        "output stage/owner differs")
    require(same(metadata["shape"], geom["shape"]) and metadata["dtype"] == "torch.float32"
        and same(metadata["bytes"], geom["output_bytes"]), "output metadata truncates or changes precision")
    path = metadata["tensor_file"]
    require(type(path) is str and path and not Path(path).is_absolute() and ".." not in Path(path).parts
        and integer(metadata["file_bytes"], minimum=geom["output_bytes"])
        and type(metadata["sha256"]) is str and HEX.fullmatch(metadata["sha256"]), "missing/unsafe full-output file identity")
    call = next(row for row in episode["calls"] if row["operation"] == stage)
    require(same(metadata["start_ns"], call["start_ns"])
        and same(metadata["client_response_ns"], call["end_ns"])
        and same(metadata["cpu_materialized_ns"], call["end_ns"]), "output clock does not reach complete decoded CPU response")
    require(integer(metadata["evidence_started_ns"], minimum=1)
        and integer(metadata["evidence_durable_ns"], minimum=1)
        and episode["close_completed_ns"] <= metadata["evidence_started_ns"] < metadata["evidence_durable_ns"]
        <= episode["durable_after_close_ns"], "output persistence occurs inside episode or after claimed evidence completion")
    metrics = metadata["metrics"]
    require(type(metrics) is dict and metrics["session_id"] == episode["owner"], "response owner is not observed")
    if stage in {"capture", "donor_capture"}:
        handle = metrics["continuation"]["handle"]
        require((type(handle) is str and bool(handle))
            or (type(handle) is dict and set(handle) == {"schema", "id"}
                and handle["schema"] == "recipient-continuation/1" and type(handle["id"]) is str and handle["id"]),
            "capture did not return an actual retained handle or input recipe")


def observed_client_resources(value, base_scope):
    """Validate actual observations; a nominal five-output byte floor is not RSS."""
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.reduce import resources
    resources(value, base_scope, client=True)
    require(value["cuda_initialized"] is False, "CPU client initialized CUDA")


def episode_resources(episode, base_scope, geom):
    value = episode["resources"]
    for key in ("before", "after_close", "after_evidence"):
        observed_client_resources(value[key], base_scope)
    require(same(value["retained_output_count"], 5)
        and same(value["retained_output_tensor_bytes"], 5*geom["output_bytes"]),
        "complete five independent client outputs were not observed retained until close")
    return {"retained_output_tensor_bytes": value["retained_output_tensor_bytes"],
        "observed_client_peak_rss_bytes": max(value[key]["peak_rss_bytes"] for key in ("before", "after_close", "after_evidence"))}


def expected_episodes(spec):
    mode = spec["mode"]
    return [(cut, True, f"r9ag-{mode}-warmup-cut-{cut:02d}") for cut in spec["warmup_cuts"]] + [
        (cut, False, f"r9ag-{mode}-case-cut-{cut:02d}") for cut in spec["selected_cuts"]]


def episode_identity(episode, expected):
    cut, warmup, owner = expected
    require(same(episode["cut_count"], cut) and type(episode["warmup"]) is bool
        and episode["warmup"] is warmup and episode["owner"] == owner, "episode cut/owner/warmup differs")
    require(set(episode["outputs"]) == set(STAGES), "complete five-output episode missing/extra")
    require(all(row["owner"] == owner for row in episode["calls"]), "request owner differs from its episode")
    close = episode["calls"][-1]["receipt"]
    require(type(close) is dict and close["status"] == "success" and close["session_id"] == owner,
        "episode ended without successful owned close")


def callable_observation(value, *, mode, arm):
    """Function flags must agree with actual code/object provenance."""
    require(value["requested_mode"] == mode
        and same(value["active_qualification_calls"], 0) and same(value["active_diagnostic_hooks"], 0)
        and integer(value["qualification_event_count"]), "mode/diagnostic state not quiescent")
    expected_original = mode == "timing"
    require(value["method_is_original"] is expected_original and value["method_is_qualification"] is (not expected_original),
        "qualification wrapper remains in timing path or selected wrapper absent")
    current = value["actual_callable"]
    original = value["original_callable"]
    wrapper = value["qualification_callable"]
    for row in (current, original, wrapper):
        require(type(row["module"]) is str and row["module"] and type(row["qualname"]) is str and row["qualname"]
            and integer(row["process_object_id"], minimum=1) and integer(row["first_line"], minimum=1)
            and type(row["source_file"]) is str and Path(row["source_file"]).is_absolute()
            and type(row["source_sha256"]) is str and HEX.fullmatch(row["source_sha256"]), "callable provenance missing")
    require(not same(original, wrapper)
        and original["process_object_id"] != wrapper["process_object_id"]
        and same(current, original if expected_original else wrapper), "actual callable is not the selected original/wrapper")
    if arm == "djinn":
        require(original["module"] == "djinn.server.hybrid_executor"
            and original["qualname"] == "HybridExecutor.execute_with_lazy_outputs"
            and Path(original["source_file"]).as_posix().endswith("/djinn/server/hybrid_executor.py"),
            "selected original is not the production executor")
    return original


def actual_mode(value):
    require(type(value) is dict, "missing actual mode observation")
    if "requested_mode" in value and "actual_callable" in value:
        return value
    if "actual" in value:
        return value["actual"]
    if "instrumentation" in value:
        return value["instrumentation"]
    if "end_actual" in value:
        return value["end_actual"]
    if "begin_actual" in value:
        return value["begin_actual"]
    raise ValueError("actual mode was not observed")


def episode_modes(episode, mode, arm):
    before, after = actual_mode(episode["mode_before"]), actual_mode(episode["mode_after"])
    selected = "qualification" if mode == "qualify" else "timing"
    left = callable_observation(before, mode=selected, arm=arm)
    right = callable_observation(after, mode=selected, arm=arm)
    require(same(left, right) and same(before["qualification_callable"], after["qualification_callable"]),
        "implementation identity changed across episode")
    if mode == "pilot":
        require(integer(episode["mode_before"]["begin_ns"], minimum=1)
            and episode["mode_before"]["begin_ns"] <= episode["start_ns"]
            and integer(episode["mode_after"]["end_ns"], minimum=1)
            and episode["mode_after"]["end_ns"] >= episode["close_completed_ns"], "pilot mode boundaries do not enclose requests")
        require(same(before["qualification_event_count"], after["qualification_event_count"]),
            "diagnostic model observer executed during timed episode")
        for value in (before, after):
            opened = value["open_episode"]
            require(opened is None or (type(opened) is dict and opened["owner"] == episode["owner"]),
                "mode boundary belongs to another owner")
    else:
        require(before["open_episode"] is None and after["open_episode"] is None,
            "qualification observation pretends to be a clean pilot episode")


def setup_observations(report, geom):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
    arm, base, setup = report["arm"], report["spec"]["base_scope"], report["setup"]
    require(same(setup["client_visible_gpus"], 0) and setup["client_cuda_initialized"] is False,
        "client GPU independence not observed")
    observed_client_resources(setup["resources"], base)
    if arm == "djinn":
        require(setup["transport"] == "normal_Djinn_TCP_complete_CPU_tensor", "public path is not the normal socket service")
        ghost = setup["client_model"]
        require(ghost["ghost"] is True and same(ghost["parameter_count"], 0) and same(ghost["buffer_count"], 0)
            and all(same(ghost[k], base["model"][k]) for k in ("model_id", "revision", "identity_kind")),
            "CPU client materialized weights or changed model identity")
        registrations = setup["registered"]["registrations"]
        require(len(registrations) == 1 and registrations[0]["success"] is True, "one actual model registration required")
        identity = prior.public_model(registrations[0]["model"], base, geom)
        require(identity == setup["registration"]["fingerprint"], "client/worker fingerprint differs")
        prior.resources(registrations[0]["before"], base)
        prior.resources(registrations[0]["after"], base)
        return identity
    ready = setup["worker"]
    require(ready["scope_sha256"] == fingerprint(report["spec"]) and ready["arm"] == arm
        and ready["djinn_imported"] is False and ready["address"] == ["127.0.0.1", 15994]
        and ready["output_transport"] == "TCP_complete_raw_FP32_bytes_no_shared_memory_tensor_reducer", "baseline service identity/transport differs")
    require(same(ready["listener_tcp_nodelay"], 1) and same(setup["connection_tcp_nodelay"], 1),
        "prospective competent TCP_NODELAY configuration not observed")
    require(ready["environment"]["torch"] == "2.8.0+cu128"
        and ready["environment"]["transformers"] == "4.44.2" and ready["environment"]["cuda_initialized"] is True,
        "baseline software/GPU execution not observed")
    prior.observed_model(ready["observed_model"], base, geom, native=True)
    prior.resources(ready["resources"], base)
    require(ready["policy"] == ("qualified_immutable_retained_context" if arm == "retained" else "donor_input_equivalent_full_recompute"),
        "baseline algorithm policy differs")
    return fingerprint(base["model"])


def retained_closed(snapshot, owner):
    require(snapshot["owner"] == owner and snapshot["records"] == [] and snapshot["members"] == []
        and snapshot["authoritative_host_members"] == [] and snapshot["all_owned_storage"] == []
        and same(snapshot["immutable_host_images"], 0) and snapshot["parked_handles"] == [],
        "retained owner/backing survived close")
    require(integer(snapshot["observed_owned_tensor_refs"], minimum=1)
        and integer(snapshot["observed_output_refs"], minimum=1)
        and same(snapshot["live_owned_tensor_refs"], 0) and same(snapshot["live_device_tensor_refs"], 0)
        and same(snapshot["live_output_refs"], 0), "closed retained state/output references still survive")


def recompute_state(snapshot, owner, cut, identity, *, closed=False):
    require(snapshot["owner"] == owner
        and snapshot["representation"] == "CPU_input_recipes_only_no_activation_or_output_cache", "recompute representation missing")
    for key in ("members", "authoritative_host_members", "current_storage", "authoritative_host_storage", "all_owned_storage", "parked_handles"):
        require(snapshot[key] == [], "recompute retained undeclared tensor/cache backing")
    for key in ("current_device_bytes", "current_host_bytes", "all_owned_device_bytes", "all_owned_host_bytes", "authoritative_host_bytes", "immutable_host_images"):
        require(same(snapshot[key], 0), "recompute tensor byte accounting differs")
    records = snapshot["records"]
    require(type(records) is list and len(records) == (0 if closed else 2), "complete CPU recipe inventory missing or unclosed")
    if not closed:
        require({v["role"] for v in records} == {"recipient", "donor"} and len({v["handle"] for v in records}) == 2
            and all(v["owner"] == owner and same(v["model_identity"], identity) and same(v["cut"], cut-1)
                and type(v["handle"]) is str and v["handle"] for v in records), "CPU recipe owner/model/cut differs")
    recipe = snapshot["recipe"]
    require(same(recipe["recipe_entries"], len(records)) and same(recipe["checkpoints"], len(records))
        and all(same(recipe[k], 0) for k in ("activation_cache_entries", "output_cache_entries", "host_bytes", "device_bytes"))
        and recipe["accounting_scope"] == "no_activation_tensor_storage; fixed_CPU_input_recipe_metadata_not_tensor_bytes",
        "CPU recipe accounting misrepresents metadata or caches")
    if closed:
        require(integer(snapshot["observed_output_refs"], minimum=1)
            and same(snapshot["live_output_refs"], 0) and same(snapshot["live_owned_tensor_refs"], 0),
            "recompute kept output/state tensor references")


def qualification_states(episode, report, geom, identity):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
    states, arm, base = episode["states"], report["arm"], report["spec"]["base_scope"]
    require(set(states) == set(prior.STATES) | {"closed"}, "complete physical/state qualification phases missing")
    if arm == "djinn":
        prior.public_states({"owner": episode["owner"], "cut_count": episode["cut_count"], "states": states}, base, geom, identity)
        empty_public_owner(states["closed"], episode["owner"])
    elif arm == "retained":
        row = {"owner": episode["owner"], "cut_count": episode["cut_count"],
            "states": {"retained": {key: states[key] for key in prior.STATES}},
            "parking": states["parked"]["qualification_parking"]}
        prior.retained_states(row, base, geom)
        retained_closed(states["closed"], episode["owner"])
    else:
        for phase in prior.STATES:
            recompute_state(states[phase], episode["owner"], episode["cut_count"], identity)
        recompute_state(states["closed"], episode["owner"], episode["cut_count"], identity, closed=True)
        for operation in ("park", "restore"):
            receipt = next(v["receipt"] for v in episode["calls"] if v["operation"] == operation)
            require(receipt["status"] == "success" and receipt["session_id"] == episode["owner"]
                and receipt["state"]["no_op"] is True
                and receipt["state"]["reason"] == "CPU input recipe owns no device activation",
                "recompute no-op pretends to be physical activation parking")


def request_for_stage(episode, stage, arm):
    if stage in {"capture", "donor_capture"}:
        result = {"op": "capture", "cut": episode["cut_count"]-1,
            "role": "donor" if stage == "donor_capture" else "recipient"}
    else:
        result = {"op": "resume", "handle": episode["handles"]["recipient"],
            "update": "donor_all_channels" if stage == "donor" else "identity"}
        if stage == "donor": result["donor"] = episode["handles"]["donor"]
    return {"schema": "recipient-continuation/1", **result} if arm == "djinn" else result


def successful_event(event, owner, request, cut, geom, *, arm, full):
    require(event["owner"] == owner and same(event["request"], request)
        and event["mode"] == "qualification" and event["success"] is True
        and event["output_produced"] is True, "event does not prove requested owner/operation/output")
    ordered_interval(event["start_ns"], event["end_ns"], name="observed worker execution")
    first = 0 if full or arm == "recompute" else cut
    require(event["visits"] == [f"block:{i}" for i in range(first, 40)] + ["final_norm", "lm_head"],
        "complete full/suffix/norm/head visits differ")
    contexts = event["forward_contexts"]
    require(type(contexts) is list and [row["block"] for row in contexts] == list(range(first, 40))
        and all(row["use_cache"] is False and row["grad_enabled"] is False
            and row["inference_mode"] is False and same(row["hidden_shape"], [1, geom["length"], geom["width"]])
            and integer(row["stream"]) for row in contexts),
        "actual CUDA execution precision/context/body coverage differs")


def event_inventory(report):
    value = report["final"]["events"]
    events = value["events"]
    expected = 45 if report["spec"]["mode"] == "qualify" else 0
    require(type(events) is list and len(events) == expected and same(value["event_count"], expected)
        and [row["index"] for row in events] == list(range(expected)), "complete qualification/timing event ledger missing/extra")
    for index, row in enumerate(events):
        ordered_interval(row["start_ns"], row["end_ns"], name="global worker event")
        if index:
            require(events[index-1]["end_ns"] <= row["start_ns"], "worker event history overlaps or reorders")
    return events


def episode_events(episode, report, geom, events):
    own = [event for event in events if event["owner"] == episode["owner"]]
    require(len(own) == 5, "primary episode has missing/extra worker execution")
    for stage, event in zip(STAGES, own):
        request = request_for_stage(episode, stage, report["arm"])
        successful_event(event, episode["owner"], request, episode["cut_count"], geom,
            arm=report["arm"], full=stage in {"capture", "donor_capture"})
        call = next(row for row in episode["calls"] if row["operation"] == stage)
        require(call["start_ns"] <= event["start_ns"] < event["end_ns"] <= call["end_ns"],
            "worker event lies outside its completed client response")
    return [event["index"] for event in own]


def plain_saved_output(metadata, owner, stage, geom):
    require(metadata["owner"] == owner and metadata["stage"] == stage
        and same(metadata["shape"], geom["shape"]) and metadata["dtype"] == "torch.float32"
        and same(metadata["bytes"], geom["output_bytes"]), "control full output/owner/precision differs")
    path = metadata["tensor_file"]
    require(type(path) is str and path and not Path(path).is_absolute() and ".." not in Path(path).parts
        and integer(metadata["file_bytes"], minimum=geom["output_bytes"])
        and type(metadata["sha256"]) is str and HEX.fullmatch(metadata["sha256"]), "control output file identity incomplete")
    ordered_interval(metadata["evidence_started_ns"], metadata["evidence_durable_ns"], name="control evidence")


def empty_public_owner(snapshot, owner):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
    require(snapshot["owner"] == owner and snapshot["records"] == [] and snapshot["members"] == []
        and snapshot["arena_present"] is False and same(snapshot["unique_device_storage_bytes"], 0)
        and same(snapshot["unique_host_storage_bytes"], 0), "closed public owner retains resources")
    prior.closed_lease(snapshot["lease"], owner, present=snapshot["session_present"])
    require(same(snapshot["all_observed_tensor_refs"]["surviving_count"], 0), "closed public owner has live observed tensors")


def control_case(value, report, geom, events, refs, load_output):
    arm, spec, cut = report["arm"], report["spec"], value["cut_count"]
    require(type(cut) is int and cut in CUTS and value["owner"] == f"r9ag-qualify-control-cut-{cut:02d}",
        "disposable control owner/cut differs")
    owner, handle = value["owner"], value["handle"]
    positive = value["positive_capture"]
    require(same(positive["request"], {"op": "capture", "cut": cut-1, "role": "recipient"})
        and positive["metrics"]["session_id"] == owner
        and same(handle, positive["metrics"]["continuation"]["handle"]), "control did not use actual successful captured handle")
    captured = value["captured_state"]
    records = captured["records"]
    require(captured["owner"] == owner and len(records) == 1 and records[0]["owner"] == owner
        and records[0]["role"] == "recipient" and same(records[0]["cut"], cut-1)
        and same(records[0]["handle"], handle["id"] if arm == "djinn" else handle),
        "control handle has no actual owned captured record")
    if arm != "recompute":
        source = next(ep["states"]["captured"] for ep in report["episodes"] if ep["cut_count"] == cut)
        wanted = [member for member in source["members"] if member["role"] == "recipient"]
        members = captured["members"]
        fields = ("name", "paths", "role", "shape", "dtype", "bytes", "content_sha256")
        require(len(members) == len(wanted) > 0 and all(member["owner"] == owner for member in members)
            and same([{key:v[key] for key in fields} for v in sorted(members,key=lambda v:v["name"])],
                     [{key:v[key] for key in fields} for v in sorted(wanted,key=lambda v:v["name"])]),
            "disposable captured recipient backing differs from independently qualified state")
    else:
        require(captured["members"] == [] and captured["recipe"]["recipe_entries"] == 1
            and captured["recipe"]["activation_cache_entries"] == captured["recipe"]["output_cache_entries"] == 0,
            "control recipe is missing or secretly tensor-cached")
    plain_saved_output(positive["output"], owner, "capture", geom)
    compare_output(load_output(positive["output"]), "capture", refs, geom["shape"])
    own = [e for e in events if e["owner"] in {owner, owner+"-foreign"}]
    require(len(own) == 4 and own[0]["owner"] == owner, "complete positive/control execution history required")
    request = {"schema": "recipient-continuation/1", **positive["request"]} if arm == "djinn" else positive["request"]
    successful_event(own[0], owner, request, cut, geom, arm=arm, full=True)
    require(own[0]["end_ns"] <= positive["output"]["evidence_started_ns"], "control output persisted before positive execution returned")
    controls = value["controls"]
    require([v["name"] for v in controls] == ["foreign_owner", "missing_backing", "stale_handle"], "typed control matrix incomplete")
    fault = value["fault"]
    require(fault["owner"] == owner and same(fault["handle"], handle) and fault["released"] is True,
        "missing-backing fault did not target actual owned state/recipe")
    for key, expected_owner in (("foreign_close", owner+"-foreign"), ("close", owner), ("stale_close", owner)):
        require(value[key]["status"] == "success" and value[key]["session_id"] == expected_owner, "control cleanup receipt differs")
    for index, (control, event) in enumerate(zip(controls, own[1:])):
        target = owner+"-foreign" if index == 0 else owner
        request = {"op": "resume", "handle": handle, "update": "identity"}
        require(control["owner"] == owner and control["requested_owner"] == target and same(control["handle"], handle)
            and same(control["request"], request) and control["output_produced"] is False
            and type(control["exception_type"]) is str and control["exception_type"]
            and type(control["error"]) is str and control["error"], "control failed for malformed request or produced output")
        ordered_interval(control["start_ns"], control["end_ns"], name="typed control")
        require(control["start_ns"] <= event["start_ns"] < event["end_ns"] <= control["end_ns"]
            and same(control["before_event_count"], event["index"])
            and same(control["after_event_count"], event["index"]+1)
            and same(control["worker_events"], [event]), "control not linked to exactly one actual failed execution")
        require(event["owner"] == target and event["success"] is False and event["output_produced"] is False
            and event["visits"] == [] and event["forward_contexts"] == []
            and same(event["request"], {"schema": "recipient-continuation/1", **request} if arm == "djinn" else request),
            "failed control executed model or changed request")
        reason = str(event.get("error", ""))
        if index == 0:
            require("foreign" in reason and "foreign" in control["error"], "foreign control failed for unrelated reason")
        elif index == 1:
            token = str(fault["state_id"]) if arm == "djinn" else "hidden" if arm == "retained" else "missing input recipe"
            require(token in reason and token in control["error"], "missing-backing control failed for unrelated reason")
        else:
            token = "missing/released checkpoint" if arm == "djinn" else "missing checkpoint" if arm == "retained" else "missing input recipe"
            require(token in reason and token in control["error"], "stale control failed for unrelated reason")
    closed = value["closed_state"]
    if arm == "djinn": empty_public_owner(closed, owner)
    elif arm == "retained":
        require(closed["records"] == [] and closed["members"] == [] and closed["authoritative_host_members"] == []
            and integer(closed["observed_owned_tensor_refs"], minimum=1)
            and same(closed["live_owned_tensor_refs"], 0) and same(closed["live_output_refs"], 0), "control retained resources survived close")
    else: recompute_state(closed, owner, cut, fingerprint(spec["base_scope"]["model"]), closed=True)
    return [event["index"] for event in own]


def final_observations(report):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
    final, base, arm = report["final"], report["spec"]["base_scope"], report["arm"]
    require(not final.get("stop_error") and not final.get("resource_error"), "worker stop or resource closure failed")
    for key in ("client_before_disconnect", "client_after_disconnect"):
        observed_client_resources(final[key], base)
    worker = final["worker_resources"]
    prior.resources(worker["resources"], base)
    actual = actual_mode(worker)
    callable_observation(actual, mode="qualification" if report["spec"]["mode"] == "qualify" else "timing", arm=arm)
    require(actual["open_episode"] is None, "final worker has an unclosed pilot episode")
    closed = final["closed_state"]
    if arm == "djinn":
        empty_public_owner(closed, "no-owner")
        store = closed["store_stats"]
        require(all(same(store[k], 0) for k in ("entries", "sessions", "resident_states", "parked_states",
            "resident_bytes", "parked_bytes", "pinned_parked_bytes", "host_reserved_bytes")), "global public tensor store did not close")
        require(same(store["host_capacity_bytes"], base["resources"]["host_state_capacity_bytes"]), "host state policy differs")
        require(final["stop"]["stopped"] is True, "public stop acknowledgment absent")
    else:
        require(same(worker["active_state_entries"], 0) and same(worker["live_output_refs"], 0)
            and closed["records"] == [] and closed["members"] == []
            and same(final["stop"]["active_state_entries"], 0)
            and same(final["stop"]["live_output_refs"], 0), "baseline global state/output ownership did not close")


def reduce_report(report, load_reference, load_output):
    """Accept one complete arm from raw observations, never producer verdicts.

    ``load_reference(cut_count, native_stage)`` and ``load_output(metadata)``
    supply complete CPU arrays.  Seals/source/guards are additionally required
    by :func:`evaluate`; raw-data acceptance alone is not capture custody.
    """
    checks, summaries, geom, identity, events = [], [], None, None, None
    def check(name, function):
        try:
            detail = function()
            checks.append({"name": name, "passed": True, "detail": detail})
            return True
        except Exception as exc:
            checks.append({"name": name, "passed": False, "detail": str(exc)})
            return False
    spec = report.get("spec", {})
    def scope():
        nonlocal geom
        geom = scope_geometry(spec)
        require(report["schema"] == "r9ag-client-report/1" and report["arm"] in ARMS
            and report["scope_sha256"] == fingerprint(spec) and report["completed"] is True
            and not report.get("failure"), "incomplete/wrong-role client acquisition")
    check("scope_and_completion", scope)
    if geom is not None:
        expected = expected_episodes(spec)
        check("complete_episode_history", lambda: require(type(report["episodes"]) is list
            and len(report["episodes"]) == len(expected), "missing/extra whole episode"))
        def setup():
            nonlocal identity
            identity = setup_observations(report, geom)
        check("setup_model_and_service", setup)
        def ledger():
            nonlocal events
            events = event_inventory(report)
        check("complete_worker_ledger", ledger)
        check("final_resources_and_cleanup", lambda: final_observations(report))
        filenames, claimed, previous_end = [], [], None
        for index, want in enumerate(expected):
            cut, warmup, _owner = want
            prefix = ("warmup" if warmup else "case") + f".cut-{cut:02d}."
            episode = report["episodes"][index] if index < len(report.get("episodes", [])) else {}
            check(prefix+"identity", lambda episode=episode,want=want: episode_identity(episode, want))
            timing = None
            def clocks():
                nonlocal timing
                timing = episode_clocks(episode)
                require(episode["completed"] is True and not episode.get("error"), "episode incomplete")
                if previous_end is not None:
                    require(previous_end <= episode["start_ns"], "episodes/evidence overlap or reorder")
            check(prefix+"clocks", clocks)
            previous_end = episode.get("durable_after_close_ns", previous_end)
            check(prefix+"client_resources", lambda episode=episode: episode_resources(episode, spec["base_scope"], geom))
            check(prefix+"mode", lambda episode=episode: episode_modes(episode, spec["mode"], report["arm"]))
            refs = None
            def reference():
                nonlocal refs
                refs = native_references(load_reference, cut, geom["shape"])
            check(prefix+"independent_reference", reference)
            for stage in STAGES:
                def output(stage=stage):
                    meta = episode["outputs"][stage]
                    output_metadata(meta, episode, stage, geom)
                    require(refs is not None, "independent reference did not qualify")
                    compare_output(load_output(meta), stage, refs, geom["shape"])
                    filenames.append(meta["tensor_file"])
                check(prefix+"output."+stage, output)
            if spec["mode"] == "qualify":
                check(prefix+"physical_state_and_cleanup", lambda episode=episode: qualification_states(episode, report, geom, identity))
                def visits():
                    require(events is not None, "global worker ledger invalid")
                    claimed.extend(episode_events(episode, report, geom, events))
                check(prefix+"actual_execution", visits)
            else:
                check(prefix+"no_intrusive_state_observer", lambda episode=episode: require(episode["states"] == {}, "pilot contains intrusive state snapshots"))
            if timing is not None:
                summaries.append({"cut_count": cut, "warmup": warmup, **timing})
        controls = report.get("qualification", {}).get("controls")
        expected_controls = list(CUTS) if spec["mode"] == "qualify" else []
        check("complete_control_history", lambda: require(type(controls) is list
            and [v["cut_count"] for v in controls] == expected_controls, "disposable control matrix missing/extra"))
        if spec["mode"] == "qualify" and type(controls) is list:
            for index, cut in enumerate(CUTS):
                def control(index=index, cut=cut):
                    require(events is not None and index < len(controls), "missing control/worker ledger")
                    refs = native_references(load_reference, cut, geom["shape"])
                    value = controls[index]
                    claimed.extend(control_case(value, report, geom, events, refs, load_output))
                    filenames.append(value["positive_capture"]["output"]["tensor_file"])
                check(f"control.cut-{cut:02d}", control)
            check("every_worker_event_accounted", lambda: require(events is not None
                and len(claimed) == len(set(claimed)) == len(events)
                and sorted(claimed) == list(range(len(events))), "unexplained/duplicated worker event"))
        check("distinct_complete_output_files", lambda: require(len(filenames) == len(set(filenames)) == 30,
            "saved outputs missing/aliased/duplicated across requests or controls"))
    accepted = bool(checks) and all(row["passed"] for row in checks)
    return {"schema": "r9ag-reduction/1", "accepted": accepted, "arm": report.get("arm"),
        "mode": spec.get("mode"), "checks": checks, "episodes": summaries,
        "base_scope_sha256": None if not spec.get("base_scope") else fingerprint(spec["base_scope"]),
        "scope_sha256": None if not spec else fingerprint(spec),
        "capture_custody_qualified": False,
        "common_endpoint_qualified": accepted,
        "actual13b_qualified": accepted and bool(geom and not geom["small"]),
        "comparative_pilot_qualified": False,
        "statistical_significance": False, "whole_program_optimality": False,
        "scope": "one arm of one uncached stepwise common-output execution-policy block; not an application benefit"}


def reduce_reports(reports_by_arm, load_reference, load_output):
    """Three-arm aggregate; warmup is kept separate and never enters ratios."""
    require(type(reports_by_arm) is dict and set(reports_by_arm) == set(ARMS), "all three arms required")
    first = reports_by_arm[ARMS[0]]["spec"]
    require(all(same(report["spec"], first) and report["arm"] == arm for arm, report in reports_by_arm.items()),
        "cannot compare different scopes/roles")
    arms = {arm: reduce_report(reports_by_arm[arm], load_reference,
        lambda metadata, arm=arm: load_output(arm, metadata)) for arm in ARMS}
    accepted = all(result["accepted"] for result in arms.values())
    cells = []
    if accepted and first["mode"] == "pilot":
        for index, cut in enumerate(CUTS):
            rows = {arm: [row for row in arms[arm]["episodes"] if not row["warmup"]][index] for arm in ARMS}
            cells.append({"cut_count": cut, "arms": rows,
                "djinn_over_retained_episode_ratio": rows["djinn"]["episode_ms"] / rows["retained"]["episode_ms"],
                "djinn_over_recompute_episode_ratio": rows["djinn"]["episode_ms"] / rows["recompute"]["episode_ms"]})
    return {"schema": "r9ag-three-arm-reduction/1", "accepted": accepted, "mode": first["mode"],
        "arms": arms, "cells": cells, "capture_custody_qualified": False,
        "comparative_pilot_qualified": False, "statistical_significance": False,
        "scope": "raw-data comparison requires independent source/reference/guard custody for every arm"}


def source_custody(root, report):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
    source = prior.read_json(root/"source_manifest.json")
    entries = source["files"]
    mandatory = prior.required_sources() | {"executed_source/OSDI_Evaluation/resubmission_replay/whitebox_13b_timing/"+name
        for name in ("client.py","run.py","protocol.py","support.py","wire.py","djinn_arm.py","retained.py","reduce.py","shared_guard.py")}
    require(source["schema"] == "r9af-source/1" and source["environment"]["cuda_initialized"] is False
        and source["environment"]["torch"] == "2.8.0+cu128" and source["environment"]["transformers"] == "4.44.2",
        "source snapshot toolchain/initial CUDA state differs")
    require(type(entries) is list and entries and mandatory <= {row["file"] for row in entries}
        and len({row["file"] for row in entries}) == len({row["original"] for row in entries}) == len(entries),
        "required executed sources missing/duplicated")
    origin = Path(source["root"])
    require(origin.is_absolute() and (source["head"] is not None or type(source["origin"]) is dict), "source origin unobserved")
    hashes = {}
    for row in entries:
        original = Path(row["original"])
        relative = original.relative_to(origin) if original.is_relative_to(origin) else Path("external")/str(original).lstrip("/")
        copy = prior.contained(root,row["file"])
        require(row["file"] == "executed_source/"+str(relative) and original.name != ".api.json"
            and copy.stat().st_size == row["bytes"] and prior.file_digest(copy) == row["sha256"], "source original/copy identity differs")
        hashes[str(original)] = row["sha256"]
    boundary = prior.read_json(root/"source_boundary.json")
    require(boundary["unchanged"] is True and len(boundary["rows"]) == len(entries)
        and len({row["original"] for row in boundary["rows"]}) == len(entries)
        and all(hashes.get(row["original"]) == row["expected"] == row["actual"] for row in boundary["rows"]),
        "source boundary changed or incomplete")
    def inspect_callable(value):
        require(hashes.get(value["source_file"]) == value["source_sha256"], "actual selected callable source absent/changed")
        if "unwrapped_body" in value: inspect_callable(value["unwrapped_body"])
    for episode in report["episodes"]:
        for mode in (episode["mode_before"],episode["mode_after"]):
            actual = actual_mode(mode)
            for key in ("actual_callable","original_callable","qualification_callable"):inspect_callable(actual[key])
    return source


def compatible_reference(report, reference_report):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
    spec, base, ref = report["spec"], report["spec"]["base_scope"], reference_report["scope"]
    prior.geometry(ref)
    require(reference_report["arm"] == "native_retained" and reference_report["completed"] is True
        and reference_report["setup"]["djinn_imported_before_load"] is False
        and reference_report["final"]["djinn_imported"] is False
        and fingerprint(ref) == spec["reference_identity"]["base_scope_sha256"], "reference role/completion/scope identity differs")
    for key in ("profile","execution","numerical","inputs","sequence_length","expected_output_shape","checkpoint_manifest","capture_semantics","endpoint"):
        require(same(base[key],ref[key]), "reference model/input/computation differs: "+key)
    omitted = {"snapshot", "model_id"} if base["profile"] == "small_gpu" else {"snapshot"}
    require(same({k:v for k,v in base["model"].items() if k not in omitted},
                 {k:v for k,v in ref["model"].items() if k not in omitted}), "reference checkpoint identity/geometry differs")
    require([row["cut_count"] for row in reference_report["rows"]] == list(CUTS), "full reference cut matrix missing")
    for row in reference_report["rows"]:
        require(all(stage in row["outputs"] and row["outputs"][stage]["visits"]
            == [f"block:{i}" for i in range(40)]+["final_norm","lm_head"] for stage in REFERENCE_STAGES),
            "reference is not an independent complete forward")


def saved_worker_custody(root, report, source, receipt):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
    spec, arm, base = report["spec"], report["arm"], report["spec"]["base_scope"]
    ready = prior.read_json(root/"ready.json")
    worker = prior.read_json(root/("worker_final.json" if arm=="djinn" else "worker_result.json"))
    require(ready["scope_sha256"] == fingerprint(spec) and ready["arm"] == arm
        and ready["receipt_sha256"] == fingerprint(receipt), "worker ready receipt/scope/arm differs")
    pid_key = "pid" if arm=="djinn" else "worker_pid"
    require(integer(ready[pid_key],minimum=1) and same(worker[pid_key],ready[pid_key]) and worker["arm"]==arm,
        "worker identity changed")
    if arm != "djinn":
        require(same(ready,report["setup"]["worker"]), "client setup differs from actual sealed worker ready record")
    require(same(worker["events"],report["final"]["events"]["events"]), "final client ledger differs from actual worker history")
    actual = worker["instrumentation"] if arm=="djinn" else worker["actual"]
    selected = "qualification" if spec["mode"]=="qualify" else "timing"
    callable_observation(actual, mode=selected, arm=arm)
    require(actual["open_episode"] is None, "worker ended with open episode")
    prior.resources(worker["resources"],base)
    if arm=="djinn":
        require(worker["scope_sha256"]==fingerprint(spec) and worker["resource_failures"]==[] and worker["live_sessions"]==[],
            "worker resource/session closure failed")
        expected = {episode["owner"] for episode in report["episodes"]} | {
            owner for value in report["qualification"]["controls"] for owner in (value["owner"],value["owner"]+"-foreign")}
        require(set(worker["sessions"])==set(worker["session_leases"])<=expected, "worker lease inventory has unrelated/missing entries")
        for owner,lease in worker["session_leases"].items():prior.closed_lease(lease,owner,present=True)
        require(same(worker["store"],report["final"]["closed_state"]["store_stats"]), "global tensor inventory differs from worker")
        require(same(worker["registrations"],report["setup"]["registered"]["registrations"])
            and len(worker["loads"])==1 and worker["loads"][0]["success"] is True,
            "worker model load/registration changed")
        require(all(same(worker["loads"][0][k],base["model"][k]) for k in ("model_id","revision")), "loaded checkpoint differs")
    else:
        require(same(worker["active_state_entries"],0) and same(worker["live_output_refs"],0)
            and same(worker["connection_tcp_nodelay"],1), "baseline worker leaked state or used another transport configuration")
    if spec["mode"]=="pilot":
        require(len(worker["episodes"])==len(report["episodes"]), "timed worker episode history incomplete")
        for actual_episode,episode in zip(worker["episodes"],report["episodes"]):
            require(actual_episode["owner"]==episode["owner"]
                and actual_episode["begin_ns"]<=episode["start_ns"]<episode["close_completed_ns"]<=actual_episode["end_ns"],
                "actual worker episode differs from completed client history")
    else:require(worker["episodes"]==[], "qualification mislabeled as observed clean pilot episodes")
    return ready[pid_key]


def guard_custody(guard_path, spec, arm, source, receipt, actor_pid):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
    path = Path(guard_path).resolve()
    status = prior.read_json(path)
    census_path=path.with_name(path.name.removesuffix(".status.json")+".census.jsonl")
    census=[json.loads(line) for line in census_path.read_text().splitlines()]
    require(same(status["returncode"],0) and status["failure"] is None and census
        and isinstance(status["elapsed_s"],(float,int)) and 0<status["elapsed_s"]<=spec["launch"]["deadline_s"]+30,
        "guard failed or complete sampled execution missing")
    command=status["command"]
    require(command[:4]==[source["environment"]["python_executable"],"-B","-m","OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.run"]
        and command[4:]==source["invocation"][1:] and command.count("--arm")==command.count("--out")==command.count("--spec")==1
        and command[command.index("--arm")+1]==arm and command[command.index("--out")+1]==receipt["capture"]
        and "--i-have-gpu-approval" in command, "guard did not execute this scoped acquisition")
    requested_scope=command[command.index("--spec")+1]
    matches=[row for row in source["files"] if row["original"]==requested_scope]
    require(len(matches)==1, "guard scope file not in executed source snapshot")
    # The caller separately checks that captured copy equals the declared spec.
    require([row["elapsed_s"] for row in census]==sorted(row["elapsed_s"] for row in census)
        and all(0<=row["elapsed_s"]<=status["elapsed_s"] for row in census), "sampled guard clock order differs")
    if spec["base_scope"]["launch"]["execution_profile"]=="shared_functional":
        r=spec["base_scope"]["resources"]
        require(status["schema"]=="r9ag-shared-functional-guard/1" and status["scope_sha256"]==fingerprint(spec)
            and status["execution_profile"]=="shared_functional" and status["performance_comparison"] is False
            and same(status["peer_termination_attempts"],0) and status["final_own"]==[]
            and status["group_cleanup"]["cleanup_complete"] is True and status["group_cleanup"]["active_remaining"]==[],
            "shared GPU ownership/cleanup incomplete")
        require(same(status["own_limit_bytes"],r["device_limit_bytes"])
            and same(status["headroom_bytes"],r["device_headroom_bytes"]), "shared resource policy changed")
        uuid=status["initial"]["uuid"]
        require(status["final"]["uuid"]==uuid and status["initial"]["free_bytes"]>=r["device_limit_bytes"]+r["device_headroom_bytes"],
            "GPU identity or initial shared headroom differs")
        seen=set()
        for row in census:
            require(row["uuid"]==uuid and row["free_bytes"]>=r["device_headroom_bytes"]
                and row["own_gpu_bytes"]==sum(v["memory_bytes"] for v in row["own"])
                and row["own_gpu_bytes"]<=r["device_limit_bytes"], "shared memory/census cap differs")
            require(same(sorted(row["processes"],key=lambda v:v["pid"]),sorted(row["own"]+row["peers"],key=lambda v:v["pid"]))
                and len({v["pid"] for v in row["processes"]})==len(row["processes"]), "shared census omits/duplicates process")
            seen.update(v["pid"] for v in row["own"])
    else:
        require("schema" not in status and status["exclusive_host"] is True and status["final_gpu_census"]==[]
            and all(row["foreign"]==[] for row in census), "exclusive guard contamination/cleanup failed")
        seen={v["pid"] for row in census for v in row["processes"]}
    require(actor_pid in seen, "actual worker PID never observed on GPU")
    return {"status":str(path),"status_sha256":prior.file_digest(path),
        "census":str(census_path),"census_sha256":prior.file_digest(census_path),"samples":len(census),"scope_file":matches[0]["file"]}


def evaluate(capture, reference=None, *, guard):
    """Complete sealed single-arm acceptance; GPU execution is never started."""
    import torch
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
    root=Path(capture).resolve();manifest=verify(root)
    report=prior.read_json(root/"report.json");spec=report["spec"]
    ref_id=spec["reference_identity"]
    ref_root=Path(ref_id["native_capture"] if reference is None else reference).resolve()
    require(ref_root==Path(ref_id["native_capture"]).resolve(), "requested reference differs from prospective identity")
    ref_manifest=verify(ref_root)
    require(prior.file_digest(ref_root/"manifest.json")==ref_id["native_manifest_sha256"], "native reference seal changed")
    ref_report=prior.read_json(ref_root/"result.json")
    compatible_reference(report,ref_report)
    ref_audit=Path(ref_id["audit_capture"]).resolve();verify(ref_audit)
    require(prior.file_digest(ref_audit/"manifest.json")==ref_id["audit_manifest_sha256"], "reference audit seal changed")
    qualification=prior.read_json(ref_audit/"reduction.json")
    require(qualification["accepted"] is True and qualification["full_matrix_qualified"] is True
        and qualification["capture_custody_qualified"] is True, "reference functional matrix was not qualified")
    summary_files=[p for p in (ref_audit/"summary.json",ref_audit/"raw_summary.json") if p.is_file()]
    require(len(summary_files)==1, "reference audit/native capture binding missing")
    old_summary=prior.read_json(summary_files[0])
    require(old_summary["native_manifest_sha256"]==ref_id["native_manifest_sha256"]
        and old_summary["scope_sha256"]==ref_id["base_scope_sha256"], "reference audit refers to another native matrix")
    def reference_loader(cut,stage):
        rows=[row for row in ref_report["rows"] if row["cut_count"]==cut]
        require(len(rows)==1, "native reference cut missing/duplicate")
        return prior.load_sealed_output(ref_root,"native_retained",rows[0]["outputs"][stage],ref_manifest)
    def output_loader(meta):
        path=prior.contained(root,meta["tensor_file"])
        records=[row for row in manifest["files"] if row["file"]==meta["tensor_file"]]
        require(len(records)==1 and path.stat().st_size==records[0]["bytes"]==meta["file_bytes"]
            and prior.file_digest(path)==records[0]["sha256"]==meta["sha256"], "full delivered output differs from independent seal")
        return torch.load(path,map_location="cpu",weights_only=True)
    result=reduce_report(report,reference_loader,output_loader)
    try:
        require(same(prior.read_json(root/"scope.json"),spec), "saved scope differs from client declaration")
        source=source_custody(root,report)
        receipt=prior.read_json(root/"validation_receipt.json")
        require(receipt["schema"]=="r9ag-acquisition-validation/1" and receipt["scope_sha256"]==fingerprint(spec)
            and receipt["checkpoint_manifest_sha256"]==fingerprint(spec["base_scope"]["checkpoint_manifest"])
            and Path(receipt["capture"]).is_absolute() and type(receipt["nonce"]) is str and HEX.fullmatch(receipt["nonce"])
            and integer(receipt["parent_pid"],minimum=1), "acquisition-specific full-validation receipt missing")
        require(set(receipt["files"])==set(spec["base_scope"]["checkpoint_manifest"])
            and all(same(row["size"],spec["base_scope"]["checkpoint_manifest"][name]["size"])
                and all(integer(row[key]) for key in ("device","inode","mtime_ns","ctime_ns")) and Path(row["path"]).is_absolute()
                for name,row in receipt["files"].items()), "checkpoint identity receipt incomplete")
        require(prior.read_json(root/"checkpoint_boundary.json")["unchanged"] is True, "checkpoint changed during acquisition")
        closure=prior.read_json(root/"summary.json");size=prior.read_json(root/"capture_bytes.json")
        require(closure["acquisition_completed"] is True and closure["completed"] is True and closure["failure"] is None
            and same(closure["client_returncode"],0) and same(closure["worker_returncode"],0)
            and closure["source_unchanged"] is True and closure["checkpoint_unchanged"] is True,
            "worker/client/source acquisition closure failed")
        require(size["within_limit"] is True and same(size["limit_bytes"],spec["base_scope"]["resources"]["evidence_limit_bytes"])
            and integer(size["observed_before_manifest_bytes"],minimum=1)
            and size["observed_before_manifest_bytes"]<=size["limit_bytes"], "evidence resource cap failed")
        actor=saved_worker_custody(root,report,source,receipt)
        detail=guard_custody(guard,spec,report["arm"],source,receipt,actor)
        require(same(prior.read_json(prior.contained(root,detail["scope_file"])),spec), "guard executed another scope")
        declared={meta["tensor_file"] for ep in report["episodes"] for meta in ep["outputs"].values()}
        declared.update(row["positive_capture"]["output"]["tensor_file"] for row in report["qualification"]["controls"])
        require(declared=={row["file"] for row in manifest["files"] if row["file"].endswith(".pt")}, "saved output inventory has undeclared/omitted tensors")
        result["checks"].append({"name":"capture_custody","passed":True,"detail":detail})
        result["capture_custody_qualified"]=True
    except Exception as exc:
        result["checks"].append({"name":"capture_custody","passed":False,"detail":str(exc)})
        result["accepted"]=result["common_endpoint_qualified"]=result["actual13b_qualified"]=False
    return result
