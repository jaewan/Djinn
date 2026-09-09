"""Independent five-cut Llama replay reduction; no execution helpers imported.

This version qualifies the named tiny CPU preparation only. Actual-13B,
public-wire, physical GPU parking and performance remain UNEVALUATED even
when structural checks pass. The full-size geometry is checked independently;
declaring that geometry is not actual-model evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "whitebox13b-acquisition/1"
CUTS = (1, 10, 20, 30, 39)
FULL_STAGES = ("native_identity_1", "native_identity_2", "native_donor_capture",
               "native_donor_1", "native_donor_2", "production_capture",
               "production_donor_capture", "retained_capture", "retained_donor_capture")
TAIL_STAGES = tuple(arm + "_" + name for arm in ("production", "retained")
                    for name in ("identity", "donor", "identity_after"))
STAGES = FULL_STAGES + TAIL_STAGES
PHASES = ("captured", "parked", "restored", "identity", "donor", "identity_after")
OPERATIONS = ("capture", "donor_capture", "park", "restore", "identity", "donor", "identity_after", "close")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
ELEMENT_BYTES = {"torch.float16": 2, "torch.float32": 4, "torch.float64": 8,
                 "torch.int64": 8, "torch.int32": 4, "torch.bool": 1,
                 "torch.uint8": 1, "torch.bfloat16": 2}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def same(left, right):
    """Unlike Python equality, distinguish bool/int and prospective JSON types."""
    return fingerprint(left) == fingerprint(right)


def scope_geometry(scope):
    """Independently derive this packet's geometry, not its producer's claims."""
    require(scope["schema"] == "whitebox13b-scope/1", "unknown scope schema")
    profile = scope["profile"]
    require(profile in {"tiny_cpu", "actual13b"}, "unknown profile")
    actual = profile == "actual13b"
    length, width, vocab, middle, heads = (2048, 5120, 32000, 13824, 40) if actual else (7, 32, 128, 64, 4)
    expected_model = {"architecture": "llama", "layers": 40, "hidden_size": width,
        "intermediate_size": middle, "num_attention_heads": heads,
        "num_key_value_heads": heads, "vocab_size": vocab, "pretraining_tp": 1,
        "seed": None if actual else 7,
        "model_id": "meta-llama/Llama-2-13b-hf" if actual else "random-llama-40layer-fixture"}
    require(all(same(scope["model"][key], value) for key, value in expected_model.items()),
            "model identity/geometry differs from independent scope")
    if not actual:
        require(scope["model"]["revision"] is None and scope["model"]["snapshot"] is None,
                "tiny fixture must not impersonate an immutable checkpoint")
    require(scope["submitted_revision"] is None, "submitted revision is unrecovered in this preparation")
    execution = {"parameter_dtype": "float16" if actual else "float32", "output_dtype": "float32",
        "attention": "eager", "use_cache": False, "batch": 1, "eval": True, "grad_enabled": False}
    require(same(scope["execution"], execution), "execution precision/context changed")
    require(type(scope["sequence_length"]) is int and scope["sequence_length"] == length,
            "sequence length differs")
    require(same(scope["cut_counts"], list(CUTS)) and same(scope["cuts_zero_based"], [c - 1 for c in CUTS]),
            "cut convention changed")
    require(same(scope["expected_output_shape"], [1, length, vocab]), "full output geometry differs")
    require(type(scope["expected_saved_output_count"]) is int and scope["expected_saved_output_count"] == 75,
            "complete saved output matrix must contain 75 tensors")
    numerical = {"native_repeats": 2, "atol": 0.0 if actual else 1e-6,
                 "rtol": 0.0 if actual else 1e-5, "require_intervention_effect": True}
    require(same(scope["numerical"], numerical), "prospective numerical policy changed")
    require(scope["capture_semantics"] == "full_forward_then_publish_checkpoint_not_early_stop"
            and scope["endpoint"] == "complete_final_logits_materialized_on_CPU",
            "endpoint or full-capture semantics changed")
    require(scope["updates"] == ["identity", "donor_all_channels", "identity_after_patch"], "update order changed")
    require(scope["actual_model_qualified"] is False and scope["performance_comparison"] is False,
            "scope declaration promoted to evidence")
    inputs = scope["inputs"]
    if not actual:
        require(same(inputs["recipient_ids"], [1, 4, 9, 2, 8, 3, 10])
                and same(inputs["donor_ids"], [1, 4, 9, 2, 8, 3, 11]), "frozen tiny IDs changed")
    for key in ("recipient_ids", "donor_ids", "attention_mask", "position_ids"):
        values = inputs[key]
        if actual and values is None:
            continue  # Unresolved preparation metadata is not launch/acceptance.
        require(type(values) is list and len(values) == length and all(type(v) is int for v in values),
                "exact integer input vector required: " + key)
        if key.endswith("ids") and key != "position_ids":
            require(all(0 <= v < vocab for v in values), "token outside vocabulary")
        elif key == "attention_mask":
            require(values == [1] * length, "padding/masked inputs unsupported")
        else:
            require(values == list(range(length)), "position IDs changed")
    if not actual:
        resources = {"host_state_capacity_bytes": 16 * 1024**2, "worker_host_limit_bytes": 4 * 1024**3,
            "client_host_limit_bytes": 1024**3, "device_limit_bytes": 0, "device_headroom_bytes": 0,
            "evidence_limit_bytes": 64 * 1024**2, "text_capacity_bytes": 0, "data_capacity_bytes": 0,
            "stack_capacity_bytes": 0, "ring_capacity_bytes": 0, "placement": "cpu",
            "execution_profile": "cpu_structural"}
        require(same(scope["resources"], resources), "frozen tiny resource caps/profile changed")
        require(inputs["tokenizer_identity"] is None
                and same(inputs["construction"], {"kind": "fixed_integer_fixture",
                    "description": "Frozen integer IDs for random tiny weights; no tokenizer or application claim"}),
                "tiny input construction/identity changed")
    return {"profile": profile, "length": length, "width": width, "vocab": vocab,
            "output_shape": [1, length, vocab], "output_bytes": 4 * length * vocab,
            "hidden_bytes": (2 if actual else 4) * length * width,
            "full_outputs": len(CUTS) * len(STAGES), "numerical": numerical}


def observed_geometry(row, scope):
    observed, model = row["observed_model"], scope["model"]
    require(observed["class"] == "LlamaForCausalLM", "wrong actual model class")
    for key in ("architecture", "layers", "hidden_size", "intermediate_size", "vocab_size",
                "num_attention_heads", "num_key_value_heads", "pretraining_tp"):
        require(same(observed[key], model[key]), "observed model differs: " + key)
    require(observed["parameter_dtype"] == "torch." + scope["execution"]["parameter_dtype"], "observed parameter dtype differs")
    require(observed["attention"] == "eager" and type(observed["training_modules"]) is int
            and observed["training_modules"] == 0, "model not eager/eval")
    require(observed["revision"] == model["revision"], "observed revision differs")
    if scope["profile"] == "tiny_cpu":
        require(observed["device"] == "cpu", "CPU fixture moved to another device")


def state_signature(snapshot, owner, cut, model_identity, arm, geometry, phase):
    require(snapshot["owner"] == owner, "state owner differs")
    require(snapshot["epoch"] is None and snapshot["epoch_scope"] == "not_exercised_by_closed_capture_protocol",
            "unexercised epoch promoted or changed")
    require(snapshot["physical_scope"] == "cpu_structural_only", "modeled CPU state promoted to physical parking")
    records = snapshot["records"]
    require(type(records) is list and len(records) == 2
            and {record["role"] for record in records} == {"recipient", "donor"}, "checkpoint pair incomplete")
    require(len({record["handle"] for record in records}) == 2, "recipient and donor handle alias")
    for record in records:
        require(record["owner"] == owner and type(record["cut"]) is int and record["cut"] == cut - 1,
                "checkpoint ownership/cut differs")
        require(isinstance(record["handle"], str) and record["handle"] and record["model_identity"] == model_identity,
                "checkpoint handle/model binding differs")
    members = snapshot["members"]
    require(type(members) is list and members, "checkpoint has no observed backing")
    require(len({member["name"] for member in members}) == len(members), "duplicate state member")
    paths, signatures, hidden = set(), [], {}
    length = geometry["length"]
    context_geometry = {"attention_mask": ([1, 1, length, length], "torch.float32"),
        "position_ids": ([1, length], "torch.int64"), "cache_position": ([length], "torch.int64"),
        "position_embeddings.0": ([1, length, 8], "torch.float32"),
        "position_embeddings.1": ([1, length, 8], "torch.float32")}
    expected_paths = {f"recipient.context.{index}.1.{field}": info
        for index in range(cut, 40) for field, info in context_geometry.items()}
    expected_paths.update({"recipient.hidden": ([1, length, geometry["width"]], "torch.float32"),
                           "donor.hidden": ([1, 1, geometry["width"]], "torch.float32")})
    for member in members:
        role, name = member["role"], member["name"]
        require(role in {"recipient", "donor"} and member["owner"] == owner and name.startswith(role + "."),
                "member ownership/role differs")
        require(type(member["paths"]) is list and member["paths"] and name in member["paths"]
                and all(isinstance(p, str) and p.startswith(role + ".") for p in member["paths"]), "invalid logical state paths")
        require(len(member["paths"]) == len(set(member["paths"])) and not paths.intersection(member["paths"]),
                "duplicated logical member path")
        paths.update(member["paths"])
        shape, dtype = member["shape"], member["dtype"]
        require(type(shape) is list and all(type(d) is int and d >= 0 for d in shape)
                and dtype in ELEMENT_BYTES, "state geometry/dtype unknown")
        require(type(member["bytes"]) is int and member["bytes"] == math.prod(shape) * ELEMENT_BYTES[dtype],
                "state byte count contradicts tensor geometry")
        require(isinstance(member["content_sha256"], str) and HEX64.fullmatch(member["content_sha256"]),
                "missing observed tensor content digest")
        require(member["device"] == "cpu" and isinstance(member["storage_id"], str) and member["storage_id"]
                and type(member["pinned"]) is bool, "CPU backing observation absent")
        require(member["residency"] == ("parked" if phase == "parked" else "resident"),
                "ACK without observed logical state transition")
        for path in member["paths"]:
            require(path in expected_paths and same([shape, dtype], list(expected_paths[path])),
                    "tail context path/geometry differs: " + path)
        if arm == "production":
            require(type(member["version"]) is int and member["version"] >= 0
                    and member["active_borrows"] == 0 and type(member["active_borrows"]) is int,
                    "production version/borrow observation invalid")
            require(isinstance(member["state_id"], str) and member["state_id"], "missing production state identity")
        else:
            require(member["version"] is None, "retained immutable worker does not claim CAS versions")
        if role + ".hidden" in member["paths"]:
            expected = [1, geometry["length"] if role == "recipient" else 1, geometry["width"]]
            require(shape == expected and dtype == "torch.float32", "captured hidden geometry differs")
            hidden[role] = name
        signature = {key: member[key] for key in
            ("name", "paths", "owner", "role", "version", "shape", "dtype", "bytes", "content_sha256")}
        if arm == "production":
            signature["state_id"] = member["state_id"]
        signatures.append(signature)
    require(set(hidden) == {"recipient", "donor"}, "hidden checkpoint member missing")
    require(paths == set(expected_paths), "captured tail context coverage incomplete")
    if arm == "production":
        stats, size, parked = snapshot["store_stats"], sum(m["bytes"] for m in members), phase == "parked"
        expected_stats = {"device": "cpu", "entries": len(members), "sessions": 1,
            "resident_states": 0 if parked else len(members), "parked_states": len(members) if parked else 0,
            "resident_bytes": 0 if parked else size, "parked_bytes": size if parked else 0,
            "pinned_parked_bytes": 0, "host_capacity_bytes": 16 * 1024**2,
            "host_reserved_bytes": size if parked else 0}
        require(all(same(stats[key], value) for key, value in expected_stats.items()),
                "observed store counts/bytes/capacity contradict backing inventory")
        require(type(stats["max_host_reserved_bytes"]) is int
                and stats["host_reserved_bytes"] <= stats["max_host_reserved_bytes"] <= stats["host_capacity_bytes"],
                "observed store host budget exceeded")
    else:
        require(type(snapshot["immutable_host_images"]) is int
                and snapshot["immutable_host_images"] == (0 if phase == "captured" else 2),
                "retained authoritative host image inventory differs")
    return {"records": sorted(records, key=lambda item: item["role"]),
            "members": sorted(signatures, key=lambda item: item["name"])}


def lifecycle(row):
    owner = row["owner"]
    events = row["lifecycle"]
    require(type(events) is list and len(events) == 2 * len(OPERATIONS), "lifecycle event count differs")
    for arm in ("production", "retained"):
        selected = [event for event in events if event["arm"] == arm]
        require([event["operation"] for event in selected] == list(OPERATIONS), "capture/park/restore/resume/close order differs")
        for index, event in enumerate(selected):
            require(event["owner"] == owner and type(event["start_ns"]) is int and type(event["end_ns"]) is int
                    and 0 < event["start_ns"] < event["end_ns"], "lifecycle clock/owner invalid")
            if index:
                require(selected[index - 1]["end_ns"] <= event["start_ns"], "overlapping serialized lifecycle operations")
            operation = event["operation"]
            phase = {"capture": None, "donor_capture": "captured", "park": "parked", "restore": "restored", "close": "closed"}.get(operation, operation)
            require(event["observation_stage"] == phase, "lifecycle observation linkage differs")
            if operation in {"capture", "donor_capture", "identity", "donor", "identity_after"}:
                stage = row["outputs"][arm + "_" + operation]
                require(event["start_ns"] <= stage["start_ns"] < stage["output_ready_ns"] <= event["end_ns"],
                        "output execution not enclosed by claimed lifecycle call")
    cleanup = row["cleanup"]
    require(cleanup["owner"] == owner, "cleanup owner differs")
    require(all(type(cleanup[key]) is int and cleanup[key] == 0 for key in
        ("store_entries", "records", "retained_states", "retained_host_images", "live_tensor_refs")), "live resources after close")
    require(type(cleanup["observed_tensor_refs"]) is int and cleanup["observed_tensor_refs"] > 0,
            "cleanup weakref observation is empty")


def retained_host_immutability(row, scope, geometry):
    """Check the cached host image separately from restored current backing.

    The two inventories can own different storages after restore. Match logical
    content, not addresses, and do not infer CUDA placement from CPU snapshots.
    """
    snapshots = row["states"]["retained"]
    require(snapshots["captured"]["authoritative_host_members"] == [],
            "authoritative host image existed before the selected first park")
    signatures = []
    def logical(signature):
        return {path: {key: member[key] for key in
            ("owner", "role", "version", "shape", "dtype", "bytes", "content_sha256")}
            for member in signature["members"] for path in member["paths"]}
    for phase in PHASES[1:]:
        snapshot = snapshots[phase]
        members = snapshot["authoritative_host_members"]
        require(type(members) is list and members
                and all(member["residency"] == "authoritative_host" for member in members),
                "separate authoritative host member inventory missing or mislabeled")
        # Reuse the independent path/geometry checker without altering the
        # original report. Its phase-specific residency applies to current
        # backing, so normalize only that already-validated host role locally.
        normalized = {**snapshot, "members": [{**member,
            "residency": "parked" if phase == "parked" else "resident"} for member in members]}
        signature = state_signature(normalized, row["owner"], row["cut_count"],
            fingerprint(scope["model"]), "retained", geometry, phase)
        if phase == "parked":
            current = state_signature(snapshot, row["owner"], row["cut_count"],
                fingerprint(scope["model"]), "retained", geometry, phase)
            require(same(logical(signature), logical(current)),
                    "parked authoritative image differs from captured current logical content")
        signatures.append(logical(signature))
    require(all(same(signature, signatures[0]) for signature in signatures[1:]),
            "authoritative host image changed after restore or intervention")


def refusal_controls(row):
    controls = row["controls"]
    require(type(controls) is list and [control["name"] for control in controls]
            == ["foreign_owner", "missing_backing", "stale_handle"], "required refusal controls incomplete")
    recipient = next(record["handle"] for record in row["states"]["production"]["captured"]["records"]
                     if record["role"] == "recipient")
    handle = row["handles"]["production_recipient"]
    require(type(handle) is dict and set(handle) == {"schema", "id"}
            and handle["schema"] == "recipient-continuation/1" and handle["id"] == recipient,
            "wire handle does not identify captured recipient record")
    require(same(row["outputs"]["production_capture"]["metadata"]["handle"], handle),
            "control handle was not returned by actual capture")
    fault = row["missing_backing_fault"]
    require(fault["released"] is True and fault["state_id"] in
        {member["state_id"] for member in row["states"]["production"]["captured"]["members"]
         if member["role"] == "recipient"}, "missing-backing control did not release known recipient state")
    closes = [event for event in row["lifecycle"] if event["operation"] == "close"]
    last_resume = max(event["end_ns"] for event in row["lifecycle"] if event["operation"] == "identity_after")
    for index, control in enumerate(controls):
        require(control["handle"] == recipient and control["visits"] == [], "refusal must use the valid captured handle and execute no model")
        require(same(control["request_handle"], handle) and control["owner"] == row["owner"]
                and control["output_produced"] is False, "refusal used a malformed/unrelated request or produced output")
        require(isinstance(control["exception_type"], str) and control["exception_type"]
                and isinstance(control["message"], str) and control["message"], "control did not report an actual exception")
        require(type(control["start_ns"]) is int and type(control["end_ns"]) is int
                and last_resume <= control["start_ns"] < control["end_ns"] <= row["end_ns"],
                "refusal clock outside actual lifecycle")
        if index:
            require(controls[index - 1]["end_ns"] <= control["start_ns"], "refusal history reordered")
        if control["name"] == "foreign_owner":
            require(control["requested_owner"] != row["owner"] and bool(control["requested_owner"]), "foreign control uses original owner")
            require(control["exception_type"] == "ContinuationError" and "foreign checkpoint" in control["message"],
                    "foreign control failed for a different reason")
        else:
            require(control["requested_owner"] == row["owner"], "missing/stale control changed owner instead")
        if control["name"] == "missing_backing":
            require(control["exception_type"] == "StateNotFound" and fault["state_id"] in control["message"],
                    "missing-backing control failed for a different reason")
        if control["name"] == "stale_handle":
            require(control["exception_type"] == "ContinuationError" and "missing/released checkpoint" in control["message"]
                    and all(event["end_ns"] <= control["start_ns"] for event in closes),
                    "stale control did not exercise released handle after close")
        else:
            require(all(control["end_ns"] <= event["start_ns"] for event in closes),
                    "ownership/backing control ran only after whole-owner close")


def reduce_report(report, load_output):
    """Load each full tensor through load_output(output_metadata); no model runs."""
    import torch
    checks, rows = [], []
    def check(name, fn):
        try:
            detail = fn()
            checks.append({"name": name, "passed": True, "detail": detail})
            return True
        except Exception as exc:
            checks.append({"name": name, "passed": False, "detail": str(exc)})
            return False
    scope, geometry = report.get("scope", {}), None
    def header():
        require(report["schema"] == SCHEMA and report["completed"] is True and not report.get("error"), "incomplete/unknown acquisition")
        require(report["profile"] == scope["profile"] and report["scope_sha256"] == fingerprint(scope), "report scope identity differs")
        require(all(report[key] is False for key in
            ("actual_model_qualified", "public_path_qualified", "physical_reclamation_qualified", "performance_comparison")), "CPU observations promoted")
    check("report_scope", header)
    try:
        geometry = scope_geometry(scope)
        checks.append({"name": "independent_geometry", "passed": True, "detail": geometry})
    except Exception as exc:
        checks.append({"name": "independent_geometry", "passed": False, "detail": str(exc)})
    if geometry is not None:
        check("named_cpu_scope", lambda: require(geometry["profile"] == "tiny_cpu", "actual13B observations are not qualified by this CPU preparation reducer"))
        def environment():
            env = report["environment"]
            require(env["transformers"] == "4.44.2" and env["device"] == "cpu"
                    and env["cuda_initialized"] is False and env["dtype"] == "float32", "pinned CPU environment differs")
        check("environment", environment)
        def resources():
            memory = report["memory"]
            require(type(memory["rss_bytes"]) is int and type(memory["peak_rss_bytes"]) is int
                    and 0 < memory["rss_bytes"] <= memory["peak_rss_bytes"] <= scope["resources"]["worker_host_limit_bytes"],
                    "observed component host RSS exceeds declared cap or is absent")
            require(75 * geometry["output_bytes"] <= scope["resources"]["evidence_limit_bytes"],
                    "full tensor payload alone exceeds evidence budget")
        check("resource_observations", resources)
        def coverage():
            require(type(report["rows"]) is list and len(report["rows"]) == len(CUTS), "five-cut matrix incomplete")
            require([row["case_id"] for row in report["rows"]] == [f"cut-{cut:02d}" for cut in CUTS], "case missing, duplicated or reordered")
        check("complete_case_matrix", coverage)
        for index, row in enumerate(report.get("rows", [])):
            prefix = f"row_{index:02d}."
            begin = len(checks)
            def identity():
                require(index < len(CUTS) and type(row["cut_count"]) is int and row["cut_count"] == CUTS[index]
                        and type(row["cut_zero_based"]) is int and row["cut_zero_based"] == CUTS[index] - 1,
                        "off-by-one or changed cut")
                require(row["case_id"] == f"cut-{CUTS[index]:02d}" and row["owner"] == "whitebox-" + row["case_id"], "case/owner identity differs")
                require(same(row["model_identity"], scope["model"]), "row checkpoint identity differs")
                require(row["endpoint"] == scope["endpoint"] and row["capture_semantics"] == scope["capture_semantics"]
                        and row["diagnostics_outside_stage_clocks"] is True and not row.get("error"),
                        "row endpoint/diagnostic boundary failed")
                observed_geometry(row, scope)
            check(prefix + "identity", identity)
            outputs = row.get("outputs", {})
            check(prefix + "output_coverage", lambda: require(set(outputs) == set(STAGES), "full-output stages missing or added"))
            payload = {}
            for name in STAGES:
                def output(name=name):
                    meta = outputs[name]
                    require(isinstance(meta["tensor_file"], str) and bool(meta["tensor_file"]), "full numerical artifact missing")
                    value = load_output(meta)
                    require(torch.is_tensor(value) and list(value.shape) == geometry["output_shape"]
                            and value.dtype == torch.float32 and value.device.type == "cpu"
                            and bool(torch.isfinite(value).all()), "empty/truncated/nonfinite/wrong-dtype full logits")
                    require(same(meta["shape"], geometry["output_shape"]) and meta["dtype"] == "torch.float32"
                            and type(meta["bytes"]) is int and meta["bytes"] == geometry["output_bytes"],
                            "reported tensor geometry contradicts loaded full output")
                    require(meta["grad_enabled"] is False and meta["transport"] == "in_process_component"
                            and meta["client_response_ns"] is None and meta["reference_only"] is name.startswith("native"),
                            "observed grad/transport/reference boundary differs")
                    wanted = [f"block:{i}" for i in range(0 if name in FULL_STAGES else row["cut_count"], 40)] + ["final_norm", "lm_head"]
                    require(meta["visits"] == wanted, "actual prefix/tail/norm/head visits differ")
                    require(meta["input_kind"] == ("donor" if name.endswith("donor_capture") else "recipient"), "actual input role differs")
                    keys = ("start_ns", "output_ready_ns", "cpu_materialized_ns", "evidence_durable_ns")
                    times = [meta[key] for key in keys]
                    require(all(type(value) is int and value > 0 for value in times)
                            and times[0] < times[1] <= times[2] <= times[3], "output/CPU/evidence clocks invalid")
                    payload[name] = value
                check(prefix + "output_" + name, output)
            def numerical():
                require(set(payload) == set(STAGES), "cannot compare missing/invalid outputs")
                require(torch.equal(payload["native_identity_1"], payload["native_identity_2"]), "native identity repeats differ")
                require(torch.equal(payload["native_donor_1"], payload["native_donor_2"]), "native intervention repeats differ")
                close = lambda a, b: bool(torch.allclose(a, b, atol=geometry["numerical"]["atol"], rtol=geometry["numerical"]["rtol"]))
                require(not close(payload["native_identity_1"], payload["native_donor_1"]), "intervention is ineffective at the declared comparison tolerance")
                for name in STAGES:
                    if name.startswith("native_"):
                        continue
                    target = "native_donor_capture" if name.endswith("donor_capture") else "native_donor_1" if name in {"production_donor", "retained_donor"} else "native_identity_1"
                    require(close(payload[name], payload[target]), "full output differs from independent oracle: " + name)
            check(prefix + "numerical", numerical)
            def states():
                require(set(row["states"]) == {"production", "retained"}, "state arm missing")
                for arm in ("production", "retained"):
                    snapshots = row["states"][arm]
                    require(set(snapshots) == set(PHASES), "state observation phase missing")
                    signatures = [state_signature(snapshots[phase], row["owner"], row["cut_count"],
                        fingerprint(scope["model"]), arm, geometry, phase) for phase in PHASES]
                    require(all(same(value, signatures[0]) for value in signatures[1:]), "retained original/ownership/version changed after park or intervention")
            check(prefix + "immutable_backing", states)
            check(prefix + "retained_host_immutability", lambda: retained_host_immutability(row, scope, geometry))
            check(prefix + "lifecycle_cleanup", lambda: lifecycle(row))
            check(prefix + "refusal_controls", lambda: refusal_controls(row))
            rows.append({"case_id": row.get("case_id"), "qualified": all(item["passed"] for item in checks[begin:])})
    qualified = bool(checks) and all(item["passed"] for item in checks) and len(rows) == len(CUTS)
    return {"schema": "whitebox13b-reduction/1", "qualified": qualified,
        "tiny_cpu_qualified": qualified, "checks": checks, "rows": rows,
        "actual_model_qualified": False, "public_path_qualified": False,
        "physical_reclamation_qualified": False, "performance_comparison": False,
        "unevaluated": ["actual13B_checkpoint", "real_client_worker_wire", "GPU_placement_reclamation",
                        "shared_GPU_interference", "timing_comparison", "lease_epoch_concurrency"],
        "claim": "named five-cut tiny CPU structural/numerical preparation only"}


def read_json(path):
    def unique(pairs):
        keys = [key for key, _ in pairs]
        require(len(keys) == len(set(keys)), "duplicate JSON key")
        return dict(pairs)
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def evaluate(capture):
    """Read-only sealed-capture path; CPU loads, no oracle/model execution."""
    import torch
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    capture = Path(capture).resolve()
    verify(capture)
    report = read_json(capture / "report.json")
    def load(meta):
        path = (capture / meta["tensor_file"]).resolve()
        require(path.is_relative_to(capture) and path.is_file(), "missing/escaping full tensor artifact")
        return torch.load(path, map_location="cpu", weights_only=True)
    return reduce_report(report, load)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    result = evaluate(args.capture)
    print(json.dumps(result, indent=2))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
