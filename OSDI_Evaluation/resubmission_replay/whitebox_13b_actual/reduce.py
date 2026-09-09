"""Independent resident-Llama GPU qualification, never a timing comparison.

No scope producer, model constructor, execution adapter or runtime is imported.
Full output arrays and complete backing inventories are checked independently.
The selected one-cut gate is not the five-cut replay or an actual13B result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

CUTS = [1, 10, 20, 30, 39]
NATIVE = ("native_identity_1", "native_identity_2", "native_donor_capture", "native_donor_1", "native_donor_2")
OPERATIONS = ("capture", "donor_capture", "park", "restore", "identity", "donor", "identity_after", "close")
STATES = ("captured", "parked", "restored", "identity", "donor", "identity_after")
RETAINED = tuple("retained_" + x for x in ("capture", "donor_capture", "identity", "donor", "identity_after"))
PUBLIC = tuple("public_" + x for x in ("capture", "donor_capture", "identity", "donor", "identity_after"))
GIB, MIB = 1024**3, 1024**2
HEX = re.compile(r"[0-9a-f]{64}\Z")
ELEMENT_BYTES = {"torch.float16": 2, "torch.float32": 4, "torch.int64": 8}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def same(left, right):
    return fingerprint(left) == fingerprint(right)


def integer(value, *, minimum=0):
    return type(value) is int and value >= minimum


def geometry(scope):
    require(scope["schema"] == "whitebox13b-gpu/1" and scope["profile"] in {"small_gpu", "actual13b"}, "unknown GPU scope")
    small = scope["profile"] == "small_gpu"
    length, width, middle, heads, vocab = (128, 32, 64, 4, 128) if small else (2048, 5120, 13824, 40, 32000)
    model = scope["model"]
    fixed = {"architecture": "llama", "layers": 40, "hidden_size": width, "intermediate_size": middle,
        "num_attention_heads": heads, "num_key_value_heads": heads, "vocab_size": vocab, "pretraining_tp": 1,
        "seed": 7 if small else None, "identity_kind": "local-generated" if small else "hf-snapshot"}
    require(all(same(model[key], value) for key, value in fixed.items()), "model geometry/identity differs")
    require(scope["submitted_revision"] is None, "unrecovered submitted revision was invented")
    require(type(model["snapshot"]) is str and Path(model["snapshot"]).is_absolute(), "materialized checkpoint identity missing")
    if small:
        require(model["model_id"] == model["snapshot"] and model["revision"] is None, "local fixture impersonates HF revision")
    else:
        require(model["model_id"] == "meta-llama/Llama-2-13b-hf" and type(model["revision"]) is str
            and re.fullmatch(r"[0-9a-f]{40}", model["revision"]), "actual immutable model revision missing")
    require(same(scope["execution"], {"parameter_dtype": "float16", "output_dtype": "float32", "attention": "eager",
        "use_cache": False, "batch": 1, "eval": True, "grad_enabled": False}), "precision or execution semantics changed")
    require(same(scope["numerical"], {"native_repeats": 2, "atol": 0.0, "rtol": 0.0, "require_intervention_effect": True}),
            "prospective exact numerical policy changed")
    require(same(scope["cut_counts"], CUTS) and same(scope["cuts_zero_based"], [x - 1 for x in CUTS]), "cut convention changed")
    selected = scope["launch"]["selected_cuts"]
    require(same(selected, [10]) or same(selected, CUTS), "only frozen cut10 or complete five-cut history is selected")
    require(integer(scope["expected_saved_output_count"]) and scope["expected_saved_output_count"] == 15 * len(selected), "saved output matrix changed")
    require(same(scope["expected_output_shape"], [1, length, vocab]) and same(scope["sequence_length"], length), "complete output/input shape changed")
    require(scope["capture_semantics"] == "full_forward_then_publish_checkpoint_not_early_stop"
        and scope["endpoint"] == "complete_final_logits_materialized_on_CPU"
        and scope["updates"] == ["identity", "donor_all_channels", "identity_after_patch"], "capture/endpoint contract changed")
    require(scope["actual_model_qualified"] is False and scope["performance_comparison"] is False, "prospective declaration promoted to evidence")
    inputs = scope["inputs"]
    for name in ("recipient_ids", "donor_ids", "attention_mask", "position_ids"):
        require(type(inputs[name]) is list and len(inputs[name]) == length and all(type(v) is int for v in inputs[name]), "complete integer input vector required")
    require(inputs["attention_mask"] == [1] * length and inputs["position_ids"] == list(range(length)), "padding/position policy changed")
    require(all(0 <= value < vocab for name in ("recipient_ids", "donor_ids") for value in inputs[name])
        and inputs["recipient_ids"] != inputs["donor_ids"], "invalid or identical recipient/donor token IDs")
    if small:
        recipient = [1] + [3 + (7 * i) % 125 for i in range(127)]
        require(inputs["recipient_ids"] == recipient and inputs["donor_ids"] == recipient[:-1] + [(recipient[-1] + 1) % 128]
            and inputs["tokenizer_identity"] is None, "fixed small fixture changed")
    else:
        identity = inputs["tokenizer_identity"]
        require(type(identity) is dict and identity["model_id"] == model["model_id"] and identity["revision"] == model["revision"]
            and identity["files_sha256"] and all(HEX.fullmatch(v) for v in identity["files_sha256"].values()), "actual tokenizer identity missing")
    require(type(inputs["construction"]) is dict and inputs["construction"].get("kind")
        and inputs["construction"].get("description"), "input construction missing")
    inventory = scope["checkpoint_manifest"]
    require(type(inventory) is dict and "config.json" in inventory and any(p.endswith(".safetensors") for p in inventory), "checkpoint manifest missing")
    for path, item in inventory.items():
        require(type(path) is str and not Path(path).is_absolute() and ".." not in Path(path).parts
            and integer(item["size"], minimum=1) and HEX.fullmatch(item["sha256"]), "checkpoint entry malformed")
    r, launch = scope["resources"], scope["launch"]
    require(launch["execution_profile"] in {"shared_functional", "exclusive_functional"}
        and (small or launch["execution_profile"] == "exclusive_functional")
        and r["execution_profile"] == launch["execution_profile"], "execution profile changed")
    require(r["placement"] == "resident" and same(r["ring_capacity_bytes"], 0), "resident non-ring scope required")
    for key in ("host_state_capacity_bytes", "worker_host_limit_bytes", "client_host_limit_bytes", "device_limit_bytes",
                "device_headroom_bytes", "evidence_limit_bytes", "text_capacity_bytes", "data_capacity_bytes", "stack_capacity_bytes"):
        require(integer(r[key], minimum=1), "positive resource cap missing: " + key)
    if small:
        exact = {"host_state_capacity_bytes": 64*MIB, "worker_host_limit_bytes": 8*GIB, "client_host_limit_bytes": 2*GIB,
            "device_limit_bytes": 4*GIB, "device_headroom_bytes": 4*GIB, "evidence_limit_bytes": GIB,
            "text_capacity_bytes": 128*MIB, "data_capacity_bytes": GIB, "stack_capacity_bytes": 512*MIB}
        require(all(same(r[k], v) for k, v in exact.items()), "small caps silently changed")
    require(integer(launch["deadline_s"], minimum=1) and launch["deadline_s"] <= 900, "unbounded launch")
    ports = launch["ports"]
    require(set(ports) == {"control", "data", "observer"} and len(set(ports.values())) == 3
        and all(integer(v, minimum=1024) and v <= 65535 for v in ports.values()), "invalid ports")
    require(type(launch["worker_env"]) is dict and launch["worker_env"]
        and all(type(k) is str and k.startswith("GENIE_VMU_") and type(v) is str for k, v in launch["worker_env"].items()), "worker placement policy missing")
    head = width // heads
    numel = 2*vocab*width + 40*(2*width*width + 2*width*heads*head + 3*width*middle + 2*width) + width
    output_bytes = 4*length*vocab
    require(r["text_capacity_bytes"] >= 2*numel and r["worker_host_limit_bytes"] >= 2*numel
        and r["device_limit_bytes"] >= 2*numel + output_bytes
        and r["evidence_limit_bytes"] >= 15*len(selected)*output_bytes, "necessary model/output byte floor is impossible")
    return {"small": small, "length": length, "width": width, "head_dim": head, "vocab": vocab,
        "numel": numel, "parameter_bytes": 2*numel, "shape": [1, length, vocab], "output_bytes": output_bytes, "selected": selected}


def resources(value, scope, *, client=False):
    cap = scope["resources"]["client_host_limit_bytes" if client else "worker_host_limit_bytes"]
    require(integer(value["rss_bytes"], minimum=1) and integer(value["peak_rss_bytes"], minimum=1)
        and value["rss_bytes"] <= value["peak_rss_bytes"] <= cap, "host resource observation missing/exceeded")
    if client:
        return
    keys = ("cuda_allocated_bytes", "cuda_reserved_bytes", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes", "driver_free_bytes", "driver_total_bytes")
    require(all(integer(value[k]) for k in keys), "physical CUDA/driver resource observation missing")
    require(value["cuda_allocated_bytes"] <= value["cuda_reserved_bytes"] <= value["cuda_peak_reserved_bytes"] <= scope["resources"]["device_limit_bytes"]
        and value["cuda_allocated_bytes"] <= value["cuda_peak_allocated_bytes"] <= value["cuda_peak_reserved_bytes"], "CUDA live/reserved peak cap/order violated")
    require(scope["resources"]["device_headroom_bytes"] <= value["driver_free_bytes"] <= value["driver_total_bytes"], "driver headroom violated")


def observed_model(value, scope, geom, *, native=False):
    require(value["class"] == "LlamaForCausalLM" and value["attention"] == "eager"
        and same(value["training_modules"], 0) and value["parameter_dtype"] == "torch.float16"
        and value["device"] == "cuda:0", "actual model class/device/context differs")
    for key in ("architecture", "layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "vocab_size", "pretraining_tp", "revision"):
        require(same(value[key], scope["model"][key]), "actual model differs: " + key)
    if native:
        require(value["parameter_dtypes"] == ["torch.float16"] and value["parameter_devices"] == ["cuda:0"]
            and same(value["parameter_numel"], geom["numel"]) and same(value["parameter_count"], 363), "heterogeneous/missing native parameters")


def tensor_layout(value, *, pointers="native"):
    shape, strides = value["shape"], value["stride"]
    require(type(shape) is list and shape and all(integer(v, minimum=1) for v in shape)
        and type(strides) is list and len(strides) == len(shape) and all(integer(v) for v in strides), "tensor shape/stride malformed")
    require(value["dtype"] in ELEMENT_BYTES, "unknown tensor precision")
    item = ELEMENT_BYTES[value["dtype"]]
    require(integer(value["bytes"], minimum=1) and value["bytes"] == math.prod(shape)*item, "tensor bytes contradict geometry")
    require(integer(value["storage_bytes"], minimum=1) and integer(value["storage_offset"]), "storage geometry missing")
    base_key, ptr_key = ("storage_data_ptr", "tensor_data_ptr") if pointers == "native" else ("storage_pointer", "pointer")
    require(integer(value[base_key], minimum=1) and integer(value[ptr_key], minimum=1)
        and value[ptr_key] == value[base_key] + item*value["storage_offset"], "tensor pointer contradicts storage offset")
    end = value["storage_offset"] + sum((n-1)*s for n, s in zip(shape, strides)) + 1
    require(end*item <= value["storage_bytes"] and type(value["storage_id"]) is str and value["storage_id"], "tensor view exceeds storage")
    require(value["device"] in {"cpu", "cuda:0"} and type(value["pinned"]) is bool, "storage device/pinning absent")
    return {"storage_id": value["storage_id"], "data_ptr": value[base_key], "device": value["device"],
            "bytes": value["storage_bytes"], "pinned": value["pinned"]}


def storage_union(values):
    result, pointers = {}, {}
    for value in values:
        key = (value["device"], value["storage_id"])
        identity = (value["device"], value["data_ptr"])
        require(key not in result or same(result[key], value), "one storage identity has contradictory metadata")
        require(identity not in pointers or pointers[identity] == key, "one physical backing has multiple claimed storage identities")
        result[key], pointers[identity] = value, key
    return result


def member_inventory(members, owner, cut, geom, *, public=False, device=None, residency=None):
    require(type(members) is list and members and len({m["name"] for m in members}) == len(members), "missing/duplicate logical members")
    length, width, head = geom["length"], geom["width"], geom["head_dim"]
    contexts = {"attention_mask": ([1, 1, length, length], "torch.float16"),
        "position_ids": ([1, length], "torch.int64"), "cache_position": ([length], "torch.int64"),
        "position_embeddings.0": ([1, length, head], "torch.float16"), "position_embeddings.1": ([1, length, head], "torch.float16")}
    expected = {f"recipient.context.{i}.1.{key}": info for i in range(cut, 40) for key, info in contexts.items()}
    expected.update({"recipient.hidden": ([1, length, width], "torch.float16"), "donor.hidden": ([1, 1, width], "torch.float16")})
    logical, backing = {}, []
    for member in members:
        require(member["owner"] == owner and member["role"] in {"recipient", "donor"}
            and type(member["paths"]) is list and member["paths"] and member["name"] in member["paths"], "logical member ownership missing")
        if public:
            require(integer(member["version"]) and same(member["active_borrows"], 0)
                and type(member["state_id"]) is str and member["state_id"], "public member version/borrow identity invalid")
        else:
            require(member["version"] is None, "retained immutable worker does not claim CAS")
        require(type(member["content_sha256"]) is str and HEX.fullmatch(member["content_sha256"]), "observed full-content digest missing")
        if device is not None:
            require(member["device"] == device and (device != "cpu" or member["pinned"] is True), "wrong tier or unpinned parked backing")
        if residency is not None:
            require(member["residency"] == residency, "ACK without observed residency transition")
        backing.append(tensor_layout(member, pointers="public" if public else "native"))
        for path in member["paths"]:
            require(path not in logical and path in expected and path.startswith(member["role"] + ".")
                and same([member["shape"], member["dtype"]], list(expected[path])), "tail member path/shape/dtype differs")
            logical[path] = {key: member[key] for key in ("owner", "role", "version", "shape", "dtype", "bytes", "content_sha256")}
            if public:
                logical[path]["state_id"] = member["state_id"]
    require(set(logical) == set(expected), "complete tail-context coverage missing")
    return logical, storage_union(backing)


def records(snapshot, owner, cut, identity):
    require(snapshot["owner"] == owner and len(snapshot["records"]) == 2
        and {r["role"] for r in snapshot["records"]} == {"recipient", "donor"}, "checkpoint pair/owner incomplete")
    for record in snapshot["records"]:
        require(record["owner"] == owner and same(record["cut"], cut - 1) and record["model_identity"] == identity
            and type(record["handle"]) is str and record["handle"], "checkpoint handle/cut/model binding differs")
    require(len({r["handle"] for r in snapshot["records"]}) == 2, "recipient/donor handles alias")
    return sorted(snapshot["records"], key=lambda r: r["role"])


def retained_states(row, scope, geom):
    snapshots = row["states"]["retained"]
    require(set(snapshots) == set(STATES), "retained observation matrix incomplete")
    prior_records, prior_current, prior_host = None, None, None
    for phase in STATES:
        snap = snapshots[phase]
        require(snap["physical_scope"] == "cuda_observed", "CPU fixture promoted to physical GPU observation")
        rec = records(snap, row["owner"], row["cut_count"], fingerprint(scope["model"]))
        current, stores = member_inventory(snap["members"], row["owner"], row["cut_count"], geom,
            device="cpu" if phase == "parked" else "cuda:0", residency="parked" if phase == "parked" else "resident")
        require(prior_records is None or same(rec, prior_records), "retained checkpoint identity changed")
        require(prior_current is None or same(current, prior_current), "retained original changed through park/restore/intervention")
        prior_records, prior_current = rec, current
        if phase == "captured":
            require(snap["authoritative_host_members"] == [] and same(snap["immutable_host_images"], 0), "host image predates first park")
            host_stores = {}
        else:
            require(same(snap["immutable_host_images"], 2), "authoritative host image absent")
            host, host_stores = member_inventory(snap["authoritative_host_members"], row["owner"], row["cut_count"], geom,
                device="cpu", residency="authoritative_host")
            require(same(host, current) and (prior_host is None or same(host, prior_host)), "separate host image changed or differs from current checkpoint")
            prior_host = host
        all_stores = storage_union(list(stores.values()) + list(host_stores.values()))
        for name, expected in (("current_storage", stores), ("authoritative_host_storage", host_stores), ("all_owned_storage", all_stores)):
            values = snap[name]
            require(type(values) is list and len(values) == len(expected)
                and same(sorted(values, key=lambda r: (r["device"], r["storage_id"])),
                         sorted(expected.values(), key=lambda r: (r["device"], r["storage_id"]))), "unique physical storage inventory inconsistent: " + name)
        amounts = {"current_device_bytes": sum(v["bytes"] for v in stores.values() if v["device"] == "cuda:0"),
            "current_host_bytes": sum(v["bytes"] for v in stores.values() if v["device"] == "cpu"),
            "authoritative_host_bytes": sum(v["bytes"] for v in host_stores.values()),
            "all_owned_device_bytes": sum(v["bytes"] for v in all_stores.values() if v["device"] == "cuda:0"),
            "all_owned_host_bytes": sum(v["bytes"] for v in all_stores.values() if v["device"] == "cpu")}
        require(all(same(snap[k], v) for k, v in amounts.items()), "physical host/device byte totals inconsistent")
        require(amounts["all_owned_host_bytes"] <= scope["resources"]["host_state_capacity_bytes"], "retained host-state cap exceeded")
        resources(snap["memory"], scope)
    parking = row["parking"]
    require(integer(parking["prepark_gpu_tensor_refs_observed"], minimum=1) and same(parking["postpark_gpu_tensor_refs_alive"], 0), "pre-park GPU state remains referenced")
    resources(parking["before"], scope); resources(parking["after"], scope)
    require(parking["before"]["cuda_allocated_bytes"] - parking["after"]["cuda_allocated_bytes"]
        >= snapshots["captured"]["current_device_bytes"], "live device allocation does not corroborate observed state release")


def parameter_shapes(scope):
    m = scope["model"]; w, mid, vocab = m["hidden_size"], m["intermediate_size"], m["vocab_size"]
    kv = m["num_key_value_heads"] * (w // m["num_attention_heads"])
    result = {"model.embed_tokens.weight": [vocab, w], "model.norm.weight": [w], "lm_head.weight": [vocab, w]}
    for i in range(40):
        prefix = f"model.layers.{i}."
        for suffix, shape in (("self_attn.q_proj.weight", [w, w]), ("self_attn.k_proj.weight", [kv, w]),
            ("self_attn.v_proj.weight", [kv, w]), ("self_attn.o_proj.weight", [w, w]),
            ("mlp.gate_proj.weight", [mid, w]), ("mlp.up_proj.weight", [mid, w]), ("mlp.down_proj.weight", [w, mid]),
            ("input_layernorm.weight", [w]), ("post_attention_layernorm.weight", [w])):
            result[prefix + suffix] = shape
    return result


def public_model(value, scope, geom):
    observed_model(value["observed_model"], scope, geom)
    require(value["ring_attached"] is False and value["text_key"] is not None and type(value["fingerprint"]) is str
        and value["fingerprint"], "model not actually registered in resident Text")
    capacities = value["vmu_capacities"]
    require(same(capacities["text"], scope["resources"]["text_capacity_bytes"])
        and integer(capacities["data"]) and capacities["data"] <= scope["resources"]["data_capacity_bytes"]
        and integer(capacities["stack"]) and capacities["stack"] <= scope["resources"]["stack_capacity_bytes"], "observed VMU capacities differ")
    allocation = value["text_allocation"]
    require(integer(value["text_base_pointer"], minimum=1) and integer(allocation["base_offset"])
        and integer(allocation["bytes"], minimum=geom["parameter_bytes"])
        and allocation["base_offset"] + allocation["bytes"] <= capacities["text"], "model Text extent invalid")
    low = value["text_base_pointer"] + allocation["base_offset"]
    expected, ranges, stores = parameter_shapes(scope), [], []
    parameters = value["parameters"]
    require(len(parameters) == len(expected) and {p["name"] for p in parameters} == set(expected), "complete actual parameter roster missing")
    for parameter in parameters:
        require(same(parameter["shape"], expected[parameter["name"]]) and parameter["dtype"] == "torch.float16"
            and parameter["device"] == "cuda:0", "actual parameter geometry/device/precision differs")
        stores.append(tensor_layout(parameter, pointers="public"))
        view = parameter["text_view"]
        require(type(view) is dict and all(same(parameter[k], view[k]) for k in
            ("shape", "stride", "dtype", "device", "bytes", "storage_id", "storage_bytes", "storage_pointer", "pointer", "storage_offset")),
            "parameter does not actually alias registered Text view")
        start, end = parameter["pointer"], parameter["pointer"] + parameter["bytes"]
        require(low <= start < end <= low + allocation["bytes"], "parameter outside its owned Text extent")
        ranges.append((start, end))
    ranges.sort()
    require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "untied Llama parameters overlap")
    require(same(value["unique_parameter_storage_bytes"], sum(v["bytes"] for v in storage_union(stores).values())), "Text storage totals inconsistent")
    expected_buffers = {"model.rotary_emb.inv_freq"} | {f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(40)}
    require(len(value["buffers"]) == 41 and {b["name"] for b in value["buffers"]} == expected_buffers
        and all(b["device"] == "cuda:0" and b["shape"] == [geom["head_dim"]//2]
            and b["dtype"] in {"torch.float16", "torch.float32"} for b in value["buffers"]), "complete rotary buffer inventory missing/wrong device")
    return value["fingerprint"]


def closed_lease(lease, owner, *, present):
    """CLEANED epoch-fence metadata is not a live session or tensor resource."""
    require(type(present) is bool, "session dictionary presence not observed")
    if not present:
        require(lease is None, "absent session has contradictory lease metadata")
        return
    require(type(lease) is dict and lease["session_id"] == owner and lease["state"] == "cleaned"
        and same(lease["references"], 0) and lease["reference_ids"] == [] and lease["reference_count"] == {}
        and lease["cleanup_in_progress"] is False and lease["is_alive"] is False
        and (lease["epoch"] is None or integer(lease["epoch"])), "session remains live, uncleaned, referenced or unfenced")


def public_states(row, scope, geom, identity):
    require(set(row["states"]) == set(STATES) | {"closed"}, "public observation matrix incomplete")
    old_records, old_logical = None, None
    for phase in STATES:
        snap = row["states"][phase]
        require(snap["physical_scope"] == "observed_worker_GPU_backing" and snap["session_present"] is True, "worker session/backing observation missing")
        rec = records(snap, row["owner"], row["cut_count"], identity)
        logical, backing = member_inventory(snap["members"], row["owner"], row["cut_count"], geom, public=True,
            device="cpu" if phase == "parked" else "cuda:0", residency="parked" if phase == "parked" else "resident")
        require(old_records is None or same(rec, old_records), "public handle/version identity changed")
        require(old_logical is None or same(logical, old_logical), "public immutable original changed")
        old_records, old_logical = rec, logical
        device_rows, host_rows = [], []
        for member in snap["members"]:
            dev, host = member["device_tensor"], member["host_tensor"]
            require((dev is None and host is not None) if phase == "parked" else (host is None and dev is not None), "entry has missing/duplicate/wrong-tier authoritative backing")
            tier = host if phase == "parked" else dev
            require(all(same(member[k], tier[k]) for k in ("shape", "stride", "dtype", "device", "bytes", "storage_id", "content_sha256", "pointer")), "member differs from actual entry tier")
            (host_rows if phase == "parked" else device_rows).append(tensor_layout(tier, pointers="public"))
        device_bytes, host_bytes = (sum(v["bytes"] for v in storage_union(values).values()) for values in (device_rows, host_rows))
        require(same(snap["unique_device_storage_bytes"], device_bytes) and same(snap["unique_host_storage_bytes"], host_bytes)
            and host_bytes <= scope["resources"]["host_state_capacity_bytes"], "public tier totals/cap inconsistent")
        expected_host = [{**{k: m[k] for k in ("name", "paths", "owner", "role", "state_id", "version")}, **m["host_tensor"]}
                         for m in snap["members"] if m["host_tensor"] is not None]
        require(same(snap["authoritative_host_members"], expected_host)
            and same(snap["all_owned_unique_host_bytes"], host_bytes), "separate authoritative host inventory differs")
        refs = snap["initial_device_tensor_refs"]
        require(integer(refs["observed_count"], minimum=1)
            and integer(refs["surviving_count"]), "state weakref census absent")
        if phase != "captured":
            require(refs["surviving_count"] == 0, "original GPU state survives physical park")
        resources(snap["resources"], scope)
    before, parked = row["states"]["captured"], row["states"]["parked"]
    require(before["resources"]["cuda_allocated_bytes"] - parked["resources"]["cuda_allocated_bytes"]
        >= before["unique_device_storage_bytes"], "worker live allocation does not corroborate release")
    final = row["states"]["closed"]
    require(final["owner"] == row["owner"] and final["members"] == [] and final["records"] == []
        and final["arena_present"] is False, "public owner resources survived close")
    closed_lease(final["lease"], row["owner"], present=final["session_present"])
    refs = final["all_observed_tensor_refs"]
    require(integer(refs["observed_count"], minimum=1) and same(refs["surviving_count"], 0), "closed public tensors still live")
    resources(final["resources"], scope)


def lifecycle(row, *, arm):
    values = row["lifecycle"]
    require([v["operation"] for v in values] == list(OPERATIONS), "full capture/park/restore/resume/close history incomplete")
    for i, event in enumerate(values):
        require(event["owner"] == row["owner"] and integer(event["start_ns"], minimum=1)
            and integer(event["end_ns"], minimum=1) and event["start_ns"] < event["end_ns"], "lifecycle clock/owner invalid")
        if i:
            require(values[i-1]["end_ns"] <= event["start_ns"], "serialized lifecycle overlaps/reorders")
        if event["operation"] in {"capture", "donor_capture", "identity", "donor", "identity_after"}:
            output = row["outputs"][arm + "_" + event["operation"]]
            require(event["start_ns"] <= output["start_ns"] < output["output_ready_ns"] <= event["end_ns"], "output not in actual lifecycle call")


def retained_controls(row):
    controls = row["controls"]
    require([v["name"] for v in controls] == ["foreign_owner", "stale_handle"], "retained owner/stale controls missing")
    handle = row["handles"]["retained_recipient"]
    record = next(v for v in row["states"]["retained"]["captured"]["records"] if v["role"] == "recipient")
    require(record["handle"] == handle, "control handle was not captured")
    close = row["lifecycle"][-1]
    for control in controls:
        require(control["owner"] == row["owner"] and control["handle"] == handle
            and same(control["request"], {"op": "resume", "handle": handle, "update": "identity"})
            and control["output_produced"] is False and control["visits"] == []
            and integer(control["start_ns"], minimum=1) and control["start_ns"] < control["end_ns"], "retained refusal did not use valid owned handle without execution")
        if control["name"] == "foreign_owner":
            require(control["requested_owner"] != row["owner"] and control["exception_type"] == "PermissionError"
                and "foreign checkpoint" in control["error"] and control["end_ns"] <= close["start_ns"], "foreign control failed for another reason")
        else:
            require(control["requested_owner"] == row["owner"] and control["exception_type"] == "KeyError"
                and "missing checkpoint" in control["error"] and control["start_ns"] >= close["end_ns"], "stale control did not exercise closed handle")
    cleanup = row["cleanup"]
    require(cleanup["owner"] == row["owner"] and all(same(cleanup[k], 0) for k in
        ("retained_states", "retained_host_images", "parked_handles", "live_tensor_refs", "live_output_refs"))
        and integer(cleanup["observed_tensor_refs"], minimum=1) and same(cleanup["observed_output_refs"], 10), "retained close/output weakref accounting failed")


def public_controls(row):
    values, handle = row["controls"], row["handles"]["recipient"]
    require(type(handle) is dict and set(handle) == {"schema", "id"}
        and handle["schema"] == "recipient-continuation/1" and type(handle["id"]) is str and handle["id"], "malformed control handle")
    recipient = next(v for v in row["states"]["captured"]["records"] if v["role"] == "recipient")
    require(handle["id"] == recipient["handle"]
        and same(row["outputs"]["public_capture"]["metrics"]["continuation"]["handle"], handle), "wire control did not use actually returned valid handle")
    require([v["name"] for v in values] == ["foreign_owner", "missing_backing", "stale_handle"], "three public refusal controls required")
    fault = row["owned_fault"]
    require(fault["owner"] == row["owner"] and fault["released"] is True
        and fault["state_id"] in {m["state_id"] for m in row["states"]["captured"]["members"] if m["role"] == "recipient"}, "missing-backing fault did not release actual owned recipient state")
    close = row["lifecycle"][-1]
    require(row["close"]["status"] == "success" and row["close"]["session_id"] == row["owner"], "public close receipt wrong owner/status")
    for i, control in enumerate(values):
        require(control["owner"] == row["owner"] and same(control["handle"], handle)
            and same(control["request"], {"op": "resume", "handle": handle, "update": "identity"})
            and control["output_produced"] is False and type(control["exception_type"]) is str and control["exception_type"]
            and type(control["error"]) is str and control["error"], "refusal was malformed or produced output")
        require(integer(control["start_ns"], minimum=1) and integer(control["end_ns"], minimum=1)
            and control["start_ns"] < control["end_ns"], "control clocks missing/inverted")
        if i:
            require(values[i-1]["end_ns"] <= control["start_ns"], "control order differs")
        before, after = control["before_event_count"], control["after_event_count"]
        require(integer(before) and integer(after) and before <= after
            and [event["index"] for event in control["worker_events"]] == list(range(before, after)), "failed-control event interval is incomplete")
        for event in control["worker_events"]:
            require(event["owner"] == control["requested_owner"] and event["success"] is False
                and same(event["request"], {"schema": "recipient-continuation/1", **control["request"]})
                and event["visits"] == [] and event["forward_contexts"] == [], "failed control executed model work")
        if control["name"] == "foreign_owner":
            require(control["requested_owner"] == row["owner"] + "-foreign"
                and "foreign checkpoint" in control["error"] and control["end_ns"] <= close["start_ns"], "foreign-owner control failed for another reason")
        elif control["name"] == "missing_backing":
            require(control["requested_owner"] == row["owner"] and fault["state_id"] in control["error"]
                and control["end_ns"] <= close["start_ns"], "backing control failed only after whole-owner close or for another reason")
        else:
            require(control["requested_owner"] == row["owner"] and "missing/released checkpoint" in control["error"]
                and control["start_ns"] >= close["end_ns"], "stale control failed for another reason")
        if control["name"] != "missing_backing":
            receipt = control["close_receipt"]
            require(receipt["status"] == "success" and receipt["session_id"] == control["requested_owner"], "disposable control owner not closed")


def reduce_reports(native, public, load_output):
    """Load complete tensors via load_output('native_retained'|'public', meta).

    Source/guard custody is independently checked by evaluate() / main capture
    integration, not inferred from these in-memory raw records.
    """
    import torch
    checks = []
    def check(name, fn):
        try:
            detail = fn()
            checks.append({"name": name, "passed": True, "detail": detail})
            return True
        except Exception as exc:
            checks.append({"name": name, "passed": False, "detail": str(exc)})
            return False
    scope, geom = native.get("scope", {}), None
    def scope_check():
        nonlocal geom
        geom = geometry(scope)
        require(same(public["scope"], scope), "native/public scopes differ")
        for role, report in (("native_retained", native), ("public", public)):
            require(report["schema"] == "whitebox13b-gpu-arm/1" and report["arm"] == role
                and report["scope_sha256"] == fingerprint(scope) and report["completed"] is True
                and report["performance_comparison"] is False and not report.get("error"), "incomplete/wrong-role acquisition")
    check("scope_and_roles", scope_check)
    if geom is not None:
        expected_cases = [f"cut-{cut:02d}" for cut in geom["selected"]]
        for role, report in (("native_retained", native), ("public", public)):
            check(role + ".complete_cases", lambda report=report: require(type(report["rows"]) is list
                and [r["case_id"] for r in report["rows"]] == expected_cases, "selected case matrix missing/extra/reordered"))
        def native_setup():
            setup, final = native["setup"], native["final"]
            require(same(setup["model_source"], scope["model"]) and same(setup["checkpoint_manifest"], scope["checkpoint_manifest"])
                and setup["djinn_imported_before_load"] is False and final["djinn_imported"] is False, "independent model/source role contaminated")
            observed_model(setup["observed_model"], scope, geom, native=True)
            for key in ("memory_before", "memory_after"):
                resources(setup[key], scope)
            resources(final["memory"], scope)
            require(final["model_ref_observed"] is True and final["model_ref_live"] is False
                and same(final["parameter_refs_observed"], 363) and same(final["parameter_refs_live"], 0), "native model/parameter references retained")
        check("native_retained.setup_and_final", native_setup)
        identity = None
        def public_setup():
            nonlocal identity
            require(public["transport"] == "real_Djinn_wire" and same(public["client_visible_gpus"], 0)
                and public["client_cuda_initialized"] is False, "modeled transport/GPU client promoted to public path")
            ghost = public["client_model"]
            require(ghost["ghost"] is True and same(ghost["parameter_count"], 0) and same(ghost["buffer_count"], 0)
                and all(same(ghost[k], scope["model"][k]) for k in ("model_id", "revision", "identity_kind")), "client is not actually a weight-free scoped ghost")
            registrations = public["registered"]["registrations"]
            require(len(registrations) == 1 and registrations[0]["success"] is True, "one real registration required")
            identity = public_model(registrations[0]["model"], scope, geom)
            require(identity == public["registration"]["fingerprint"], "client/worker registration identity differs")
            resources(registrations[0]["before"], scope); resources(registrations[0]["after"], scope)
            resources(public["memory"], scope, client=True)
        check("public.registration_and_placement", public_setup)
        for index, cut in enumerate(geom["selected"]):
            prefix = f"cut-{cut:02d}."
            nr = native.get("rows", [])[index] if index < len(native.get("rows", [])) else {}
            pr = public.get("rows", [])[index] if index < len(public.get("rows", [])) else {}
            payload = {}
            for role, report_row, stages, label in (("native_retained", nr, NATIVE + RETAINED, "retained"), ("public", pr, PUBLIC, "public")):
                def row_identity(row=report_row, label=label):
                    require(row["case_id"] == f"cut-{cut:02d}" and same(row["cut_count"], cut) and same(row["cut_zero_based"], cut - 1)
                        and row["owner"] == ("whitebox-" if label == "retained" else "whitebox-public-") + row["case_id"], "row cut/owner differs")
                    if label == "retained":
                        observed_model(row["observed_model"], scope, geom, native=True)
                        require(row["physical_scope"] == "cuda_observed" and same(row["model_identity"], scope["model"]), "CPU/wrong model row promoted")
                    else:
                        require(row["completed"] is True and not row.get("close_error"), "public row incomplete")
                check(prefix + role + ".identity", row_identity)
                outputs = report_row.get("outputs", {})
                check(prefix + role + ".output_coverage", lambda outputs=outputs, stages=stages: require(set(outputs) == set(stages), "output stage missing/extra"))
                for stage in stages:
                    def output(stage=stage, outputs=outputs, row=report_row, role=role):
                        meta = outputs[stage]
                        value = load_output(role, meta)
                        require(torch.is_tensor(value) and list(value.shape) == geom["shape"] and value.dtype == torch.float32
                            and value.device.type == "cpu" and bool(torch.isfinite(value).all()), "full finite FP32 CPU logits required")
                        require(same(meta["shape"], geom["shape"]) and meta["dtype"] == "torch.float32"
                            and same(meta["bytes"], geom["output_bytes"]), "reported output shape/bytes differs from array")
                        full = stage in NATIVE or stage.endswith("capture")
                        require(meta["visits"] == [f"block:{i}" for i in range(0 if full else cut, 40)] + ["final_norm", "lm_head"], "actual full/tail/norm/head visits differ")
                        require(meta["input_kind"] == ("donor" if stage.endswith("donor_capture") else "recipient"), "input role changed")
                        times = [meta[k] for k in ("start_ns", "output_ready_ns", "cpu_materialized_ns", "evidence_durable_ns")]
                        require(all(integer(t, minimum=1) for t in times) and times[0] < times[1] <= times[2] <= times[3], "stage/evidence clocks invalid")
                        if role == "native_retained":
                            require(meta["grad_enabled"] is False and meta["client_response_ns"] is None
                                and meta["transport"] == "in_process_native_or_retained"
                                and meta["reference_only"] is stage.startswith("native")
                                and isinstance(meta["gpu_event_ms"], (int, float)) and meta["gpu_event_ms"] > 0
                                and same(meta["output_d2h_payload_bytes"], geom["output_bytes"]), "native context/GPU/output transfer observation missing")
                            resources(meta["memory_before"], scope); resources(meta["memory_after"], scope)
                        else:
                            require(meta["owner"] == row["owner"] and meta["metrics"]["session_id"] == row["owner"]
                                and same(meta["client_response_ns"], meta["output_ready_ns"]), "wire endpoint/owner differs")
                            event = meta["worker_event"]
                            operation = stage[len("public_"):]
                            request = ({"op": "capture", "cut": cut-1, "role": "donor" if operation == "donor_capture" else "recipient"}
                                if full else {"op": "resume", "handle": row["handles"]["recipient"],
                                    "update": "donor_all_channels" if operation == "donor" else "identity",
                                    **({"donor": row["handles"]["donor"]} if operation == "donor" else {})})
                            require(event["owner"] == row["owner"] and event["success"] is True
                                and same(event["index"], meta["worker_event_index"]) and event["visits"] == meta["visits"]
                                and same(event["request"], {"schema": "recipient-continuation/1", **request})
                                and meta["start_ns"] <= event["start_ns"] < event["end_ns"] <= meta["output_ready_ns"], "response not linked to actual worker event")
                            require(public_model(event["model"], scope, geom) == identity, "model placement/identity changed during execution")
                            contexts = event["forward_contexts"]
                            require(len(contexts) == (40 if full else 40-cut)
                                and [v["block"] for v in contexts] == list(range(0 if full else cut, 40))
                                and all(v["use_cache"] is False and v["grad_enabled"] is False
                                        and same(v["hidden_shape"], [1, geom["length"], geom["width"]]) for v in contexts), "actual model context/cache mode differs")
                            resources(event["resources"], scope)
                        payload[stage] = value
                    check(prefix + stage, output)
                check(prefix + role + ".lifecycle", lambda row=report_row, label=label: lifecycle(row, arm=label))
            def numerical():
                require(set(payload) == set(NATIVE + RETAINED + PUBLIC), "cannot compare invalid/incomplete outputs")
                require(torch.equal(payload["native_identity_1"], payload["native_identity_2"])
                    and torch.equal(payload["native_donor_1"], payload["native_donor_2"]), "independent native repetitions differ")
                require(not torch.equal(payload["native_identity_1"], payload["native_donor_1"]), "intervention ineffective")
                for stage in RETAINED + PUBLIC:
                    target = "native_donor_capture" if stage.endswith("donor_capture") else "native_donor_1" if stage.endswith("_donor") else "native_identity_1"
                    require(torch.equal(payload[stage], payload[target]), "complete output differs from independent oracle: " + stage)
            check(prefix + "exact_oracles", numerical)
            check(prefix + "retained_backing", lambda: retained_states(nr, scope, geom))
            check(prefix + "retained_controls_and_cleanup", lambda: retained_controls(nr))
            check(prefix + "public_backing_and_cleanup", lambda: public_states(pr, scope, geom, identity))
            check(prefix + "public_controls", lambda: public_controls(pr))
    accepted = bool(checks) and all(v["passed"] for v in checks)
    selected = [] if geom is None else geom["selected"]
    full = selected == CUTS
    return {"schema": "whitebox13b-gpu-reduction/1", "accepted": accepted, "checks": checks,
        "selected_cuts": selected, "full_matrix_qualified": accepted and full,
        "small_gpu_qualified": accepted and bool(geom and geom["small"]),
        "actual_one_cut_qualified": accepted and bool(geom and not geom["small"]) and not full,
        "actual_model_qualified": accepted and bool(geom and not geom["small"]) and full,
        "performance_comparison": False,
        "capture_custody_qualified": False,
        "scope": "selected resident full-output functional history, not application quality or timing comparison"}


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON value")))


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def contained(root, name):
    require(type(name) is str and not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe capture path")
    path = (root / name).resolve()
    require(path.is_relative_to(root) and path.is_file(), "missing/escaping capture member")
    return path


def required_sources():
    """Only live package/runtime directories, never recursively captured artifacts."""
    root = Path(__file__).resolve().parents[3]
    paths = list((root / "djinn").rglob("*.py"))
    for folder in ("OSDI_Evaluation/resubmission_continuation", "OSDI_Evaluation/resubmission_replay/whitebox_13b",
                   "OSDI_Evaluation/resubmission_replay/whitebox_13b_actual"):
        paths += list((root / folder).glob("*.py"))
    paths += [root / "OSDI_Evaluation/resubmission_pilot/run_guarded.py", root / "DJINN_RESUBMISSION_MASTER_PLAN.md"]
    return {"executed_source/" + str(p.relative_to(root)) for p in paths}


def source_custody(root, scope):
    source = read_json(root / "source_manifest.json")
    require(source["schema"] == "r9af-source/1" and source["environment"]["torch"] == "2.8.0+cu128"
        and source["environment"]["transformers"] == "4.44.2" and source["environment"]["cuda_initialized"] is False,
        "unqualified capture/toolchain/source boundary")
    entries = source["files"]
    require(type(entries) is list and entries and len({r["file"] for r in entries}) == len(entries)
        and len({r["original"] for r in entries}) == len(entries)
        and required_sources() <= {r["file"] for r in entries}, "required executed sources missing/duplicate")
    roots = Path(source["root"])
    require(roots.is_absolute() and (source["head"] is not None or type(source["origin"]) is dict), "copied source has no declared origin")
    by_original = {}
    for entry in entries:
        path = contained(root, entry["file"])
        original = Path(entry["original"])
        relative = original.relative_to(roots) if original.is_relative_to(roots) else Path("external") / str(original).lstrip("/")
        require(entry["file"] == "executed_source/" + str(relative) and original.name != ".api.json"
            and path.stat().st_size == entry["bytes"] and file_digest(path) == entry["sha256"], "source copy/original/digest differs")
        by_original[str(original)] = entry["sha256"]
    boundary = read_json(root / "source_boundary.json")
    require(boundary["unchanged"] is True and len(boundary["rows"]) == len(entries)
        and len({r["original"] for r in boundary["rows"]}) == len(entries)
        and all(by_original.get(row["original"]) == row["expected"] == row["actual"] for row in boundary["rows"]),
        "executed source boundary changed or incomplete")
    checkpoint = read_json(root / "checkpoint_boundary.json")
    require(checkpoint["unchanged"] is True and same(checkpoint["manifest"], scope["checkpoint_manifest"]), "checkpoint changed during acquisition")
    require(same(read_json(root / "scope.json"), scope), "stored scope differs from reported scope")
    size = read_json(root / "capture_bytes.json")
    require(size["within_limit"] is True and same(size["limit_bytes"], scope["resources"]["evidence_limit_bytes"])
        and integer(size["observed_before_manifest_bytes"], minimum=1)
        and size["observed_before_manifest_bytes"] <= size["limit_bytes"], "capture resource bound violated")
    return source


def public_global(report, final, ready, event_files):
    scope = report["scope"]
    require(final["scope_sha256"] == ready["scope_sha256"] == fingerprint(scope)
        and same(final["pid"], ready["pid"]) and integer(final["pid"], minimum=1)
        and final["resource_failures"] == [] and final["live_sessions"] == [], "worker final scope/process/session/resource failure")
    leases, sessions = final["session_leases"], final["sessions"]
    expected_owners = {owner for row in report["rows"] for owner in (row["owner"], row["owner"] + "-foreign")}
    require(type(leases) is dict and type(sessions) is list and len(sessions) == len(set(sessions))
        and set(leases) == set(sessions) <= expected_owners, "missing or unrelated final session inventory")
    for owner, lease in leases.items():
        closed_lease(lease, owner, present=True)
    store = final["store"]
    require(all(same(store[k], 0) for k in ("entries", "sessions", "resident_states", "parked_states", "resident_bytes",
        "parked_bytes", "pinned_parked_bytes", "host_reserved_bytes"))
        and store["host_capacity_bytes"] == scope["resources"]["host_state_capacity_bytes"], "global persistent state survived close")
    require(ready["torch"] == "2.8.0+cu128" and ready["transformers"] == "4.44.2"
        and same(ready["ports"], scope["launch"]["ports"]) and ready["automatic_idle_detection"] is False
        and ready["persistent_host_capacity_bytes"] == scope["resources"]["host_state_capacity_bytes"], "worker readiness differs from selected profile")
    require(all(ready["environment"][k] == v for k, v in scope["launch"]["worker_env"].items()), "observed worker placement environment differs")
    resources(ready["resources"], scope); resources(final["resources"], scope)
    require(same(final["registrations"], report["registered"]["registrations"])
        and len(final["loads"]) == 1 and final["loads"][0]["success"] is True
        and all(same(final["loads"][0][k], scope["model"][k]) for k in ("model_id", "revision")), "load/registration history changed")
    events, claimed = final["events"], []
    for row in report["rows"]:
        claimed += [row["outputs"][stage]["worker_event"] for stage in PUBLIC]
        for control in row["controls"]:
            require(same(events[control["before_event_count"]:control["after_event_count"]], control["worker_events"]), "control interval differs from complete worker history")
            claimed += control["worker_events"]
    require([e["index"] for e in events] == list(range(len(events)))
        and len({e["index"] for e in claimed}) == len(claimed)
        and same(sorted(claimed, key=lambda e: e["index"]), events)
        and same(event_files, events), "worker execution ledger omitted/duplicated/changed an event")
    require(all(events[i]["end_ns"] <= events[i+1]["start_ns"] for i in range(len(events)-1)), "worker events overlap/reorder")


def guard_custody(status, census, scope, role, source, actor_pid):
    require(same(status["returncode"], 0) and status["failure"] is None and census
        and isinstance(status["elapsed_s"], (int, float)) and 0 < status["elapsed_s"] <= scope["launch"]["deadline_s"] + 10,
        "guard failed/missing sampled execution")
    command = status["command"]
    require(len(command) == 10 and command[0] == source["environment"]["python_executable"]
        and command[1:4] == ["-B", "-m", "OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.run"]
        and command[4] == role and command[5] == "--scope" and command[7] == "--out"
        and command[9] == "--i-have-gpu-approval" and command[4:] == source["invocation"][1:], "guard does not bind actual role invocation")
    require([r["elapsed_s"] for r in census] == sorted(r["elapsed_s"] for r in census)
        and all(0 <= r["elapsed_s"] <= status["elapsed_s"] for r in census), "guard census clocks invalid")
    if scope["launch"]["execution_profile"] == "shared_functional":
        require(status["schema"] == "r9af-shared-functional-guard/1" and status["execution_profile"] == "shared_functional"
            and status["performance_comparison"] is False and status["sampled_not_enforced"] is True
            and status["peer_termination_attempts"] == 0 and status["final_own"] == [] and status["final_census_error"] is None
            and status["group_cleanup"]["cleanup_complete"] is True and status["group_cleanup"]["active_remaining"] == [], "shared guard cleanup/isolation incomplete")
        binding = status["scope_binding"]
        require(binding["scope_sha256"] == fingerprint(scope) and binding["role"] == role
            and binding["scope_path"] == command[6] and binding["out"] == command[8]
            and same(binding["selected_cuts"], scope["launch"]["selected_cuts"]), "guard scope/role binding differs")
        require(same(status["own_limit_bytes"], scope["resources"]["device_limit_bytes"])
            and same(status["headroom_bytes"], scope["resources"]["device_headroom_bytes"]), "guard resource caps differ")
        uuid = status["initial"]["uuid"]
        require(uuid and status["final"]["uuid"] == uuid
            and status["initial"]["free_bytes"] >= status["own_limit_bytes"] + status["headroom_bytes"], "guard GPU identity/prelaunch capacity invalid")
        seen = set()
        for row in census:
            require(row["uuid"] == uuid and row["free_bytes"] >= status["headroom_bytes"]
                and row["own_gpu_bytes"] == sum(p["memory_bytes"] for p in row["own"])
                and row["own_gpu_bytes"] <= status["own_limit_bytes"], "sampled resource/identity bound violated")
            require(len({p["pid"] for p in row["own"] + row["peers"]}) == len(row["own"] + row["peers"])
                and same(sorted(row["processes"], key=lambda p:p["pid"]), sorted(row["own"]+row["peers"], key=lambda p:p["pid"])), "shared census partition incomplete")
            seen.update(p["pid"] for p in row["own"])
        require(actor_pid in seen, "actual actor PID never observed in owned GPU group")
        return uuid
    require("schema" not in status and status["final_gpu_census"] == []
        and all(row["foreign"] == [] for row in census), "exclusive GPU census not clean")
    require(actor_pid in {p["pid"] for row in census for p in row["processes"]}, "actual actor PID absent from exclusive census")
    return None


def load_sealed_output(root, arm, metadata, manifest):
    """Native stores size/digest in the seal; public also repeats them per output."""
    import torch
    root = Path(root).resolve()
    path = contained(root, metadata["tensor_file"])
    entries = [entry for entry in manifest["files"] if entry["file"] == metadata["tensor_file"]]
    require(len(entries) == 1, "output missing/duplicate in independent seal")
    entry = entries[0]
    size, sha = path.stat().st_size, file_digest(path)
    require(size == entry["bytes"] and sha == entry["sha256"], "full output differs from sealed size/digest")
    if arm == "public":
        require(size == metadata["file_bytes"] and sha == metadata["sha256"], "public output metadata differs from sealed file")
    else:
        require(arm == "native_retained", "unknown output arm")
    return torch.load(path, map_location="cpu", weights_only=True)


def evaluate(native_capture, public_capture, *, native_guard, public_guard):
    import torch
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    roots = {"native_retained": Path(native_capture).resolve(), "public": Path(public_capture).resolve()}
    manifests = {arm: verify(root) for arm, root in roots.items()}
    native = read_json(roots["native_retained"] / "result.json")
    public = read_json(roots["public"] / "report.json")
    def load(arm, meta):
        return load_sealed_output(roots[arm], arm, meta, manifests[arm])
    result = reduce_reports(native, public, load)
    custody, guard_ids = [], []
    try:
        ready = read_json(contained(roots["public"], public["ready_file"]))
        final = read_json(contained(roots["public"], public["worker_final_file"]))
        event_files = [read_json(p) for p in sorted((roots["public"] / "worker_events").glob("*.json"))]
        public_global(public, final, ready, event_files)
        env = native["environment"]
        require(env["torch"] == "2.8.0+cu128" and env["transformers"] == "4.44.2" and env["requested_device"] == "cuda:0"
            and env["device"]["name"] == ready["device_name"], "native/public toolchain or device differs")
        for role, report, guard in (("native_retained", native, native_guard), ("public", public, public_guard)):
            source = source_custody(roots[role], report["scope"])
            guard = Path(guard).resolve()
            census_path = guard.with_name(guard.name.removesuffix(".status.json") + ".census.jsonl")
            status = read_json(guard)
            census = [json.loads(line) for line in census_path.read_text().splitlines()]
            guard_ids.append(guard_custody(status, census, report["scope"], "native" if role == "native_retained" else role,
                source, env["pid"] if role == "native_retained" else ready["pid"]))
            custody.append({"arm": role, "guard_status": str(guard), "guard_sha256": file_digest(guard),
                "census": str(census_path), "census_sha256": file_digest(census_path), "source_count": len(source["files"])})
            if role == "public":
                require(same(read_json(roots[role] / "exit.json"), {"client":0, "worker":0, "returncode":0}), "public worker/client failed")
            else:
                require(read_json(roots[role] / "summary.json")["acquisition_completed"] is True, "native acquisition closure incomplete")
        require(guard_ids[0] == guard_ids[1], "guard observations refer to different devices/profiles")
        result["checks"].append({"name":"capture_custody", "passed":True, "detail":custody})
        result["capture_custody_qualified"] = True
    except Exception as exc:
        result["checks"].append({"name":"capture_custody", "passed":False, "detail":str(exc)})
        for key in ("accepted", "full_matrix_qualified", "small_gpu_qualified", "actual_one_cut_qualified", "actual_model_qualified"):
            result[key] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--native-guard", type=Path, required=True)
    parser.add_argument("--public-guard", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.native, args.public, native_guard=args.native_guard, public_guard=args.public_guard)
    print(json.dumps(result, indent=2))
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
