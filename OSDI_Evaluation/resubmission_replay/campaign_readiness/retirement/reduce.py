"""Independent bounded immutable-image retirement reader.

No producer, image provider or runtime is imported. This reader preserves the
native reference's copy_back scope and explicitly checks the sole public mode
difference; it never rewrites observed copies to satisfy an inherited reader.
Copy API events are issuance observations, not hardware DMA measurements.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys

from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, verify, write_json
from OSDI_Evaluation.resubmission_replay.actual_roster import reduce as actual
from OSDI_Evaluation.resubmission_replay.campaign_readiness.switching import reduce as switching
from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger
from OSDI_Evaluation.resubmission_replay.switching_policy import policy
from . import protocol as p

SCHEMA = "r9ak-retirement-reduction/1"
MODULE = "OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement.service"
GUARD = "OSDI_Evaluation.resubmission_replay.campaign_readiness.guard"
require, read, integer, Checks = actual.require, actual.read, actual.integer, actual.Checks
COPY_KEYS = actual.COPY_KEYS
ORDER = ("reference", "baseline", "copy_back_0", "reuse_image_0", "reuse_image_1", "copy_back_1")
IMAGE_BYTES = 33_519_663_104


def validate_scope(spec, *, files=False):
    p.validate_scope(spec, files=files)
    for key, model in spec["models"].items():
        geometry = actual.geometry(key, model["config"])
        require(model["expected_weight_bytes"] == geometry["weight_bytes"]
                and model["expected_aux_bytes"] == geometry["aux_bytes"], "independent actual geometry differs")
    require(sum(model["expected_weight_bytes"] for model in spec["models"].values()) == IMAGE_BYTES,
            "authoritative roster payload differs")
    return spec


def compatible(reference, candidate):
    """Only the declared public retirement mode may differ; no ignored fields."""
    validate_scope(reference)
    validate_scope(candidate)
    require(reference["retirement_mode"] == "copy_back"
            and candidate["retirement_mode"] in {"copy_back", "reuse_image"}, "unsupported comparison mode")
    require(set(reference) == set(candidate), "comparison scope field set differs")
    require(all(reference[key] == candidate[key] and type(reference[key]) is type(candidate[key])
                for key in reference if key != "retirement_mode"),
            "comparison differs beyond explicit retirement mode")


def decode_wire(path, identity):
    """Independent pinned-v2 parser for complete G50 final-logit response bytes."""
    import torch
    require(sys.byteorder == "little", "qualified tensor encoding requires little-endian host")
    def pairs(items):
        value = dict(items)
        require(len(value) == len(items), "duplicate wire JSON key")
        return value
    def parsed(value):
        return json.loads(value.decode("utf-8"), object_pairs_hook=pairs,
            parse_constant=lambda _: require(False, "nonfinite wire JSON"))
    with Path(path).open("rb") as stream:
        def take(count):
            value = stream.read(count)
            require(len(value) == count, "truncated wire response")
            return value
        header = take(6)
        require(header[0] == 2 and header[5] == 1, "not qualified single-tensor response")
        length = struct.unpack(">I", header[1:5])[0]
        require(0 < length <= 1024**2, "unbounded wire metadata")
        metadata = parsed(take(length))
        require(set(metadata) <= {"status", "metrics", "result_structure", "message"}
                and metadata["status"] == "success" and metadata["result_structure"] is None
                and isinstance(metadata["metrics"], dict), "wire status/structure differs")
        length = struct.unpack(">I", take(4))[0]
        require(0 < length <= 128, "invalid shape frame")
        shape = parsed(take(length))
        length = struct.unpack(">I", take(4))[0]
        require(0 < length <= 32, "invalid dtype frame")
        dtype = take(length).decode("utf-8")
        require(shape == [1, 1, identity["config"]["vocab_size"]] and dtype == "torch.float32",
                "wrong complete FP32 G50 wire geometry")
        length = struct.unpack(">Q", take(8))[0]
        require(length == math.prod(shape) * 4, "wire tensor byte count differs")
        raw = bytearray(take(length))
        require(stream.read(1) == b"", "trailing/repeated response bytes")
    value = torch.frombuffer(raw, dtype=torch.float32).reshape(shape)
    actual.tensor(value, shape)
    return value, metadata


def reference_audit(spec, native, load):
    refs = {}
    require(native["completed"] is True and native["schema"] == "r9ab-native-g50/1"
            and set(native["models"]) == set(spec["models"]), "native reference roster incomplete")
    for key, identity in spec["models"].items():
        target = native["models"][key]
        require(all(target[k] == v for k, v in identity.items()) and target["dtype"] == "torch.float16",
                "native identity/input/config differs")
        actual.tokens(target["generated_ids"], identity["config"]["vocab_size"])
        require(target["generated_ids"] == target["repeat_ids"] and len(target["outputs"]) == 2,
                "native repeats missing/differ")
        shape = actual.geometry(key, identity["config"])["g50_shape"]
        refs[key] = actual.tensor(load(target["logits_file"]), shape)
        actual.equal(refs[key], load(target["repeat_logits_file"]), shape)
        for output in target["outputs"]:
            require(output["generated_ids"] == target["generated_ids"], "reference redundant IDs differ")
            actual.equal(refs[key], load(output["final_logits"]), shape)
        actual.memory(target["resources"], spec, gpu=True)
    import torch
    require(not torch.equal(refs["llama7b"], refs["mistral7b"]), "native oracle cannot distinguish actual checkpoints")
    return refs


def history(spec, arm, *, public):
    require(arm["completed"] is True and arm["setup_start_ns"] < arm["setup_finished_ns"], "arm incomplete/setup differs")
    require(len(arm["requests"]) == len(spec["trace"])
            and all(a["service_cycle_end_ns"] <= b["request_start_ns"]
                    for a, b in zip(arm["requests"], arm["requests"][1:])), "missing/overlapping requests")
    field = "expected_ring_bytes" if public else "expected_weight_bytes"
    return policy.audit_lru_history(spec["trace"], {k: m[field] for k, m in spec["models"].items()},
                                   spec["gpu_weight_budget_bytes"], arm["requests"], "contiguous" if public else "packed")


def request(spec, native, refs, arm, index, load, *, public, worker=None, wire_load=None):
    row, key = arm["requests"][index], spec["trace"][index]
    target, identity = native["models"][key], spec["models"][key]
    geometry = actual.geometry(key, identity["config"])
    require(row["ordinal"] == index and row["model"] == key
            and row["setup_finished_ns"] == arm["setup_finished_ns"], "request order/identity/setup differs")
    policy.validate_completed_request(row, {"model": key, "revision": target["revision"],
        "input_ids": target["input_ids"], "generated_ids": target["generated_ids"]})
    actual.generation(row, target, public=public)
    actual.equal(load(row["logits_file"]), refs[key], geometry["g50_shape"])
    copies = actual.transfers(row, public=public)
    for kind, field in (("weight", "expected_weight_bytes"), ("buffer", "expected_aux_bytes")):
        expected = 0 if row["hit"] else identity[field]
        require(copies[kind + "_h2d_bytes"] == expected, "activation payload differs")
        expected = sum(spec["models"][victim][field] for victim in row["evicted"]) if public else 0
        if public and kind == "weight" and spec["retirement_mode"] == "reuse_image":
            expected = 0
        require(copies[kind + "_d2h_bytes"] == expected, "mode-specific actual retirement payload differs")
    if not public:
        actual.baseline_inventory(row["inventories"], row["resident_lru_order"], spec)
        closed = row["session_cleanup"]
        require(integer(closed["observed_tensor_objects_before_close"], minimum=1)
                and closed["tensor_objects_still_alive_after_close"] == 0
                and all(closed[k] is True for k in ("ids_is_none", "logits_is_none", "cache_is_none")),
                "baseline session tensors survive close")
        actual.memory(row["resources"], spec, gpu=True)
    else:
        fingerprints = arm["fingerprints"]
        instances = {k: arm["warm_start"]["models"][fp]["instance"] for k, fp in fingerprints.items()}
        decoded, owner = row["complete_decoded_response"], f"r9ab-{index:03d}-{key}"
        require(decoded["message_type"] == 6 and decoded["status"] == "success"
                and decoded["metrics"] == row["metrics"] and decoded["metrics"]["generation"] == row["generation"],
                "decoded response/summary differs")
        actual.no_kv(decoded)
        require(decoded["result"]["shape"] == geometry["g50_shape"]
                and decoded["result"]["dtype"] == "torch.float32", "wrong complete decoded endpoint")
        actual.equal(load(decoded["result"]["tensor_file"]), refs[key], geometry["g50_shape"])
        require(wire_load is not None, "raw wire capture unavailable")
        value, metadata = wire_load(row, identity)
        actual.equal(value, refs[key], geometry["g50_shape"])
        require(metadata["metrics"] == row["metrics"] and metadata.get("message") == decoded.get("message"),
                "independent raw wire metadata differs")
        require(row["owner"] == row["returned_session_id"] == row["hints"]["session_id"]
                == decoded["metrics"]["session_id"] == row["close"]["session_id"] == owner,
                "foreign request/response/close owner")
        require(row["close"]["status"] == "success" and row["close_success"] is True, "public close refused")
        closed = row["close"]["closed"]
        require(closed["kv_bytes"] == 72 * geometry["kv_bytes_per_token"]
                and all(closed[k] == 0 for k in ("persistent_states", "pending_refs", "pending_executions_cancelled")),
                "G50 physical cache/close boundary differs")
        before_active = [] if index == 0 else arm["requests"][index - 1]["resident_lru_order"]
        actual.public_inventory(row["before"], before_active, spec, fingerprints, instances)
        actual.public_inventory(row["after"], row["resident_lru_order"], spec, fingerprints, instances)
        require(row["fingerprint"] == fingerprints[key]
                and row["after"]["registrations"][fingerprints[key]]["allocation_start"] == row["offset"],
                "actual allocation offset differs")
        require(row["before"]["forward_count"] == index and row["after"]["forward_count"] == index + 1,
                "missing/extra worker execution")
        for obs in (row["before"], row["after"]):
            require(obs["loads"] == arm["warm_start"]["loads"]
                    and (obs["worker_pid"], obs["worker_start_ticks"]) ==
                    (arm["warm_start"]["worker_pid"], arm["warm_start"]["worker_start_ticks"]),
                    "worker restart/checkpoint reload")
        require(row["before"]["monotonic_ns"] <= row["request_start_ns"]
                and row["after"]["monotonic_ns"] >= row["service_cycle_end_ns"], "inventory intrudes into response")
        event = worker["forwards"][index]
        require(event["owner"] == owner and event["name"] == identity["model_id"]
                and event["instance"] == instances[key] and event["success"] is True
                and row["request_start_ns"] <= event["start_ns"] < event["end_ns"] <= row["output_received_ns"],
                "worker execution/response differs")
    return {"model": key, "hit": row["hit"], "actual_copy_api_bytes": copies}


def baseline_boundaries(spec, baseline, lifecycle):
    require(baseline["spec"] == spec and baseline["schema"] == "r9ab-pinned-lru/1"
            and baseline["initial_resident_models"] == [] and baseline["immutable_host_images_unchanged"] is True,
            "baseline scope/start/immutable image differs")
    require([r["model"] for r in baseline["setup"]] == list(p.KEYS), "baseline setup order differs")
    for row in baseline["setup"]:
        actual.memory(row["memory"], spec)
        require(row["start_ns"] < row["loaded_ns"] < row["pinned_ns"] <= baseline["setup_finished_ns"],
                "baseline setup clocks differ")
    require(baseline["final"]["resident_models"] == [], "baseline model remains resident")
    actual.baseline_inventory(baseline["final"]["inventories"], [], spec)
    actual.memory(baseline["final"]["resources"], spec, gpu=True)
    return switching.baseline_lifecycle(spec, baseline, lifecycle)


def public_boundaries(spec, public, worker):
    fingerprints = public["fingerprints"]
    instances = {k: public["warm_start"]["models"][fp]["instance"] for k, fp in fingerprints.items()}
    require(public["schema"] == p.SCHEMA and public["client_visible_gpus"] == 0
            and public["client_cuda_initialized"] is False, "public scope or GPU-free client differs")
    actual.client_memory(public["client_memory"], spec)
    require(set(fingerprints) == set(p.KEYS) and len(set(fingerprints.values())) == 3
            and all(integer(x, minimum=1) for x in instances.values()), "model instance/fingerprint differs")
    require(public["observed_footprint_bytes"] == {k: m["expected_ring_bytes"] for k, m in spec["models"].items()},
            "observed ring footprint differs")
    require([r["model"] for r in public["setup"]] == list(p.KEYS), "bootstrap setup order differs")
    seen = set()
    for row in public["setup"]:
        require(row["before"]["registrations"] == row["after"]["registrations"] == {}, "bootstrap retirement incomplete")
        seen.add(row["model"])
        actual.public_inventory(row["registered"], [row["model"]], spec, fingerprints, instances,
                                present=seen, cold_registered=[row["model"]])
        actual.public_inventory(row["after"], [], spec, fingerprints, instances, present=seen)
    actual.public_inventory(public["warm_start"], [], spec, fingerprints, instances)
    actual.public_inventory(public["final"], [], spec, fingerprints, instances)
    require(public["final"]["loads"] == worker["loads"] == public["warm_start"]["loads"]
            and len(worker["loads"]) == 3, "checkpoint load ledger differs")
    owners = [f"r9ab-{i:03d}-{key}" for i, key in enumerate(spec["trace"])]
    require([r["owner"] for r in public["requests"]] == [r["owner"] for r in worker["forwards"]] == owners
            and set(public["final"]["sessions"]) == set(owners)
            and public["final"]["forward_count"] == len(owners), "owner/execute/session closure differs")
    for key, event in zip(p.KEYS, worker["loads"]):
        require(event["name"] == spec["models"][key]["model_id"] and event["revision"] == spec["models"][key]["revision"]
                and event["instance"] == instances[key]
                and public["setup_start_ns"] <= event["start_ns"] < event["end_ns"] <= public["setup_finished_ns"],
                "checkpoint load identity/window differs")
    expected = [r["retirement"] for r in public["setup"]] + [op for r in public["requests"]
        for op in r["operations"] if op["kind"] in {"retire", "reactivate"}] + public["final_retirements"]
    require(len(expected) == len(worker["lifecycle"]), "lifecycle event count differs")
    for op, event in zip(expected, worker["lifecycle"]):
        require(event["action"] == op["kind"] and event["fingerprint"] == fingerprints[op["model"]]
                and event["success"] is True and op["wire_message_type"] == 5 and op["response"]["status"] == "success"
                and op["start_ns"] <= event["start_ns"] < event["end_ns"] <= op["end_ns"],
                "wire/worker lifecycle contradiction")
    return {"worker_execute_calls": len(owners), "models": 3, "empty_terminal_ring": True}


def lifecycle_windows(public):
    windows = []
    def append(phase, action, key, start, end, operation):
        require(integer(start, minimum=1) and integer(end, minimum=1) and start < end,
                "invalid lifecycle interval")
        windows.append(dict(phase=phase, action=action, model=key, start_ns=start, end_ns=end, operation=operation))
    for row in public["setup"]:
        append("setup", "register", row["model"], row["start_ns"], row["registration_end_ns"], row)
        op = row["retirement"]
        require(op["kind"] == "retire" and op["role"] == "setup" and op["model"] == row["model"],
                "bootstrap operation differs")
        append("setup", "retire", row["model"], op["start_ns"], op["end_ns"], op)
    for row in public["requests"]:
        for op in row["operations"]:
            if op["kind"] in {"retire", "reactivate", "forward"}:
                append("trace", op["kind"], op.get("model", row["model"]), op["start_ns"], op["end_ns"], op)
    terminal = public["final_retirements"]
    require(len(terminal) == len(public["requests"][-1]["resident_lru_order"])
            and set(op["model"] for op in terminal) == set(public["requests"][-1]["resident_lru_order"]),
            "terminal retirement roster incomplete/duplicate")
    for op in terminal:
        require(op["kind"] == "retire" and op["role"] == "terminal_cleanup", "terminal phase differs")
        append("final_retirement", "retire", op["model"], op["start_ns"], op["end_ns"], op)
    require(all(a["end_ns"] <= b["start_ns"] for a, b in zip(windows, windows[1:])),
            "lifecycle windows overlap/reorder")
    return windows


def expected_copies(spec, window):
    """Per-tensor event multiset derived independently from actual architecture."""
    geo = actual.geometry(window["model"], spec["models"][window["model"]]["config"])
    action, phase = window["action"], window["phase"]
    parts = []
    if action in {"register", "reactivate"}:
        parts.extend(("weight", "h2d", row["bytes"]) for row in geo["parameters"].values())
        if action == "reactivate":
            parts.extend(("buffer", "h2d", row["bytes"]) for row in geo["buffers"].values())
    elif action == "retire":
        if phase == "setup" or spec["retirement_mode"] == "copy_back":
            parts.extend(("weight", "d2h", row["bytes"]) for row in geo["parameters"].values())
        if phase != "setup":
            parts.extend(("buffer", "d2h", row["bytes"]) for row in geo["buffers"].values())
    return Counter(parts)


def copy_history(spec, public, worker):
    events = worker["copies"]
    require(isinstance(events, list), "complete copy history missing")
    totals, prefixes = dict.fromkeys(COPY_KEYS, 0), {0: dict.fromkeys(COPY_KEYS, 0)}
    previous = -1
    for index, event in enumerate(events, 1):
        ledger.signature(event)
        require(event["start_ns"] >= previous, "copy history order differs")
        previous = event["start_ns"]
        source, target = event["source_device"], event["target_device"]
        require((source == "cpu" and target.startswith("cuda")) if event["direction"] == "h2d"
                else (source.startswith("cuda") and target == "cpu"), "copy direction contradicts actual devices")
        totals[event["role"] + "_" + event["direction"] + "_bytes"] += event["bytes"]
        prefixes[index] = dict(totals)
    last_count, last_clock = 0, 0
    for obs in switching.observations(public):
        count = obs["copy_count"]
        require(integer(count) and last_count <= count <= len(events) and count == len(obs["copy_events"])
                and list(obs["copy_events"]) == events[:count] and obs["copy_totals"] == prefixes[count],
                "copy prefix missing/replayed/rewritten or counters unknown")
        require(integer(obs["monotonic_ns"], minimum=1) and obs["monotonic_ns"] >= last_clock, "observation order differs")
        require(not count or events[count - 1]["end_ns"] <= obs["monotonic_ns"], "prefix observes future copy")
        require(count == len(events) or events[count]["end_ns"] > obs["monotonic_ns"], "stale prefix omits completed copy")
        last_count, last_clock = count, obs["monotonic_ns"]
    require(public["initial"]["copy_count"] == 0 and public["final"]["copy_count"] == len(events),
            "initial/terminal copy history incomplete")
    phases = {name: {"copy_api_bytes": dict.fromkeys(COPY_KEYS, 0), "events": 0,
        "copy_api_issuance_ns": 0, "whole_operation_ns": 0, "operations": 0,
        "candidate_resident_weight_retirement_bytes": 0} for name in ("setup", "trace", "final_retirement")}
    cursor = 0
    for win in lifecycle_windows(public):
        group = []
        while cursor < len(events) and events[cursor]["start_ns"] < win["end_ns"]:
            event = events[cursor]
            require(win["start_ns"] <= event["start_ns"] < event["end_ns"] <= win["end_ns"],
                    "copy lacks a complete enclosing operation")
            group.append(event)
            cursor += 1
        observed = Counter((event["role"], event["direction"], event["bytes"]) for event in group)
        require(observed == expected_copies(spec, win), "model/phase/mode per-tensor copy event census differs")
        phase = phases[win["phase"]]
        phase["operations"] += 1
        phase["events"] += len(group)
        phase["whole_operation_ns"] += win["end_ns"] - win["start_ns"]
        phase["copy_api_issuance_ns"] += sum(event["end_ns"] - event["start_ns"] for event in group)
        if win["action"] == "retire":
            phase["candidate_resident_weight_retirement_bytes"] += spec["models"][win["model"]]["expected_weight_bytes"]
        for event in group:
            phase["copy_api_bytes"][event["role"] + "_" + event["direction"] + "_bytes"] += event["bytes"]
    require(cursor == len(events), "orphan terminal events")
    return {"mode": spec["retirement_mode"], "events": len(events), "all_copy_api_bytes": totals, "phases": phases,
        "zero_basis": "complete per-tensor setup/trace/terminal event coverage, not absent instrumentation",
        "meaning": "API bytes and enclosing operation intervals; issuance durations are not hardware DMA time"}


def image_inventory(spec, obs, *, expected_keys, fingerprints, instances):
    wrapper = obs["retirement_images"]
    require(wrapper["schema"] == "r9ak-worker-image-observation/1"
            and wrapper["mode"] == spec["retirement_mode"]
            and wrapper["forward_count"] == obs["forward_count"]
            and integer(wrapper["observation"], minimum=1)
            and obs["monotonic_ns"] <= wrapper["start_ns"] < wrapper["end_ns"],
            "worker image observation mode/clock/count differs")
    terminal = wrapper["ownership_before_final_release"] is not None
    census = wrapper["ownership_before_final_release"] if terminal else wrapper["inventory"]
    require(census["schema"] == "r9ak-retirement-images/1" and census["mode"] == spec["retirement_mode"]
            and (isinstance(census["provider_identity"], str) and re.fullmatch(r"r9ak-[0-9a-f]{32}", census["provider_identity"]) if wrapper["provider_installed"]
                 else census["provider_identity"] is None) and census["released"] is False
            and census["poisoned"] is False, "image provider mode/identity/state differs")
    images = census["images"]
    if isinstance(images, list):
        images = actual.named(images, "fingerprint")
    require(isinstance(images, dict) and set(images) == {fingerprints[k] for k in expected_keys},
            "missing/extra authoritative image, including resident model authority")
    storage, image_views, logical, identities = {}, 0, 0, {}
    for key in expected_keys:
        fp, model = fingerprints[key], spec["models"][key]
        row, geo = images[fp], actual.geometry(key, model["config"])
        require(row["fingerprint"] == fp and row["revision"] == model["revision"]
                and row["model_identity"] == instances[key] and row["model_id"] == model["model_id"]
                and integer(row["generation"], minimum=1) and row["valid"] is True,
                "image is not bound to the actual cache/model/revision/generation")
        active = fp in obs["registrations"]
        require(row["active"] is active and row["retired"] is (not active), "image/model lifecycle differs")
        tensors = actual.named(row["tensors"])
        bindings = actual.named(obs["models"][fp]["parameters"])
        require(set(tensors) == set(geo["parameters"]), "image named-tensor census differs")
        groups, objects, local_storage = set(), set(), {}
        for name, tensor in tensors.items():
            expected = geo["parameters"][name]
            require(tensor["device"] == "cpu" and tensor["pinned"] is True
                    and tensor["shape"] == expected["shape"] and tensor["dtype"] == expected["dtype"]
                    and tensor["logical_bytes"] == expected["bytes"], "image tensor not independent pinned CPU geometry")
            stride, offset = tensor["stride"], tensor["storage_offset"]
            expected_stride, running = [], 1
            for dim in reversed(tensor["shape"]):
                expected_stride.insert(0, running)
                running *= dim
            require(stride == expected_stride and offset == 0, "unsupported image stride/offset")
            identity, size = tensor["storage_id"], tensor["storage_bytes"]
            require(integer(identity, minimum=1) and integer(size, minimum=1) and size == expected["bytes"]
                    and identity != obs["ring_storage"] and identity not in storage,
                    "image aliases GPU ring, another model, or an unqualified tensor")
            require(integer(tensor["alias_group"]) and integer(tensor["object_alias_group"])
                    and tensor["alias_group"] not in groups and tensor["object_alias_group"] not in objects
                    and integer(tensor["parameter_identity"], minimum=1), "unexpected actual-roster image aliases")
            groups.add(tensor["alias_group"])
            objects.add(tensor["object_alias_group"])
            storage[identity] = local_storage[identity] = size
            binding = bindings[name]
            require((binding["device"].startswith("cuda") and binding["storage"] != identity) if active
                    else (binding["device"] == "cpu" and binding["storage"] == identity),
                    "retired binding not own host image, or active binding aliases host image")
            identities[fp + ":" + name] = (row["generation"], tensor["parameter_identity"], identity)
            image_views += 1
        require(row["logical_parameter_bytes"] == row["unique_storage_bytes"] == geo["weight_bytes"]
                == sum(local_storage.values()), "image logical/unique byte census differs")
        logical += geo["weight_bytes"]
    require(census["logical_parameter_bytes"] == logical and census["unique_storage_bytes"] == sum(storage.values())
            and census["image_view_count"] == image_views, "global image counters missing/double-counted/unknown")
    union = {}
    def add(identity, size, pinned, owner, kind):
        require(integer(identity, minimum=1) and integer(size, minimum=1) and type(pinned) is bool,
                "unknown host storage geometry/pinning")
        known = union.setdefault(identity, dict(storage_id=identity, storage_bytes=size,
            pinned=pinned, owners=[], kinds=[]))
        require(known["storage_bytes"] == size and known["pinned"] is pinned, "contradictory aliased host storage")
        known["owners"].append(owner)
        if kind not in known["kinds"]:
            known["kinds"].append(kind)
    for fp, image in images.items():
        for tensor in image["tensors"]:
            add(tensor["storage_id"], tensor["storage_bytes"], tensor["pinned"],
                f"image:{fp}:{tensor['name']}", "authoritative_image")
    for fp, model in obs["models"].items():
        for kind in ("parameters", "buffers"):
            for tensor in model[kind]:
                if tensor["device"] == "cpu":
                    add(tensor["storage"], tensor["storage_bytes"], tensor["pinned"],
                        f"model:{fp}:{kind}:{tensor['name']}", kind)
    for reg in obs["registrations"].values():
        require(reg["host_weights"] == [] and reg["block_host_buffers"] == []
                and reg["streamed_bytes"] == reg["streaming_slot_count"] == 0,
                "unexpected streamed backing in fully resident profile")
    observed = wrapper["owner_union"]
    require(observed["schema"] == "r9ak-image-model-host-storage-union/1"
            and observed["storages"] == sorted(union.values(), key=lambda row: row["storage_id"]),
            "host owner/alias union differs from independently rebuilt storage table")
    total = sum(row["storage_bytes"] for row in union.values())
    pinned = sum(row["storage_bytes"] for row in union.values() if row["pinned"])
    require(integer(observed["unique_storage_bytes"]) and observed["unique_storage_bytes"] == total
            and observed["known_pinned_storage_bytes"] == pinned and observed["image_unique_storage_bytes"] == sum(storage.values())
            and total <= spec["host_budget_bytes"] and observed["all_process_cuda_pinned_bytes"] is None,
            "host union unknown/over-counted/over budget or unobserved pinned bytes relabelled zero")
    switching.observed_host_storage(obs, spec)
    return {"provider_identity": census["provider_identity"], "logical_parameter_bytes": logical,
        "unique_image_storage_bytes": sum(storage.values()), "known_union_host_storage_bytes": total,
        "image_view_count": image_views, "identities": identities}


def guard_check(path, capture, spec, role, *, lane="retirement"):
    """Exact retirement module/scope binding; independent sampled-cap checks."""
    path, capture = Path(path), Path(capture).resolve()
    status = read(path)
    require(status["schema"] == "r9ai-exclusive-functional-guard/2" and status["returncode"] == 0
            and status["failure"] is None and status["execution_profile"] == "exclusive_functional"
            and status["performance_comparison"] is False and status["scope_and_checkpoints_unchanged"] is True
            and status["monitor_failures"] == [], "guard incomplete/unqualified")
    binding = status["scope_binding"]
    require(binding["lane"] == lane and binding["guard_adapter"] == GUARD
            and binding["role"] == role and binding["out"] == str(capture)
            and binding["profile"] == spec["profile"] and binding["scope_sha256"] == p.fingerprint(spec),
            "guard lane/scope/role/path differs")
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
            and status["final_own"] == [] and status["peer_termination_attempts"] == 0, "owned process cleanup incomplete")
    require(status["sampled_not_enforced"] is True and all(status[a] == spec[b] and type(status[a]) is type(spec[b]) for a, b in
        (("own_limit_bytes", "device_limit_bytes"), ("headroom_bytes", "device_headroom_bytes"),
         ("host_limit_bytes", "host_budget_bytes"), ("host_headroom_bytes", "host_headroom_bytes"),
         ("monitor_query_timeout_s", "monitor_query_timeout_s"), ("monitor_nominal_period_s", "monitor_nominal_period_s"))),
        "guard resource/monitor contract differs")
    require(type(status["elapsed_s"]) in (int, float) and math.isfinite(status["elapsed_s"])
            and status["elapsed_s"] > 0, "whole guard time unknown/nonfinite")
    first, final = status["initial"], status["final"]
    start, deadline, end = (status[name] for name in ("active_start_ns", "active_deadline_ns", "active_end_ns"))
    require(all(integer(value, minimum=1) for value in (start, deadline, end))
            and deadline == start + spec["deadline_s"] * 10**9
            and first["snapshot_end_ns"] <= start <= end <= deadline and end <= final["snapshot_start_ns"],
            "active deadline/observation windows differ")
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
    timings, previous = [actual.monitor_snapshot(first, spec)], first["snapshot_end_ns"]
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
                and row["host_available_bytes"] >= spec["host_headroom_bytes"], "unknown/over-budget owned host memory")
    timings.append(actual.monitor_snapshot(final, spec, previous))
    return {"status_sha256": digest(path), "samples": len(samples), "uuid": first["uuid"], "driver": first["driver"],
        "start_ns": start, "end_ns": end, "whole_guard_elapsed_s": status["elapsed_s"],
        "max_observation_gap_s": max(row["interval_since_previous_completed_sample_s"] or 0 for row in timings),
        "sampled_not_enforced": True}


def source_check(root, role):
    result = actual.seal_source(root, role)
    rows = read(root / "source_manifest.json")["files"]
    required = {"executed_source/OSDI_Evaluation/resubmission_replay/campaign_readiness/" + name for name in
        ("__init__.py", "guard.py", "retirement/protocol.py", "retirement/service.py", "retirement/images.py")}
    require(required <= {row["file"] for row in rows}, "retirement/guard execution source missing")
    require(read(root / "spec.json") == read(root / "protocol.json"), "captured scope copies disagree")
    spec, preflight = read(root / "protocol.json"), read(root / "driver_preflight.json")
    require(preflight["schema"] == "r9aj-switching-preflight/1" and preflight["scope_sha256"] == p.fingerprint(spec)
            and preflight["out"] == str(root.resolve())
            and preflight["required_disk_free_bytes"] == spec["output_disk_free_required_bytes"]
            and integer(preflight["disk_free_bytes"]) and preflight["disk_free_bytes"] >= spec["output_disk_free_required_bytes"],
            "pre-acquisition disk observation missing/different/insufficient")
    return result


def raw_wire_loader(root, report):
    root = Path(root).resolve()
    receipts = read(root / "raw_response_capture.json")
    require(receipts["schema"] == "r9ak-complete-wire-capture/1"
            and receipts["pending_responses"] == 0 and receipts["adapters_restored"] is True
            and receipts["failure"] is None and receipts["responses"] ==
                [row["complete_decoded_response"]["raw_wire_receipt"] for row in report["requests"]]
            and len({row["file"] for row in receipts["responses"]}) == len(report["requests"]),
            "raw response capture incomplete/duplicated or adapters not restored")
    # Sidecar shape is checked here, before numerical parsing. Payload data is
    # read from the original bytes, not passed through Djinn's decoder again.
    def load(row, identity):
        receipt = row["complete_decoded_response"]["raw_wire_receipt"]
        path = root / receipt["file"]
        require(not Path(receipt["file"]).is_absolute() and path.resolve().is_relative_to(root)
                and path.is_file() and path.stat().st_size == receipt["bytes"] and digest(path) == receipt["sha256"]
                and receipt["message_type"] == 6
                and row["service_cycle_end_ns"] <= receipt["start_ns"] < receipt["end_ns"]
                <= row["after"]["monotonic_ns"], "raw response file/identity/capture window differs")
        return decode_wire(path, identity)
    return load, receipts


def public_timings(spec, public, worker):
    result = switching.timings(spec, public, public=True)
    result["worker_execution_total_ns"] = sum(event["end_ns"] - event["start_ns"] for event in worker["forwards"])
    final_end = public["final"]["retirement_images"]["end_ns"]
    require(final_end >= public["final"]["monotonic_ns"], "image terminal observation precedes existing census")
    result["post_last_cycle_through_terminal_image_integrity_release_ns"] = final_end - public["requests"][-1]["service_cycle_end_ns"]
    result["setup_through_terminal_image_integrity_release_ns"] = final_end - public["setup_start_ns"]
    result["interpretation"] = ("instrumented full response and enclosing operations; terminal integrity/release separately included; "
        "no subtraction of nested API issuance and no fitted DMA share")
    return result


def image_lifetime(spec, public, worker, artifact):
    require(artifact["schema"] == "r9ak-worker-retirement-images/1"
            and artifact["mode"] == spec["retirement_mode"] and artifact["completed"] is True
            and artifact["generation_completed"] == len(spec["trace"])
            and artifact["adapters_restored"] is True and artifact["failure"] is None,
            "image lifecycle/adapter capture incomplete")
    fingerprints = public["fingerprints"]
    instances = {k: public["warm_start"]["models"][fp]["instance"] for k, fp in fingerprints.items()}
    inventory_sequence = [(public["initial"], set())]
    seen = set()
    for row in public["setup"]:
        inventory_sequence.extend(((row["before"], set(seen)), (row["registered"], set(seen))))
        seen.add(row["model"])
        inventory_sequence.append((row["after"], set(seen)))
    inventory_sequence.append((public["warm_start"], set(seen)))
    for row in public["requests"]:
        inventory_sequence.extend(((row["before"], set(seen)), (row["after"], set(seen))))
    inventory_sequence.extend(((public["trace_end"], set(seen)), (public["final"], set(seen))))
    identities, observed, last_observation, host_peak = {}, {}, 0, 0
    measured = []
    for obs, keys in inventory_sequence:
        result = image_inventory(spec, obs, expected_keys=keys, fingerprints=fingerprints, instances=instances)
        wrapper = obs["retirement_images"]
        serial = wrapper["observation"]
        require(serial >= last_observation, "image observations reorder")
        if serial in observed:
            require(observed[serial] == wrapper, "replayed image observation changed contents")
        observed[serial], last_observation = wrapper, serial
        if result["provider_identity"] is not None:
            require(result["provider_identity"] == artifact["provider_identity"], "provider changed after installation")
        require(wrapper["provider_installed"] is (len(keys) == len(spec["models"])), "provider installed before complete equal setup")
        for key, identity in result["identities"].items():
            require(key not in identities or identities[key] == identity, "image generation/Parameter/storage ownership changed")
            identities[key] = identity
        host_peak = max(host_peak, result["known_union_host_storage_bytes"])
        if len(keys) == len(spec["models"]):
            require(result["logical_parameter_bytes"] == result["unique_image_storage_bytes"] == IMAGE_BYTES,
                    "measured resident/inactive image footprint differs from equal-allocation contract")
            measured.append(result)
    require(set(observed) == set(range(1, artifact["observations"] + 1)), "missing image observation or unknown total")
    initial, final = artifact["initial_integrity"], artifact["final_integrity"]
    for record, phase in ((initial, "initial"), (final, "verification")):
        require(record["verified"] is True and record["phase"] == phase
                and record["provider_identity"] == artifact["provider_identity"], "initial/terminal image integrity missing")
        images = actual.named(record["images"], "fingerprint")
        require(set(images) == set(fingerprints.values()), "integrity image roster incomplete")
        for key, fp in fingerprints.items():
            image = images[fp]
            require(image["revision"] == spec["models"][key]["revision"] and image["generation"] == 1
                    and image["verified"] is True, "integrity image identity differs")
            tensors = actual.named(next(r for r in artifact["final_before_release"]["images"] if r["fingerprint"] == fp)["tensors"])
            by_group = {row["alias_group"]: row["storage_bytes"] for row in tensors.values()}
            digests = actual.named(image["digests"], "alias_group")
            require(set(digests) == set(by_group), "full image digest coverage incomplete")
            for group, row in digests.items():
                require(row["bytes"] == by_group[group] and isinstance(row["sha256"], str)
                        and re.fullmatch(r"[0-9a-f]{64}", row["sha256"]), "image digest geometry/identity missing")
    require(initial["images"] == final["images"], "immutable authoritative host image changed")
    terminal = public["final"]["retirement_images"]
    require(artifact["final_before_release"] == terminal["ownership_before_final_release"]
            and artifact["final_after_release"] == terminal["inventory"]
            and artifact["final_integrity"] == terminal["final_integrity"]
            and artifact["release"] == terminal["release"], "terminal observer/sidecar ownership differs")
    after, release = artifact["final_after_release"], artifact["release"]
    require(after["released"] is True and after["poisoned"] is False
            and after["mode"] == spec["retirement_mode"] and after["provider_identity"] == artifact["provider_identity"]
            and after["logical_parameter_bytes"] == after["unique_storage_bytes"] == after["image_view_count"] == 0
            and len(after["images"]) == 3 and all(row["released"] is True and row["tensors"] == []
                and row["logical_parameter_bytes"] == row["unique_storage_bytes"] == row["image_view_count"] == 0
                and row["active"] is False and row["retired"] is True for row in after["images"]),
            "experiment-owned image views survive terminal release")
    require(release["released"] is True and release["provider_identity"] == artifact["provider_identity"]
            and release["owned_views_before"] == measured[-1]["image_view_count"]
            and release["weakref_views_alive_after"] == release["remaining_image_storage_bytes"] == 0,
            "terminal weakref/view release incomplete")
    require(integer(artifact["worker_end_ns"], minimum=1) and artifact["worker_end_ns"] >= terminal["end_ns"],
            "worker finalized before image release")
    operations = [win for win in lifecycle_windows(public) if win["action"] in {"retire", "reactivate"}]
    require(len(artifact["events"]) == len(operations) == len(worker["lifecycle"]), "image lifecycle event count differs")
    selections, provider_history, prep_ns = [], [], 0
    for win, event, old in zip(operations, artifact["events"], worker["lifecycle"]):
        key, fp = win["model"], fingerprints[win["model"]]
        phase = "terminal" if win["phase"] == "final_retirement" else win["phase"]
        require(event["action"] == win["action"] and event["phase"] == phase and event["model"] == key
                and event["fingerprint"] == fp and event["revision"] == spec["models"][key]["revision"]
                and event["model_identity"] == instances[key] and event["mode"] == spec["retirement_mode"]
                and event["success"] is True and event["receipt"] == old["receipt"]
                and old["start_ns"] <= event["start_ns"] <= event["operation_end_ns"] <= event["end_ns"] <= old["end_ns"],
                "actual image lifecycle identity/window/receipt differs")
        receipt = event["receipt"]
        if phase == "setup":
            require(event["provider_identity"] is None and "retirement_image" not in receipt
                    and event["operation_end_ns"] <= event["image_capture_start_ns"] < event["image_capture_end_ns"] <= event["end_ns"]
                    and event["image"]["fingerprint"] == fp, "bootstrap not unchanged retirement then independent image capture")
            if key == p.KEYS[-1]:
                require(event["image_capture_end_ns"] <= event["provider_install_start_ns"] < event["provider_install_end_ns"] <= event["end_ns"]
                        and event["installed_provider_identity"] == artifact["provider_identity"], "complete setup install/integrity timing missing")
            continue
        require(event["provider_identity"] == artifact["provider_identity"], "operation used another provider")
        if win["action"] != "retire":
            require(receipt["reactivated"] is True and receipt["model_id"] == fp
                    and receipt["device_synchronized"] is True and receipt["host_checkpoint_reused"] is True
                    and receipt["resident_h2d_payload_bytes"] == spec["models"][key]["expected_weight_bytes"]
                    and receipt["buffer_h2d_payload_bytes"] == spec["models"][key]["expected_aux_bytes"]
                    and receipt["streamed_payload_bytes_per_pass"] == 0,
                    "reactivation publication/placement/fence differs")
            provider_history.append(dict(event="reactivated", fingerprint=fp, generation=1,
                provider_identity=artifact["provider_identity"], mode=spec["retirement_mode"]))
            continue
        selection = receipt["retirement_image"]
        geo = actual.geometry(key, spec["models"][key]["config"])
        copied = spec["retirement_mode"] == "copy_back"
        require(selection["schema"] == "r9ak-retirement-selection/1"
                and selection["mode"] == spec["retirement_mode"] and selection["provider_identity"] == artifact["provider_identity"]
                and selection["fingerprint"] == fp and selection["revision"] == spec["models"][key]["revision"]
                and selection["generation"] == 1 and selection["candidate_resident_weight_bytes"] == geo["weight_bytes"]
                and selection["copied_resident_weight_bytes"] == (geo["weight_bytes"] if copied else 0)
                and selection["resident_copy_calls"] == (len(geo["parameters"]) if copied else 0)
                and integer(selection["source_preparation_ns"]) and selection["source_preparation_ns"] <= event["operation_end_ns"] - event["start_ns"],
                "source selection/copy counters unknown or mode differs")
        sources = actual.named(selection["sources"])
        require(set(sources) == set(geo["parameters"]), "source selection omitted/duplicated tensor")
        for name, source in sources.items():
            require(source["bytes"] == geo["parameters"][name]["bytes"] and source["selected"] is True
                    and source["copied"] is copied and source["source_storage_id"] == identities[fp + ":" + name][2],
                    "retirement selected foreign/non-authoritative destination")
        require(receipt["resident_d2h_bytes"] == selection["copied_resident_weight_bytes"]
                and receipt["auxiliary_d2h_bytes"] == geo["aux_bytes"] and receipt["host_detached"] is True
                and receipt["device_synchronized"] is True and receipt["retired"] is True,
                "retirement copy/fence/detach receipt differs")
        selections.append(selection)
        provider_history.append(selection)
        prep_ns += selection["source_preparation_ns"]
    require(artifact["provider_events"] == provider_history, "provider event ledger missing/extra/poisoned/reordered")
    return {"mode": spec["retirement_mode"], "provider_identity": artifact["provider_identity"],
        "physical_image_bytes_through_trace": IMAGE_BYTES, "known_union_host_storage_peak_bytes": host_peak,
        "unique_observations": len(observed), "resident_selections": len(selections),
        "source_preparation_ns": prep_ns, "initial_terminal_full_digests_equal": True,
        "experiment_views_released": True, "model_aliases_remain_until_worker_cleanup": True,
        "all_process_cuda_pinned_bytes": None,
        "image_content_comparison": [{"model": key, "digests": next(row["digests"] for row in initial["images"]
            if row["fingerprint"] == public["fingerprints"][key])} for key in p.KEYS],
        "logical_comparison": [{"model": key, "weight_bytes": spec["models"][key]["expected_weight_bytes"],
            "tensor_geometry": actual.geometry(key, spec["models"][key]["config"])["parameters"]} for key in p.KEYS]}


def outcome(checks, *, through, summaries=None, paired=None):
    qualified = bool(checks.rows) and all(row["passed"] is True for row in checks.rows)
    return dict(schema=SCHEMA, qualified=qualified, through=through, selected_roles=list(ORDER[:ORDER.index(through) + 1]),
        qualified_roles=list(ORDER[:ORDER.index(through) + 1]) if qualified else [],
        experiment_complete=through == ORDER[-1] and qualified, checks=checks.rows, summaries=summaries or {}, paired=paired or [],
        publication_statistics=False, performance_qualified=False,
        scope="fixed A40 short-trace equal-host-allocation copy decision; baseline contextual, complete endpoints preserved")


def paired_summaries(summaries):
    """Show both chronological pair directions and every ordinal, never pool selectively."""
    pairs = []
    for left, right in (("copy_back_0", "reuse_image_0"), ("reuse_image_1", "copy_back_1")):
        if left not in summaries or right not in summaries:
            continue
        a, b = summaries[left], summaries[right]
        require(a["images"]["logical_comparison"] == b["images"]["logical_comparison"]
                and a["images"]["image_content_comparison"] == b["images"]["image_content_comparison"]
                and a["images"]["physical_image_bytes_through_trace"] == b["images"]["physical_image_bytes_through_trace"] == IMAGE_BYTES,
                "paired image geometry/footprint differs")
        copy_name, reuse_name = (left, right) if left.startswith("copy_back") else (right, left)
        control, treatment = summaries[copy_name], summaries[reuse_name]
        require(len(control["requests"]) == len(treatment["requests"]) == 12, "paired request count differs")
        rows = []
        for c, t in zip(control["requests"], treatment["requests"]):
            require(all(c[key] == t[key] for key in ("ordinal", "model", "hit")), "paired workload ordinal/model/hit differs")
            rows.append({"ordinal": c["ordinal"], "model": c["model"], "hit": c["hit"],
                "copy_back": {key: value for key, value in c.items() if key.endswith("_ns")},
                "reuse_image": {key: value for key, value in t.items() if key.endswith("_ns")}})
        pairs.append(dict(chronological=[left, right], control=copy_name, treatment=reuse_name, requests=rows,
            copy_back_totals_ns=control["totals_ns"], reuse_image_totals_ns=treatment["totals_ns"],
            response_ratio=treatment["totals_ns"]["response_ns"] / control["totals_ns"]["response_ns"],
            retirement_ratio=treatment["totals_ns"]["victim_retirement_operation_ns"] /
                control["totals_ns"]["victim_retirement_operation_ns"],
            causal_interpretation="observed equal-allocation copy-decision contrast includes software observation effects; no DMA decomposition"))
    return pairs


def evaluate(experiment, *, through=ORDER[-1]):
    require(through in ORDER, "unknown incremental gate")
    checks, summaries, guards, roots, specs = Checks(), {}, {}, {}, {}
    entries = experiment["entries"][:ORDER.index(through) + 1]
    def inputs():
        p.validate_experiment(experiment, files=False)
        for mode, row in experiment["scopes"].items():
            value = validate_scope(read(row["path"]), files=mode == "copy_back")
            require(p.fingerprint(value) == row["sha256"] and value["retirement_mode"] == mode,
                    "experiment scope identity differs")
            specs[mode] = value
        compatible(specs["copy_back"], specs["reuse_image"])
        require(p.comparison_fingerprint(specs["copy_back"]) == experiment["comparison_sha256"],
                "prospective comparison identity differs")
        identities, device = [], []
        previous_end = 0
        for entry in entries:
            name, role, spec = entry["name"], entry["role"], specs[entry["mode"]]
            root = roots[name] = Path(entry["out"]).resolve()
            require(read(root / "protocol.json") == spec, "captured scope differs from original mode-specific identity")
            source = source_check(root, role)
            guard = guard_check(entry["guard"], root, spec, role)
            require(guard["start_ns"] >= previous_end, "role acquisitions overlap or contradict frozen six-role order")
            previous_end = guard["end_ns"]
            identities.append(source["runtime_source_identity"])
            device.append((guard["uuid"], guard["driver"]))
            guards[name] = {**source, **guard}
            status = read(root / "status.json")
            require(status["scope_sha256"] == p.fingerprint(spec)
                    and guard["start_ns"] <= status["start_ns"] < status["end_ns"] <= guard["end_ns"],
                    "service/guard scope or interval differs")
            if role != "public":
                require(entry["mode"] == "copy_back" and not (root / "retirement_images.json").exists(),
                        "reference/baseline unexpectedly entered public image extension")
        require(len(set(identities)) == len(set(device)) == 1, "producer source or device/driver differs across compared roles")
        return {"comparison_sha256": experiment["comparison_sha256"], "guards": guards}
    if checks("sealed_prospective_scopes_same_source_device_order", inputs) is None:
        return outcome(checks, through=through)
    reference_root = roots["reference"]
    native = read(reference_root / "reference.json")
    refs = checks("reference.complete_repeated_actual_G50_oracle", lambda: reference_audit(specs["copy_back"], native,
        lambda name: actual.load_output(reference_root, name)), summarize=lambda value: {"complete_repeats": 2, "models": list(value)})
    if refs is None:
        return outcome(checks, through=through)
    if "baseline" in roots:
        root, spec = roots["baseline"], specs["copy_back"]
        baseline = read(root / "result.json")
        checks("baseline.independent_packed_LRU", lambda: history(spec, baseline, public=False))
        for index in range(len(spec["trace"])):
            checks(f"baseline.request_{index:03d}", lambda index=index: request(spec, native, refs, baseline, index,
                lambda name: actual.load_output(root, name), public=False))
        movement = checks("baseline.unchanged_lifetime_and_terminal_release", lambda: baseline_boundaries(spec, baseline,
            read(root / "baseline_lifecycle.json")))
        summary = checks("baseline.separate_endpoints", lambda: switching.timings(spec, baseline))
        if summary is not None:
            summary["movement"] = movement
            summaries["baseline"] = summary
    for entry in entries:
        if entry["role"] != "public":
            continue
        name, spec, root = entry["name"], specs[entry["mode"]], roots[entry["name"]]
        decoded = checks(name + ".lossless_operational_copy_ledger", lambda root=root: actual.decoded_public(root),
            summarize=lambda value: {"worker_copy_events": len(value[1]["copies"])})
        if decoded is None:
            continue
        public, worker = decoded
        checks(name + ".independent_contiguous_LRU", lambda: history(spec, public, public=True))
        wire = checks(name + ".original_complete_wire_capture", lambda: raw_wire_loader(root, public),
            summarize=lambda value: {"responses": len(value[1]["responses"]), "independent_parser": True})
        for index in range(len(spec["trace"])):
            checks(f"{name}.request_{index:03d}", lambda index=index: request(spec, native, refs, public, index,
                lambda filename: actual.load_output(root, filename), public=True, worker=worker,
                wire_load=None if wire is None else wire[0]))
        checks(name + ".actual_setup_worker_owner_close_lifecycle", lambda: public_boundaries(spec, public, worker))
        movement = checks(name + ".complete_mode_specific_copy_history", lambda: copy_history(spec, public, worker))
        images = checks(name + ".independent_image_ownership_integrity_release", lambda: image_lifetime(spec, public, worker,
            read(root / "retirement_images.json")))
        checks(name + ".finite_children_and_adapter_restoration", lambda: switching.public_children_check(root, spec))
        def tail():
            row = read(root / "client_tail.json")
            actual.client_memory(row["memory"], spec)
            require(row["failure"] is None and row["monotonic_ns"] > public["final"]["retirement_images"]["end_ns"],
                    "client serialization tail precedes image release or failed")
            return row
        checks(name + ".complete_client_serialization_tail", tail)
        summary = checks(name + ".separate_response_close_setup_integrity_endpoints", lambda: public_timings(spec, public, worker))
        if summary is not None and images is not None and movement is not None:
            summary.update(mode=spec["retirement_mode"], images=images, movement=movement)
            summaries[name] = summary
    for name, summary in summaries.items():
        status = read(roots[name] / "status.json")
        summary.update(guard=guards[name], service_acquisition_ns=status["end_ns"] - status["start_ns"])
    pairs = checks("paired_equal_host_images_and_chronological_endpoints", lambda: paired_summaries(summaries))
    return outcome(checks, through=through, summaries=summaries, paired=pairs)


def main(argv=None, *, extra_sources=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--through", choices=ORDER, default=ORDER[-1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.dont_write_bytecode,
            "independent reader requires hidden CUDA and Python -B")
    args.out.mkdir(parents=True, exist_ok=False)
    sources = {Path(__file__), Path(__file__).with_name("test_reduce.py"), Path(p.__file__), Path(actual.__file__),
        Path(switching.__file__), Path(ledger.__file__), Path(policy.__file__), Path(p.switching.__file__),
        Path(p.switching.actual.__file__), Path(p.switching.actual.original.__file__),
        Path(p.switching.recipe.__file__), Path(p.switching.recipe.contract.__file__),
        Path(sys.modules[actual.memory.__module__].__file__), Path(sys.modules[verify.__module__].__file__)}
    sources.update(Path(path) for path in extra_sources)
    source_rows, input_hashes, roots = [], {}, []
    for index, original in enumerate(sorted(sources)):
        target = args.out / "executed_source" / f"{index:02d}_{original.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        before = digest(original)
        shutil.copyfile(original, target)
        require(digest(target) == before == digest(original), "reader source changed during capture")
        source_rows.append(dict(original=str(original), file=str(target.relative_to(args.out)), sha256=before))
    try:
        input_hashes[str(args.experiment.resolve())] = digest(args.experiment)
        experiment = read(args.experiment)
        p.validate_experiment(experiment, files=False)
        for row in experiment["scopes"].values():
            input_hashes[row["path"]] = digest(row["path"])
        for entry in experiment["entries"][:ORDER.index(args.through) + 1]:
            root, guard = Path(entry["out"]), Path(entry["guard"])
            roots.append(root)
            input_hashes[str(root / "manifest.json")] = digest(root / "manifest.json")
            input_hashes[str(guard)] = digest(guard)
            status = read(guard)
            for name in ("census_file", "log_file"):
                extra = guard.parent / status[name]
                require(extra.resolve().is_relative_to(guard.parent.resolve()), "guard sidecar escapes")
                input_hashes[str(extra)] = digest(extra)
        result = evaluate(experiment, through=args.through)
    except Exception as exc:
        failed = Checks()
        failed("reader_failed_closed", lambda: require(False, repr(exc)))
        result = outcome(failed, through=args.through)
    source_ok = all(digest(row["original"]) == row["sha256"] for row in source_rows)
    input_ok = all(Path(path).is_file() and digest(path) == value for path, value in input_hashes.items())
    try:
        for root in roots:
            verify(root)
    except Exception:
        input_ok = False
    result["checks"].append(dict(name="reader_source_and_input_boundaries", passed=source_ok and input_ok,
        status="PASS" if source_ok and input_ok else "FAIL",
        detail=dict(reader_source_unchanged=source_ok, sealed_inputs_unchanged=input_ok)))
    result["qualified"] &= source_ok and input_ok
    result["experiment_complete"] &= result["qualified"]
    if not result["qualified"]:
        result["qualified_roles"] = []
    write_json(args.out / "source_manifest.json", dict(files=source_rows, invocation=sys.argv))
    write_json(args.out / "inputs.json", input_hashes)
    write_json(args.out / "reduction.json", result)
    seal(args.out)
    print(json.dumps(dict(qualified=result["qualified"], through=args.through, checks=len(result["checks"]),
        failures=[row for row in result["checks"] if not row["passed"]])))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
