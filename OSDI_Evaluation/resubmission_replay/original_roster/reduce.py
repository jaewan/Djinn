"""Independent bounded synthetic-family G50 reader, never a performance gate.

No acquisition or Djinn runtime module is imported. The prospective geometry is
architecture-specific; the old GPT2 vocabulary, ties, buffers and KV formula are
not applicable. P128 public GPU and original checkpoints remain unevaluated.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, verify, write_json
from OSDI_Evaluation.resubmission_replay.original_roster import protocol as p
from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger
from OSDI_Evaluation.resubmission_replay.switching_policy.policy import audit_lru_history, validate_completed_request

SCHEMA = "r9ah-original-roster-functional-reduction/1"
SCOPE_SCHEMA = "r9ah-synthetic-public-switching/1"
COPY_KEYS = tuple(f"{kind}_{direction}_bytes" for kind in ("weight", "buffer") for direction in ("h2d", "d2h"))
CUDA_KEYS = ("cuda_allocated_bytes", "cuda_reserved_bytes", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    def unique(rows):
        result = dict(rows)
        require(len(result) == len(rows), "duplicate JSON key")
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def integer(value, *, minimum=0):
    return type(value) is int and value >= minimum


def named(rows, field="name"):
    require(isinstance(rows, list), "missing inventory list")
    result = {row[field]: row for row in rows}
    require(len(result) == len(rows), "duplicate inventory member")
    return result


def buffers(key):
    return {name: {"shape": shape, "dtype": "torch.float16" if name.endswith(("cos_cached", "sin_cached")) else "torch.float32",
        "bytes": math.prod(shape) * (2 if name.endswith(("cos_cached", "sin_cached")) else 4), "persistent": False}
        for name, shape in p.buffer_shapes(key, tiny=True).items()}


def validate_scope(spec, *, files=False):
    expected = {"schema": SCOPE_SCHEMA, "profile": "small_shared_functional", "generated_tokens": 50,
        "batch": 1, "dtype": "float16", "attention": "eager", "trace": list(p.TRACE),
        "stop_on_eos": False, "do_sample": False, "gpu_weight_budget_bytes": 320 * 1024,
        "ring_capacity_bytes": 320 * 1024, "host_budget_bytes": 8 * 1024**3,
        "device_limit_bytes": 4 * 1024**3, "device_headroom_bytes": 4 * 1024**3,
        "deadline_s": 300, "logits_shape": [1, 1, 128], "atol": 0., "rtol": 0.,
        "timing_comparison": False, "original_model_qualified": False, "upstream_revision_recovered": False}
    require(all(spec.get(k) == v and type(spec.get(k)) is type(v) for k, v in expected.items()), "scope/profile differs")
    require(set(spec["models"]) == set(p.KEYS), "complete named synthetic roster required")
    require(spec["ports"] == dict(control=16970, data=16971, client_control=16972, client_data=16973, observer=16974), "port profile differs")
    env = spec["worker_environment"]
    require(env["GENIE_VMU_TEXT_CAP_GB"] == "0.125" and env["GENIE_VMU_RING_THRESHOLD"] == "0"
        and float(env["GENIE_VMU_RING_BUFFER_GB"]) * 1024**3 == 320 * 1024
        and env["DJINN_ENABLE_RING_TURNOVER"] == "1" and env["DJINN_RING_REQUIRE_VMU"] == "1"
        and env["DJINN_RING_RESIDENT_ALIASES"] == "separate" and env["DJINN_RING_RESIDENCY_POLICY"] == "registration",
        "prospective ring/turnover environment differs")
    for key, model in spec["models"].items():
        require(model["model_id"] == f"djinn-fixtures/r9ah-{key}"
            and model["identity_kind"] == "synthetic_content_address_not_upstream_git_revision", "not honest synthetic identity")
        require(model["input_ids"] == p.ids(23) and all(type(x) is int for x in model["input_ids"]), "input vector differs")
        weight = 2 * sum(math.prod(shape) for shape in p.parameter_shapes(key, tiny=True).values())
        require(model["expected_weight_bytes"] == model["expected_ring_bytes"] == weight
            and model["expected_aux_bytes"] == sum(v["bytes"] for v in buffers(key).values()), "named-family physical geometry differs")
        members = model["checkpoint_manifest"]
        require(set(members) == {"config.json", "generation_config.json", "model.safetensors"}, "checkpoint file set differs")
        require(all(integer(row["size"], minimum=1) and re.fullmatch("[0-9a-f]{64}", row["sha256"])
                    for row in members.values()), "invalid checkpoint manifest")
        require(model["revision"] == p.fingerprint({"identity_kind": "generated-manifest-SHA256-prefix40",
            "model": model["model_id"], "files": members})[:40], "synthetic content address differs")
        root = Path(model["snapshot"])
        require(root.is_absolute() and root.name == model["revision"] and root.parent.name == "snapshots"
            and root.parent.parent.name == "models--" + model["model_id"].replace("/", "--"), "snapshot/cache identity differs")
        if files:
            for name, entry in members.items():
                path = root / name
                require(path.is_file() and path.stat().st_size == entry["size"] and digest(path) == entry["sha256"], "checkpoint changed")
            cfg = read(root / "config.json")
            require(all(cfg.get(k) == v for k, v in p.config_values(key, tiny=True).items()), "loaded architecture config differs")
    require(env["DJINN_RING_TURNOVER_ALLOWED_MODELS"].split(",") == [spec["models"][k]["model_id"] for k in p.KEYS], "turnover roster differs")
    return spec


def memory(row, spec, *, gpu=False):
    require(all(integer(row[k], minimum=1) and row[k] <= spec["host_budget_bytes"] for k in ("rss_bytes", "peak_rss_bytes")), "unknown/excess per-process host memory")
    require(row["rss_bytes"] <= row["peak_rss_bytes"], "RSS exceeds process HWM")
    if gpu:
        require(all(integer(row[k]) and row[k] <= spec["device_limit_bytes"] for k in CUDA_KEYS), "unknown/excess CUDA counters")
        require(row["cuda_allocated_bytes"] <= row["cuda_reserved_bytes"]
            and row["cuda_allocated_bytes"] <= row["cuda_peak_allocated_bytes"]
            and row["cuda_reserved_bytes"] <= row["cuda_peak_reserved_bytes"], "CUDA counters contradict")


def tokens(ids):
    require(isinstance(ids, list) and len(ids) == 50 and all(type(x) is int and 0 <= x < 128 for x in ids), "not complete valid G50 IDs")


def tensor(value):
    import torch
    require(torch.is_tensor(value) and value.device.type == "cpu" and value.dtype == torch.float32
        and list(value.shape) == [1, 1, 128] and bool(torch.isfinite(value).all()), "missing full finite FP32 endpoint")
    return value


def equal(left, right):
    import torch
    require(torch.equal(tensor(left), tensor(right)), "full final logits differ")


def load_output(directory, name):
    import torch
    root, name = Path(directory).resolve(), Path(name)
    require(not name.is_absolute() and (root / name).resolve().is_relative_to(root), "escaping output artifact")
    return tensor(torch.load(root / name, map_location="cpu", weights_only=True))


def baseline_inventory(rows, active, spec):
    require(set(rows) == set(spec["models"]), "baseline inventory roster incomplete")
    identities = []
    for key, inv in rows.items():
        shapes, aux = p.parameter_shapes(key, tiny=True), buffers(key)
        require(inv["resident"] is (key in active), "baseline resident state differs")
        require(inv["weight_storage_bytes"] == spec["models"][key]["expected_weight_bytes"]
            and inv["auxiliary_buffer_storage_bytes"] == spec["models"][key]["expected_aux_bytes"], "baseline physical footprint differs")
        bindings = named(inv["bindings"])
        require(set(bindings) == set(shapes) | set(aux), "baseline member coverage differs")
        host, device = named(inv["authoritative_host"], "storage_group"), named(inv["device_copy_storage"], "storage_group")
        require(set(host) == {r["storage_group"] for r in bindings.values()} and host, "missing authoritative backing")
        require(set(device) == (set(host) if key in active else set()), "unexpected/missing GPU copies")
        kinds = {}
        for name, row in bindings.items():
            expected = {"shape": shapes[name], "dtype": "torch.float16", "bytes": 2 * math.prod(shapes[name])} if name in shapes else aux[name]
            require(row["shape"] == expected["shape"] and row["dtype"] == expected["dtype"]
                and row["logical_bytes"] == expected["bytes"] and row["kind"] == ("weight" if name in shapes else "buffer"), "baseline tensor geometry differs")
            group = row["storage_group"]
            require(group not in kinds, "unrelated unaliased fixture members share storage")
            kinds[group] = row["kind"]
            target = (device if key in active else host)[group]
            require(row["storage_id"] == target["storage_id"] and row["device"] == target["device"], "baseline binding not in own physical storage")
            require(row["device"].startswith("cuda") if key in active else row["device"] == "cpu", "stale baseline device binding")
            stride = row["stride"]
            require(len(stride) == len(row["shape"]) and all(integer(x) for x in stride) and integer(row["storage_offset"]), "invalid baseline view")
            span = row["storage_offset"] + 1 + sum((n - 1) * s for n, s in zip(row["shape"], stride))
            require(span * (2 if row["dtype"] == "torch.float16" else 4) <= target["bytes"], "view escapes storage")
        for group, row in host.items():
            require(row["device"] == "cpu" and row["pinned"] is True and integer(row["bytes"], minimum=1), "unpinned host image")
            if group in device:
                require(device[group]["device"].startswith("cuda") and device[group]["bytes"] == row["bytes"], "device copy geometry differs")
        for kind, field in (("weight", "expected_weight_bytes"), ("buffer", "expected_aux_bytes")):
            require(sum(row["bytes"] for g, row in host.items() if kinds[g] == kind) == spec["models"][key][field], "host physical bytes mismatch")
        identities.extend(row["storage_id"] for row in list(host.values()) + list(device.values()))
    require(len(identities) == len(set(identities)), "physical storage aliases another model/group/tier")


def public_inventory(obs, active, spec, fingerprints, instances, *, present=None, cold_registered=()):
    present = set(spec["models"]) if present is None else set(present)
    require(set(active) <= present, "resident model not loaded")
    require(set(obs["models"]) == {fingerprints[k] for k in present}, "public model coverage differs")
    require(set(obs["registrations"]) == set(obs["cached_fingerprints"]) == {fingerprints[k] for k in active}, "cache/ring/LRU disagree")
    require(set(obs["retired_fingerprints"]) == {fingerprints[k] for k in present - set(active)}, "retired cache differs")
    require(obs["ring_capacity_bytes"] == spec["ring_capacity_bytes"] and obs["text_capacity_bytes"] == 128 * 1024**2
        and obs["ring_backing"] == "vmu_text_tail", "physical Text/ring profile differs")
    memory(obs["memory"], spec)
    memory({**obs["memory"], **{k: obs[k] for k in CUDA_KEYS}}, spec, gpu=True)
    ranges = []
    for key in present:
        model, fp = spec["models"][key], fingerprints[key]
        row, resident = obs["models"][fp], key in active
        require(row["name"] == model["model_id"] and row["revision"] == model["revision"]
            and row["attention"] == "eager" and row["instance"] == instances[key], "worker model replaced or identity/attention differs")
        require(row["retired_marker"] is (not resident), "retirement fence differs")
        params, aux = named(row["parameters"]), named(row["buffers"])
        shapes, expected_aux = p.parameter_shapes(key, tiny=True), buffers(key)
        require(set(params) == set(shapes) and set(aux) == set(expected_aux), "public parameter/buffer coverage differs")
        if resident:
            reg = obs["registrations"][fp]
            left, right = reg["allocation_start"], reg["allocation_end"]
            require(integer(left) and integer(right, minimum=1) and left % 16 == 0 and 0 <= left < right <= spec["ring_capacity_bytes"], "invalid ring range")
            require(right - left == reg["aligned_footprint_bytes"] == reg["resident_bytes"] == model["expected_ring_bytes"]
                and reg["streamed_bytes"] == reg["streaming_slot_count"] == 0, "unexpected streamed/placement geometry")
            spans = sorted(reg["allocation_intervals"])
            require(spans and spans[0][0] == left and spans[-1][1] == right and all(a < b for a, b in spans)
                and all(a[1] == b[0] for a, b in zip(spans, spans[1:])), "registration does not cover complete own range")
            ranges.append((left, right))
        physical = []
        for name, part in params.items():
            require(part["shape"] == shapes[name] and part["dtype"] == "torch.float16" and part["bytes"] == 2 * math.prod(shapes[name]), "public parameter geometry differs")
            require(part["ring_bound"] is resident, "public binding/placement disagree")
            if resident:
                start = part["pointer"] - obs["ring_base_pointer"]
                require(part["device"].startswith("cuda") and part["storage"] == obs["ring_storage"]
                    and left <= start < start + part["bytes"] <= right, "parameter escapes OWN ring interval")
                physical.append((start, start + part["bytes"]))
            else:
                require(part["device"] == "cpu" and part["pinned"] is True, "retired parameter not pinned CPU")
        physical.sort()
        require(all(a[1] <= b[0] for a, b in zip(physical, physical[1:])), "unrelated untied parameters overlap")
        for name, part in aux.items():
            require(all(part[k] == expected_aux[name][k] for k in ("shape", "dtype", "bytes", "persistent")), "public rotary buffer geometry differs")
            # Registration installs only persistent weights into the ring.
            # These named nonpersistent buffers remain CPU until reactivation/
            # execution. This exception is only the observed cold setup stage.
            require(part["device"].startswith("cuda") if resident and key not in cold_registered else part["device"] == "cpu", "public buffer residency differs")
    ranges.sort()
    require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "simultaneously resident models overlap")
    require(obs["kv_sessions"] == [] and obs["live_state_entries"] == 0, "live session tensor state remains")
    for lease in obs["sessions"].values():
        require(lease["state"] == "cleaned" and lease["reference_count"] == {} and lease["refs"] == 0
            and lease["cleanup_in_progress"] is False, "live session resources remain")


def generation(row, target, *, public):
    g = row["generation"] if public else row
    tokens(row["generated_ids"])
    require(row["generated_ids"] == target["generated_ids"], "generated sequence differs")
    require(g["generated_token_count"] == g["requested_new_tokens"] == 50 and g["stop_on_eos"] is False
        and g["stop_reason"] == "max_new_tokens" and g["eos_token_ids"] == target["eos_token_ids"], "generation contract differs")
    pos = next((i for i, value in enumerate(row["generated_ids"]) if value in g["eos_token_ids"]), None)
    require(g["eos_position"] == pos, "EOS observation differs")
    if public:
        require(g["contract"] == "generation/1" and g["generated_ids"] == row["generated_ids"]
            and g["pending_suffix"] == row["generated_ids"][-1:] and g["cached_generated_tokens"] == 49, "public generation/cache contract differs")


def transfers(row, *, public):
    totals = dict.fromkeys(COPY_KEYS, 0)
    if public:
        before, after = row["before"], row["after"]
        require(before["copy_count"] == len(before["copy_events"]) and after["copy_count"] == len(after["copy_events"])
            and after["copy_events"][:before["copy_count"]] == before["copy_events"], "copy history rewritten/count differs")
        events = after["copy_events"][before["copy_count"]:]
        ops = [op for op in row["operations"] if op["kind"] in {"h2d", "d2h"}]
        require(len(ops) == len(events), "copy operations missing/extra")
        for event, op in zip(events, ops):
            require((op["kind"], op["tensor_role"], op["bytes"], op["start_ns"], op["end_ns"]) ==
                (event["direction"], event["role"], event["bytes"], event["start_ns"], event["end_ns"]), "copy timeline contradicts events")
    else:
        events = row["transfers"]
    for event in events:
        kind = event["role"] if public else event["kind"]
        direction = event["direction"] if public else "h2d"
        key = kind + "_" + direction + "_bytes"
        require(key in totals and integer(event["bytes"], minimum=1), "unknown copy/bytes")
        require(row["request_start_ns"] <= event["start_ns"] < event["end_ns"] <= row["output_received_ns"], "copy outside request")
        source, dest = event["source_device"], event["target_device"] if public else event["destination_device"]
        require((source == "cpu" and dest.startswith("cuda")) if direction == "h2d" else
                (source.startswith("cuda") and dest == "cpu"), "copy direction contradicts devices")
        totals[key] += event["bytes"]
    require(all(row[k] == value for k, value in totals.items()), "copy scalar/event disagreement")
    if public:
        require(row["copy_bytes"] == totals and all(after["copy_totals"][k] - before["copy_totals"][k] == v for k, v in totals.items()), "copy prefix totals differ")
    return totals


def no_kv(value):
    if isinstance(value, dict):
        require(not ({"past_key_values", "past_key_value", "pkv", "kv_cache", "kv_tensors"} & set(value)), "KV leaked into response")
        for item in value.values(): no_kv(item)
    elif isinstance(value, list):
        for item in value: no_kv(item)


def audit(spec, native, baseline, public, worker, load):
    """Full raw-record gates; injected loaders allow cheap non-seal mutations."""
    checks, refs, histories = [], {}, {}
    def check(name, fn):
        try:
            detail = fn()
            checks.append({"name": name, "passed": True, "detail": detail})
            return detail
        except Exception as exc:
            checks.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
    check("prospective_scope", lambda: p.fingerprint(validate_scope(spec)))
    def reference():
        require(native["completed"] is True and set(native["models"]) == set(p.KEYS), "native roster incomplete")
        for key, identity in spec["models"].items():
            model = native["models"][key]
            require(all(model[k] == v for k, v in identity.items()) and model["dtype"] == "torch.float16", "native identity/input/geometry differs")
            tokens(model["generated_ids"])
            require(model["generated_ids"] == model["repeat_ids"] and len(model["outputs"]) == 2, "native repeats differ")
            refs[key] = tensor(load("reference", model["logits_file"]))
            equal(refs[key], load("reference", model["repeat_logits_file"]))
            for output in model["outputs"]:
                require(output["generated_ids"] == model["generated_ids"], "native redundant IDs differ")
                equal(refs[key], load("reference", output["final_logits"]))
            memory(model["resources"], spec, gpu=True)
        import torch
        require(all(not torch.equal(a, b) for i, a in enumerate(refs.values()) for b in list(refs.values())[i + 1:]), "oracle does not distinguish families")
        return {"families": 3, "repeats_per_family": 2, "full_logits_shape": [1, 1, 128], "actual_generated_tokens": 50}
    check("native_full_output_oracle", reference)
    fingerprints = public.get("fingerprints", {})
    instances = {k: public.get("warm_start", {}).get("models", {}).get(fp, {}).get("instance") for k, fp in fingerprints.items()}
    owners = [f"r9ab-{i:03d}-{key}" for i, key in enumerate(spec["trace"])]
    for arm_name, arm, placement, size_field in (("baseline", baseline, "packed", "expected_weight_bytes"), ("public", public, "contiguous", "expected_ring_bytes")):
        sizes = {k: m[size_field] for k, m in spec["models"].items()}
        def history(arm=arm, sizes=sizes, placement=placement):
            require(arm["completed"] is True and arm["setup_start_ns"] < arm["setup_finished_ns"], "arm incomplete/setup invalid")
            require(all(a["service_cycle_end_ns"] <= b["request_start_ns"] for a, b in zip(arm["requests"], arm["requests"][1:])), "overlapping sequential requests")
            return audit_lru_history(spec["trace"], sizes, spec["gpu_weight_budget_bytes"], arm["requests"], placement)
        histories[arm_name] = check(arm_name + ".independent_lru", history)
        for index, row in enumerate(arm.get("requests", [])):
            def request(index=index, row=row, arm_name=arm_name, arm=arm, sizes=sizes):
                key = spec["trace"][index]
                target = native["models"][key]
                require(row["ordinal"] == index and row["model"] == key and row["setup_finished_ns"] == arm["setup_finished_ns"], "request identity/order/setup differs")
                validate_completed_request(row, {"model": key, "revision": target["revision"], "input_ids": target["input_ids"], "generated_ids": target["generated_ids"]})
                generation(row, target, public=arm_name == "public")
                equal(load(arm_name, row["logits_file"]), refs[key])
                copy = transfers(row, public=arm_name == "public")
                for kind, field in (("weight", "expected_weight_bytes"), ("buffer", "expected_aux_bytes")):
                    require(copy[kind + "_h2d_bytes"] == (0 if row["hit"] else spec["models"][key][field]), "H2D differs from required unique model storage")
                    expected = sum(spec["models"][victim][field] for victim in row["evicted"]) if arm_name == "public" else 0
                    require(copy[kind + "_d2h_bytes"] == expected, "D2H differs from actual retirement policy")
                if arm_name == "baseline":
                    baseline_inventory(row["inventories"], row["resident_lru_order"], spec)
                    cleanup = row["session_cleanup"]
                    require(integer(cleanup["observed_tensor_objects_before_close"], minimum=1)
                        and cleanup["tensor_objects_still_alive_after_close"] == 0
                        and all(cleanup[k] is True for k in ("ids_is_none", "logits_is_none", "cache_is_none")), "baseline session not freed")
                    memory(row["resources"], spec, gpu=True)
                else:
                    wire, owner = row["complete_decoded_response"], owners[index]
                    require(wire["message_type"] == 6 and wire["status"] == "success" and wire["metrics"] == row["metrics"]
                        and wire["metrics"]["generation"] == row["generation"], "wire/result contradiction")
                    no_kv(wire)
                    require(wire["result"]["shape"] == [1, 1, 128] and wire["result"]["dtype"] == "torch.float32", "wrong named-family raw wire dtype/shape")
                    equal(load("public", wire["result"]["tensor_file"]), refs[key])
                    require(row["owner"] == row["returned_session_id"] == row["hints"]["session_id"] == wire["metrics"]["session_id"] == row["close"]["session_id"] == owner, "owner mismatch")
                    require(row["close"]["status"] == "success" and row["close_success"] is True, "close refused")
                    cfg, closed = p.config_values(key, tiny=True), row["close"]["closed"]
                    kv = 72 * 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * (cfg["hidden_size"] // cfg["num_attention_heads"]) * 2
                    require(closed["kv_bytes"] == kv and all(closed[k] == 0 for k in ("persistent_states", "pending_refs", "pending_executions_cancelled")), "GQA/cache boundary/close differs")
                    public_inventory(row["before"], [] if index == 0 else arm["requests"][index - 1]["resident_lru_order"], spec, fingerprints, instances)
                    public_inventory(row["after"], row["resident_lru_order"], spec, fingerprints, instances)
                    require(row["fingerprint"] == fingerprints[key] and row["after"]["registrations"][fingerprints[key]]["allocation_start"] == row["offset"], "actual ring offset differs")
                    require(row["before"]["forward_count"] == index and row["after"]["forward_count"] == index + 1, "missing/extra worker execute")
                    for observation in (row["before"], row["after"]):
                        require(observation["loads"] == public["warm_start"]["loads"] and
                            (observation["worker_pid"], observation["worker_start_ticks"]) ==
                            (public["warm_start"]["worker_pid"], public["warm_start"]["worker_start_ticks"]), "worker restarted/model reloaded")
                    require(row["before"]["monotonic_ns"] <= row["request_start_ns"] and row["after"]["monotonic_ns"] >= row["service_cycle_end_ns"], "observer intrudes into response")
                    event = worker["forwards"][index]
                    require(event["owner"] == owner and event["name"] == spec["models"][key]["model_id"]
                        and event["instance"] == instances[key] and event["success"] is True
                        and row["request_start_ns"] <= event["start_ns"] < event["end_ns"] <= row["output_received_ns"], "actual worker execution differs")
                return {"model": key, "hit": row["hit"], "copies_python_api_proxy": copy}
            check(f"{arm_name}.request_{index:03d}", request)
    def boundaries():
        require(baseline["spec"] == spec and baseline["initial_resident_models"] == [] and baseline["immutable_host_images_unchanged"] is True, "baseline start/immutability differs")
        require([r["model"] for r in baseline["setup"]] == list(p.KEYS), "baseline setup roster differs")
        for row in baseline["setup"]:
            memory(row["memory"], spec)
            require(row["start_ns"] < row["loaded_ns"] < row["pinned_ns"] <= baseline["setup_finished_ns"], "baseline setup clocks differ")
        require(baseline["final"]["resident_models"] == [], "baseline final resident model")
        baseline_inventory(baseline["final"]["inventories"], [], spec)
        memory(baseline["final"]["resources"], spec, gpu=True)
        require(public["schema"] == SCOPE_SCHEMA and public["client_visible_gpus"] == 0 and public["client_cuda_initialized"] is False, "public profile/GPU-free client differs")
        memory(public["client_memory"], spec)
        require(set(fingerprints) == set(p.KEYS) and len(set(fingerprints.values())) == 3 and all(integer(x, minimum=1) for x in instances.values()), "missing/aliased model fingerprints")
        require(public["observed_footprint_bytes"] == {k: m["expected_ring_bytes"] for k, m in spec["models"].items()}, "cold ring geometry differs")
        require([r["model"] for r in public["setup"]] == list(p.KEYS), "public setup roster differs")
        seen = set()
        for row in public["setup"]:
            require(row["before"]["registrations"] == row["after"]["registrations"] == {}, "setup retirement incomplete")
            seen.add(row["model"])
            public_inventory(row["registered"], [row["model"]], spec, fingerprints, instances, present=seen, cold_registered=[row["model"]])
            public_inventory(row["after"], [], spec, fingerprints, instances, present=seen)
        public_inventory(public["warm_start"], [], spec, fingerprints, instances)
        public_inventory(public["final"], [], spec, fingerprints, instances)
        require(public["final"]["loads"] == worker["loads"] == public["warm_start"]["loads"] and len(worker["loads"]) == 3, "checkpoint loads differ")
        require([r["owner"] for r in public["requests"]] == owners and [r["owner"] for r in worker["forwards"]] == owners
            and set(public["final"]["sessions"]) == set(owners) and public["final"]["forward_count"] == len(owners), "exact request/owner/forward closure differs")
        for key, event in zip(p.KEYS, worker["loads"]):
            require(event["name"] == spec["models"][key]["model_id"] and event["revision"] == spec["models"][key]["revision"]
                and event["instance"] == instances[key] and public["setup_start_ns"] <= event["start_ns"] < event["end_ns"] <= public["setup_finished_ns"], "actual cold load identity/boundary differs")
        expected = [r["retirement"] for r in public["setup"]] + [op for r in public["requests"] for op in r["operations"] if op["kind"] in {"retire", "reactivate"}] + public["final_retirements"]
        require(len(expected) == len(worker["lifecycle"]), "lifecycle event missing/extra")
        for op, event in zip(expected, worker["lifecycle"]):
            require(event["action"] == op["kind"] and event["fingerprint"] == fingerprints[op["model"]]
                and event["success"] is True and op["wire_message_type"] == 5 and op["response"]["status"] == "success"
                and op["start_ns"] <= event["start_ns"] < event["end_ns"] <= op["end_ns"], "wire/worker lifecycle contradiction")
        return {"worker_execute_calls": len(owners), "prepared_host_models": 3, "empty_initial_final_residency": True}
    check("setup_ownership_lifetime_and_actual_call_ledger", boundaries)
    passed = bool(checks) and all(row["passed"] for row in checks)
    return {"schema": SCHEMA, "qualified": passed, "checks": checks,
        "synthetic_g50_qualified": passed, "original_model_qualified": False, "public_p128_gpu_qualified": False,
        "performance_comparison": False, "policy_histories": histories if passed else {},
        "scope": "One synthetic Llama/Mistral/Phi G50 shared-GPU functional history. Python copy calls are not hardware DMA; native worker and public wire timing are not compared."}


def seal_source(path, role):
    manifest = verify(path)
    sources = read(path / "source_manifest.json")["files"]
    names = [row["file"] for row in sources]
    require(sources and len(names) == len(set(names)), "duplicate/missing source rows")
    boundary, status = read(path / "source_boundary.json"), read(path / "status.json")
    require(boundary == {"changed_sources": [], "unchanged": True} and status["role"] == role
        and all(status[k] is True for k in ("completed", "source_unchanged", "checkpoint_unchanged")), "failed/incomplete/source-drift capture")
    require(status["environment"]["torch"] == p.PINNED_TORCH and status["environment"]["transformers"] == p.PINNED_TRANSFORMERS, "wrong environment")
    for row in sources:
        require(row["file"] in {r["file"] for r in manifest["files"]} and digest(path / row["file"]) == row["sha256"]
            and digest(row["original"]) == row["sha256"], "source copy/current frozen boundary hash mismatch")
    required = {"executed_source/OSDI_Evaluation/resubmission_replay/" + name for name in (
        "original_roster/service.py", "original_roster/guard.py", "original_roster/protocol.py", "original_roster/prepare.py",
        "switching_compare/baseline.py", "switching_compare/public.py", "switching_policy/policy.py", "switching_pilot/ledger.py", "switching_pilot/pilot.py")}
    require(required <= set(names) and len([n for n in names if n.startswith("executed_source/djinn/") and n.endswith(".py")]) >= 287, "required executed source inventory missing")
    return {"manifest_sha256": digest(path / "manifest.json"), "files": len(manifest["files"]), "sources": len(sources)}


def guard_check(path, capture, spec, role):
    status = read(path)
    require(status["role"] == role and status["scope_sha256"] == p.fingerprint(spec)
        and status["shared_functional_only"] is True and status["returncode"] == 0 and status["failure"] is None, "guard failed or scope/role differs")
    require(read(status["scope_path"]) == spec, "guard scope file differs")
    command = status["command"]
    require(len(command) == 10 and command[1:5] == ["-B", "-m", "OSDI_Evaluation.resubmission_replay.original_roster.service", role]
        and command[5:] == ["--out", str(capture), "--protocol", status["scope_path"], "--i-have-gpu-approval"], "guard command/capture differs")
    cleanup = status["cleanup"]
    require(cleanup["cleanup_complete"] is True and cleanup["active_remaining"] == [] and cleanup["observation_error"] is None
        and integer(cleanup["created_pgid"], minimum=1) and all(x in {9, 15} for x in cleanup["signals"]), "owned-group cleanup incomplete")
    require(status["final_groups"]["own"] == [] and status["final_groups"]["own_gpu_bytes"] == 0, "owned GPU context survived")
    first, final = status["initial"], status["final"]
    require(first["uuid"] == final["uuid"] and first["free_bytes"] >= 8 * 1024**3 and final["free_bytes"] >= 4 * 1024**3, "device/headroom boundary differs")
    census_path = Path(str(path).removesuffix(".status.json") + ".census.jsonl")
    observations = [json.loads(line) for line in census_path.read_text().splitlines()]
    require(observations, "missing shared GPU census")
    for row in observations:
        require(row["uuid"] == first["uuid"] and row["free_bytes"] >= 4 * 1024**3
            and row["own_gpu_bytes"] == sum(v["memory_bytes"] for v in row["own"]) <= 4 * 1024**3, "sampled shared limits exceeded")
        require({v["pid"] for v in row["own"]}.isdisjoint(v["pid"] for v in row["peers"]), "peer/owned census overlaps")
    return {"status_sha256": digest(path), "census_sha256": digest(census_path), "samples": len(observations),
        "sampled_not_reserved": True, "peer_processes_initial": len(first["processes"]), "peer_processes_final": len(status["final_groups"]["peers"])}


def evaluate(reference, baseline, public, *, guard_paths):
    paths = {k: Path(v).resolve() for k, v in (("reference", reference), ("baseline", baseline), ("public", public))}
    extra = []
    try:
        spec = validate_scope(read(paths["reference"] / "protocol.json"), files=True)
        for role, root in paths.items():
            require(read(root / "protocol.json") == spec, "arm scopes differ")
            detail = seal_source(root, role)
            detail["guard"] = guard_check(Path(guard_paths[role]), root, spec, role)
            extra.append({"name": role + ".source_seal_guard", "passed": True, "detail": detail})
        root = paths["public"]
        artifact, sender = read(root / "copy_ledger.json"), read(root / "observer_delta_sender.json")
        worker = read(root / "worker_trace.json")
        decoded = ledger.resolver(artifact)(read(root / "result.json"))
        require(artifact["events"] == worker["copies"] and sender["listener_restored"] is True
            and sender["sha256"] == artifact["sha256"] and sender["worker"] == artifact["worker"]
            and sender["frames"] == artifact["frames"] and sender["transmitted_copy_events"] == artifact["transmitted_copy_events"] == len(worker["copies"])
            and sender["final_count"] == len(worker["copies"]) and artifact["worker"] == [decoded["final"]["worker_pid"], decoded["final"]["worker_start_ticks"]], "worker/sender/receiver ledgers differ")
        tail = read(root / "client_tail.json")
        memory(tail["memory"], spec)
        require(tail["failure"] is None and tail["monotonic_ns"] > decoded["final"]["monotonic_ns"], "client serialization failure/unknown tail")
        extra.append({"name": "lossless_copy_ledger_and_client_tail", "passed": True, "detail": {"events": len(worker["copies"]), "frames": artifact["frames"]}})
        result = audit(spec, read(paths["reference"] / "reference.json"), read(paths["baseline"] / "result.json"), decoded, worker,
            lambda role, name: load_output(paths[role], name))
    except Exception as exc:
        result = {"schema": SCHEMA, "qualified": False, "synthetic_g50_qualified": False,
            "original_model_qualified": False, "public_p128_gpu_qualified": False, "performance_comparison": False,
            "policy_histories": {}, "checks": [{"name": "capture_inputs", "passed": False, "detail": repr(exc)}]}
    result["checks"] = extra + result["checks"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "baseline", "public", "reference-guard", "baseline-guard", "public-guard", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.dont_write_bytecode, "reader requires CUDA hidden and Python -B")
    paths = {k: getattr(args, k).resolve() for k in ("reference", "baseline", "public")}
    guards = {k: getattr(args, k + "_guard").resolve() for k in paths}
    args.out.mkdir(parents=True, exist_ok=False)
    source_paths = [Path(__file__), Path(__file__).with_name("test_reduce.py"), Path(p.__file__), Path(ledger.__file__),
        Path(sys.modules[audit_lru_history.__module__].__file__), Path(sys.modules[verify.__module__].__file__)]
    source_rows = []
    for index, path in enumerate(source_paths):
        target = args.out / "executed_source" / f"{index:02d}_{path.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        before = digest(path)
        shutil.copyfile(path, target)
        require(digest(target) == before, "reader source changed during copy")
        source_rows.append({"original": str(path), "file": str(target.relative_to(args.out)), "sha256": before})
    inputs = {str(path / "manifest.json"): digest(path / "manifest.json") for path in paths.values()}
    for guard in guards.values():
        inputs[str(guard)] = digest(guard)
        census = Path(str(guard).removesuffix(".status.json") + ".census.jsonl")
        inputs[str(census)] = digest(census)
    result = evaluate(**paths, guard_paths=guards)
    source_ok = all(digest(row["original"]) == row["sha256"] for row in source_rows)
    input_ok = all(digest(path) == value for path, value in inputs.items())
    result["checks"].append({"name": "reader_source_and_input_boundaries", "passed": source_ok and input_ok})
    result["qualified"] = result["synthetic_g50_qualified"] = all(row["passed"] for row in result["checks"])
    if not result["qualified"]: result["policy_histories"] = {}
    write_json(args.out / "source_manifest.json", {"files": source_rows, "invocation": sys.argv})
    write_json(args.out / "source_boundary.json", {"unchanged": source_ok})
    write_json(args.out / "inputs.json", inputs)
    write_json(args.out / "reduction.json", result)
    seal(args.out)
    print(json.dumps({"qualified": result["qualified"], "checks": len(result["checks"]), "failures": [v for v in result["checks"] if not v["passed"]]}))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
