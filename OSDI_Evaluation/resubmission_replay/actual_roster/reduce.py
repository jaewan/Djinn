"""Independent complete-output reader for the actual original-model roster.

Only pure protocol, policy and evidence helpers are imported. No producer,
Djinn runtime or model implementation supplies the expected geometry. Missing
observations are UNEVALUATED, contradictory observations FAIL; neither qualifies.
Python copy events establish API byte accounting, not measured PCIe traffic.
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
from OSDI_Evaluation.resubmission_replay.original_roster import protocol as roster
from OSDI_Evaluation.resubmission_replay.original_roster.reduce import (
    COPY_KEYS, CUDA_KEYS, integer, memory, named, no_kv, read, require, transfers,
)
from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger
from OSDI_Evaluation.resubmission_replay.switching_policy.policy import audit_lru_history, validate_completed_request

SCHEMA = "r9ai-actual-roster-reduction/2"
SCOPE_SCHEMA = "r9ai-actual-roster/2"


def geometry(key, cfg):
    """Independent config equations for the selected three untied architectures.

    All checkpoint weights/persistent buffers must appear in this named census;
    currently these three selected architectures have no persistent buffers.
    The separate nonpersistent rotary census is pinned to Transformers4.44.2.
    Unexpected architectural flags fail closed rather than silently disappearing.
    """
    require(key in roster.KEYS and cfg.get("model_type") == roster.ROSTER[key]["model_type"], "wrong named architecture")
    require(cfg.get("tie_word_embeddings", False) is False, "tied checkpoint needs an explicit alias geometry contract")
    phi = key == "phi2"
    h, width, vocab, layers, heads = (cfg[x] for x in ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers", "num_attention_heads"))
    kvheads = cfg.get("num_key_value_heads", heads)
    require(all(integer(x, minimum=1) for x in (h, width, vocab, layers, heads, kvheads)) and h % heads == 0, "invalid model geometry")
    require(not cfg.get("qk_layernorm", False) and not cfg.get("attention_bias", False)
            and not cfg.get("mlp_bias", False), "unqualified extra bias/norm geometry")
    params = {"model.embed_tokens.weight": [vocab, h], "lm_head.weight": [vocab, h]}
    norm = "final_layernorm" if phi else "norm"
    params[f"model.{norm}.weight"] = [h]
    if phi:
        params[f"model.{norm}.bias"] = [h]
        params["lm_head.bias"] = [vocab]
    kvwidth = kvheads * (h // heads)
    for i in range(layers):
        prefix = f"model.layers.{i}."
        for name, shape in (("q_proj", [h, h]), ("k_proj", [kvwidth, h]),
                            ("v_proj", [kvwidth, h]), ("dense" if phi else "o_proj", [h, h])):
            params[prefix + "self_attn." + name + ".weight"] = shape
            if phi:
                params[prefix + "self_attn." + name + ".bias"] = [shape[0]]
        mlp = (("fc1", [width, h]), ("fc2", [h, width])) if phi else (
            ("gate_proj", [width, h]), ("up_proj", [width, h]), ("down_proj", [h, width]))
        for name, shape in mlp:
            params[prefix + "mlp." + name + ".weight"] = shape
            if phi:
                params[prefix + "mlp." + name + ".bias"] = [shape[0]]
        params[prefix + "input_layernorm.weight"] = [h]
        params[prefix + ("input_layernorm.bias" if phi else "post_attention_layernorm.weight")] = [h]
    rotary = h // heads
    if phi:
        rotary = int(rotary * cfg["partial_rotary_factor"])
    require(rotary > 0 and rotary % 2 == 0, "invalid rotary geometry")
    aux = {f"model.layers.{i}.self_attn.rotary_emb.inv_freq": [rotary // 2] for i in range(layers)}
    if key == "llama7b":
        aux["model.rotary_emb.inv_freq"] = [rotary // 2]
    if phi:
        for i in range(layers):
            for leaf in ("cos_cached", "sin_cached"):
                aux[f"model.layers.{i}.self_attn.rotary_emb.{leaf}"] = [cfg["max_position_embeddings"], rotary]
    weights = {name: {"shape": shape, "dtype": "torch.float16", "bytes": 2 * math.prod(shape),
                      "persistent": True, "kind": "weight"} for name, shape in params.items()}
    buffers = {name: {"shape": shape, "dtype": "torch.float16" if name.endswith(("cos_cached", "sin_cached")) else "torch.float32",
                      "bytes": math.prod(shape) * (2 if name.endswith(("cos_cached", "sin_cached")) else 4),
                      "persistent": False, "kind": "buffer"} for name, shape in aux.items()}
    return {"parameters": weights, "buffers": buffers,
            "weight_bytes": sum(r["bytes"] for r in weights.values()),
            "aux_bytes": sum(r["bytes"] for r in buffers.values()),
            "kv_bytes_per_token": 2 * layers * kvheads * (h // heads) * 2,
            "g50_shape": [1, 1, vocab], "p128_shape": [1, 128, vocab]}


def validate_scope(spec, *, files=False):
    from OSDI_Evaluation.resubmission_replay.actual_roster.protocol import validate_scope as validate_prospective
    validate_prospective(spec, files=files)
    require(spec["schema"] == SCOPE_SCHEMA and spec["profile"] == "actual_roster_a40", "not actual A40 scope")
    require(spec["trace"] == list(roster.TRACE) and set(spec["models"]) == set(roster.KEYS), "not complete predeclared roster")
    require(spec["generated_tokens"] == 50 and spec["batch"] == 1 and spec["dtype"] == "float16"
            and spec["attention"] == "eager" and spec["stop_on_eos"] is False
            and spec["do_sample"] is False, "G50 contract differs")
    require(spec["gpu_weight_budget_bytes"] == 25 * 1024**3 and spec["ring_capacity_bytes"] == spec["gpu_weight_budget_bytes"], "matched25GiB budget differs")
    for key, model in spec["models"].items():
        g = geometry(key, model["config"])
        require(model["model_id"] == roster.ROSTER[key]["model_id"] and re.fullmatch(r"[0-9a-f]{40}", model["revision"]), "actual immutable identity missing")
        require(model["expected_weight_bytes"] == g["weight_bytes"] and model["expected_aux_bytes"] == g["aux_bytes"], "config/declared weight or aux geometry differs")
        require(g["weight_bytes"] <= model["expected_ring_bytes"] <= spec["ring_capacity_bytes"], "unaligned/impossible ring footprint")
        for field, count in (("input_ids", 23), ("forward_input_ids", 128)):
            ids = model[field]
            require(isinstance(ids, list) and len(ids) == count and all(type(x) is int and 0 <= x < model["config"]["vocab_size"] for x in ids), "actual input vector differs")
    return spec


def tensor(value, shape):
    import torch
    require(torch.is_tensor(value) and value.device.type == "cpu" and value.dtype == torch.float32
            and list(value.shape) == list(shape) and bool(torch.isfinite(value).all()), "missing complete finite FP32 endpoint")
    return value


def equal(left, right, shape):
    import torch
    require(torch.equal(tensor(left, shape), tensor(right, shape)), "complete output values differ")


def load_output(directory, name):
    import torch
    root, relative = Path(directory).resolve(), Path(name)
    require(not relative.is_absolute() and (root / relative).resolve().is_relative_to(root), "escaping output artifact")
    return torch.load(root / relative, map_location="cpu", weights_only=True)


def tokens(value, vocab):
    require(isinstance(value, list) and len(value) == 50 and all(type(x) is int and 0 <= x < vocab for x in value), "not complete valid G50 IDs")


def client_memory(row, spec):
    """Client4GiB and aggregate-owned96GiB are independent obligations."""
    memory(row, {**spec, "host_budget_bytes": spec["client_host_limit_bytes"]})


def generation(row, target, *, public):
    g = row["generation"] if public else row
    tokens(row["generated_ids"], target["config"]["vocab_size"])
    require(row["generated_ids"] == target["generated_ids"], "G50 sequence differs")
    require(g["generated_token_count"] == g["requested_new_tokens"] == 50
            and g["stop_on_eos"] is False and g["stop_reason"] == "max_new_tokens"
            and g["eos_token_ids"] == target["eos_token_ids"], "generation/EOS contract differs")
    expected = next((i for i, token in enumerate(row["generated_ids"]) if token in g["eos_token_ids"]), None)
    require(g["eos_position"] == expected, "EOS position differs")
    if public:
        require(g["contract"] == "generation/1" and g["generated_ids"] == row["generated_ids"]
                and g["pending_suffix"] == row["generated_ids"][-1:] and g["cached_generated_tokens"] == 49, "generation pending/cache boundary differs")


def baseline_inventory(rows, active, spec):
    require(set(rows) == set(spec["models"]), "baseline inventory roster incomplete")
    all_storages = []
    for key, inv in rows.items():
        model = spec["models"][key]
        geo = geometry(key, model["config"])
        require(inv["resident"] is (key in active), "baseline residency differs")
        require(inv["weight_storage_bytes"] == geo["weight_bytes"] and inv["auxiliary_buffer_storage_bytes"] == geo["aux_bytes"], "baseline physical bytes differ")
        expected = {**geo["parameters"], **geo["buffers"]}
        bindings = named(inv["bindings"])
        require(set(bindings) == set(expected), "baseline named census differs")
        host, device = named(inv["authoritative_host"], "storage_group"), named(inv["device_copy_storage"], "storage_group")
        require(host and set(host) == {x["storage_group"] for x in bindings.values()}, "missing baseline authoritative storage")
        require(set(device) == (set(host) if key in active else set()), "baseline device copies differ")
        groups = {}
        for name, row in bindings.items():
            value = expected[name]
            require(row["shape"] == value["shape"] and row["dtype"] == value["dtype"]
                    and row["logical_bytes"] == value["bytes"] and row["kind"] == value["kind"], "baseline tensor geometry differs")
            group = row["storage_group"]
            require(group not in groups, "selected untied model unexpectedly aliases storage")
            groups[group] = value["kind"]
            backing = (device if key in active else host)[group]
            require(row["storage_id"] == backing["storage_id"] and row["device"] == backing["device"], "foreign baseline storage")
            stride = row["stride"]
            require(len(stride) == len(row["shape"]) and all(integer(x) for x in stride)
                    and integer(row["storage_offset"]), "invalid baseline view")
            span = row["storage_offset"] + 1 + sum((n - 1) * s for n, s in zip(row["shape"], stride))
            require(span * (2 if row["dtype"] == "torch.float16" else 4) <= backing["bytes"], "view escapes baseline storage")
        for group, value in host.items():
            require(value["device"] == "cpu" and value["pinned"] is True and integer(value["bytes"], minimum=1), "host authority not pinned CPU")
            if group in device:
                require(device[group]["device"].startswith("cuda") and device[group]["bytes"] == value["bytes"], "device copy geometry differs")
        for kind, count in (("weight", geo["weight_bytes"]), ("buffer", geo["aux_bytes"])):
            require(sum(x["bytes"] for group, x in host.items() if groups[group] == kind) == count, "baseline unique physical accounting differs")
        all_storages.extend(x["storage_id"] for x in [*host.values(), *device.values()])
    require(len(all_storages) == len(set(all_storages)), "baseline foreign-model/tier storage alias")


def public_inventory(obs, active, spec, fingerprints, instances, *, present=None, cold_registered=()):
    present = set(spec["models"]) if present is None else set(present)
    active = set(active)
    require(active <= present and set(obs["models"]) == {fingerprints[k] for k in present}, "public model census differs")
    require(set(obs["registrations"]) == set(obs["cached_fingerprints"]) == {fingerprints[k] for k in active}
            and set(obs["retired_fingerprints"]) == {fingerprints[k] for k in present - active}, "ring/cache/retired residency disagree")
    expected_text = spec.get("text_capacity_bytes")
    if expected_text is None:
        expected_text = int(float(spec["worker_environment"]["GENIE_VMU_TEXT_CAP_GB"]) * 1024**3)
    require(obs["ring_capacity_bytes"] == spec["ring_capacity_bytes"] and obs["text_capacity_bytes"] == expected_text
            and obs["ring_backing"] == "vmu_text_tail", "physical Text/ring budget differs")
    memory({**obs["memory"], **{k: obs[k] for k in CUDA_KEYS}}, spec, gpu=True)
    ranges, host_ranges = [], {}
    for key in present:
        identity, fp = spec["models"][key], fingerprints[key]
        g = geometry(key, identity["config"])
        row, resident = obs["models"][fp], key in active
        require(row["name"] == identity["model_id"] and row["revision"] == identity["revision"]
                and row["instance"] == instances[key] and row["attention"] == "eager"
                and row["retired_marker"] is (not resident), "worker identity/instance/retirement differs")
        params, aux = named(row["parameters"]), named(row["buffers"])
        require(set(params) == set(g["parameters"]) and set(aux) == set(g["buffers"]), "public named tensor census differs")
        intervals = []
        if resident:
            reg = obs["registrations"][fp]
            left, right = reg["allocation_start"], reg["allocation_end"]
            require(integer(left) and integer(right, minimum=1) and left % 16 == 0 and left < right <= spec["ring_capacity_bytes"], "invalid own ring interval")
            require(right - left == reg["aligned_footprint_bytes"] == reg["resident_bytes"] == identity["expected_ring_bytes"]
                    and reg["streamed_bytes"] == reg["streaming_slot_count"] == 0, "unexpected streaming/aligned geometry")
            ranges.append((left, right))
        for name, part in params.items():
            expected = g["parameters"][name]
            require(all(part[k] == expected[k] for k in ("shape", "dtype", "bytes")), "public parameter geometry differs")
            require(part["ring_bound"] is resident, "parameter not in declared placement")
            if resident:
                start = part["pointer"] - obs["ring_base_pointer"]
                require(part["device"].startswith("cuda") and part["storage"] == obs["ring_storage"]
                        and start % 16 == 0 and left <= start < start + part["bytes"] <= right, "parameter escapes OWN aligned ring interval")
                intervals.append((start, start + part["bytes"]))
            else:
                require(part["device"] == "cpu" and part["pinned"] is True, "retired parameter is not pinned CPU")
                owner = host_ranges.setdefault(part["storage"], key)
                require(owner == key, "retired weights alias another model")
        intervals.sort()
        require(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])), "untied parameter ring views overlap")
        if resident:
            require([list(x) for x in intervals] == sorted(reg["allocation_intervals"]), "registration/tensor intervals differ")
            require(sum(end - start for start, end in intervals) == g["weight_bytes"], "actual raw resident payload differs")
        for name, part in aux.items():
            require(all(part[k] == g["buffers"][name][k] for k in ("shape", "dtype", "bytes", "persistent")), "public nonpersistent buffer geometry differs")
            require(part["device"].startswith("cuda") if resident and key not in cold_registered else part["device"] == "cpu", "public auxiliary placement differs")
    ranges.sort()
    require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "resident model allocations overlap")
    require(obs["kv_sessions"] == [] and obs["live_state_entries"] == 0, "live session tensor state remains")
    for session in obs["sessions"].values():
        require(session["state"] == "cleaned" and session["reference_count"] == {}
                and session["refs"] == 0 and session["cleanup_in_progress"] is False, "session ownership not cleaned")


class Checks:
    def __init__(self):
        self.rows = []

    def __call__(self, name, fn, *, summarize=None):
        try:
            detail = fn()
            self.rows.append({"name": name, "status": "PASS", "passed": True,
                              "detail": summarize(detail) if summarize else detail})
            return detail
        except (KeyError, FileNotFoundError) as exc:
            self.rows.append({"name": name, "status": "UNEVALUATED", "passed": False, "detail": repr(exc)})
        except Exception as exc:
            self.rows.append({"name": name, "status": "FAIL", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})


def result(checks, *, p128=False, histories=None):
    qualified = bool(checks.rows) and all(x["status"] == "PASS" for x in checks.rows)
    return {"schema": SCHEMA, "qualified": qualified, "checks": checks.rows,
            "actual_g50_qualified": qualified and not p128, "public_p128_gpu_qualified": qualified and p128,
            "original_model_qualified": qualified, "historical_revision_recovered": False,
            "performance_comparison": False, "policy_histories": histories if qualified and histories is not None else {},
            "scope": "Current-build actual-checkpoint functional qualification; no historical cloud replay or latency-ratio claim."}


def audit(spec, native, baseline, public, worker, load):
    """Read raw G50 records; tests may inject full CPU tensors without any GPU."""
    checks, refs, histories = Checks(), {}, {}
    checks("prospective_actual_scope", lambda: roster.fingerprint(validate_scope(spec)))
    def oracle():
        require(native["completed"] is True and native["schema"] == "r9ab-native-g50/1"
                and set(native["models"]) == set(roster.KEYS), "native roster incomplete")
        for key, identity in spec["models"].items():
            target = native["models"][key]
            require(all(target[k] == v for k, v in identity.items()) and target["dtype"] == "torch.float16", "native identity/input/config differs")
            tokens(target["generated_ids"], identity["config"]["vocab_size"])
            require(target["generated_ids"] == target["repeat_ids"] and len(target["outputs"]) == 2, "native repeats incomplete/differ")
            shape = geometry(key, identity["config"])["g50_shape"]
            refs[key] = tensor(load("reference", target["logits_file"]), shape)
            equal(refs[key], load("reference", target["repeat_logits_file"]), shape)
            for output in target["outputs"]:
                require(output["generated_ids"] == target["generated_ids"], "native redundant tokens disagree")
                equal(refs[key], load("reference", output["final_logits"]), shape)
            memory(target["resources"], spec, gpu=True)
        import torch
        require(not torch.equal(refs["llama7b"], refs["mistral7b"]), "equal-vocabulary oracle fails to distinguish actual checkpoints")
        return {"models": 3, "independent_repeats": 2, "full_logits_shapes": {k: list(v.shape) for k, v in refs.items()}}
    checks("native_repeated_full_output_oracle", oracle)
    fingerprints = public.get("fingerprints", {})
    instances = {k: public.get("warm_start", {}).get("models", {}).get(fp, {}).get("instance") for k, fp in fingerprints.items()}
    owners = [f"r9ab-{i:03d}-{key}" for i, key in enumerate(spec["trace"])]
    for arm_name, arm, placement, field in (("baseline", baseline, "packed", "expected_weight_bytes"),
                                           ("public", public, "contiguous", "expected_ring_bytes")):
        sizes = {k: m[field] for k, m in spec["models"].items()}
        def history(arm=arm, sizes=sizes, placement=placement):
            require(arm["completed"] is True and arm["setup_start_ns"] < arm["setup_finished_ns"], "arm incomplete/setup invalid")
            require(all(a["service_cycle_end_ns"] <= b["request_start_ns"] for a, b in zip(arm["requests"], arm["requests"][1:])), "requests overlap")
            return audit_lru_history(spec["trace"], sizes, spec["gpu_weight_budget_bytes"], arm["requests"], placement)
        histories[arm_name] = checks(arm_name + ".independent_lru", history)
        for index in range(len(spec["trace"])):
            def request(index=index, arm_name=arm_name, arm=arm):
                row = arm["requests"][index]
                key = spec["trace"][index]
                target = native["models"][key]
                g = geometry(key, spec["models"][key]["config"])
                require(row["ordinal"] == index and row["model"] == key and row["setup_finished_ns"] == arm["setup_finished_ns"], "request identity/order/setup differs")
                validate_completed_request(row, {"model": key, "revision": target["revision"], "input_ids": target["input_ids"], "generated_ids": target["generated_ids"]})
                generation(row, target, public=arm_name == "public")
                equal(load(arm_name, row["logits_file"]), refs[key], g["g50_shape"])
                copied = transfers(row, public=arm_name == "public")
                for kind, count_field in (("weight", "expected_weight_bytes"), ("buffer", "expected_aux_bytes")):
                    require(copied[kind + "_h2d_bytes"] == (0 if row["hit"] else spec["models"][key][count_field]), "activation byte accounting differs")
                    expected = sum(spec["models"][victim][count_field] for victim in row["evicted"]) if arm_name == "public" else 0
                    require(copied[kind + "_d2h_bytes"] == expected, "retirement byte accounting differs")
                if arm_name == "baseline":
                    baseline_inventory(row["inventories"], row["resident_lru_order"], spec)
                    closed = row["session_cleanup"]
                    require(integer(closed["observed_tensor_objects_before_close"], minimum=1)
                            and closed["tensor_objects_still_alive_after_close"] == 0
                            and all(closed[k] is True for k in ("ids_is_none", "logits_is_none", "cache_is_none")), "baseline session tensors survive close")
                    memory(row["resources"], spec, gpu=True)
                else:
                    wire, owner = row["complete_decoded_response"], owners[index]
                    require(wire["message_type"] == 6 and wire["status"] == "success" and wire["metrics"] == row["metrics"]
                            and wire["metrics"]["generation"] == row["generation"], "wire/summary contradiction")
                    no_kv(wire)
                    require(wire["result"]["shape"] == g["g50_shape"] and wire["result"]["dtype"] == "torch.float32", "wrong full wire endpoint")
                    equal(load("public", wire["result"]["tensor_file"]), refs[key], g["g50_shape"])
                    require(row["owner"] == row["returned_session_id"] == row["hints"]["session_id"]
                            == wire["metrics"]["session_id"] == row["close"]["session_id"] == owner, "foreign request/response/close owner")
                    require(row["close"]["status"] == "success" and row["close_success"] is True, "close refused")
                    closed = row["close"]["closed"]
                    require(closed["kv_bytes"] == 72 * g["kv_bytes_per_token"]
                            and all(closed[k] == 0 for k in ("persistent_states", "pending_refs", "pending_executions_cancelled")), "G50 actual cache/close geometry differs")
                    before_active = [] if index == 0 else arm["requests"][index - 1]["resident_lru_order"]
                    public_inventory(row["before"], before_active, spec, fingerprints, instances)
                    public_inventory(row["after"], row["resident_lru_order"], spec, fingerprints, instances)
                    require(row["fingerprint"] == fingerprints[key] and row["after"]["registrations"][fingerprints[key]]["allocation_start"] == row["offset"], "actual allocation offset differs")
                    require(row["before"]["forward_count"] == index and row["after"]["forward_count"] == index + 1, "missing/extra worker execute")
                    for observation in (row["before"], row["after"]):
                        require(observation["loads"] == public["warm_start"]["loads"]
                                and (observation["worker_pid"], observation["worker_start_ticks"]) ==
                                (public["warm_start"]["worker_pid"], public["warm_start"]["worker_start_ticks"]), "worker restarted/checkpoint reloaded")
                    require(row["before"]["monotonic_ns"] <= row["request_start_ns"]
                            and row["after"]["monotonic_ns"] >= row["service_cycle_end_ns"], "observation intrudes into request")
                    event = worker["forwards"][index]
                    require(event["owner"] == owner and event["name"] == spec["models"][key]["model_id"]
                            and event["instance"] == instances[key] and event["success"] is True
                            and row["request_start_ns"] <= event["start_ns"] < event["end_ns"] <= row["output_received_ns"], "worker actual execution differs")
                return {"model": key, "hit": row["hit"], "python_copy_api_bytes": copied}
            checks(f"{arm_name}.request_{index:03d}", request)
    def boundaries():
        require(baseline["spec"] == spec and baseline["schema"] == "r9ab-pinned-lru/1"
                and baseline["initial_resident_models"] == [] and baseline["immutable_host_images_unchanged"] is True, "baseline scope/start/immutability differs")
        require([r["model"] for r in baseline["setup"]] == list(roster.KEYS), "baseline setup roster differs")
        for row in baseline["setup"]:
            memory(row["memory"], spec)
            require(row["start_ns"] < row["loaded_ns"] < row["pinned_ns"] <= baseline["setup_finished_ns"], "baseline setup clocks differ")
        require(baseline["final"]["resident_models"] == [], "baseline final model resident")
        baseline_inventory(baseline["final"]["inventories"], [], spec)
        memory(baseline["final"]["resources"], spec, gpu=True)
        require(public["schema"] == SCOPE_SCHEMA and public["client_visible_gpus"] == 0
                and public["client_cuda_initialized"] is False, "public actual scope/GPU-free client differs")
        client_memory(public["client_memory"], spec)
        require(set(fingerprints) == set(roster.KEYS) and len(set(fingerprints.values())) == 3
                and all(integer(x, minimum=1) for x in instances.values()), "model fingerprints/instances missing/aliased")
        require(public["observed_footprint_bytes"] == {k: m["expected_ring_bytes"] for k, m in spec["models"].items()}, "observed ring footprint differs")
        require([r["model"] for r in public["setup"]] == list(roster.KEYS), "public setup roster differs")
        seen = set()
        for row in public["setup"]:
            require(row["before"]["registrations"] == row["after"]["registrations"] == {}, "setup retirement incomplete")
            seen.add(row["model"])
            public_inventory(row["registered"], [row["model"]], spec, fingerprints, instances, present=seen, cold_registered=[row["model"]])
            public_inventory(row["after"], [], spec, fingerprints, instances, present=seen)
        public_inventory(public["warm_start"], [], spec, fingerprints, instances)
        public_inventory(public["final"], [], spec, fingerprints, instances)
        require(public["final"]["loads"] == worker["loads"] == public["warm_start"]["loads"] and len(worker["loads"]) == 3, "actual checkpoint load ledger differs")
        require([r["owner"] for r in public["requests"]] == owners and [r["owner"] for r in worker["forwards"]] == owners
                and set(public["final"]["sessions"]) == set(owners) and public["final"]["forward_count"] == len(owners), "request/owner/forward closure differs")
        for key, event in zip(roster.KEYS, worker["loads"]):
            require(event["name"] == spec["models"][key]["model_id"] and event["revision"] == spec["models"][key]["revision"]
                    and event["instance"] == instances[key]
                    and public["setup_start_ns"] <= event["start_ns"] < event["end_ns"] <= public["setup_finished_ns"], "checkpoint load identity/interval differs")
        expected = [r["retirement"] for r in public["setup"]] + [op for r in public["requests"] for op in r["operations"] if op["kind"] in {"retire", "reactivate"}] + public["final_retirements"]
        require(len(expected) == len(worker["lifecycle"]), "lifecycle events missing/extra")
        for op, event in zip(expected, worker["lifecycle"]):
            require(event["action"] == op["kind"] and event["fingerprint"] == fingerprints[op["model"]]
                    and event["success"] is True and op["wire_message_type"] == 5 and op["response"]["status"] == "success"
                    and op["start_ns"] <= event["start_ns"] < event["end_ns"] <= op["end_ns"], "wire/worker lifecycle contradiction")
        return {"worker_execute_calls": 12, "models": 3, "empty_initial_final_residency": True}
    checks("setup_custody_and_actual_worker_lifecycle", boundaries)
    return result(checks, histories=histories)


def forward_contract(identity):
    return {"input_ids": [identity["forward_input_ids"]], "attention_mask": [[1] * 128],
            "position_ids": [list(range(128))], "use_cache": True, "return_dict": True,
            "flag_source": "model_config_defaults_verified_at_worker"}


def cache_contract(row, geo, identity):
    require(row["cache_length"] == 128 and row["kv_tensor_bytes"] == 128 * geo["kv_bytes_per_token"]
            and row["kv_tensor_count"] == 2 * identity["config"]["num_hidden_layers"]
            and row["kv_dtypes"] == ["torch.float16"] and row["kv_devices"] == ["cuda:0"], "actual P128 cache tensors differ")


def audit_p128(spec, native, public, worker, contracts, load):
    """P128 is a separate full-forward qualification, not a G50 substitute."""
    checks, references = Checks(), {}
    checks("prospective_actual_scope", lambda: roster.fingerprint(validate_scope(spec)))
    def oracle():
        require(native["schema"] == "r9ai-p128-reference/1" and native["completed"] is True
                and native["timing_comparison"] is False and set(native["models"]) == set(roster.KEYS), "P128 native roster incomplete")
        for key, identity in spec["models"].items():
            row, geo = native["models"][key], geometry(key, identity["config"])
            require(all(row[k] == v for k, v in identity.items()) and row["forward_contract"] == forward_contract(identity)
                    and row["effective_use_cache"] is row["effective_return_dict"] is True, "P128 native identity/forward contract differs")
            require(len(row["outputs"]) == 2, "P128 native repetitions missing")
            for output in row["outputs"]:
                require(output["shape"] == geo["p128_shape"] and output["dtype"] == "torch.float32", "native full P128 shape/dtype differs")
                value = tensor(load("p128-reference", output["logits_file"]), geo["p128_shape"])
                if key in references:
                    equal(value, references[key], geo["p128_shape"])
                references[key] = value
                cache_contract(output, geo, identity)
            memory(row["resources"], spec, gpu=True)
        return {"models": 3, "repeats": 2, "all_positions": 128, "complete_outputs": True}
    checks("p128.native_repeated_full_output_oracle", oracle)
    fingerprints = public.get("fingerprints", {})
    instances = {row["model"]: row.get("registered", {}).get("models", {}).get(row.get("fingerprint"), {}).get("instance")
                 for row in public.get("requests", [])}
    def identities():
        require(public["schema"] == "r9ai-p128-public/1" and public["completed"] is True and public["timing_comparison"] is False, "P128 public incomplete")
        require(public["client_visible_gpus"] == 0 and public["client_cuda_initialized"] is False, "P128 client used CUDA")
        client_memory(public["client_memory"], spec)
        require(set(fingerprints) == set(roster.KEYS) and len(set(fingerprints.values())) == 3
                and set(instances) == set(roster.KEYS) and all(integer(x, minimum=1) for x in instances.values()), "P128 model identity census differs")
        require([r["model"] for r in public["requests"]] == list(roster.KEYS)
                and len(worker["forwards"]) == len(worker["loads"]) == len(worker["lifecycle"]) == 3
                and contracts["schema"] == "r9ai-p128-worker/1" and len(contracts["forwards"]) == 3, "P128 exact load/forward/retirement census differs")
        return True
    checks("p128.public_identity_and_exact_request_census", identities)
    for index, key in enumerate(roster.KEYS):
        def request(index=index, key=key):
            row, identity = public["requests"][index], spec["models"][key]
            owner, geo = f"r9ai-p128-{key}", geometry(key, identity["config"])
            expected = forward_contract(identity)
            require(row["ordinal"] == index and row["model"] == key and row["revision"] == identity["revision"]
                    and row["input_ids"] == identity["forward_input_ids"] and row["forward_contract"] == expected
                    and row["generated_tokens"] == 0 and row["hints"]["use_generate"] is False, "P128 actual request differs")
            require(row["owner"] == row["returned_session_id"] == row["hints"]["session_id"]
                    == row["metrics"]["session_id"] == row["close"]["session_id"] == owner, "P128 foreign owner")
            require(row["close_success"] is True and row["close"]["status"] == "success", "P128 close refused")
            require(row["registration_start_ns"] < row["registration_end_ns"] <= row["request_start_ns"]
                    < row["output_received_ns"] <= row["close_start_ns"] < row["close_end_ns"] == row["service_cycle_end_ns"], "P128 endpoint clocks differ")
            require(row["logits_shape"] == geo["p128_shape"] and row["logits_dtype"] == "torch.float32", "P128 client projection/dtype differs")
            equal(load("p128-public", row["logits_file"]), references[key], geo["p128_shape"])
            wire = row["complete_decoded_response"]
            require(wire["message_type"] == 6 and wire["status"] == "success"
                    and wire["metrics"] == row["metrics"] and wire["result"]["shape"] == geo["p128_shape"]
                    and wire["result"]["dtype"] == "torch.float32", "P128 complete wire contract differs")
            no_kv(wire)
            equal(load("p128-public", wire["result"]["tensor_file"]), references[key], geo["p128_shape"])
            closed = row["close"]["closed"]
            require(closed["kv_bytes"] == 128 * geo["kv_bytes_per_token"]
                    and all(closed[k] == 0 for k in ("persistent_states", "pending_refs", "pending_executions_cancelled")), "P128 close cache geometry differs")
            contract = contracts["forwards"][index]
            require(contract["owner"] == owner and contract["name"] == identity["model_id"] and contract["revision"] == identity["revision"]
                    and contract["effective_use_cache"] is contract["effective_return_dict"] is True
                    and contract["kwargs"] == {k: expected[k] for k in ("input_ids", "attention_mask", "position_ids")}, "worker did not execute actual full forward inputs/defaults")
            require({"input_ids", "attention_mask", "position_ids"} <= set(contract["input_keys"])
                    and contract["shape"] == geo["p128_shape"] and contract["dtype"] == "torch.float32"
                    and row["request_start_ns"] <= contract["start_ns"] < contract["end_ns"] <= row["output_received_ns"], "worker P128 kernel endpoint differs")
            cache_contract(contract, geo, identity)
            present = set(roster.KEYS[:index + 1])
            public_inventory(row["registered"], [key], spec, fingerprints, instances, present=present, cold_registered=[key])
            public_inventory(row["after"], [key], spec, fingerprints, instances, present=present)
            public_inventory(row["after_retirement"], [], spec, fingerprints, instances, present=present)
            require(row["before"]["forward_count"] == index and row["after"]["forward_count"] == index + 1
                    and row["before"]["registrations"] == row["after_retirement"]["registrations"] == {}, "P128 starts/ends with resident predecessor")
            require(row["before"]["monotonic_ns"] <= row["registration_start_ns"]
                    and row["after"]["monotonic_ns"] >= row["close_end_ns"], "P128 observer crosses request interval")
            event, loaded, retired = worker["forwards"][index], worker["loads"][index], worker["lifecycle"][index]
            require(event["owner"] == owner and event["name"] == identity["model_id"] and event["instance"] == instances[key]
                    and event["success"] is True and row["request_start_ns"] <= event["start_ns"] < event["end_ns"] <= row["output_received_ns"], "P128 worker execute mismatch")
            require(loaded["name"] == identity["model_id"] and loaded["revision"] == identity["revision"]
                    and loaded["instance"] == instances[key]
                    and row["registration_start_ns"] <= loaded["start_ns"] < loaded["end_ns"] <= row["registration_end_ns"], "P128 worker load mismatch")
            retirement = row["retirement"]
            require(retirement["wire_message_type"] == 5 and retirement["response"]["status"] == "success"
                    and retired["action"] == "retire" and retired["fingerprint"] == fingerprints[key]
                    and retired["success"] is True and retirement["start_ns"] <= retired["start_ns"] < retired["end_ns"] <= retirement["end_ns"], "P128 actual retirement differs")
            return {"model": key, "full_positions": 128, "complete_elements": math.prod(geo["p128_shape"])}
        checks(f"p128.{key}.full_public_contract_and_lifecycle", request)
    def final():
        require(public["initial"]["models"] == public["initial"]["registrations"] == {}
                and public["initial"]["loads"] == [] and public["initial"]["forward_count"] == 0, "P128 initial state not cold")
        public_inventory(public["final"], [], spec, fingerprints, instances)
        owners = {f"r9ai-p128-{key}" for key in roster.KEYS}
        require(set(public["final"]["sessions"]) == owners and public["final"]["forward_count"] == 3
                and public["final"]["loads"] == worker["loads"], "P128 final closure differs")
        require(all((ob["worker_pid"], ob["worker_start_ticks"]) ==
                    (public["initial"]["worker_pid"], public["initial"]["worker_start_ticks"])
                    for row in public["requests"] for ob in (row["before"], row["registered"], row["after"], row["after_retirement"])),
                "P128 worker process identity changed")
        return {"empty_final_residency": True, "closed_session_owners": 3}
    checks("p128.final_owned_state_closure", final)
    return result(checks, p128=True)


def seal_source(root, role):
    manifest = verify(root)
    source = read(root / "source_manifest.json")
    rows = source["files"]
    names = [row["file"] for row in rows]
    require(names and len(names) == len(set(names)), "source inventory empty/duplicate")
    status, boundary = read(root / "status.json"), read(root / "source_boundary.json")
    require(status["schema"] == "r9ai-service-status/1" and status["role"] == role
            and all(status[k] is True for k in ("completed", "source_unchanged", "checkpoint_unchanged"))
            and boundary == {"unchanged": True, "changed_sources": []}, "incomplete/changed source capture")
    require(status["environment"]["torch"] == roster.PINNED_TORCH
            and status["environment"]["transformers"] == roster.PINNED_TRANSFORMERS, "unqualified library environment")
    files = {row["file"]: row for row in manifest["files"]}
    for row in rows:
        require(row["file"] in files and digest(root / row["file"]) == row["sha256"], "captured source hash differs")
    required = {"executed_source/OSDI_Evaluation/resubmission_replay/" + name for name in (
        "actual_roster/service.py", "actual_roster/protocol.py", "actual_roster/guard.py",
        "switching_compare/baseline.py", "switching_compare/public.py", "switching_policy/policy.py",
        "switching_pilot/pilot.py", "switching_pilot/ledger.py")}
    required |= {"executed_source/djinn/" + name for name in (
        "server/server.py", "server/hybrid_executor.py", "server/model_turnover.py", "server/ring_buffer_model_cache.py",
        "backend/runtime/ring_buffer.py", "backend/runtime/weight_hooks.py", "backend/runtime/unified_vmu.py",
        "core/enhanced_model_manager.py", "core/model_execution_serializer.py", "core/secure_serializer.py",
        "wire/transport/protocol.py")}
    require(required <= set(names), "execution source closure missing")
    return {"manifest_sha256": digest(root / "manifest.json"), "sources": len(rows),
            "runtime_source_identity": roster.fingerprint({r["file"]: r["sha256"] for r in rows
                if r["file"].startswith(("executed_source/djinn/", "executed_source/OSDI_Evaluation/"))})}


def monitor_snapshot(row, spec, previous_completed_ns=None, *, active_deadline_ns=None):
    """Validate observed monitor clocks, never infer a one-second sample rate.

    The two NVIDIA queries are sequential, not an atomic device/process census.
    Query timeouts are still failures. A successful longer snapshot must expose
    its actual interval instead of being relabelled as the nominal sleep period.
    """
    bound = spec["monitor_query_timeout_s"]
    require(type(bound) is int and bound == 30 and row["monitor_query_timeout_s"] == bound
            and type(row["monitor_query_timeout_s"]) is int, "monitor timeout not bound to prospective scope")
    require(row["snapshot_active_deadline_ns"] == active_deadline_ns
            and type(row["snapshot_active_deadline_ns"]) is type(active_deadline_ns), "snapshot role deadline differs")
    require(active_deadline_ns is None or integer(active_deadline_ns, minimum=1), "invalid active deadline")
    names = ("snapshot_start_ns", "gpu_summary_start_ns", "gpu_summary_end_ns",
             "gpu_processes_start_ns", "gpu_processes_end_ns", "snapshot_end_ns")
    clocks = [row[name] for name in names]
    require(all(integer(value, minimum=1) for value in clocks) and all(a <= b for a, b in zip(clocks, clocks[1:])),
            "monitor query clocks missing/order contradicts sequential observation")
    require(integer(row["monotonic_ns"], minimum=1) and row["monotonic_ns"] == row["snapshot_end_ns"],
            "monitor completion timestamp differs")
    durations = {}
    for prefix in ("gpu_summary", "gpu_processes", "snapshot"):
        value = row[prefix + "_duration_s"]
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                "monitor duration unknown/boolean/nonfinite/negative")
        require(value == (row[prefix + "_end_ns"] - row[prefix + "_start_ns"]) / 1e9,
                "monitor duration contradicts observed clocks")
        if prefix != "snapshot":
            effective = row[prefix + "_effective_timeout_s"]
            expected = bound if active_deadline_ns is None else min(bound, (active_deadline_ns - row[prefix + "_start_ns"]) / 1e9)
            require(type(effective) in (int, float) and math.isfinite(effective) and 0 < effective <= bound
                    and effective == expected, "query effective timeout not bounded by observed remaining role deadline")
            require(value <= effective, "successful query exceeded declared query timeout")
        durations[prefix + "_duration_s"] = value
    interval = row["interval_since_previous_completed_sample_s"]
    if previous_completed_ns is None:
        require(interval is None, "initial monitor interval must be explicitly unavailable")
    else:
        require(integer(previous_completed_ns, minimum=1) and row["snapshot_start_ns"] >= previous_completed_ns,
                "monitor snapshots overlap or completion order differs")
        require(type(interval) in (int, float) and math.isfinite(interval) and interval >= 0
                and interval == (row["snapshot_end_ns"] - previous_completed_ns) / 1e9,
                "monitor completed-sample gap contradicts observed clocks")
    return {**durations, "interval_since_previous_completed_sample_s": interval}


def guard_check(path, capture, spec, role):
    path, capture = Path(path), Path(capture).resolve()
    status = read(path)
    require(status["schema"] == "r9ai-exclusive-functional-guard/2" and status["returncode"] == 0
            and status["failure"] is None and status["execution_profile"] == "exclusive_functional"
            and status["performance_comparison"] is False and status["scope_and_checkpoints_unchanged"] is True,
            "guard failed/changed scope/unqualified profile")
    require(status["monitor_failures"] == [], "monitor failure cannot be hidden behind successful process exit")
    require(all(status[field] == spec[field] and type(status[field]) is type(spec[field])
                for field in ("monitor_query_timeout_s", "monitor_nominal_period_s")),
            "guard monitor policy differs from prospective scope")
    binding = status["scope_binding"]
    require(binding["role"] == role and binding["out"] == str(capture) and binding["profile"] == spec["profile"]
            and binding["scope_sha256"] == roster.fingerprint(spec), "guard scope/role/destination differs")
    scope_path = Path(binding["scope_path"])
    require(read(scope_path) == spec and digest(scope_path) == binding["scope_file_sha256"], "guard scope payload differs")
    command = status["command"]
    require(len(command) == 10 and command[1:] == ["-B", "-m", "OSDI_Evaluation.resubmission_replay.actual_roster.service", role,
            "--scope", str(scope_path), "--out", str(capture), "--i-have-gpu-approval"], "guard launch/role differs")
    cleanup = status["group_cleanup"]
    require(cleanup["cleanup_complete"] is True and cleanup["active_remaining"] == []
            and cleanup["observation_error"] is None and integer(status["owned_process_group"], minimum=1)
            and cleanup["created_pgid"] == status["owned_process_group"]
            and all(s in {9, 15} for s in cleanup["signals"])
            and status["final_own"] == [] and status["peer_termination_attempts"] == 0, "owned process-group cleanup incomplete")
    require(status["sampled_not_enforced"] is True and status["own_limit_bytes"] == spec["device_limit_bytes"]
            and status["headroom_bytes"] == spec["device_headroom_bytes"]
            and status["host_limit_bytes"] == spec["host_budget_bytes"]
            and status["host_headroom_bytes"] == spec["host_headroom_bytes"], "guard resource budget differs")
    first, final = status["initial"], status["final"]
    timings = [monitor_snapshot(first, spec)]
    active_start, active_deadline, active_end = (status[name] for name in
        ("active_start_ns", "active_deadline_ns", "active_end_ns"))
    require(all(integer(value, minimum=1) for value in (active_start, active_deadline, active_end))
            and active_deadline == active_start + spec["deadline_s"] * 1_000_000_000
            and first["snapshot_end_ns"] <= active_start <= active_end <= active_deadline
            and active_end <= final["snapshot_start_ns"], "active acquisition/deadline/cleanup monitor window differs")
    require(first["name"] == final["name"] == "NVIDIA A40" and first["uuid"] == final["uuid"]
            and first["processes"] == final["processes"] == []
            and first["free_bytes"] >= spec["device_limit_bytes"] + spec["device_headroom_bytes"]
            and final["free_bytes"] >= spec["device_headroom_bytes"], "guard initial/final GPU ownership/headroom differs")
    require(status["initial_host"]["host_available_bytes"] >= spec["host_budget_bytes"] + spec["host_headroom_bytes"]
            and status["final_host"]["host_available_bytes"] >= spec["host_headroom_bytes"]
            and status["final_host"]["host_processes"] == [] and status["final_host"]["own_host_rss_bytes"] == 0, "guard host boundary differs")
    census = path.parent / status["census_file"]
    log = path.parent / status["log_file"]
    require(census.resolve().is_relative_to(path.parent.resolve()) and log.resolve().is_relative_to(path.parent.resolve()), "guard sidecar path escapes")
    require(digest(census) == status["census_sha256"] and digest(log) == status["log_sha256"], "guard census/log hash differs")
    observations = [json.loads(line) for line in census.read_text().splitlines()]
    require(observations, "no GPU/host census observations")
    previous_completed_ns = first["snapshot_end_ns"]
    for row in observations:
        require(active_start <= row["snapshot_start_ns"] <= row["snapshot_end_ns"] <= active_end,
                "monitor sample falls outside active acquisition window")
        timings.append(monitor_snapshot(row, spec, previous_completed_ns, active_deadline_ns=active_deadline))
        previous_completed_ns = row["snapshot_end_ns"]
        raw_processes = named(row["processes"], "pid")
        own, peers = named(row["own"], "pid"), named(row["peers"], "pid")
        require(set(own).isdisjoint(peers) and raw_processes == {**own, **peers},
                "raw CUDA process lacks complete matching ownership classification")
        require(row["name"] == "NVIDIA A40" and row["uuid"] == first["uuid"] and row["peers"] == []
                and row["free_bytes"] >= spec["device_headroom_bytes"]
                and row["own_gpu_bytes"] == sum(x["memory_bytes"] for x in row["own"]) <= spec["device_limit_bytes"], "sampled GPU cap/ownership differs")
        require(row["own_host_rss_bytes"] == sum(x["rss_bytes"] for x in row["host_processes"]) <= spec["host_budget_bytes"]
                and row["host_available_bytes"] >= spec["host_headroom_bytes"], "sampled host cap/headroom differs")
    timings.append(monitor_snapshot(final, spec, previous_completed_ns))
    return {"status_sha256": digest(path), "samples": len(observations), "sampled_not_enforced": True,
            "owned_process_group_gone": True, "foreign_gpu_observed": False,
            "monitor_query_timeout_s": spec["monitor_query_timeout_s"],
            "monitor_nominal_period_s": spec["monitor_nominal_period_s"],
            "observation_window_start_ns": first["snapshot_start_ns"],
            "observation_window_end_ns": final["snapshot_end_ns"],
            "observation_window_s": (final["snapshot_end_ns"] - first["snapshot_start_ns"]) / 1e9,
            "active_acquisition_window_s": (active_end - active_start) / 1e9,
            "max_gpu_summary_query_s": max(t["gpu_summary_duration_s"] for t in timings),
            "max_gpu_processes_query_s": max(t["gpu_processes_duration_s"] for t in timings),
            "max_snapshot_duration_s": max(t["snapshot_duration_s"] for t in timings),
            "max_completed_sample_interval_s": max(t["interval_since_previous_completed_sample_s"]
                for t in timings if t["interval_since_previous_completed_sample_s"] is not None)}


def decoded_public(root, *, p128=False):
    artifact = read(root / "copy_ledger.json")
    sender, worker = read(root / "observer_delta_sender.json"), read(root / "worker_trace.json")
    decoded = ledger.resolver(artifact)(read(root / ("p128_result.json" if p128 else "result.json")))
    require(artifact["events"] == worker["copies"] and sender["listener_restored"] is True
            and sender["sha256"] == artifact["sha256"] and sender["worker"] == artifact["worker"]
            and sender["frames"] == artifact["frames"] and sender["transmitted_copy_events"] == artifact["transmitted_copy_events"] == len(worker["copies"])
            and sender["final_count"] == len(worker["copies"])
            and artifact["worker"] == [decoded["final"]["worker_pid"], decoded["final"]["worker_start_ticks"]], "copy ledger sender/receiver/worker differs")
    return decoded, worker


def evaluate(reference, baseline=None, public=None, *, guard_paths, p128=False):
    paths = {"p128-reference" if p128 else "reference": Path(reference).resolve(),
             "p128-public" if p128 else "public": Path(public).resolve()}
    if not p128:
        paths["baseline"] = Path(baseline).resolve()
    checks = Checks()
    def inputs():
        spec = validate_scope(read(paths["p128-reference" if p128 else "reference"] / "protocol.json"), files=True)
        identities = []
        for role, root in paths.items():
            require(read(root / "protocol.json") == spec, "arm scopes differ")
            source = seal_source(root, role)
            identities.append(source["runtime_source_identity"])
            checks(role + ".source_and_guard", lambda role=role, root=root, source=source:
                   {**source, "guard": guard_check(Path(guard_paths[role]), root, spec, role)})
        require(len(set(identities)) == 1, "executed runtime/acquisition source differs across arms")
        return spec
    spec = checks("sealed_capture_inputs", inputs, summarize=lambda v: {"scope_sha256": roster.fingerprint(v)})
    if spec is None:
        return result(checks, p128=p128)
    public_role = "p128-public" if p128 else "public"
    data = checks("append_only_observation_ledger", lambda: decoded_public(paths[public_role], p128=p128),
                  summarize=lambda v: {"worker_copy_events": len(v[1]["copies"])})
    if data is None:
        return result(checks, p128=p128)
    decoded, worker = data
    def client_tail():
        tail = read(paths[public_role] / "client_tail.json")
        client_memory(tail["memory"], spec)
        require(tail["failure"] is None and tail["monotonic_ns"] > decoded["final"]["monotonic_ns"], "client serialization tail failed")
        return True
    checks("public_client_serialization_tail", client_tail)
    if p128:
        body = audit_p128(spec, read(paths["p128-reference"] / "p128_reference.json"), decoded, worker,
                          read(paths["p128-public"] / "p128_worker_contract.json"),
                          lambda role, name: load_output(paths[role], name))
    else:
        body = audit(spec, read(paths["reference"] / "reference.json"), read(paths["baseline"] / "result.json"), decoded, worker,
                     lambda role, name: load_output(paths[role], name))
    checks.rows.extend(body["checks"])
    return result(checks, p128=p128, histories=body["policy_histories"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "public", "reference-guard", "public-guard", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--baseline-guard", type=Path)
    parser.add_argument("--p128", action="store_true")
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.dont_write_bytecode, "reader requires CUDA hidden and Python -B")
    require(args.p128 or args.baseline is not None and args.baseline_guard is not None, "G50 requires the capable baseline capture")
    roles = {"p128-reference" if args.p128 else "reference": args.reference_guard,
             "p128-public" if args.p128 else "public": args.public_guard}
    if not args.p128:
        roles["baseline"] = args.baseline_guard
    args.out.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(__file__).with_name("test_reduce.py"), Path(roster.__file__),
               Path(ledger.__file__), Path(sys.modules[verify.__module__].__file__),
               Path(sys.modules[memory.__module__].__file__), Path(sys.modules[audit_lru_history.__module__].__file__),
               Path(__file__).with_name("protocol.py")]
    source_rows = []
    for index, original in enumerate(sources):
        target = args.out / "executed_source" / f"{index:02d}_{original.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        before = digest(original)
        shutil.copyfile(original, target)
        require(digest(target) == before == digest(original), "reader source changed during copy")
        source_rows.append({"original": str(original), "file": str(target.relative_to(args.out)), "sha256": before})
    inputs = {str(root / "manifest.json"): digest(root / "manifest.json") for root in
              [args.reference, args.public] + ([] if args.p128 else [args.baseline])}
    inputs.update({str(path): digest(path) for path in roles.values()})
    for path in roles.values():
        status = read(path)
        for field in ("census_file", "log_file"):
            extra = path.parent / status[field]
            require(extra.resolve().is_relative_to(path.parent.resolve()), "guard sidecar path escapes")
            inputs[str(extra)] = digest(extra)
        scope_path = Path(status["scope_binding"]["scope_path"])
        inputs[str(scope_path)] = digest(scope_path)
    try:
        evaluated = evaluate(args.reference, args.baseline, args.public, guard_paths=roles, p128=args.p128)
    except Exception as exc:
        failed = Checks()
        failed("reader_failed_closed", lambda: require(False, repr(exc)))
        evaluated = result(failed, p128=args.p128)
    source_ok = all(digest(r["original"]) == r["sha256"] for r in source_rows)
    input_ok = all(digest(path) == value for path, value in inputs.items())
    try:
        for path in [args.reference, args.public] + ([] if args.p128 else [args.baseline]):
            verify(path)
    except Exception:
        input_ok = False
    evaluated["checks"].append({"name": "reader_source_and_input_boundaries",
        "status": "PASS" if source_ok and input_ok else "FAIL", "passed": source_ok and input_ok,
        "detail": {"reader_source_unchanged": source_ok, "capture_and_guard_inputs_unchanged": input_ok}})
    if not source_ok or not input_ok:
        for name in ("qualified", "actual_g50_qualified", "public_p128_gpu_qualified", "original_model_qualified"):
            evaluated[name] = False
        evaluated["policy_histories"] = {}
    write_json(args.out / "source_manifest.json", {"files": source_rows, "invocation": sys.argv})
    write_json(args.out / "source_boundary.json", {"unchanged": source_ok})
    write_json(args.out / "inputs.json", inputs)
    write_json(args.out / "reduction.json", evaluated)
    seal(args.out)
    print(json.dumps({"qualified": evaluated["qualified"], "checks": len(evaluated["checks"]),
                      "failures": [row for row in evaluated["checks"] if not row["passed"]]}))
    return 0 if evaluated["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
