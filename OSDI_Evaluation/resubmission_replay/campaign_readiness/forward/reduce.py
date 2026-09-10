"""Independent full-output, retained-lifetime and plan-cache pilot reader.

No producer/runtime import; outputs are read one at a time against two complete
native oracles. A cache failure is reported independently of forward correctness.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys

from . import protocol as p
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, verify
from OSDI_Evaluation.resubmission_replay.actual_roster import reduce as prior
from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger

SCHEMA = "r9aj-p128-reduction/1"
MODULE = "OSDI_Evaluation.resubmission_replay.campaign_readiness.forward.service"
require, read, Checks = prior.require, prior.read, prior.Checks


def equal(left, right, identity):
    import torch
    shape = [1, 128, identity["config"]["vocab_size"]]
    for value in (left, right):
        require(torch.is_tensor(value) and value.device.type == "cpu" and list(value.shape) == shape
                and str(value.dtype) == identity["output_dtype"] and bool(torch.isfinite(value).all()),
                "complete finite model-specific raw logits required")
    require(torch.equal(left, right), "full output values differ")


def decode_wire(path, identity):
    """Read the pinned v2 single-tensor frame without importing its serializer."""
    import torch
    require(sys.byteorder == "little", "raw tensor wire requires the qualified little-endian host")
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, "duplicate wire JSON key")
            value[key] = item
        return value
    def parsed(data):
        return json.loads(data.decode("utf-8"), object_pairs_hook=pairs,
                          parse_constant=lambda value: require(False, "nonfinite wire JSON"))
    with Path(path).open("rb") as stream:
        def take(count):
            value = stream.read(count)
            require(len(value) == count, "truncated wire response")
            return value
        header = take(6)
        require(header[0] == 2 and header[5] == 1, "not the qualified v2 full-tensor response")
        metadata_size = struct.unpack(">I", header[1:5])[0]
        require(0 < metadata_size <= 1024**2, "unbounded/empty wire metadata")
        metadata = parsed(take(metadata_size))
        require(set(metadata) <= {"status", "metrics", "result_structure", "message"}
                and metadata["status"] == "success" and metadata["result_structure"] is None
                and isinstance(metadata["metrics"], dict), "wire status/result structure differs")
        shape_size = struct.unpack(">I", take(4))[0]
        require(0 < shape_size <= 128, "invalid wire shape frame")
        shape = parsed(take(shape_size))
        dtype_size = struct.unpack(">I", take(4))[0]
        require(0 < dtype_size <= 32, "invalid wire dtype frame")
        dtype = take(dtype_size).decode("utf-8")
        require(shape == [1, 128, identity["config"]["vocab_size"]] and dtype == identity["output_dtype"],
                "wire full raw output geometry/dtype differs")
        tensor_size = struct.unpack(">Q", take(8))[0]
        expected = math.prod(shape) * (2 if dtype == "torch.float16" else 4)
        require(tensor_size == expected, "wire tensor byte count differs")
        raw = bytearray(take(tensor_size))
        require(stream.read(1) == b"", "trailing data/duplicate wire response")
    value = torch.frombuffer(raw, dtype=getattr(torch, dtype.removeprefix("torch."))).reshape(shape)
    require(bool(torch.isfinite(value).all()), "nonfinite wire output")
    return value, metadata


def compatible(left, right):
    p.validate_scope(left)
    p.validate_scope(right)
    allowed = {"stage", "mode", "cache_capacity", "qualification", "output_disk_min_bytes", "timing_profile", "copy_observation"}
    require({k: v for k, v in left.items() if k not in allowed} ==
            {k: v for k, v in right.items() if k not in allowed}, "model/input/resource/placement scope drift")


def clocks(row):
    fields = ("request_start_ns", "output_received_ns", "close_start_ns", "close_end_ns", "capture_start_ns", "capture_end_ns")
    values = [row[key] for key in fields]
    require(all(type(v) is int and v > 0 for v in values)
            and all(a <= b for a, b in zip(values, values[1:])) and values[0] < values[1], "response/close/capture clocks differ")
    require(row["service_cycle_end_ns"] == row["close_end_ns"], "service cycle endpoint differs")


def memory(row, spec, *, client=False):
    cap = spec["client_host_limit_bytes"] if client else spec["host_budget_bytes"]
    require(all(type(row[key]) is int and 0 <= row[key] <= cap for key in ("rss_bytes", "peak_rss_bytes"))
            and row["rss_bytes"] <= row["peak_rss_bytes"], "unknown/exceeded host memory")


def cache_geometry(identity):
    cfg = identity["config"]
    layers = cfg["n_layer"] if cfg["model_type"] == "gpt2" else cfg["num_hidden_layers"]
    heads = cfg["n_head"] if cfg["model_type"] == "gpt2" else cfg.get("num_key_value_heads", cfg["num_attention_heads"])
    width = cfg["n_embd"] // cfg["n_head"] if cfg["model_type"] == "gpt2" else cfg["hidden_size"] // cfg["num_attention_heads"]
    return dict(cache_length=128, kv_tensor_count=layers * 2, kv_tensor_bytes=layers * 2 * heads * 128 * width * 2,
                kv_dtypes=["torch.float16"], kv_devices=["cuda:0"])


def cache_contract(row, identity):
    require(all(row[k] == v for k, v in cache_geometry(identity).items()), "actual cache length/bytes/dtype/placement differ")


def audit_cache(artifact, owners):
    capacity, calls, estimates = artifact["configured_capacity"], artifact["calls"], artifact["estimates"]
    require(type(capacity) is int and capacity in {0, 1000}, "unknown cache capacity")
    require([row["owner"] for row in calls] == list(owners), "missing/extra/foreign plan call")
    previous = dict(hits=0, misses=0, evictions=0, cache_size=0, hit_rate_percent=0)
    cursor = 0
    for row in calls:
        require(row["capacity"] == capacity and row["before"] == previous, "cache counters reset/discontinuous")
        before, after = row["before"], row["after"]
        require(all(type(stats[k]) is int and stats[k] >= 0 for stats in (before, after)
                    for k in ("hits", "misses", "evictions", "cache_size"))
                and type(row["success"]) is bool and type(row["consumed"]) is bool, "unknown/invalid cache counters or outcome")
        hit = after["hits"] - before["hits"]
        miss = after["misses"] - before["misses"]
        require((hit, miss) in {(1, 0), (0, 1)}, "one hit or miss must be observed")
        require(row["estimate_start"] == cursor and row["estimate_end"] == cursor + miss, "estimator invocation distinction removed")
        own = estimates[cursor:cursor + miss]
        require(len(own) == miss and all(e["owner"] == row["owner"] and
            row["start_ns"] <= e["start_ns"] < e["end_ns"] <= row["end_ns"] for e in own), "estimator owner/interval differs")
        if miss:
            require(row["success"] is own[0]["success"], "get_plan/estimator outcome differs")
        else:
            require(row["success"] is True, "cache hit failed")
        require(after["cache_size"] == (1 if capacity and row["success"] else before["cache_size"])
                and after["evictions"] - before["evictions"] == (1 if not capacity and row["success"] else 0),
                "cache occupancy/eviction differs")
        require(after["hit_rate_percent"] == after["hits"] / (after["hits"] + after["misses"]) * 100,
                "cache hit rate contradicts counters")
        if row["success"]:
            require(type(row["peak_memory_bytes"]) is int and row["peak_memory_bytes"] > 0 and row["plan_summary"], "successful plan is empty")
            if row["consumed"]:
                require(row["consumer_summary"] == row["plan_summary"] and row["consumer"] ==
                    "HybridExecutor.ExecutionMetrics.plan_summary_observability_only", "live plan consumer differs")
        else:
            require(row["consumed"] is False, "failed plan reported consumed")
        cursor, previous = row["estimate_end"], after
    require(cursor == len(estimates), "missing/orphan estimator observations")
    successful = sum(e["success"] for e in estimates)
    failed = len(estimates) - successful
    hits = previous["hits"]
    consumed = sum(row["consumed"] for row in calls)
    return dict(configured_capacity=capacity, occupancy=previous["cache_size"], hits=hits,
        misses=previous["misses"], evictions=previous["evictions"], successful_estimates=successful,
        failed_estimates=failed, consumed_plans=consumed,
        cache_hit_qualified=bool(hits and successful and not failed and consumed == len(calls)),
        benefit_claim=False, interpretation="requires matched zero-capacity successful-invocation control; observability only")


def cache_ablation(default, disabled):
    owners = [row["owner"] for row in default["calls"]]
    a, b = audit_cache(default, owners), audit_cache(disabled, owners)
    require((a["configured_capacity"], b["configured_capacity"]) == (1000, 0), "ablation capacities differ")
    require(all(x.get("plan_summary") == y.get("plan_summary") for x, y in zip(default["calls"], disabled["calls"])), "capacity intervention changed returned plans")
    qualified = (a["cache_hit_qualified"] and b["failed_estimates"] == 0 and b["hits"] == 0
        and b["consumed_plans"] == len(owners) and b["successful_estimates"] - a["successful_estimates"] == a["hits"])
    return dict(qualified=qualified, default=a, disabled=b, avoided_successful_estimates=(a["hits"] if qualified else None),
                scope="successful estimator invocations avoided, not plan-driven allocation or latency benefit")


def gpt2_inventory(obs, spec, fingerprint, instance, *, resident, cold=False):
    identity = spec["models"]["gpt2"]
    require(set(obs["models"]) == {fingerprint} and obs["cached_fingerprints"] == ([fingerprint] if resident else [])
            and obs["retired_fingerprints"] == ([] if resident else [fingerprint]), "GPT2 retained model census differs")
    row = obs["models"][fingerprint]
    require(row["name"] == identity["model_id"] and row["revision"] == identity["revision"]
            and row["instance"] == instance and row["attention"] == "eager" and row["retired_marker"] is not resident,
            "GPT2 loaded identity/instance differs")
    require(obs["ring_capacity_bytes"] == spec["ring_capacity_bytes"] and obs["text_capacity_bytes"] == spec["text_capacity_bytes"]
            and obs["ring_backing"] == "vmu_text_tail", "observed ring/Text geometry differs")
    params = {r["name"]: r for r in row["parameters"]}
    buffers = {r["name"]: r for r in row["buffers"]}
    require(set(params) == p.old_switch.expected_parameter_names("A") and len(params) == len(row["parameters"]), "GPT2 named parameter census differs")
    shapes = {"transformer.wte.weight": [50257, 768], "lm_head.weight": [50257, 768],
        "transformer.wpe.weight": [1024, 768], "transformer.ln_f.weight": [768], "transformer.ln_f.bias": [768]}
    for index in range(12):
        for name, shape in {"ln_1": [768], "ln_2": [768], "attn.c_attn": [768, 2304],
                            "attn.c_proj": [768, 768], "mlp.c_fc": [768, 3072], "mlp.c_proj": [3072, 768]}.items():
            shapes[f"transformer.h.{index}.{name}.weight"] = shape
            shapes[f"transformer.h.{index}.{name}.bias"] = [shape[-1]]
    intervals, bindings = [], {}
    if resident:
        require(set(obs["registrations"]) == {fingerprint}, "resident registration missing/extra")
        reg = obs["registrations"][fingerprint]
        left, right = reg["allocation_start"], reg["allocation_end"]
        require(0 <= left < right <= spec["ring_capacity_bytes"] and left % 16 == 0 and
            right-left == reg["resident_bytes"] == reg["aligned_footprint_bytes"] == identity["expected_ring_bytes"]
            and reg["streamed_bytes"] == reg["streaming_slot_count"] == 0, "GPT2 full ring residency differs")
    else:
        require(obs["registrations"] == {}, "retired model remains registered")
    for name, item in params.items():
        require(item["shape"] == shapes[name] and item["bytes"] == 2 * math.prod(shapes[name])
                and item["dtype"] == "torch.float16" and item["ring_bound"] is resident, "GPT2 parameter geometry/binding differs")
        bindings.setdefault((item["storage"], item["pointer"], item["bytes"]), []).append(name)
        if resident:
            offset = item["pointer"] - obs["ring_base_pointer"]
            require(item["device"] == "cuda:0" and item["storage"] == obs["ring_storage"] and offset % 16 == 0
                    and left <= offset < offset+item["bytes"] <= right, "GPT2 parameter escapes own ring interval")
            intervals.append([offset, offset + item["bytes"]])
        else:
            require(item["device"] == "cpu" and item["pinned"] is True
                    and item["storage"] != obs["ring_storage"] and item["storage_bytes"] == item["bytes"],
                    "retired GPT2 host authority differs")
    tied = {"transformer.wte.weight", "lm_head.weight"}
    require([set(names) for names in bindings.values() if len(names) > 1] == [tied]
            and sum(item["bytes"] for item in params.values()) == identity["expected_ring_bytes"]
            and sum(key[2] for key in bindings) == identity["expected_weight_bytes"],
            "GPT2 exact tied-pair/named/unique weight geometry differs")
    if resident:
        # The unchanged full-resident registrar allocates/copies every state-dict
        # name. Its binder then visits both names of the SAME Parameter; the last
        # lm_head assignment binds both names to the final span. Retirement, in
        # contrast, deduplicates id(tensor). Do not confuse allocated named bytes
        # with the smaller live unique weight footprint, or allow arbitrary aliases.
        allocated = sorted(tuple(span) for span in reg["allocation_intervals"])
        live = sorted(set(map(tuple, intervals)))
        tied_bytes = params["lm_head.weight"]["bytes"]
        tied_offset = params["lm_head.weight"]["pointer"] - obs["ring_base_pointer"]
        require(len(allocated) == len(params) and len(live) == len(params)-1
                and all(left <= a < b <= right and a % 16 == 0 for a, b in allocated)
                and all(a[1] == b[0] for a, b in zip(allocated, allocated[1:]))
                and allocated[0][0] == left and allocated[-1][1] == right
                and set(live) <= set(allocated)
                and set(allocated)-set(live) == {(left, left+tied_bytes)}
                and (tied_offset, tied_offset+tied_bytes) == (right-tied_bytes, right)
                and all(a[1] <= b[0] for a, b in zip(live, live[1:])),
                "GPT2 allocated named/live tied placement intervals differ")
    else:
        require(len({key[0] for key in bindings}) == len(bindings), "retired GPT2 unique host weights share storage")
    expected = p.old_switch.expected_buffer_inventory("A")
    require(set(buffers) == set(expected) and len(buffers) == len(row["buffers"]), "GPT2 buffers missing/extra")
    for name, value in expected.items():
        require(all(buffers[name][key] == item for key, item in value.items())
                and buffers[name]["device"] == ("cuda:0" if resident and not cold else "cpu"), "GPT2 auxiliary geometry/placement differs")
    prior.memory({**obs["memory"], **{k: obs[k] for k in prior.CUDA_KEYS}}, spec, gpu=True)
    require(obs["kv_sessions"] == [] and obs["live_state_entries"] == 0 and all(
        lease["state"] == "cleaned" and lease["reference_count"] == {} and lease["refs"] == 0
        and lease["cleanup_in_progress"] is False for lease in obs["sessions"].values()), "live public state after close")


def inventory(obs, spec, fp, instance, *, resident, cold=False):
    key = spec["model"]
    if key == "gpt2":
        gpt2_inventory(obs, spec, fp, instance, resident=resident, cold=cold)
    else:
        prior.public_inventory(obs, [key] if resident else [], {**spec, "models": {key: spec["models"][key]}},
            {key: fp}, {key: instance}, present={key}, cold_registered=[key] if cold else [])


def audit(spec, reference, native, public, worker, observed, load):
    checks = Checks()
    identity = spec["models"][spec["model"]]
    checks("frozen_scope", lambda: p.fingerprint(p.validate_scope(spec)))
    oracles = []
    def oracle():
        require(reference["role"] == "reference" and reference["completed"] is True
                and reference["contract_sha256"] == spec["contract_sha256"]
                and [r["phase"] for r in reference["requests"]] == ["oracle", "oracle"], "independent oracle repeats missing")
        for row in reference["requests"]:
            oracles.append(load("reference", row["logits_file"]))
            cache_contract(row, identity)
            clocks(row)
        equal(oracles[0], oracles[1], identity)
        return dict(repeats=2, shape=list(oracles[0].shape), dtype=str(oracles[0].dtype))
    checks("two_complete_native_oracles", oracle)
    for role, report in (("native", native), ("public", public)):
        def census(role=role, report=report):
            expected = p.phases(spec, role)
            require(report["schema"] == "r9aj-p128-result/1" and report["completed"] is True
                    and report["role"] == role and report["model"] == spec["model"] and report["mode"] == spec["mode"]
                    and report["contract_sha256"] == spec["contract_sha256"], "role/result identity differs")
            require([r["ordinal"] for r in report["requests"]] == list(range(len(expected)))
                    and [r["phase"] for r in report["requests"]] == expected, "missing/duplicate/extra/reclassified request")
            require(report["episode_start_ns"] <= report["setup_start_ns"] < report["setup_end_ns"] <= report["requests"][0]["request_start_ns"]
                    and report["requests"][-1]["capture_end_ns"] <= report["block_end_ns"] <= report["episode_end_ns"], "setup/block/episode clocks differ")
            require(all(a["capture_end_ns"] <= b["request_start_ns"] for a, b in zip(report["requests"], report["requests"][1:])), "reply capture overlaps next request")
            if role == "native":
                require(report["model_released_after_block"] is True and report["defaults"] ==
                        dict(effective_use_cache=True, effective_return_dict=True), "native model/default/lifetime differs")
                model = report["model_identity"]
                require(model["model_id"] == identity["model_id"] and model["revision"] == identity["revision"]
                        and model["attention"] == "eager" and model["training"] is False
                        and model["parameter_dtypes"] == ["torch.float16"] and model["parameter_devices"] == ["cuda:0"], "native loaded model differs")
                memory(report["final_memory"], spec)
            else:
                require(report["client_visible_gpus"] == 0 and report["client_cuda_initialized"] is False, "client initialized CUDA")
                require(report["reply_slot"] == dict(received=len(expected), consumed=len(expected), pending=0, peak_pending=1), "unbounded/missing/extra wire reply")
                memory(report["client_memory"], spec, client=True)
            return dict(requests=len(expected))
        checks(role + ".exact_retained_block", census)
        for index in range(len(p.phases(spec, role))):
            def request(role=role, report=report, index=index):
                row = report["requests"][index]
                require(row["owner"] == p.owner(spec, index) and row["model"] == spec["model"]
                    and row["revision"] == identity["revision"] and row["input_ids"] == identity["forward_input_ids"]
                    and row["contract_sha256"] == spec["contract_sha256"] and row["generated_tokens"] == 0, "request identity/inputs differ")
                clocks(row)
                require(row["logits_shape"] == [1, 128, identity["config"]["vocab_size"]]
                        and row["logits_dtype"] == identity["output_dtype"] and row["close_success"] is True, "endpoint/close differs")
                require(len(oracles) == 2, "no qualified oracle")
                value = load(role, row["logits_file"])
                equal(value, oracles[0], identity)
                if role == "native":
                    cache_contract(row, identity)
                    require(row["input_h2d_bytes"] == 3 * 128 * 8 and row["output_d2h_bytes"] == value.numel()*value.element_size()
                            and not any(row["request_tensors_alive_after_close"].values()), "native input/CPU endpoint/cleanup differs")
                    require(row["request_start_ns"] <= row["input_issued_ns"] <= row["forward_issued_ns"] <= row["output_received_ns"],
                            "native input/forward/materialization issue clocks differ")
                    for field in ("input_event_ms", "forward_event_ms", "materialize_event_ms"):
                        require(type(row[field]) in {int, float} and math.isfinite(row[field]) and row[field] >= 0,
                                "unknown/nonfinite native CUDA-event interval")
                else:
                    wire = row["complete_decoded_response"]
                    require(wire["message_type"] == 6 and wire["status"] == "success" and wire["metrics"] == row["metrics"]
                            and row["decoded_public_full_value_equality"] is True, "wire metadata/equality evidence differs")
                    prior.no_kv(wire)
                    equal(load(role, wire["result"]["tensor_file"]), oracles[0], identity)
                    require(row["owner"] == row["returned_session_id"] == row["metrics"]["session_id"] == row["hints"]["session_id"]
                            == row["close"]["session_id"] and row["close"]["status"] == "success"
                            and row["hints"] == dict(use_generate=False, session_id=row["owner"], execution_phase="llm_prefill"), "request/response/close owner or phase differs")
                    closed = row["close"]["closed"]
                    require(closed["kv_bytes"] == cache_geometry(identity)["kv_tensor_bytes"]
                            and all(closed[k] == 0 for k in ("persistent_states", "pending_refs", "pending_executions_cancelled")), "close cache cleanup differs")
                    event = observed["forwards"][index]
                    require(event["owner"] == row["owner"] and event["name"] == identity["model_id"] and event["revision"] == identity["revision"]
                        and event["mode"] == spec["mode"] and event["contract_sha256"] == spec["contract_sha256"]
                        and event["forward_count"] == 1 and event["success"] is True
                        and row["request_start_ns"] <= event["start_ns"] <= event["forward_start_ns"] < event["forward_end_ns"] <= event["end_ns"] <= row["output_received_ns"], "actual root forward identity/count/timing differs")
                    require(event["effective_use_cache"] is event["effective_return_dict"] is True
                        and event["prior_kv_present"] is event["generation_params_present"] is False
                        and event["input_keys"] == ["attention_mask", "input_ids", "position_ids"]
                        and event["input_shapes"] == dict.fromkeys(("attention_mask", "input_ids", "position_ids"), [1, 128])
                        and event["logits_shape"] == row["logits_shape"] and event["logits_dtype"] == identity["output_dtype"], "actual tensor/default/full-output contract differs")
                    cache_contract(event, identity)
                    require(event["start_ns"] <= event["input_move_start_ns"] <= event["input_move_end_ns"] <= event["forward_start_ns"]
                        and event["forward_end_ns"] <= event["materialize_start_ns"] <= event["materialize_end_ns"] <= event["end_ns"],
                        "input/forward/materialization partitions overlap or escape execution")
                    require(event["input_h2d_bytes"] == 3072 and event["output_d2h_bytes"] == value.numel()*value.element_size()
                        and event["materializer_logit_source_device"] == "cuda:0" and event["materializer_logit_target_device"] == "cpu",
                        "public actual input/output materialization differs")
                    cache_contract(event["materialized_cache"], identity)
                    for field in ("input_event_ms", "forward_event_ms", "materialize_event_ms"):
                        require(type(event[field]) in {int, float} and math.isfinite(event[field]) and event[field] >= 0,
                                "unknown/nonfinite completed CUDA-event interval")
                    plan_call = observed["cache"]["calls"][index]
                    require(event["start_ns"] <= plan_call["start_ns"] < plan_call["end_ns"] <= event["end_ns"],
                            "plan call is not inside its worker execution")
                    require(event["input_value_reads"] is (spec["mode"] == "instrumented"), "instrumentation mode identity differs")
                    if spec["mode"] == "instrumented":
                        require(event["kwargs"] == {k: p.contract(identity)[k] for k in ("input_ids", "attention_mask", "position_ids")}, "worker mask/position/input values differ")
                    else:
                        require("kwargs" not in event, "lean mode contains synchronizing CUDA value reads")
                    require(row["reply_slot"] == dict(received=index+1, consumed=index+1, pending=0, peak_pending=1), "wire slot not released before next request")
                    memory(row["client_memory"], spec, client=True)
                return dict(phase=row["phase"], response_ms=(row["output_received_ns"]-row["request_start_ns"])/1e6,
                            close_ms=(row["close_end_ns"]-row["close_start_ns"])/1e6,
                            capture_ms=(row["capture_end_ns"]-row["capture_start_ns"])/1e6,
                            completed_stream_intervals_ms={k: (row if role == "native" else event)[k]
                                for k in ("input_event_ms", "forward_event_ms", "materialize_event_ms")})
            checks(f"{role}.request_{index:03d}", request)
    def retained():
        fp = public["fingerprint"]
        instance = public["registered"]["models"][fp]["instance"]
        count = len(p.phases(spec, "public"))
        require(len(worker["loads"]) == len(worker["lifecycle"]) == 1
                and len(worker["forwards"]) == len(observed["forwards"]) == count, "extra load/retirement/worker forward")
        require(public["initial"]["models"] == public["initial"]["registrations"] == {} and public["initial"]["forward_count"] == 0, "initial worker not cold")
        inventory(public["registered"], spec, fp, instance, resident=True, cold=True)
        snapshots = [public["registered"]]
        for index, row in enumerate(public["requests"]):
            ob = row["after"]
            inventory(ob, spec, fp, instance, resident=True)
            require(ob["registrations"][fp] == public["registered"]["registrations"][fp]
                and ob["ring_storage"] == public["registered"]["ring_storage"]
                and ob["models"][fp]["parameters"] == public["registered"]["models"][fp]["parameters"],
                "resident weight bindings changed inside retained block")
            if index:
                require(ob["models"][fp]["buffers"] == public["requests"][0]["after"]["models"][fp]["buffers"],
                        "auxiliary bindings changed after first forward")
            require(ob["forward_count"] == index+1 and ob["monotonic_ns"] >= row["capture_end_ns"], "observation/forward count differs")
            event = worker["forwards"][index]
            require(event["owner"] == row["owner"] and event["instance"] == instance and event["name"] == identity["model_id"]
                    and event["success"] is True and event["diagnostic_copy_observer"] is (spec["mode"] == "instrumented"), "actual service execution/mode differs")
            original = spec["mode"] == "lean"
            methods = event["diagnostic_method_identity"]
            require(methods["to_is_original"] is methods["copy_is_original"] is original
                    and methods["to_is_observer"] is methods["copy_is_observer"] is not original, "copy wrapper mode unobserved")
            if original:
                require(all(v is None for v in ob["copy_totals"].values()) and ob["copy_observation_status"] == "UNEVALUATED", "disabled movement reported as zero")
            snapshots.append(ob)
        inventory(public["final"], spec, fp, instance, resident=False)
        snapshots.append(public["final"])
        require(all((ob["worker_pid"], ob["worker_start_ticks"]) == (public["initial"]["worker_pid"], public["initial"]["worker_start_ticks"])
                and ob["loads"] == worker["loads"] for ob in snapshots), "worker restarted/model reloaded")
        require(set(public["final"]["sessions"]) == {p.owner(spec, i) for i in range(count)}, "foreign/missing final session owner")
        retired = worker["lifecycle"][0]
        require(retired["action"] == "retire" and retired["fingerprint"] == fp and retired["success"] is True
                and public["block_end_ns"] <= public["retirement_start_ns"] <= retired["start_ns"] < retired["end_ns"] <= public["retirement"]["end_ns"]
                and public["retirement"]["message_type"] == 5 and public["retirement"]["response"]["status"] == "success", "retirement before block end/failed")
        if spec["model"] == "gpt2":
            turnover = public["retirement"]["response"]["turnover"]
            require(turnover["tensor_names"] == 149+24 and turnover["unique_tensor_objects"] == 148+24
                    and turnover["resident_d2h_bytes"] == identity["expected_weight_bytes"]
                    and turnover["auxiliary_d2h_bytes"] == identity["expected_aux_bytes"]
                    and turnover["reusable_ring_bytes"] == identity["expected_ring_bytes"]
                    and turnover["host_retained_unique_storage_bytes"] == identity["expected_weight_bytes"]+identity["expected_aux_bytes"]
                    and turnover["host_detached"] is turnover["retired"] is turnover["device_synchronized"] is True,
                    "GPT2 retirement named/unique transfer receipt differs")
        return dict(one_retained_model=True, final_sessions_cleaned=count)
    checks("public.retained_placement_and_lifecycle", retained)
    cache = checks("actual_plan_cache_counters_and_invocations", lambda: audit_cache(observed["cache"],
        [p.owner(spec, i) for i in range(len(p.phases(spec, "public")))]))
    return dict(schema=SCHEMA, qualified=all(row["passed"] for row in checks.rows), checks=checks.rows,
        model=spec["model"], mode=spec["mode"], stage=spec["stage"], contract_sha256=spec["contract_sha256"],
        cache=cache, publication_statistics=False, performance_comparison=False,
        endpoint_caveat="native retained CPU output versus complete public wire response; partitions are not causal attribution")


def source_check(root, role):
    verify(root)
    source, status, boundary = (read(root / name) for name in ("source_manifest.json", "status.json", "source_boundary.json"))
    require(status["schema"] == "r9aj-p128-status/1" and status["role"] == role and
            all(status[k] is True for k in ("completed", "source_unchanged", "checkpoint_unchanged"))
            and boundary == dict(unchanged=True, changed_sources=[]), "source/role/checkpoint boundary failed")
    require(status["environment"]["torch"] == p.actual.original.PINNED_TORCH
            and status["environment"]["transformers"] == p.actual.original.PINNED_TRANSFORMERS, "unqualified environment")
    spec = p.load_scope(root / "protocol.json", verify_payloads=False)
    require(status["scope_sha256"] == p.fingerprint(spec) and status["contract_sha256"] == spec["contract_sha256"]
            and status["mode"] == spec["mode"], "source status scope/mode identity differs")
    rows = source["files"]
    require(len({r["file"] for r in rows}) == len(rows) and rows, "empty/duplicate sources")
    for row in rows:
        require((root / row["file"]).resolve().is_relative_to(root.resolve())
                and digest(root / row["file"]) == row["sha256"], "copied source changed/escaped capture")
    required = {"executed_source/OSDI_Evaluation/resubmission_replay/campaign_readiness/"+name
                for name in ("guard.py", "__init__.py", "forward/service.py", "forward/protocol.py")}
    required |= {"executed_source/djinn/server/"+name for name in ("meta_simulator.py", "hybrid_executor.py", "server.py")}
    require(required <= {r["file"] for r in rows}, "producer source closure missing")
    return p.fingerprint({r["file"]: r["sha256"] for r in rows if r["file"].endswith(".py")})


def guard_check(path, root, spec, role):
    path, root = Path(path), Path(root).resolve()
    status = read(path)
    require(status["schema"] == "r9ai-exclusive-functional-guard/2" and status["execution_profile"] == "exclusive_functional"
        and status["performance_comparison"] is False and status["returncode"] == 0 and status["failure"] is None
        and status["scope_and_checkpoints_unchanged"] is True and status["monitor_failures"] == [], "failed/missing guard")
    require(all(status[field] == spec[field] and type(status[field]) is type(spec[field])
                for field in ("monitor_query_timeout_s", "monitor_nominal_period_s")), "guard monitor policy differs")
    binding = status["scope_binding"]
    require(binding["lane"] == "forward" and binding["guard_adapter"] == "OSDI_Evaluation.resubmission_replay.campaign_readiness.guard"
        and binding["scope_sha256"] == p.fingerprint(spec) and binding["role"] == role and binding["out"] == str(root)
        and binding["profile"] == spec["profile"], "foreign guard module/role/scope binding")
    scope_path = Path(binding["scope_path"])
    require(read(scope_path) == spec and digest(scope_path) == binding["scope_file_sha256"], "guard scope file changed")
    command = status["command"]
    require(len(command) == 10 and command[1:] == ["-B", "-m", MODULE, role, "--scope", str(scope_path), "--out", str(root), "--i-have-gpu-approval"], "unqualified launch command")
    cleanup = status["group_cleanup"]
    require(cleanup["cleanup_complete"] is True and cleanup["active_remaining"] == [] and cleanup["observation_error"] is None
        and cleanup["created_pgid"] == status["owned_process_group"] and status["final_own"] == []
        and status["peer_termination_attempts"] == 0 and all(sig in {9, 15} for sig in cleanup["signals"]), "owned process group survives/foreign cleanup")
    require(status["sampled_not_enforced"] is True and status["own_limit_bytes"] == spec["device_limit_bytes"]
        and status["headroom_bytes"] == spec["device_headroom_bytes"] and status["host_limit_bytes"] == spec["host_budget_bytes"]
        and status["host_headroom_bytes"] == spec["host_headroom_bytes"], "guard budgets differ")
    first, final = status["initial"], status["final"]
    prior.monitor_snapshot(first, spec)
    start, deadline, end = (status[key] for key in ("active_start_ns", "active_deadline_ns", "active_end_ns"))
    require(first["snapshot_end_ns"] <= start <= end <= deadline == start + spec["deadline_s"] * 10**9
            and end <= final["snapshot_start_ns"], "guard active deadline differs")
    require(first["name"] == final["name"] == "NVIDIA A40" and first["uuid"] == final["uuid"]
        and first["processes"] == final["processes"] == [] and first["free_bytes"] >= spec["device_limit_bytes"] + spec["device_headroom_bytes"]
        and final["free_bytes"] >= spec["device_headroom_bytes"], "GPU hardware/ownership/headroom differs")
    require(status["initial_host"]["host_available_bytes"] >= spec["host_budget_bytes"] + spec["host_headroom_bytes"]
        and status["final_host"]["host_available_bytes"] >= spec["host_headroom_bytes"]
        and status["final_host"]["host_processes"] == [] and status["final_host"]["own_host_rss_bytes"] == 0, "host boundary differs")
    for field in ("census", "log"):
        target = (path.parent / status[field + "_file"]).resolve()
        require(target.is_relative_to(path.parent.resolve()) and digest(target) == status[field + "_sha256"], "guard sidecar missing/changed/escaping")
    rows = [json.loads(line) for line in (path.parent / status["census_file"]).read_text().splitlines()]
    require(rows, "no guard samples")
    previous = first["snapshot_end_ns"]
    for row in rows:
        prior.monitor_snapshot(row, spec, previous, active_deadline_ns=deadline)
        previous = row["snapshot_end_ns"]
        require(start <= row["snapshot_start_ns"] <= row["snapshot_end_ns"] <= end
            and row["uuid"] == first["uuid"] and row["name"] == "NVIDIA A40" and row["peers"] == []
            and row["processes"] == row["own"] and row["own_gpu_bytes"] == sum(x["memory_bytes"] for x in row["own"]) <= spec["device_limit_bytes"]
            and row["free_bytes"] >= spec["device_headroom_bytes"] and row["host_available_bytes"] >= spec["host_headroom_bytes"]
            and row["own_host_rss_bytes"] == sum(x["rss_bytes"] for x in row["host_processes"]) <= spec["host_budget_bytes"], "sampled resource/ownership bound differs")
    prior.monitor_snapshot(final, spec, previous)
    return dict(uuid=first["uuid"], name=first["name"], driver=first["driver"], samples=len(rows))


def public_data(root, spec):
    report, worker = read(root / "result.json"), read(root / "worker_trace.json")
    if spec["mode"] == "instrumented":
        artifact = read(root / "copy_ledger.json")
        report = ledger.resolver(artifact)(report)
        sender = read(root / "observer_delta_sender.json")
        require(artifact["events"] == worker["copies"] and sender["sha256"] == artifact["sha256"]
            and sender["frames"] == artifact["frames"] and sender["final_count"] == len(worker["copies"])
            and sender["worker"] == artifact["worker"] == [report["final"]["worker_pid"], report["final"]["worker_start_ticks"]]
            and sender["transmitted_copy_events"] == artifact["transmitted_copy_events"] == len(worker["copies"])
            and sender["listener_restored"] is True, "copy ledger missing/replayed/contradictory")
        copy_history(report, spec)
    else:
        require(report["observation_evidence"] == "raw_frames_copy_telemetry_UNEVALUATED", "lean observer mode differs")
        for row in report["requests"]:
            require(row["after"]["copy_events"] == worker["copies"][:row["after"]["copy_count"]], "lean captured setup-copy prefix changed")
    return report, worker


def copy_history(report, spec):
    """Validate every observed prefix and the separately charged movement phases."""
    observations = [report["initial"], report["registered"]] + [row["after"] for row in report["requests"]] + [report["final"]]
    identity = spec["models"][spec["model"]]
    previous = dict.fromkeys(ledger.TOTAL_KEYS, 0)
    previous_count = 0
    for index, ob in enumerate(observations):
        events = ob["copy_events"]
        for event in events:
            ledger.signature(dict(event))
            source, target = ("cpu", "cuda:0") if event["direction"] == "h2d" else ("cuda:0", "cpu")
            require((event["source_device"], event["target_device"]) == (source, target), "copy direction contradicts source/target devices")
        require(ob["copy_count"] == len(events), "snapshot copy count differs from saved prefix")
        totals = {key: sum(event["bytes"] for event in events if key == event["role"]+"_"+event["direction"]+"_bytes")
                  for key in ledger.TOTAL_KEYS}
        require(totals == ob["copy_totals"] and all(event["end_ns"] <= ob["monotonic_ns"] for event in events),
                "snapshot copy totals/timestamps contradict prefix")
        delta = {key: totals[key]-previous[key] for key in totals}
        expected = dict.fromkeys(ledger.TOTAL_KEYS, 0)
        if index == 1:
            expected["weight_h2d_bytes"] = identity["expected_ring_bytes"]
        elif index == 2:
            expected["buffer_h2d_bytes"] = identity["expected_aux_bytes"]
        elif index == len(observations)-1:
            expected["weight_d2h_bytes"] = identity["expected_weight_bytes"]
            expected["buffer_d2h_bytes"] = identity["expected_aux_bytes"]
        require(delta == expected, "setup/first auxiliary/request/final movement differs")
        if index:
            if index == 1:
                left, right = report["setup_start_ns"], report["setup_end_ns"]
            elif index == len(observations)-1:
                left, right = report["retirement_start_ns"], report["retirement"]["end_ns"]
            else:
                row = report["requests"][index-2]
                left, right = row["request_start_ns"], row["output_received_ns"]
            require(all(left <= event["start_ns"] < event["end_ns"] <= right for event in events[previous_count:]),
                    "movement event outside declared setup/request/retirement interval")
        previous_count = len(events)
        previous = totals


def evaluate(paths, guards, *, check_link=True):
    paths = {role: Path(root).resolve() for role, root in paths.items()}
    require(set(paths) == set(guards) == {"reference", "native", "public"}, "all three roles and guards required")
    specs, sources, hardware = {}, {}, {}
    for role, root in paths.items():
        specs[role] = p.load_scope(root / "protocol.json", verify_payloads=False)
        sources[role] = source_check(root, role)
        hardware[role] = guard_check(guards[role], root, specs[role], role)
    spec = specs["public"]
    for other in specs.values():
        compatible(spec, other)
    require(specs["native"]["stage"] == spec["stage"] and specs["native"]["mode"] == spec["mode"]
            and len(set(sources.values())) == 1
            and len({(r["uuid"], r["name"], r["driver"]) for r in hardware.values()}) == 1, "paired mode/source/hardware differs")
    public, worker = public_data(paths["public"], spec)
    result = audit(spec, read(paths["reference"] / "result.json"), read(paths["native"] / "result.json"), public, worker,
        read(paths["public"] / "forward_worker.json"), lambda role, name: prior.load_output(paths[role], name))
    tail = read(paths["public"] / "client_tail.json")
    memory(tail["memory"], spec, client=True)
    require(tail["failure"] is None and tail["monotonic_ns"] >= public["episode_end_ns"], "public serialization tail failed")
    for row in public["requests"]:
        wire = paths["public"] / row["wire_file"]
        require(wire.resolve().is_relative_to(paths["public"]) and wire.stat().st_size == row["wire_bytes"] > 0, "complete wire payload missing/truncated")
        decoded, metadata = decode_wire(wire, spec["models"][spec["model"]])
        expected = row["complete_decoded_response"]
        require(metadata["metrics"] == row["metrics"] == expected["metrics"]
            and metadata["status"] == expected["status"] and metadata.get("message") == expected["message"]
            and expected["result"]["shape"] == list(decoded.shape) and expected["result"]["dtype"] == str(decoded.dtype),
            "independent wire decode contradicts saved metadata")
        equal(decoded, prior.load_output(paths["public"], row["logits_file"]), spec["models"][spec["model"]])
        del decoded
    result.update(source_identity=sources["public"], hardware=hardware["public"],
        captures={role: dict(path=str(root), manifest_sha256=digest(root / "manifest.json"),
            guard_path=str(Path(guards[role]).resolve()), guard_sha256=digest(guards[role])) for role, root in paths.items()})
    if check_link and spec["mode"] == "lean":
        link = spec["qualification"]
        require(link is not None and digest(link["path"]) == link["sha256"], "lean qualification receipt absent/changed")
        receipt_path = Path(link["path"])
        verify(receipt_path.parent)
        receipt = read(receipt_path)
        require(receipt["schema"] == SCHEMA and receipt["qualified"] is True and receipt["mode"] == "instrumented"
                and receipt["contract_sha256"] == spec["contract_sha256"] and receipt["source_identity"] == sources["public"], "qualification source/contract/mode differs")
        links = receipt["captures"]
        require(all(digest(Path(row["path"]) / "manifest.json") == row["manifest_sha256"] and
                    digest(row["guard_path"]) == row["guard_sha256"] for row in links.values()), "instrumented capture/guard link changed")
        instrumented = evaluate({role: row["path"] for role, row in links.items()},
            {role: row["guard_path"] for role, row in links.items()}, check_link=False)
        require(instrumented["qualified"] and instrumented["mode"] == "instrumented"
                and instrumented["hardware"]["uuid"] == hardware["public"]["uuid"], "instrumented gate no longer qualifies/same device absent")
        compatible(spec, p.load_scope(Path(links["public"]["path"]) / "protocol.json", verify_payloads=False))
        oracle = prior.load_output(paths["reference"], read(paths["reference"] / "result.json")["requests"][0]["logits_file"])
        linked_public = read(Path(links["public"]["path"]) / "result.json")
        for row in linked_public["requests"]:
            equal(oracle, prior.load_output(links["public"]["path"], row["logits_file"]), spec["models"][spec["model"]])
        result["instrumented_qualification"] = dict(receipt_sha256=link["sha256"], independent_reaudit_qualified=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("reference", "native", "public"):
        parser.add_argument("--" + role, type=Path, required=True)
        parser.add_argument("--" + role + "-guard", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-disabled-public", type=Path)
    parser.add_argument("--cache-disabled-public-guard", type=Path)
    args = parser.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.dont_write_bytecode, "reader requires hidden CUDA and -B")
    paths = {role: getattr(args, role) for role in ("reference", "native", "public")}
    guards = {role: getattr(args, role + "_guard") for role in paths}
    args.out.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(p.__file__), Path(prior.__file__), Path(ledger.__file__),
               Path(sys.modules[verify.__module__].__file__), Path(p.actual.__file__),
               Path(p.old_forward.__file__), Path(p.old_switch.__file__), Path(p.actual.original.__file__),
               Path(sys.modules[prior.memory.__module__].__file__),
               Path(sys.modules[prior.audit_lru_history.__module__].__file__)]
    captured = []
    for index, source in enumerate(sources):
        target = args.out / "executed_source" / f"{index:02d}_{source.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        before = digest(source)
        shutil.copyfile(source, target)
        require(before == digest(source) == digest(target), "reader source changed while capturing")
        captured.append(dict(original=str(source), file=str(target.relative_to(args.out)), sha256=before))
    try:
        input_paths = [root / name for root in paths.values() for name in ("manifest.json", "protocol.json")]
        guard_inputs = list(guards.values())
        if args.cache_disabled_public is not None:
            input_paths += [args.cache_disabled_public / name for name in ("manifest.json", "protocol.json")]
            require(args.cache_disabled_public_guard is not None, "zero-capacity public guard required")
            guard_inputs.append(args.cache_disabled_public_guard)
        for path in guard_inputs:
            status = read(path)
            input_paths += [path, Path(status["scope_binding"]["scope_path"])]
            input_paths += [path.parent / status[field] for field in ("census_file", "log_file")]
        inputs_before = {str(path.resolve()): digest(path) for path in input_paths}
        result = evaluate(paths, guards)
        if args.cache_disabled_public is not None:
            require(args.cache_disabled_public_guard is not None, "zero-capacity public guard required")
            disabled_paths = {**paths, "public": args.cache_disabled_public}
            disabled_guards = {**guards, "public": args.cache_disabled_public_guard}
            disabled = evaluate(disabled_paths, disabled_guards)
            require(result["qualified"] and disabled["qualified"], "both full-output forward arms must qualify before ablation")
            result["cache_ablation"] = cache_ablation(read(paths["public"] / "forward_worker.json")["cache"],
                read(args.cache_disabled_public / "forward_worker.json")["cache"])
            result["cache_disabled_public"] = disabled
            verify(args.cache_disabled_public)
        for root in paths.values():
            verify(root)
        require(all(digest(r["original"]) == r["sha256"] for r in captured), "reader source changed during reduction")
        require(all(digest(path) == value for path, value in inputs_before.items()), "capture/guard/scope inputs changed during reduction")
        result["reader_input_boundaries"] = dict(unchanged=True, sha256_by_path=inputs_before)
    except Exception as exc:
        result = dict(schema=SCHEMA, qualified=False, error=f"{type(exc).__name__}: {exc}")
    for name, value in (("reduction.json", result), ("source_manifest.json", dict(files=captured, invocation=sys.argv))):
        with (args.out / name).open("x") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
    seal(args.out)
    print(json.dumps(dict(qualified=result["qualified"], error=result.get("error"),
        failures=[row for row in result.get("checks", []) if not row["passed"]])))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
