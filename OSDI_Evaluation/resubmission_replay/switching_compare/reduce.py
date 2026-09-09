"""Independent, fail-closed offline reduction of the bounded R9-AB captures.

This establishes the listed observations on the selected G50 history, not all
runtime correctness, native/public transport equivalence, or statistical speedup.
No acquisition module or Djinn runtime is imported. Saved tensors load CPU-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, verify, write_json
from OSDI_Evaluation.resubmission_replay.switching_compare.contract import (
    MODELS, TRACE, INPUT_IDS, GPU_WEIGHT_BUDGET, HOST_BUDGET, protocol,
    expected_parameter_names, expected_buffer_inventory, footprints,
)
from OSDI_Evaluation.resubmission_replay.switching_policy.policy import (
    audit_lru_history, validate_completed_request,
)

COPY_KEYS = ("weight_h2d_bytes", "weight_d2h_bytes", "buffer_h2d_bytes", "buffer_d2h_bytes")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def load_logits(directory, name):
    import torch
    path = Path(directory) / name
    require(path.resolve().is_relative_to(Path(directory).resolve()), "escaping numerical artifact")
    value = torch.load(path, map_location="cpu", weights_only=True)
    require(torch.is_tensor(value) and list(value.shape) == [1, 1, 50257], "missing full final logits")
    require(value.dtype in (torch.float16, torch.float32), "unexpected raw logits dtype")
    require(bool(torch.isfinite(value).all()), "nonfinite logits")
    # FP16 -> FP32 is lossless. No rounding, tolerance fitting or scores filtering.
    return value.float()


def same_logits(left, right):
    import torch
    require(torch.equal(left, right), "complete final logits differ")


def named(rows):
    require(isinstance(rows, list) and rows, "empty/missing binding inventory")
    values = {row["name"]: row for row in rows}
    require(len(values) == len(rows), "duplicate binding name")
    return values


def parameter_shapes(key):
    """Independent GPT-2-family geometry from the frozen model dimensions."""
    width = MODELS[key]["n_embd"]
    shapes = {"transformer.wte.weight": [50257, width],
              "lm_head.weight": [50257, width], "transformer.wpe.weight": [1024, width],
              "transformer.ln_f.weight": [width], "transformer.ln_f.bias": [width]}
    for i in range(MODELS[key]["n_layer"]):
        prefix = f"transformer.h.{i}."
        for norm in ("ln_1", "ln_2"):
            for leaf in ("weight", "bias"):
                shapes[prefix + norm + "." + leaf] = [width]
        for projection, dims in (("attn.c_attn", [width, 3 * width]),
                                 ("attn.c_proj", [width, width]),
                                 ("mlp.c_fc", [width, 4 * width]),
                                 ("mlp.c_proj", [4 * width, width])):
            shapes[prefix + projection + ".weight"] = dims
            shapes[prefix + projection + ".bias"] = [dims[1]]
    return shapes


def numel(shape):
    result = 1
    for dim in shape:
        require(type(dim) is int and dim > 0, "invalid tensor dimension")
        result *= dim
    return result


def memory(row, *, gpu=False):
    for key in ("rss_bytes", "peak_rss_bytes"):
        require(type(row[key]) is int and 0 < row[key] <= HOST_BUDGET, "unknown/excess host memory: " + key)
    require(row["rss_bytes"] <= row["peak_rss_bytes"], "RSS exceeds peak")
    if gpu:
        for key in ("cuda_allocated_bytes", "cuda_reserved_bytes", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes"):
            require(type(row[key]) is int and row[key] >= 0, "unknown device memory: " + key)
        require(row["cuda_allocated_bytes"] <= row["cuda_reserved_bytes"], "live exceeds reserved device bytes")


def generation(row, native, *, public=False):
    g = row["generation"] if public else row
    ids = row["generated_ids"]
    require(g["requested_new_tokens"] == g["generated_token_count"] == 50, "not actual fixed G50")
    require(g["stop_on_eos"] is False and g["stop_reason"] == "max_new_tokens", "generation mode changed")
    require(g["eos_token_ids"] == native["eos_token_ids"], "EOS identity changed")
    positions = [i for i, token in enumerate(ids) if token in g["eos_token_ids"]]
    require(g["eos_position"] == (positions[0] if positions else None), "incorrect EOS observation")
    if public:
        require(g["contract"] == "generation/1" and g["generated_ids"] == ids, "generation response contradiction")
        require(g["pending_suffix"] == ids[-1:] and g["cached_generated_tokens"] == 49, "pending/cache boundary contradiction")


def public_inventory(obs, active, fingerprints, instances, *, all_models=True):
    require(set(obs["registrations"]) == {fingerprints[k] for k in active}, "observed registrations contradict residency")
    require(set(obs["cached_fingerprints"]) == set(obs["registrations"]), "cache/ring resident disagreement")
    require(obs["ring_capacity_bytes"] == obs["text_capacity_bytes"] == GPU_WEIGHT_BUDGET,
            "physical Text/ring capacity differs from prospective profile")
    require(obs["ring_backing"] == "vmu_text_tail", "ring not backed by declared arbiter")
    memory(obs["memory"])
    memory({**obs["memory"], **{k: obs[k] for k in (
        "cuda_allocated_bytes", "cuda_reserved_bytes", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes")}}, gpu=True)
    if all_models:
        require(set(obs["models"]) == set(fingerprints.values()), "model inventory incomplete")
        require(set(obs["retired_fingerprints"]) == set(fingerprints.values()) - set(obs["registrations"]), "retired inventory mismatch")
    ranges = []
    for key, fp in fingerprints.items():
        m = obs["models"][fp]
        require(m["name"] == MODELS[key]["model_id"] and m["revision"] == MODELS[key]["revision"], "worker model identity mismatch")
        require(m["instance"] == instances[key] and m["attention"] == "eager", "model replaced/reloaded or attention changed")
        params, buffers = named(m["parameters"]), named(m["buffers"])
        require(set(params) == expected_parameter_names(key), "parameter coverage incomplete")
        expected = expected_buffer_inventory(key)
        require(set(buffers) == set(expected), "buffer coverage incomplete")
        for name, value in buffers.items():
            require(all(value[k] == expected[name][k] for k in ("shape", "dtype", "bytes", "persistent")), "buffer geometry changed")
        resident = key in active
        require(m["retired_marker"] is (not resident), "retirement fence marker disagrees")
        if resident:
            reg = obs["registrations"][fp]
            left, right = reg["allocation_start"], reg["allocation_end"]
            size = MODELS[key]["expected_ring_bytes"]
            require(0 <= left < right <= GPU_WEIGHT_BUDGET and right - left == size, "invalid own allocation")
            require(reg["aligned_footprint_bytes"] == reg["resident_bytes"] == size, "footprint mismatch")
            require(reg["streamed_bytes"] == reg["streaming_slot_count"] == 0, "selected fully-resident profile changed")
            intervals = sorted(reg["allocation_intervals"])
            require(intervals and intervals[0][0] == left and intervals[-1][1] == right,
                    "incomplete own registration intervals")
            require(all(a < b for a, b in intervals) and all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])), "overlapping own intervals")
            ranges.append((left, right))
        shapes = parameter_shapes(key)
        parameter_intervals = {}
        for name, value in params.items():
            require(value["dtype"] == "torch.float16" and value["shape"] == shapes[name]
                    and value["bytes"] == 2 * numel(shapes[name]), "parameter shape/dtype/size changed")
            require(value["ring_bound"] is resident, "parameter ring binding contradicts residency")
            if resident:
                require(value["device"].startswith("cuda") and value["storage"] == obs["ring_storage"], "active parameter not in ring")
                start = value["pointer"] - obs["ring_base_pointer"]
                require(left <= start < start + value["bytes"] <= right, "parameter outside OWN model allocation")
                parameter_intervals.setdefault((start, start + value["bytes"]), set()).add(name)
            else:
                require(value["device"] == "cpu" and value["pinned"] is True, "retired parameter not pinned host")
        if resident:
            for names in parameter_intervals.values():
                require(len(names) == 1 or names == {"transformer.wte.weight", "lm_head.weight"}, "unrelated parameters alias one ring view")
            spans = sorted(parameter_intervals)
            require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "unrelated parameter ring views overlap")
        for value in buffers.values():
            require(value["device"].startswith("cuda") if resident else value["device"] == "cpu", "buffer residency differs from model")
        require(params["transformer.wte.weight"]["pointer"] == params["lm_head.weight"]["pointer"], "tied binding split")
    ranges.sort()
    require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "neighbor model allocations overlap")
    require(obs["kv_sessions"] == [] and obs["live_state_entries"] == 0, "live KV/persistent state after close")
    for s in obs["sessions"].values():
        require(s["state"] == "cleaned" and s["reference_count"] == {} and s["refs"] == 0
                and s["cleanup_in_progress"] is False, "session remains owned after close")


def baseline_inventory(inventories, active):
    require(set(inventories) == set(MODELS), "baseline model inventory incomplete")
    all_storage_ids = []
    for key, inv in inventories.items():
        require(inv["resident"] is (key in active), "baseline residency contradicts LRU")
        require(inv["weight_storage_bytes"] == MODELS[key]["expected_weight_bytes"] and
                inv["auxiliary_buffer_storage_bytes"] == MODELS[key]["expected_aux_bytes"], "unique storage budget changed")
        binding = named(inv["bindings"])
        require(set(binding) == expected_parameter_names(key) | set(expected_buffer_inventory(key)), "baseline parameter/buffer coverage incomplete")
        host = {s["storage_group"]: s for s in inv["authoritative_host"]}
        dev = {s["storage_group"]: s for s in inv["device_copy_storage"]}
        require(len(host) == len(inv["authoritative_host"]) and host, "empty/duplicate pinned storage inventory")
        require(len(dev) == len(inv["device_copy_storage"]), "duplicate device storage inventory")
        all_storage_ids.extend(s["storage_id"] for s in list(host.values()) + list(dev.values()))
        require(set(host) == {x["storage_group"] for x in binding.values()}, "missing authoritative storage group")
        require(set(dev) == (set(host) if key in active else set()), "extra/missing device copies")
        for item in host.values():
            require(item["pinned"] is True and item["device"] == "cpu" and item["bytes"] > 0, "host image is not pinned")
        kind_by_group = {}
        for item in binding.values():
            group = item["storage_group"]
            require(kind_by_group.get(group, item["kind"]) == item["kind"], "mixed storage group accounting")
            kind_by_group[group] = item["kind"]
        for kind, field in (("weight", "expected_weight_bytes"), ("buffer", "expected_aux_bytes")):
            require(sum(s["bytes"] for group, s in host.items() if kind_by_group[group] == kind) == MODELS[key][field],
                    "physical unique host bytes contradict claimed budget")
        for group, item in dev.items():
            require(item["bytes"] == host[group]["bytes"] and item["storage_id"] != host[group]["storage_id"],
                    "device copy size/identity contradicts host storage")
        shapes = parameter_shapes(key)
        for name, item in binding.items():
            target = (dev if key in active else host)[item["storage_group"]]
            require(item["storage_id"] == target["storage_id"] and item["device"] == target["device"], "binding not in corresponding storage")
            require(item["device"].startswith("cuda") if key in active else item["device"] == "cpu", "baseline stale device binding")
            require(item["logical_bytes"] > 0 and item["storage_offset"] >= 0, "invalid tensor view")
            shape, stride = item["shape"], item["stride"]
            require(len(shape) == len(stride) and all(type(s) is int and s >= 0 for s in stride), "invalid tensor strides")
            element_bytes = 1 if item["dtype"] == "torch.bool" else 2
            require(item["logical_bytes"] == numel(shape) * element_bytes, "logical shape bytes mismatch")
            span = item["storage_offset"] + sum((n - 1) * s for n, s in zip(shape, stride)) + 1
            require(span * element_bytes <= target["bytes"], "view extends beyond physical storage")
            if name in expected_parameter_names(key):
                require(item["shape"] == shapes[name] and item["dtype"] == "torch.float16"
                        and item["kind"] == "weight", "baseline parameter geometry")
            else:
                expected = expected_buffer_inventory(key)[name]
                require(item["shape"] == expected["shape"] and item["dtype"] == expected["dtype"]
                        and item["logical_bytes"] == expected["bytes"] and item["kind"] == "buffer", "baseline buffer geometry")
        left, right = binding["transformer.wte.weight"], binding["lm_head.weight"]
        require(all(left[k] == right[k] for k in ("storage_id", "storage_group", "shape", "stride", "storage_offset")), "baseline tied aliases changed")
    require(len(all_storage_ids) == len(set(all_storage_ids)), "physical storage identity counted in multiple groups/models")


def transfer_totals(row, *, public=False):
    result = {key: 0 for key in COPY_KEYS}
    if public:
        before, after = row["before"], row["after"]
        require(before["copy_count"] == len(before["copy_events"]) and after["copy_count"] == len(after["copy_events"]), "copy count mismatch")
        require(after["copy_events"][:before["copy_count"]] == before["copy_events"], "copy history rewritten")
        events = after["copy_events"][before["copy_count"]:]
        for e in events:
            require(row["request_start_ns"] <= e["start_ns"] < e["end_ns"] <= row["output_received_ns"], "late/misassigned copy")
            k = e["role"] + "_" + e["direction"] + "_bytes"
            require(k in result and type(e["bytes"]) is int and e["bytes"] > 0, "unknown copy kind/size")
            result[k] += e["bytes"]
        require(row["copy_bytes"] == result, "normalized copies contradict observer")
        for key in COPY_KEYS:
            require(after["copy_totals"][key] - before["copy_totals"][key] == result[key], "copy total delta mismatch")
        ops = [e for e in row["operations"] if e["kind"] in ("h2d", "d2h")]
        require(len(ops) == len(events), "copy timing event omitted")
        for e, op in zip(events, ops):
            require((op["kind"], op["tensor_role"], op["bytes"], op["start_ns"], op["end_ns"]) ==
                    (e["direction"], e["role"], e["bytes"], e["start_ns"], e["end_ns"]), "copy timeline contradiction")
    else:
        for e in row["transfers"]:
            require(e["source_device"] == "cpu" and e["destination_device"].startswith("cuda"), "baseline unexpected transfer direction")
            require(row["request_start_ns"] <= e["start_ns"] < e["end_ns"] <= row["output_received_ns"], "baseline transfer outside response")
            require(type(e["bytes"]) is int and e["bytes"] > 0, "missing baseline transfer bytes")
            result[e["kind"] + "_h2d_bytes"] += e["bytes"]
    require(all(row[k] == result[k] for k in COPY_KEYS), "reported transfers contradict per-copy records")
    return result


def audit_records(native, baseline, public, native_dir, baseline_dir, public_dir):
    """Pure raw-JSON audit except read-only numerical artifact loads.

    Mutation tests use independent deep copies; no seal checks here, so a
    mutation cannot fail merely because its saved JSON hash would have changed.
    """
    checks, summaries = [], {}

    def check(name, callback):
        try:
            detail = callback()
            checks.append({"name": name, "passed": True, "detail": detail})
            return detail
        except Exception as exc:
            checks.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
            return None

    def native_check():
        require(native["completed"] is True and set(native["models"]) == set(MODELS), "incomplete native cohort")
        logits = {}
        for key, model in native["models"].items():
            require(all(model[k] == v for k, v in protocol()["models"][key].items()), "native identity/geometry/input mismatch")
            require(model["dtype"] == "torch.float16", "native compute dtype changed")
            ids = model["generated_ids"]
            require(len(ids) == 50 and all(type(t) is int and t >= 0 for t in ids), "native not G50")
            require(ids == model["repeat_ids"] and len(model["outputs"]) == 2, "native repeated IDs differ")
            for output in model["outputs"]:
                require(output["generated_ids"] == ids, "native output vector contradiction")
                same_logits(load_logits(native_dir, output["final_logits"]), load_logits(native_dir, model["logits_file"]))
            logits[key] = load_logits(native_dir, model["logits_file"])
            same_logits(logits[key], load_logits(native_dir, model["repeat_logits_file"]))
            memory(model["resources"], gpu=True)
        import torch
        require(all(not torch.equal(logits[a], logits[b]) for a, b in (("A", "B"), ("A", "C"), ("B", "C"))), "native numerical endpoint does not distinguish roster")
        return {"models": 3, "repeats_per_model": 2, "tokens_per_request": 50, "final_logits_values": 50257}

    check("native.complete_repeatable_independent_endpoint", native_check)

    for name, arm, path, placement in (("baseline", baseline, baseline_dir, "packed"), ("public", public, public_dir, "contiguous")):
        def arm_history(arm=arm, name=name, placement=placement):
            require(arm["completed"] is True, "arm did not complete")
            require(arm["setup_start_ns"] < arm["setup_finished_ns"], "unknown setup interval")
            require(all(a["service_cycle_end_ns"] <= b["request_start_ns"] for a, b in
                        zip(arm["requests"], arm["requests"][1:])), "overlapping sequential service cycles")
            return audit_lru_history(TRACE, footprints("djinn" if name == "public" else "baseline"),
                                     GPU_WEIGHT_BUDGET, arm["requests"], placement)
        history = check(name + ".independent_lru", arm_history)
        times = []
        for index, row in enumerate(arm.get("requests", [])):
            def request_check(row=row, index=index, name=name, path=path):
                key = TRACE[index]
                n = native["models"][key]
                require(row["model"] == key and row["ordinal"] == index, "wrong request index/model")
                require(row["setup_finished_ns"] == arm["setup_finished_ns"], "row setup boundary differs")
                oracle = {"model": key, "revision": n["revision"], "input_ids": n["input_ids"], "generated_ids": n["generated_ids"]}
                timing = validate_completed_request(row, oracle)
                generation(row, n, public=name == "public")
                same_logits(load_logits(path, row["logits_file"]), load_logits(native_dir, n["logits_file"]))
                copies = transfer_totals(row, public=name == "public")
                required_h2d = 0 if row["hit"] else footprints("djinn" if name == "public" else "baseline")[key]
                require(copies["weight_h2d_bytes"] == required_h2d, "copy provenance differs from actual activation geometry")
                require(copies["buffer_h2d_bytes"] == (0 if row["hit"] else MODELS[key]["expected_aux_bytes"]), "auxiliary H2D missing")
                require(copies["weight_d2h_bytes"] == (sum(MODELS[k]["expected_weight_bytes"] for k in row["evicted"]) if name == "public" else 0), "victim D2H mismatch")
                require(copies["buffer_d2h_bytes"] == (sum(MODELS[k]["expected_aux_bytes"] for k in row["evicted"]) if name == "public" else 0), "victim auxiliary D2H mismatch")
                if name == "baseline":
                    baseline_inventory(row["inventories"], row["resident_lru_order"])
                    s = row["session_cleanup"]
                    require(s["observed_tensor_objects_before_close"] > 0 and s["tensor_objects_still_alive_after_close"] == 0,
                            "baseline leaked generation object")
                    require(all(s[k] is True for k in ("ids_is_none", "logits_is_none", "cache_is_none")), "baseline close incomplete")
                    memory(row["resources"], gpu=True)
                else:
                    wire = row["complete_decoded_response"]
                    require(wire["status"] == "success" and wire["message_type"] == 6, "decoded wire response not success")
                    require(wire["metrics"] == row["metrics"] and wire["metrics"]["generation"] == row["generation"], "wire/summary contradiction")
                    def no_kv_keys(value):
                        if isinstance(value, dict):
                            require(not ({"past_key_values", "kv_cache", "kv_tensors"} & set(value)), "KV appears in decoded response")
                            for v in value.values(): no_kv_keys(v)
                        elif isinstance(value, list):
                            for v in value: no_kv_keys(v)
                    no_kv_keys(wire)
                    require(wire["result"]["shape"] == [1, 1, 50257] and wire["result"]["dtype"] == "torch.float16", "wire numerical shape/dtype")
                    same_logits(load_logits(path, wire["result"]["tensor_file"]), load_logits(native_dir, n["logits_file"]))
                    owner = f"r9ab-{index:03d}-{key}"
                    require(row["owner"] == row["returned_session_id"] == row["hints"]["session_id"] == wire["metrics"]["session_id"] == row["close"]["session_id"] == owner, "session ownership mismatch")
                    require(row["close"]["status"] == "success" and row["close_success"] is True, "close failed")
                    closed = row["close"]["closed"]
                    require(closed["kv_bytes"] == (len(INPUT_IDS) + 49) * MODELS[key]["n_layer"] * MODELS[key]["n_embd"] * 4,
                            "observed close KV bytes do not match actual G50 boundary")
                    require(all(closed[k] == 0 for k in ("persistent_states", "pending_refs", "pending_executions_cancelled")), "unfinished close work")
                    fp = public["fingerprints"]
                    require(row["fingerprint"] == fp[key], "fingerprint mismatch")
                    instances = {k: public["warm_start"]["models"][v]["instance"] for k, v in fp.items()}
                    public_inventory(row["after"], row["resident_lru_order"], fp, instances)
                    require(row["after"]["registrations"][fp[key]]["allocation_start"] == row["offset"],
                            "observed placement differs from independent first fit")
                    before_active = [] if index == 0 else public["requests"][index - 1]["resident_lru_order"]
                    public_inventory(row["before"], before_active, fp, instances)
                    require(row["before"]["forward_count"] == index and row["after"]["forward_count"] == index + 1, "extra/missing worker generation")
                    for obs in (row["before"], row["after"]):
                        require(len(obs["loads"]) == 3, "model reloaded inside trace")
                        require((obs["worker_pid"], obs["worker_start_ticks"]) ==
                                (public["warm_start"]["worker_pid"], public["warm_start"]["worker_start_ticks"]),
                                "worker process identity changed")
                    require(row["before"]["monotonic_ns"] <= row["request_start_ns"] and
                            row["after"]["monotonic_ns"] >= row["service_cycle_end_ns"], "observer inside measured cycle")
                return {"ordinal": index, "model": key, "hit": row["hit"], **timing, **copies}
            value = check(f"{name}.request_{index:03d}", request_check)
            if value is not None:
                times.append(value)
        if history is not None and len(times) == len(TRACE):
            summaries[name] = {"history": history, "requests": times,
                "response_total_ns": sum(t["response_ns"] for t in times),
                "service_cycle_total_ns": sum(t["service_cycle_ns"] for t in times),
                "copies": {k: sum(t[k] for t in times) for k in COPY_KEYS}}

    def boundaries():
        require(baseline["spec"] == protocol() and baseline["initial_resident_models"] == [], "baseline changed contract or nonempty initial state")
        require(baseline["immutable_host_images_unchanged"] is True, "baseline host image mutated")
        require([r["model"] for r in baseline["setup"]] == list(MODELS), "baseline cold roster incomplete")
        for row in baseline["setup"]:
            memory(row["memory"])
        require(baseline["final"]["resident_models"] == [], "baseline final resident storage")
        baseline_inventory(baseline["final"]["inventories"], [])
        memory(baseline["final"]["resources"], gpu=True)
        require(public["client_cuda_initialized"] is False and public["client_visible_gpus"] == 0, "client is not GPU-free")
        memory(public["client_memory"])
        fp = public["fingerprints"]
        require(set(fp) == set(MODELS) and len(set(fp.values())) == 3, "fingerprints missing/aliased")
        require(public["observed_footprint_bytes"] == footprints("djinn"), "measured cold footprints differ from prospective geometry")
        require([r["model"] for r in public["setup"]] == list(MODELS), "public cold roster incomplete")
        for row in public["setup"]:
            require(row["before"]["registrations"] == row["after"]["registrations"] == {}, "cold models not retired between setup visits")
            require(set(row["registered"]["registrations"]) == {fp[row["model"]]}, "cold registration missing/extra")
            for obs in (row["before"], row["registered"], row["after"]):
                memory(obs["memory"])
        instances = {k: public["warm_start"]["models"][v]["instance"] for k, v in fp.items()}
        public_inventory(public["warm_start"], [], fp, instances)
        public_inventory(public["final"], [], fp, instances)
        require(public["final"]["forward_count"] == 12 and len(public["final"]["loads"]) == 3, "unexpected final worker loads/forwards")
        require(len(public["final"]["sessions"]) == 12, "missing close/session observations")
        return "empty start; 3 retained host instances; complete trace; closed sessions; no final model/KV residency"
    check("complete_setup_and_terminal_boundaries", boundaries)
    return {"schema": "r9ab-independent-reduction/1", "qualified": bool(checks) and all(c["passed"] for c in checks),
            "checks": checks, "summaries": summaries,
            "scope": "one instrumented tiny-roster G50 trace, not publication performance or all runtime correctness",
            "timing_caveat": "public wire endpoint versus native worker endpoint; observations outside individual cycles still add episode cost"}


def evaluate(native_dir, baseline_dir, public_dir, *, check_seals=True):
    paths = [Path(native_dir), Path(baseline_dir), Path(public_dir)]
    checks = []
    if check_seals:
        for path in paths:
            try:
                manifest = verify(path)
                source_manifest = read(path / "source_manifest.json")
                source = source_manifest["files"]
                boundary = read(path / "source_boundary.json")["files"]
                require(source and len({r["file"] for r in source}) == len(source), "empty/duplicate executed source manifest")
                source_names = {r["file"] for r in source}
                driver = "public.py" if path == paths[2] else "baseline.py"
                mandatory = {"executed_source/OSDI_Evaluation/resubmission_replay/switching_compare/" + p
                             for p in (driver, "contract.py")}
                if path == paths[2]:
                    mandatory |= {"executed_source/djinn/" + p for p in (
                        "server/model_turnover.py", "server/model_cache_v23.py", "server/server.py",
                        "server/hybrid_executor.py", "backend/runtime/ring_buffer.py", "backend/runtime/weight_hooks.py")}
                require(mandatory <= source_names, "mandatory executed sources missing")
                require(len(boundary) == len(source) and len({r["file"] for r in boundary}) == len(boundary), "missing/duplicate source boundary")
                by_file = {r["file"]: r for r in boundary}
                for item in source:
                    require(digest(path / item["file"]) == item["sha256"] == by_file[item["file"]]["live_sha256"], "executed source changed during acquisition")
                spec_name = "protocol.json" if (path / "protocol.json").exists() else "spec.json"
                require(read(path / spec_name) == protocol(), "capture protocol differs")
                status = read(path.parent / (path.name + ".guard.status.json"))
                require(status["returncode"] == 0 and status["failure"] is None and status["final_gpu_census"] == [], "guard failure/unclean GPU")
                command = status["command"]
                invocation = source_manifest["invocation"]
                require("--out" in command and "--out" in invocation and
                        command[command.index("--out") + 1] == invocation[invocation.index("--out") + 1]
                        and Path(command[command.index("--out") + 1]).name == path.name,
                        "guard does not identify the recorded acquisition (including recoverable copies)")
                census = [json.loads(line) for line in (path.parent / (path.name + ".guard.census.jsonl")).read_text().splitlines()]
                require(len(census) >= 2 and all(row["foreign"] == [] for row in census), "missing/contaminated sampled GPU census")
                checks.append({"name": path.name + ".seal_source_guard", "passed": True, "detail": {"files": len(manifest["files"]), "gpu_samples": len(census)}})
            except Exception as exc:
                checks.append({"name": path.name + ".seal_source_guard", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
    try:
        result = audit_records(read(paths[0] / "reference.json"), read(paths[1] / "result.json"), read(paths[2] / "result.json"), *paths)
    except Exception as exc:
        result = {"schema": "r9ab-independent-reduction/1", "checks": [{"name": "raw_records", "passed": False, "detail": repr(exc)}], "summaries": {}}
    result["checks"] = checks + result["checks"]
    result["qualified"] = bool(result["checks"]) and all(c["passed"] for c in result["checks"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "baseline", "public", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    out = snapshot(args.out, extra=list(Path(__file__).parent.glob("*.py")))
    result = evaluate(args.native, args.baseline, args.public)
    identities = {}
    for name in ("native", "baseline", "public"):
        path = getattr(args, name)
        identities[name] = {"path": str(path), "manifest_sha256": digest(path / "manifest.json"), "guard_sidecars": []}
        for suffix in (".guard.status.json", ".guard.census.jsonl", ".guard.log"):
            original = path.parent / (path.name + suffix)
            target = out / (name + suffix)
            # Preserve external guard evidence with the reduction, not only a
            # mutable pathname. Source capture is already sealed separately.
            import shutil
            shutil.copyfile(original, target)
            require(digest(original) == digest(target), "guard changed during custody copy")
            identities[name]["guard_sidecars"].append({"original": str(original), "file": target.name, "sha256": digest(target)})
    write_json(out / "inputs.json", identities)
    write_json(out / "verdicts.json", result)
    seal(out)
    print(json.dumps({"qualified": result["qualified"], "checks": len(result["checks"]),
                      "failed": [c for c in result["checks"] if not c["passed"]]}))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
