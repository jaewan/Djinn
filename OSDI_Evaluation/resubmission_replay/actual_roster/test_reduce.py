"""CPU negative controls of actual-geometry readers; not acquisition evidence."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch

from OSDI_Evaluation.resubmission_replay.actual_roster import reduce as r
from OSDI_Evaluation.resubmission_replay.original_roster import protocol as old


def scope_metadata():
    models = {}
    for i, key in enumerate(old.KEYS):
        cfg = old.config_values(key)
        geo = r.geometry(key, cfg)
        models[key] = {"model_id": old.ROSTER[key]["model_id"], "revision": str(i + 1) * 40,
                       "config": cfg, "expected_weight_bytes": geo["weight_bytes"],
                       "expected_ring_bytes": geo["weight_bytes"], "expected_aux_bytes": geo["aux_bytes"],
                       "input_ids": old.ids(23, vocab_size=cfg["vocab_size"]),
                       "forward_input_ids": old.ids(128, vocab_size=cfg["vocab_size"])}
    return {"models": models, "gpu_weight_budget_bytes": 25 * 1024**3,
            "ring_capacity_bytes": 25 * 1024**3, "text_capacity_bytes": 26 * 1024**3,
            "device_limit_bytes": 36 * 1024**3, "host_budget_bytes": 96 * 1024**3}


def memory():
    return {"rss_bytes": 100, "peak_rss_bytes": 120, "cuda_allocated_bytes": 20,
            "cuda_reserved_bytes": 30, "cuda_peak_allocated_bytes": 25,
            "cuda_peak_reserved_bytes": 40}


def baseline_inventory(spec, active):
    rows = {}
    for model_index, (key, identity) in enumerate(spec["models"].items()):
        geo = r.geometry(key, identity["config"])
        inventory = {"resident": key in active, "weight_storage_bytes": geo["weight_bytes"],
                     "auxiliary_buffer_storage_bytes": geo["aux_bytes"], "bindings": [],
                     "authoritative_host": [], "device_copy_storage": []}
        for group, (name, value) in enumerate({**geo["parameters"], **geo["buffers"]}.items()):
            host_id = 100000 * (model_index + 1) + group
            gpu_id = host_id + 1000000
            stride = [math_product(value["shape"][n + 1:]) for n in range(len(value["shape"]))]
            inventory["bindings"].append({"name": name, "kind": value["kind"], "storage_group": group,
                "storage_id": gpu_id if key in active else host_id, "device": "cuda:0" if key in active else "cpu",
                "shape": value["shape"], "stride": stride, "storage_offset": 0,
                "dtype": value["dtype"], "logical_bytes": value["bytes"]})
            inventory["authoritative_host"].append({"storage_group": group, "storage_id": host_id,
                "bytes": value["bytes"], "device": "cpu", "pinned": True})
            if key in active:
                inventory["device_copy_storage"].append({"storage_group": group, "storage_id": gpu_id,
                    "bytes": value["bytes"], "device": "cuda:0"})
        rows[key] = inventory
    return rows


def math_product(values):
    result = 1
    for value in values:
        result *= value
    return result


def public_inventory(spec, active=("llama7b", "phi2")):
    fp = {key: "fp-" + key for key in old.KEYS}
    instances = {key: i + 1 for i, key in enumerate(old.KEYS)}
    row = {"models": {}, "registrations": {}, "cached_fingerprints": [fp[k] for k in active],
           "retired_fingerprints": [fp[k] for k in old.KEYS if k not in active],
           "ring_capacity_bytes": spec["ring_capacity_bytes"], "text_capacity_bytes": spec["text_capacity_bytes"],
           "ring_backing": "vmu_text_tail", "ring_base_pointer": 999999,
           "ring_storage": 123, "memory": memory(), **memory(), "kv_sessions": [],
           "live_state_entries": 0, "sessions": {}}
    offset = 0
    for model_index, (key, identity) in enumerate(spec["models"].items()):
        g = r.geometry(key, identity["config"])
        record = {"name": identity["model_id"], "revision": identity["revision"], "instance": instances[key],
                  "attention": "eager", "retired_marker": key not in active, "parameters": [], "buffers": []}
        start, spans = offset, []
        for i, (name, value) in enumerate(g["parameters"].items()):
            part = {"name": name, **value, "device": "cuda:0" if key in active else "cpu",
                    "ring_bound": key in active, "pinned": key not in active,
                    "storage": 123 if key in active else 10000 * (model_index + 1) + i,
                    "pointer": row["ring_base_pointer"] + offset if key in active else i * 16}
            record["parameters"].append(part)
            if key in active:
                spans.append([offset, offset + value["bytes"]])
                offset += value["bytes"]
        for name, value in g["buffers"].items():
            record["buffers"].append({"name": name, **value, "device": "cuda:0" if key in active else "cpu"})
        if key in active:
            row["registrations"][fp[key]] = {"allocation_start": start, "allocation_end": offset,
                "aligned_footprint_bytes": offset - start, "resident_bytes": offset - start,
                "streamed_bytes": 0, "streaming_slot_count": 0, "allocation_intervals": spans}
        row["models"][fp[key]] = record
    return row, fp, instances


def p128_raw_fixture(directory):
    """Self-consistent invented metadata for logic tests, not a GPU capture."""
    from OSDI_Evaluation.resubmission_replay.actual_roster import protocol
    from OSDI_Evaluation.resubmission_replay.actual_roster.test_protocol import receipt_fixture
    spec = protocol.make_scope(receipt_fixture(Path(directory)))
    native = {"schema": "r9ai-p128-reference/1", "completed": True, "timing_comparison": False, "models": {}}
    outputs = {}
    fps = {key: "fp-" + key for key in old.KEYS}
    instances = {key: i + 1 for i, key in enumerate(old.KEYS)}
    worker = {"loads": [], "forwards": [], "lifecycle": []}
    contracts = {"schema": "r9ai-p128-worker/1", "forwards": []}
    owners = []
    def observation(active, present, forward_count, clock, cold=False):
        obs, _, _ = public_inventory(spec, active)
        obs["models"] = {fp: value for fp, value in obs["models"].items() if fp in {fps[k] for k in present}}
        obs["retired_fingerprints"] = [fps[k] for k in present if k not in active]
        if cold:
            for key in active:
                for value in obs["models"][fps[key]]["buffers"]:
                    value["device"] = "cpu"
        obs.update(worker_pid=901, worker_start_ticks=5000, monotonic_ns=clock,
                   forward_count=forward_count, loads=copy.deepcopy(worker["loads"]),
                   sessions={name: {"state": "cleaned", "reference_count": {}, "refs": 0,
                                    "cleanup_in_progress": False} for name in owners})
        return obs
    initial = observation([], [], 0, 1)
    public = {"schema": "r9ai-p128-public/1", "completed": True, "timing_comparison": False,
              "client_visible_gpus": 0, "client_cuda_initialized": False, "client_memory": memory(),
              "fingerprints": fps, "initial": initial, "requests": []}
    for index, (key, identity) in enumerate(spec["models"].items()):
        start, owner = 1000 * (index + 1), "r9ai-p128-" + key
        geo = r.geometry(key, identity["config"])
        value = torch.arange(identity["config"]["vocab_size"], dtype=torch.float32)[None, None, :].expand(geo["p128_shape"])
        cache = {"cache_length": 128, "kv_tensor_bytes": 128 * geo["kv_bytes_per_token"],
                 "kv_tensor_count": 2 * identity["config"]["num_hidden_layers"],
                 "kv_dtypes": ["torch.float16"], "kv_devices": ["cuda:0"]}
        names = [f"native_{key}_{repeat}.pt" for repeat in range(2)]
        for name in names:
            outputs[("p128-reference", name)] = value
        native["models"][key] = {**identity, "forward_contract": r.forward_contract(identity),
            "effective_use_cache": True, "effective_return_dict": True, "resources": memory(),
            "outputs": [{"logits_file": name, "shape": geo["p128_shape"], "dtype": "torch.float32", **cache} for name in names]}
        before = observation([], old.KEYS[:index], index, start)
        worker["loads"].append({"name": identity["model_id"], "revision": identity["revision"],
                                "instance": instances[key], "start_ns": start + 2, "end_ns": start + 5})
        registered = observation([key], old.KEYS[:index + 1], index, start + 7, cold=True)
        metrics = {"session_id": owner}
        path, wire_path = f"public_{key}.pt", f"wire_{key}.pt"
        outputs[("p128-public", path)] = outputs[("p128-public", wire_path)] = value
        row = {"ordinal": index, "model": key, "revision": identity["revision"], "owner": owner,
               "returned_session_id": owner, "input_ids": identity["forward_input_ids"],
               "forward_contract": r.forward_contract(identity), "generated_tokens": 0,
               "hints": {"use_generate": False, "session_id": owner}, "metrics": metrics,
               "fingerprint": fps[key], "before": before, "registered": registered,
               "registration_start_ns": start + 1, "registration_end_ns": start + 6,
               "request_start_ns": start + 10, "output_received_ns": start + 20,
               "close_start_ns": start + 21, "close_end_ns": start + 25, "service_cycle_end_ns": start + 25,
               "close_success": True, "close": {"session_id": owner, "status": "success", "closed": {
                   "kv_bytes": cache["kv_tensor_bytes"], "persistent_states": 0, "pending_refs": 0,
                   "pending_executions_cancelled": 0}},
               "logits_shape": geo["p128_shape"], "logits_dtype": "torch.float32", "logits_file": path,
               "complete_decoded_response": {"message_type": 6, "status": "success", "metrics": metrics,
                   "result": {"shape": geo["p128_shape"], "dtype": "torch.float32", "tensor_file": wire_path}}}
        owners.append(owner)
        row["after"] = observation([key], old.KEYS[:index + 1], index + 1, start + 26)
        row["retirement"] = {"wire_message_type": 5, "response": {"status": "success"},
                             "start_ns": start + 27, "end_ns": start + 30}
        row["after_retirement"] = observation([], old.KEYS[:index + 1], index + 1, start + 31)
        public["requests"].append(row)
        worker["forwards"].append({"owner": owner, "name": identity["model_id"], "instance": instances[key],
                                   "success": True, "start_ns": start + 11, "end_ns": start + 19})
        worker["lifecycle"].append({"action": "retire", "fingerprint": fps[key], "success": True,
                                    "start_ns": start + 28, "end_ns": start + 29})
        contracts["forwards"].append({"owner": owner, "name": identity["model_id"], "revision": identity["revision"],
            "effective_use_cache": True, "effective_return_dict": True,
            "kwargs": {k: r.forward_contract(identity)[k] for k in ("input_ids", "attention_mask", "position_ids")},
            "input_keys": ["input_ids", "attention_mask", "position_ids"], "shape": geo["p128_shape"],
            "dtype": "torch.float32", "start_ns": start + 12, "end_ns": start + 18, **cache})
    public["final"] = observation([], old.KEYS, 3, 5000)
    return {"spec": spec, "native": native, "public": public, "worker": worker, "contracts": contracts}, outputs


def g50_raw_fixture(directory):
    """Invented complete12-request metadata, actual shapes, no model inference."""
    from OSDI_Evaluation.resubmission_replay.actual_roster import protocol
    from OSDI_Evaluation.resubmission_replay.actual_roster.test_protocol import receipt_fixture
    from OSDI_Evaluation.resubmission_replay.switching_policy.policy import plan_lru
    spec = protocol.make_scope(receipt_fixture(Path(directory)))
    native = {"schema": "r9ab-native-g50/1", "completed": True, "models": {}}
    outputs = {}
    for index, (key, identity) in enumerate(spec["models"].items()):
        vocab = identity["config"]["vocab_size"]
        logits = torch.arange(vocab, dtype=torch.float32).reshape(1, 1, vocab) + index
        names, ids = [f"reference_{key}_{i}.pt" for i in range(2)], [vocab - 1] * 50
        for name in names:
            outputs[("reference", name)] = logits
        native["models"][key] = {**identity, "dtype": "torch.float16", "generated_ids": ids,
            "repeat_ids": ids, "logits_file": names[0], "repeat_logits_file": names[1], "eos_token_ids": [2],
            "outputs": [{"generated_ids": ids, "final_logits": name} for name in names], "resources": memory()}
    fp = {key: "fp-" + key for key in old.KEYS}
    instances = {key: i + 1 for i, key in enumerate(old.KEYS)}
    worker = {"loads": [{"name": spec["models"][key]["model_id"], "revision": spec["models"][key]["revision"],
                           "instance": instances[key], "start_ns": 2 + i * 20, "end_ns": 5 + i * 20}
                          for i, key in enumerate(old.KEYS)], "forwards": [], "lifecycle": []}
    events, completed_owners = [], []
    def observe(active, offsets, count, clock, present=None, cold=False):
        present = set(old.KEYS if present is None else present)
        obs, _, _ = public_inventory(spec, active)
        obs["models"] = {k: v for k, v in obs["models"].items() if k in {fp[name] for name in present}}
        obs["retired_fingerprints"] = [fp[k] for k in present if k not in active]
        for key in active:
            reg = obs["registrations"][fp[key]]
            delta = offsets[key] - reg["allocation_start"]
            reg["allocation_start"] += delta
            reg["allocation_end"] += delta
            reg["allocation_intervals"] = [[a + delta, b + delta] for a, b in reg["allocation_intervals"]]
            for part in obs["models"][fp[key]]["parameters"]:
                part["pointer"] += delta
            if cold:
                for part in obs["models"][fp[key]]["buffers"]:
                    part["device"] = "cpu"
        obs.update(worker_pid=901, worker_start_ticks=5000, forward_count=count, monotonic_ns=clock,
                   loads=[v for v in worker["loads"] if v["name"] in {spec["models"][k]["model_id"] for k in present}],
                   copy_count=len(events), copy_events=list(events),
                   copy_totals={name: sum(v["bytes"] for v in events if v["role"] + "_" + v["direction"] + "_bytes" == name) for name in r.COPY_KEYS},
                   sessions={owner: {"state": "cleaned", "reference_count": {}, "refs": 0,
                                     "cleanup_in_progress": False} for owner in completed_owners})
        return obs
    baseline = {"schema": "r9ab-pinned-lru/1", "spec": spec, "completed": True, "setup_start_ns": 1,
                "setup_finished_ns": 100, "initial_resident_models": [], "immutable_host_images_unchanged": True,
                "setup": [{"model": key, "start_ns": 2 + i * 20, "loaded_ns": 4 + i * 20,
                           "pinned_ns": 6 + i * 20, "memory": memory()} for i, key in enumerate(old.KEYS)],
                "requests": [], "final": {"resident_models": [], "inventories": baseline_inventory(spec, []), "resources": memory()}}
    public = {"schema": r.SCOPE_SCHEMA, "completed": True, "setup_start_ns": 1, "setup_finished_ns": 100,
              "fingerprints": fp, "client_visible_gpus": 0, "client_cuda_initialized": False,
              "client_memory": memory(), "observed_footprint_bytes": {k: v["expected_ring_bytes"] for k, v in spec["models"].items()},
              "setup": [], "requests": [], "final_retirements": []}
    def lifecycle(key, kind, start):
        op = {"kind": kind, "model": key, "wire_message_type": 5, "response": {"status": "success"},
              "start_ns": start, "end_ns": start + 3}
        worker["lifecycle"].append({"action": kind, "fingerprint": fp[key], "success": True,
                                    "start_ns": start + 1, "end_ns": start + 2})
        return op
    for index, key in enumerate(old.KEYS):
        start = 10 + index * 20
        public["setup"].append({"model": key, "before": observe([], {}, 0, start, old.KEYS[:index]),
            "registered": observe([key], {key: 0}, 0, start + 1, old.KEYS[:index + 1], cold=True),
            "retirement": lifecycle(key, "retire", start + 2),
            "after": observe([], {}, 0, start + 6, old.KEYS[:index + 1])})
    public["warm_start"] = observe([], {}, 0, 101)
    base_plan = plan_lru(spec["trace"], {k: m["expected_weight_bytes"] for k, m in spec["models"].items()}, spec["gpu_weight_budget_bytes"], "packed")
    pub_plan = plan_lru(spec["trace"], {k: m["expected_ring_bytes"] for k, m in spec["models"].items()}, spec["gpu_weight_budget_bytes"], "contiguous")
    offsets, previous = {}, []
    for index, key in enumerate(spec["trace"]):
        identity, target, start = spec["models"][key], native["models"][key], 1000 * (index + 1)
        owner = f"r9ab-{index:03d}-{key}"
        common = {"ordinal": index, "model": key, "revision": identity["revision"], "input_ids": identity["input_ids"],
            "setup_finished_ns": 100, "request_start_ns": start, "output_received_ns": start + 900,
            "close_ack_ns": start + 950, "service_cycle_end_ns": start + 950, "close_success": True,
            "generated_ids": target["generated_ids"], "generated_token_count": 50, "requested_new_tokens": 50,
            "stop_on_eos": False, "stop_reason": "max_new_tokens", "eos_token_ids": [2], "eos_position": None}
        before = observe(previous, offsets, index, start - 1)
        for arm, planned, role in ((baseline, base_plan[index], "baseline"), (public, pub_plan[index], "public")):
            row = {**planned, **common, "operations": []}
            path = f"{role}_{index:03d}.pt"
            outputs[(role, path)] = outputs[("reference", target["logits_file"])]
            row["logits_file"] = path
            fresh = []
            clock = start + 10
            if role == "public":
                row["before"] = before
                for victim in row["evicted"]:
                    op = lifecycle(victim, "retire", clock)
                    op["role"] = "victim_retirement"
                    row["operations"].append(op)
                    clock += 5
                    for kind, field in (("weight", "expected_weight_bytes"), ("buffer", "expected_aux_bytes")):
                        fresh.append({"role": kind, "direction": "d2h", "bytes": spec["models"][victim][field],
                                      "source_device": "cuda:0", "target_device": "cpu", "start_ns": clock, "end_ns": clock + 1})
                        clock += 2
                    offsets.pop(victim)
                if not row["hit"]:
                    op = lifecycle(key, "reactivate", clock)
                    op["role"] = "activation"
                    row["operations"].append(op)
                    clock += 5
                    offsets[key] = row["offset"]
            if not row["hit"]:
                for kind, field in (("weight", "expected_weight_bytes"), ("buffer", "expected_aux_bytes")):
                    fresh.append({"role": kind, "direction": "h2d", "bytes": identity[field], "source_device": "cpu",
                                  "target_device": "cuda:0", "start_ns": clock, "end_ns": clock + 1})
                    clock += 2
            for event in fresh:
                row["operations"].append({"kind": event["direction"], "tensor_role": event["role"], "bytes": event["bytes"],
                    "role": "activation" if event["direction"] == "h2d" else "victim_retirement",
                    "start_ns": event["start_ns"], "end_ns": event["end_ns"]})
            totals = {name: sum(v["bytes"] for v in fresh if v["role"] + "_" + v["direction"] + "_bytes" == name) for name in r.COPY_KEYS}
            row.update(totals)
            row["operations"] += [{"kind": "forward", "role": "generation", "start_ns": start + 800, "end_ns": start + 890},
                                  {"kind": "close", "role": "session_close", "start_ns": start + 901, "end_ns": start + 950}]
            if role == "baseline":
                row.update(transfers=[{"kind": v["role"], "bytes": v["bytes"], "source_device": v["source_device"],
                                       "destination_device": v["target_device"], "start_ns": v["start_ns"], "end_ns": v["end_ns"]} for v in fresh],
                           inventories=baseline_inventory(spec, row["resident_lru_order"]), resources=memory(),
                           session_cleanup={"observed_tensor_objects_before_close": 66, "tensor_objects_still_alive_after_close": 0,
                                            "ids_is_none": True, "logits_is_none": True, "cache_is_none": True})
            else:
                events.extend(fresh)
                completed_owners.append(owner)
                generation = {k: common[k] for k in ("generated_ids", "generated_token_count", "requested_new_tokens", "stop_on_eos", "stop_reason", "eos_token_ids", "eos_position")}
                generation.update(contract="generation/1", pending_suffix=target["generated_ids"][-1:], cached_generated_tokens=49)
                metrics = {"session_id": owner, "generation": generation}
                wire_path = f"wire_{index:03d}.pt"
                outputs[(role, wire_path)] = outputs[(role, path)]
                row.update(generation=generation, metrics=metrics, owner=owner, returned_session_id=owner,
                           hints={"session_id": owner}, fingerprint=fp[key], copy_bytes=totals,
                           close={"status": "success", "session_id": owner, "closed": {
                               "kv_bytes": 72 * r.geometry(key, identity["config"])["kv_bytes_per_token"],
                               "persistent_states": 0, "pending_refs": 0, "pending_executions_cancelled": 0}},
                           after=observe(row["resident_lru_order"], offsets, index + 1, start + 951),
                           complete_decoded_response={"message_type": 6, "status": "success", "metrics": metrics,
                                "result": {"shape": [1, 1, identity["config"]["vocab_size"]], "dtype": "torch.float32", "tensor_file": wire_path}})
                worker["forwards"].append({"owner": owner, "name": identity["model_id"], "instance": instances[key],
                                            "success": True, "start_ns": start + 805, "end_ns": start + 880})
                previous = row["resident_lru_order"]
            arm["requests"].append(row)
    for index, key in enumerate(previous):
        public["final_retirements"].append(lifecycle(key, "retire", 15000 + index * 10))
    public["final"] = observe([], {}, 12, 16000)
    return {"spec": spec, "native": native, "baseline": baseline, "public": public, "worker": worker}, outputs


class ActualGeometryTests(unittest.TestCase):
    def test_actual_geometry_matches_independent_declared_architectures(self):
        spec = scope_metadata()
        self.assertEqual([m["expected_weight_bytes"] for m in spec["models"].values()],
                         [13476831232, 14483464192, 5559367680])
        self.assertEqual([m["expected_aux_bytes"] for m in spec["models"].values()], [8448, 8192, 8390656])
        self.assertEqual(r.geometry("mistral7b", spec["models"]["mistral7b"]["config"])["kv_bytes_per_token"], 131072)
        self.assertEqual(r.geometry("phi2", spec["models"]["phi2"]["config"])["p128_shape"], [1, 128, 51200])

    def test_config_geometry_not_tiny_or_fixed_vocabulary(self):
        cfg = old.config_values("phi2")
        cfg["vocab_size"] += 17
        derived = r.geometry("phi2", cfg)
        self.assertEqual(derived["parameters"]["lm_head.bias"]["shape"], [51217])
        self.assertEqual(derived["g50_shape"], [1, 1, 51217])
        self.assertGreater(derived["weight_bytes"], 5559367680)

    def test_unqualified_tying_or_extra_parameters_fail(self):
        for field in ("tie_word_embeddings", "qk_layernorm", "attention_bias", "mlp_bias"):
            with self.subTest(field=field):
                cfg = old.config_values("llama7b")
                cfg[field] = True
                with self.assertRaises(ValueError):
                    r.geometry("llama7b", cfg)

    def test_complete_last_element_matters_for_each_actual_vocabulary(self):
        for key in old.KEYS:
            shape = r.geometry(key, old.config_values(key))["g50_shape"]
            original = torch.arange(shape[-1], dtype=torch.float32).reshape(shape)
            r.equal(original, original.clone(), shape)
            bad = original.clone()
            bad[0, 0, -1] += 1
            candidates = [bad, original[:, :, :128], original.half(), original[:, 0], torch.full_like(original, float("nan"))]
            for value in candidates:
                with self.subTest(key=key, shape=tuple(value.shape), dtype=value.dtype):
                    with self.assertRaises(ValueError):
                        r.equal(original, value, shape)

    def test_p128_full_positions_not_final_token(self):
        shape = [1, 128, 32000]
        value = torch.zeros(shape, dtype=torch.float32)
        r.equal(value, value, shape)
        changed = value.clone()
        changed[0, 0, -1] = 1
        with self.assertRaises(ValueError):
            r.equal(value, changed, shape)
        with self.assertRaises(ValueError):
            r.tensor(value[:, -1:], shape)

    def test_g50_token_domain_not_128(self):
        r.tokens([51000] * 50, 51200)
        for bad in ([True] * 50, [51200] * 50, [-1] * 50, [10] * 49):
            with self.subTest(first=bad[:1], length=len(bad)):
                with self.assertRaises(ValueError):
                    r.tokens(bad, 51200)

    def test_generation_contract_mutations(self):
        ids = [49000] * 50
        target = {"config": {"vocab_size": 51200}, "generated_ids": ids, "eos_token_ids": [50256]}
        gen = {"contract": "generation/1", "generated_ids": ids, "pending_suffix": ids[-1:],
               "cached_generated_tokens": 49, "generated_token_count": 50, "requested_new_tokens": 50,
               "stop_on_eos": False, "stop_reason": "max_new_tokens", "eos_token_ids": [50256], "eos_position": None}
        row = {"generated_ids": ids, "generation": gen}
        r.generation(row, target, public=True)
        for field, bad in (("pending_suffix", []), ("cached_generated_tokens", 50),
                           ("stop_on_eos", True), ("generated_token_count", 49),
                           ("eos_token_ids", [2]), ("eos_position", 0)):
            with self.subTest(field=field):
                changed = copy.deepcopy(row)
                changed["generation"][field] = bad
                with self.assertRaises(ValueError):
                    r.generation(changed, target, public=True)


class OwnershipAndResourceTests(unittest.TestCase):
    def test_actual_baseline_inventory_and_negative_controls(self):
        spec = scope_metadata()
        inv = baseline_inventory(spec, {"llama7b", "phi2"})
        r.baseline_inventory(inv, {"llama7b", "phi2"}, spec)
        changes = [("weight_storage_bytes", 0), ("auxiliary_buffer_storage_bytes", 0), ("resident", False)]
        for field, value in changes:
            with self.subTest(field=field):
                changed = copy.deepcopy(inv)
                changed["llama7b"][field] = value
                with self.assertRaises(ValueError):
                    r.baseline_inventory(changed, {"llama7b", "phi2"}, spec)
        for field, value in (("storage_id", -1), ("logical_bytes", 2), ("storage_offset", 1), ("device", "cpu")):
            with self.subTest(binding=field):
                changed = copy.deepcopy(inv)
                changed["llama7b"]["bindings"][0][field] = value
                with self.assertRaises(ValueError):
                    r.baseline_inventory(changed, {"llama7b", "phi2"}, spec)

    def test_public_inventory_actual_intervals_and_cold_buffers(self):
        spec = scope_metadata()
        row, fps, ids = public_inventory(spec)
        r.public_inventory(row, {"llama7b", "phi2"}, spec, fps, ids)
        cold = copy.deepcopy(row)
        for entry in cold["models"][fps["llama7b"]]["buffers"]:
            entry["device"] = "cpu"
        r.public_inventory(cold, {"llama7b", "phi2"}, spec, fps, ids, cold_registered={"llama7b"})
        with self.assertRaises(ValueError):
            r.public_inventory(cold, {"llama7b", "phi2"}, spec, fps, ids)

    def test_public_inventory_binding_census_and_lifetime_mutations(self):
        spec = scope_metadata()
        row, fps, ids = public_inventory(spec)
        mutations = [
            (("ring_capacity_bytes",), 320 * 1024),
            (("text_capacity_bytes",), 128 * 1024**2),
            (("kv_sessions",), ["unclosed"]),
            (("live_state_entries",), 1),
            (("cuda_reserved_bytes",), 37 * 1024**3),
            (("models", fps["llama7b"], "parameters", 0, "pointer"), 0),
            (("models", fps["llama7b"], "parameters", 0, "ring_bound"), False),
            (("models", fps["llama7b"], "parameters", 0, "shape"), [128, 40]),
            (("models", fps["llama7b"], "instance"), 100),
            (("models", fps["llama7b"], "buffers"), []),
            (("models", fps["llama7b"], "buffers", 0, "dtype"), "torch.float16"),
            (("models", fps["mistral7b"], "parameters", 0, "pinned"), False),
            (("registrations", fps["llama7b"], "streamed_bytes"), 1),
            (("registrations", fps["llama7b"], "allocation_intervals"), []),
        ]
        for path, value in mutations:
            with self.subTest(path=path):
                changed = copy.deepcopy(row)
                dest = changed
                for part in path[:-1]:
                    dest = dest[part]
                dest[path[-1]] = value
                with self.assertRaises(ValueError):
                    r.public_inventory(changed, {"llama7b", "phi2"}, spec, fps, ids)

    def test_unknown_is_unevaluated_not_pass(self):
        checks = r.Checks()
        checks("exists", lambda: 1)
        checks("missing", lambda: {}["actual_observation"])
        checks("wrong", lambda: r.require(False, "observed contradiction"))
        verdict = r.result(checks)
        self.assertEqual([x["status"] for x in verdict["checks"]], ["PASS", "UNEVALUATED", "FAIL"])
        self.assertFalse(verdict["qualified"])
        self.assertFalse(verdict["original_model_qualified"])
        self.assertFalse(verdict["public_p128_gpu_qualified"])

    def test_kv_wire_and_json_path_negatives(self):
        for name in ("past_key_values", "past_key_value", "pkv", "kv_cache", "kv_tensors"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    r.no_kv({"metrics": {name: []}})
        with tempfile.TemporaryDirectory() as directory:
            duplicate = Path(directory) / "duplicate.json"
            duplicate.write_text('{"a":1,"a":2}')
            with self.assertRaises(ValueError):
                r.read(duplicate)
            with self.assertRaises(ValueError):
                r.load_output(directory, "../elsewhere.pt")

    def test_reader_imports_no_acquisition_or_runtime(self):
        # Check reader source imports (other test files may import production in
        # the same pytest process). The standalone reader never imports them.
        import ast
        tree = ast.parse(Path(r.__file__).read_text())
        modules = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        self.assertFalse(any(x.startswith("djinn.") or x.endswith((".service", ".baseline", ".public", ".acquire")) for x in modules))
        self.assertFalse(torch.cuda.is_initialized())


class P128CompleteReaderTests(unittest.TestCase):
    def test_full_raw_positive_not_a_gpu_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, outputs = p128_raw_fixture(directory)
            verdict = r.audit_p128(**raw, load=lambda role, name: outputs[(role, name)])
            self.assertTrue(verdict["qualified"], [row for row in verdict["checks"] if not row["passed"]])
            self.assertTrue(verdict["public_p128_gpu_qualified"])
            self.assertFalse(verdict["actual_g50_qualified"])
            self.assertFalse(verdict["performance_comparison"])

    def test_raw_mutations_not_only_seal_discrimination(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, outputs = p128_raw_fixture(directory)
            mutations = [
                (("native", "models", "phi2", "outputs"), []),
                (("native", "models", "llama7b", "forward_contract", "use_cache"), False),
                (("public", "requests", 0, "returned_session_id"), "other"),
                (("public", "requests", 1, "complete_decoded_response", "result", "shape"), [1, 1, 32000]),
                (("public", "requests", 2, "close", "closed", "kv_bytes"), 0),
                (("public", "requests", 0, "close_success"), False),
                (("public", "client_visible_gpus"), 1),
                (("public", "client_memory", "peak_rss_bytes"), 5 * 1024**3),
                (("contracts", "forwards", 0, "kwargs", "position_ids"), [[0] * 128]),
                (("contracts", "forwards", 1, "cache_length"), 127),
                (("contracts", "forwards", 2, "kv_dtypes"), ["torch.float32"]),
                (("worker", "forwards", 2, "success"), False),
                (("worker", "lifecycle", 0, "fingerprint"), "foreign"),
                (("public", "final", "kv_sessions"), ["stale"]),
            ]
            for path, value in mutations:
                with self.subTest(path=path):
                    # Only metadata is copied; complete tensors remain independent
                    # immutable values in the injected loader, not report flags.
                    changed = copy.deepcopy(raw)
                    dest = changed
                    for part in path[:-1]:
                        dest = dest[part]
                    dest[path[-1]] = value
                    verdict = r.audit_p128(**changed, load=lambda role, name: outputs[(role, name)])
                    self.assertFalse(verdict["qualified"], path)

    def test_full_output_mutation_in_native_and_actual_wire(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, outputs = p128_raw_fixture(directory)
            for role, name in (("p128-reference", "native_phi2_1.pt"), ("p128-public", "public_phi2.pt"),
                               ("p128-public", "wire_phi2.pt")):
                with self.subTest(role=role, name=name):
                    changed = outputs[(role, name)].clone()
                    changed[0, 0, -1] += 1
                    def load(wanted_role, wanted_name):
                        return changed if (wanted_role, wanted_name) == (role, name) else outputs[(wanted_role, wanted_name)]
                    self.assertFalse(r.audit_p128(**raw, load=load)["qualified"])


class G50CompleteReaderTests(unittest.TestCase):
    def test_complete12_raw_positive_not_a_gpu_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, outputs = g50_raw_fixture(directory)
            verdict = r.audit(**raw, load=lambda role, name: outputs[(role, name)])
            self.assertTrue(verdict["qualified"], [row for row in verdict["checks"] if not row["passed"]])
            self.assertTrue(verdict["actual_g50_qualified"])
            self.assertFalse(verdict["public_p128_gpu_qualified"])
            self.assertEqual(verdict["policy_histories"]["public"]["requests"], 12)

    def test_full12_complete_endpoint_and_owner_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, outputs = g50_raw_fixture(directory)
            mutations = [
                (("baseline", "requests"), raw["baseline"]["requests"][:-1]),
                (("public", "requests"), raw["public"]["requests"][:-1]),
                (("public", "requests", 11, "close", "session_id"), "foreign"),
                (("public", "requests", 0, "close", "closed", "kv_bytes"), 0),
                (("public", "requests", 0, "generation", "cached_generated_tokens"), 50),
                (("public", "requests", 0, "after", "copy_count"), 0),
                (("public", "requests", 3, "weight_d2h_bytes"), 0),
                (("public", "client_memory", "peak_rss_bytes"), 5 * 1024**3),
                (("baseline", "requests", 0, "weight_h2d_bytes"), 0),
                (("baseline", "requests", 0, "session_cleanup", "cache_is_none"), False),
                (("worker", "forwards", 2, "success"), False),
            ]
            for path, value in mutations:
                with self.subTest(path=path):
                    changed = copy.deepcopy(raw)
                    dest = changed
                    for part in path[:-1]:
                        dest = dest[part]
                    dest[path[-1]] = value
                    self.assertFalse(r.audit(**changed, load=lambda role, name: outputs[(role, name)])["qualified"])
            for role, name in (("reference", "reference_phi2_1.pt"), ("baseline", "baseline_011.pt"),
                               ("public", "public_011.pt"), ("public", "wire_011.pt")):
                with self.subTest(role=role, name=name):
                    changed = outputs[(role, name)].clone()
                    changed[0, 0, -1] += 1
                    def load(wanted_role, wanted_name):
                        return changed if (wanted_role, wanted_name) == (role, name) else outputs[(wanted_role, wanted_name)]
                    self.assertFalse(r.audit(**raw, load=load)["qualified"])


class GuardReaderTests(unittest.TestCase):
    def test_raw_guard_positive_and_negative_controls(self):
        from OSDI_Evaluation.resubmission_replay.actual_roster import protocol
        from OSDI_Evaluation.resubmission_replay.actual_roster.test_protocol import receipt_fixture
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = protocol.make_scope(receipt_fixture(root / "cache"))
            scope_path, capture = root / "protocol.json", root / "capture"
            scope_path.write_text(json.dumps(spec))
            capture.mkdir()
            log = root / "public.log"
            log.write_text("test-only dummy log, no GPU process executed\n")
            census = root / "public.census.jsonl"
            gpu = {"uuid": "test-gpu", "name": "NVIDIA A40", "free_bytes": 44 * 1024**3,
                   "processes": []}
            host = {"host_available_bytes": 200 * 1024**3, "host_processes": [], "own_host_rss_bytes": 0}
            initial_gpu = {**gpu, **monitor_metadata(1_000_000_000)}
            active_start = initial_gpu["snapshot_end_ns"] + 1_000
            active_deadline = active_start + spec["deadline_s"] * 1_000_000_000
            first_timing = monitor_metadata(initial_gpu["snapshot_end_ns"] + 1_000_000_000,
                                            initial_gpu["snapshot_end_ns"], active_deadline_ns=active_deadline)
            observation = {**gpu, **host, **first_timing, "peers": [], "own": [{"pid": 123, "memory_bytes": 100}],
                           "own_gpu_bytes": 100, "processes": [{"pid": 123, "memory_bytes": 100}]}
            final_gpu = {**gpu, **monitor_metadata(observation["snapshot_end_ns"] + 1_000_000_000,
                                                  observation["snapshot_end_ns"])}
            census.write_text(json.dumps(observation) + "\n")
            path = root / "public.status.json"
            state = {"schema": "r9ai-exclusive-functional-guard/2", "returncode": 0, "failure": None,
                "execution_profile": "exclusive_functional", "performance_comparison": False,
                "scope_and_checkpoints_unchanged": True,
                "monitor_query_timeout_s": 30, "monitor_nominal_period_s": 1.0, "monitor_failures": [],
                "active_start_ns": active_start, "active_deadline_ns": active_deadline,
                "active_end_ns": observation["snapshot_end_ns"] + 1_000,
                "scope_binding": {"role": "public", "out": str(capture), "profile": spec["profile"],
                    "scope_sha256": r.roster.fingerprint(spec), "scope_path": str(scope_path), "scope_file_sha256": r.digest(scope_path)},
                "command": [sys.executable, "-B", "-m", "OSDI_Evaluation.resubmission_replay.actual_roster.service",
                            "public", "--scope", str(scope_path), "--out", str(capture), "--i-have-gpu-approval"],
                "group_cleanup": {"cleanup_complete": True, "active_remaining": [], "observation_error": None,
                                  "created_pgid": 123, "signals": []},
                "owned_process_group": 123, "final_own": [], "peer_termination_attempts": 0,
                "sampled_not_enforced": True, "own_limit_bytes": spec["device_limit_bytes"],
                "headroom_bytes": spec["device_headroom_bytes"], "host_limit_bytes": spec["host_budget_bytes"],
                "host_headroom_bytes": spec["host_headroom_bytes"], "initial": initial_gpu, "final": final_gpu,
                "initial_host": host, "final_host": host, "census_file": census.name,
                "census_sha256": r.digest(census), "log_file": log.name, "log_sha256": r.digest(log)}
            path.write_text(json.dumps(state))
            self.assertEqual(r.guard_check(path, capture, spec, "public")["samples"], 1)
            later_final = copy.deepcopy(state)
            later_final["final"] = {**gpu, **monitor_metadata(active_deadline + 1_000_000_000,
                                                              observation["snapshot_end_ns"])}
            path.write_text(json.dumps(later_final))
            late = r.guard_check(path, capture, spec, "public")
            self.assertGreater(late["observation_window_s"], spec["deadline_s"])
            self.assertLess(late["active_acquisition_window_s"], spec["deadline_s"])
            mutations = [("returncode", 2), ("failure", "timeout"), ("scope_and_checkpoints_unchanged", False),
                         ("final_own", [{"pid": 123}]), ("owned_process_group", 456),
                         ("peer_termination_attempts", 1), ("host_limit_bytes", 1), ("own_limit_bytes", 1),
                         ("sampled_not_enforced", False), ("schema", "r9ai-exclusive-functional-guard/1"),
                         ("monitor_failures", [{"query": "gpu_summary", "error": "timeout"}]),
                         ("monitor_query_timeout_s", 3), ("monitor_nominal_period_s", True),
                         ("active_start_ns", initial_gpu["snapshot_start_ns"]),
                         ("active_deadline_ns", active_deadline + 1),
                         ("active_end_ns", active_deadline + 1), ("active_end_ns", False)]
            for field, value in mutations:
                with self.subTest(status=field):
                    changed = copy.deepcopy(state)
                    changed[field] = value
                    path.write_text(json.dumps(changed))
                    with self.assertRaises(ValueError):
                        r.guard_check(path, capture, spec, "public")
            for field, value in (("peers", [{"pid": 999}]), ("processes", [{"pid": 999, "memory_bytes": 100}]), ("own_gpu_bytes", 1),
                                 ("own_host_rss_bytes", 1), ("free_bytes", 0), ("host_available_bytes", 0),
                                 ("interval_since_previous_completed_sample_s", 1.0),
                                 ("gpu_summary_effective_timeout_s", 31.0)):
                with self.subTest(census=field):
                    changed = copy.deepcopy(observation)
                    changed[field] = value
                    census.write_text(json.dumps(changed) + "\n")
                    status = copy.deepcopy(state)
                    status["census_sha256"] = r.digest(census)  # bypass seal to exercise raw gate
                    path.write_text(json.dumps(status))
                    with self.assertRaises(ValueError):
                        r.guard_check(path, capture, spec, "public")


def monitor_metadata(start_ns, previous_completed_ns=None, *, summary_ns=50_000_000, processes_ns=60_000_000,
                     active_deadline_ns=None):
    summary_start = start_ns + 1_000
    summary_end = summary_start + summary_ns
    process_start = summary_end + 1_000
    process_end = process_start + processes_ns
    end_ns = process_end + 1_000
    effective = lambda start: 30.0 if active_deadline_ns is None else min(30.0, (active_deadline_ns - start) / 1e9)
    return {"monitor_query_timeout_s": 30, "snapshot_active_deadline_ns": active_deadline_ns,
            "gpu_summary_effective_timeout_s": effective(summary_start),
            "gpu_processes_effective_timeout_s": effective(process_start), "gpu_summary_start_ns": summary_start,
            "gpu_summary_end_ns": summary_end, "gpu_summary_duration_s": summary_ns / 1e9,
            "gpu_processes_start_ns": process_start, "gpu_processes_end_ns": process_end,
            "gpu_processes_duration_s": processes_ns / 1e9, "snapshot_start_ns": start_ns,
            "snapshot_end_ns": end_ns, "snapshot_duration_s": (end_ns - start_ns) / 1e9,
            "monotonic_ns": end_ns,
            "interval_since_previous_completed_sample_s": None if previous_completed_ns is None else
                (end_ns - previous_completed_ns) / 1e9}


class MonitorTimingReaderTests(unittest.TestCase):
    def test_measured_slow_query_is_not_nominal_one_second_sampling(self):
        spec = {"monitor_query_timeout_s": 30}
        initial = monitor_metadata(1_000_000_000)
        r.monitor_snapshot(initial, spec)
        second = monitor_metadata(initial["snapshot_end_ns"] + 1_000_000_000,
                                  initial["snapshot_end_ns"], summary_ns=7_000_000_000)
        result = r.monitor_snapshot(second, spec, initial["snapshot_end_ns"])
        self.assertGreater(result["interval_since_previous_completed_sample_s"], 8.0)
        self.assertEqual(result["gpu_summary_duration_s"], 7.0)

    def test_missing_boolean_nonfinite_negative_and_arithmetic_controls(self):
        spec = {"monitor_query_timeout_s": 30}
        initial = monitor_metadata(1_000_000_000)
        good = monitor_metadata(initial["snapshot_end_ns"] + 1_000_000_000, initial["snapshot_end_ns"])
        for field in ("gpu_summary_duration_s", "gpu_processes_duration_s", "snapshot_duration_s",
                      "interval_since_previous_completed_sample_s", "gpu_summary_effective_timeout_s",
                      "gpu_processes_effective_timeout_s"):
            for value in (False, None, float("nan"), float("inf"), -1.0, good[field] + .001):
                with self.subTest(field=field, value=value):
                    changed = dict(good)
                    changed[field] = value
                    with self.assertRaises(ValueError):
                        r.monitor_snapshot(changed, spec, initial["snapshot_end_ns"])
        for field in good:
            with self.subTest(missing=field):
                changed = dict(good)
                del changed[field]
                with self.assertRaises((ValueError, KeyError)):
                    r.monitor_snapshot(changed, spec, initial["snapshot_end_ns"])

    def test_scope_bound_clock_order_and_initial_gap_controls(self):
        spec = {"monitor_query_timeout_s": 30}
        initial = monitor_metadata(1_000_000_000)
        changed = dict(initial, interval_since_previous_completed_sample_s=0.0)
        with self.assertRaises(ValueError):
            r.monitor_snapshot(changed, spec)
        for field, value in (("monitor_query_timeout_s", 3), ("monitor_query_timeout_s", 30.0),
                             ("snapshot_start_ns", False), ("snapshot_start_ns", 0), ("gpu_summary_start_ns", float("nan")),
                             ("gpu_processes_start_ns", initial["gpu_summary_end_ns"] - 1),
                             ("monotonic_ns", initial["snapshot_end_ns"] + 1)):
            with self.subTest(field=field):
                changed = dict(initial)
                changed[field] = value
                with self.assertRaises(ValueError):
                    r.monitor_snapshot(changed, spec)

    def test_query_duration_above_limit_even_with_consistent_clocks(self):
        spec = {"monitor_query_timeout_s": 30}
        for field in ("summary_ns", "processes_ns"):
            with self.subTest(query=field):
                value = monitor_metadata(1_000_000_000, **{field: 30_000_000_001})
                with self.assertRaises(ValueError):
                    r.monitor_snapshot(value, spec)

    def test_completed_gap_cannot_be_replaced_with_nominal_period(self):
        spec = {"monitor_query_timeout_s": 30}
        first = monitor_metadata(1_000_000_000)
        second = monitor_metadata(first["snapshot_end_ns"] + 1_000_000_000,
                                  first["snapshot_end_ns"], processes_ns=9_000_000_000)
        second["interval_since_previous_completed_sample_s"] = 1.0
        with self.assertRaises(ValueError):
            r.monitor_snapshot(second, spec, first["snapshot_end_ns"])
        overlapping = monitor_metadata(first["snapshot_end_ns"] - 1, first["snapshot_end_ns"])
        with self.assertRaises(ValueError):
            r.monitor_snapshot(overlapping, spec, first["snapshot_end_ns"])

    def test_remaining_role_time_binds_each_query(self):
        spec = {"monitor_query_timeout_s": 30}
        deadline = 2_000_000_000
        sample = monitor_metadata(1_000_000_000, active_deadline_ns=deadline)
        result = r.monitor_snapshot(sample, spec, active_deadline_ns=deadline)
        self.assertLess(sample["gpu_processes_effective_timeout_s"], 1.0)
        self.assertGreaterEqual(result["snapshot_duration_s"], .11)
        for field, value in (("gpu_summary_effective_timeout_s", 30.0), ("gpu_processes_effective_timeout_s", False),
                             ("snapshot_active_deadline_ns", deadline + 1)):
            with self.subTest(field=field):
                changed = dict(sample)
                changed[field] = value
                with self.assertRaises(ValueError):
                    r.monitor_snapshot(changed, spec, active_deadline_ns=deadline)
        exhausted = monitor_metadata(1_000_000_000, active_deadline_ns=1_020_000_000)
        with self.assertRaises(ValueError):
            r.monitor_snapshot(exhausted, spec, active_deadline_ns=1_020_000_000)


if __name__ == "__main__":
    unittest.main()
