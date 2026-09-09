"""Independent single200 audit; reuse qualified invariants, not the12-row gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, verify, write_json
from OSDI_Evaluation.resubmission_replay.switching_compare import contract, reduce as checks
from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger, protocol as scope
from OSDI_Evaluation.resubmission_replay.switching_policy.policy import audit_lru_history, validate_completed_request

require = checks.require


def read(path):
    def unique(pairs):
        keys = [key for key, _ in pairs]
        require(len(keys) == len(set(keys)), "duplicate JSON key")
        return dict(pairs)
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def owners_complete(public, worker, trace):
    expected = scope.expected_owners(trace)
    require(len(public["requests"]) == len(expected), "public request count differs from trace")
    require([row["owner"] for row in public["requests"]] == expected, "owner vector missing/extra/duplicated")
    require(set(public["final"]["sessions"]) == set(expected), "final session owner set differs")
    require(public["final"]["forward_count"] == len(expected), "final worker forward count differs")
    require([f["owner"] for f in worker["forwards"]] == expected and all(f["success"] is True for f in worker["forwards"]),
            "actual worker forward owners missing/extra/duplicated or failed")
    return len(expected)


def _no_kv(value):
    if isinstance(value, dict):
        require(not ({"past_key_values", "past_key_value", "pkv", "kv_cache", "kv_tensors"} & set(value)), "KV in decoded response")
        for item in value.values():
            _no_kv(item)
    elif isinstance(value, list):
        for item in value:
            _no_kv(item)


def audit(native, baseline, public, worker, native_dir, baseline_dir, public_dir,
          *, load_logits=None, compare_logits=None):
    """Numerical loaders are injectable for CPU tests, never bypassed on capture."""
    load_logits = checks.load_logits if load_logits is None else load_logits
    compare_logits = checks.same_logits if compare_logits is None else compare_logits
    spec, results, summaries = scope.protocol(), [], {}
    trace = spec["trace"]
    def check(name, invoke):
        try:
            value = invoke()
            results.append({"name": name, "passed": True, "detail": value})
            return value
        except Exception as exc:
            results.append({"name": name, "passed": False, "detail": repr(exc)})
            return None
    native_logits = {}
    def reference():
        require(native["completed"] is True and set(native["models"]) == set(contract.MODELS), "native roster incomplete")
        for key, expected in spec["models"].items():
            model = native["models"][key]
            require(all(model[k] == v for k, v in expected.items()), "native identity/geometry/input mismatch")
            require(model["dtype"] == "torch.float16", "native compute dtype changed")
            require(model["generated_ids"] == model["repeat_ids"] and len(model["generated_ids"]) == 50,
                    "native repeated token vectors differ")
            require(len(model["outputs"]) == 2, "native repeat missing")
            value = load_logits(native_dir, model["logits_file"])
            for output in model["outputs"]:
                require(output["generated_ids"] == model["generated_ids"], "native output token contradiction")
                compare_logits(value, load_logits(native_dir, output["final_logits"]))
            compare_logits(value, load_logits(native_dir, model["repeat_logits_file"]))
            native_logits[key] = value
        # Distinctness is separately rechecked against real tensors in evaluate.
        return {"models": 3, "repeats": 2, "unchanged_task_endpoint": True}
    check("native_task_endpoint", reference)
    for name, arm, directory, placement in (("baseline", baseline, baseline_dir, "packed"),
                                            ("public", public, public_dir, "contiguous")):
        footprint = contract.footprints("djinn" if name == "public" else "baseline")
        def history(arm=arm, placement=placement, footprint=footprint):
            require(arm["completed"] is True, "incomplete arm")
            require(arm["setup_start_ns"] < arm["setup_finished_ns"], "missing setup interval")
            require(all(a["service_cycle_end_ns"] <= b["request_start_ns"]
                        for a, b in zip(arm["requests"], arm["requests"][1:])), "overlapping sequential requests")
            return audit_lru_history(trace, footprint, contract.GPU_WEIGHT_BUDGET, arm["requests"], placement)
        policy = check(name + ".independent_policy", history)
        timings = []
        for index, row in enumerate(arm.get("requests", [])):
            def request(row=row, index=index, name=name, directory=directory, arm=arm, footprint=footprint):
                key = trace[index]
                target = native["models"][key]
                require(row["ordinal"] == index and row["model"] == key, "request order differs")
                require(row["setup_finished_ns"] == arm["setup_finished_ns"], "per-row setup boundary differs")
                times = validate_completed_request(row, {"model": key, "revision": target["revision"],
                    "input_ids": target["input_ids"], "generated_ids": target["generated_ids"]})
                checks.generation(row, target, public=name == "public")
                compare_logits(load_logits(directory, row["logits_file"]), native_logits[key])
                copies = checks.transfer_totals(row, public=name == "public")
                require(copies["weight_h2d_bytes"] == (0 if row["hit"] else footprint[key]), "actual H2D differs from activated storage")
                require(copies["buffer_h2d_bytes"] == (0 if row["hit"] else contract.MODELS[key]["expected_aux_bytes"]), "auxiliary H2D differs")
                for role, field in (("weight", "expected_weight_bytes"), ("buffer", "expected_aux_bytes")):
                    require(copies[role + "_d2h_bytes"] == (sum(contract.MODELS[k][field] for k in row["evicted"])
                        if name == "public" else 0), "victim D2H differs")
                if name == "baseline":
                    checks.baseline_inventory(row["inventories"], row["resident_lru_order"])
                    cleanup = row["session_cleanup"]
                    require(cleanup["observed_tensor_objects_before_close"] > 0
                        and cleanup["tensor_objects_still_alive_after_close"] == 0
                        and all(cleanup[k] is True for k in ("ids_is_none", "logits_is_none", "cache_is_none")),
                        "baseline session not cleaned")
                    checks.memory(row["resources"], gpu=True)
                else:
                    wire, owner = row["complete_decoded_response"], scope.expected_owners(trace)[index]
                    require(wire["message_type"] == 6 and wire["status"] == "success", "public response refused")
                    require(wire["metrics"] == row["metrics"] and wire["metrics"]["generation"] == row["generation"], "wire/summary contradiction")
                    _no_kv(wire)
                    compare_logits(load_logits(directory, wire["result"]["tensor_file"]), native_logits[key])
                    require(wire["result"]["shape"] == [1, 1, 50257] and wire["result"]["dtype"] == "torch.float16", "wire endpoint shape/dtype differs")
                    require(row["owner"] == row["returned_session_id"] == row["hints"]["session_id"]
                        == wire["metrics"]["session_id"] == row["close"]["session_id"] == owner, "owner mismatch")
                    require(row["close"]["status"] == "success" and row["close_success"] is True, "close refused")
                    closed = row["close"]["closed"]
                    require(closed["kv_bytes"] == 72 * contract.MODELS[key]["n_layer"] * contract.MODELS[key]["n_embd"] * 4,
                            "closed KV bytes do not match P23/G50 cache boundary")
                    require(all(closed[k] == 0 for k in ("persistent_states", "pending_refs", "pending_executions_cancelled")), "close left work")
                    fp = public["fingerprints"]
                    instances = {k: public["warm_start"]["models"][v]["instance"] for k, v in fp.items()}
                    checks.public_inventory(row["after"], row["resident_lru_order"], fp, instances)
                    checks.public_inventory(row["before"], [] if index == 0 else public["requests"][index - 1]["resident_lru_order"], fp, instances)
                    require(row["fingerprint"] == fp[key]
                        and row["after"]["registrations"][fp[key]]["allocation_start"] == row["offset"], "actual placement mismatch")
                    require(row["before"]["forward_count"] == index and row["after"]["forward_count"] == index + 1, "extra/missing execution")
                    for observation in (row["before"], row["after"]):
                        require(len(observation["loads"]) == 3, "checkpoint reloaded inside trace")
                        require((observation["worker_pid"], observation["worker_start_ticks"]) ==
                            (public["warm_start"]["worker_pid"], public["warm_start"]["worker_start_ticks"]), "worker restarted")
                    require(row["before"]["monotonic_ns"] <= row["request_start_ns"]
                        and row["after"]["monotonic_ns"] >= row["service_cycle_end_ns"], "observer inside timing interval")
                return {"ordinal": index, "model": key, "hit": row["hit"], "miss_class": row["miss_class"], **times, **copies}
            value = check(f"{name}.request_{index:03d}", request)
            if value is not None:
                timings.append(value)
        if policy is not None and len(timings) == len(trace):
            summaries[name] = {"history": policy, "requests": timings,
                "response_total_ns": sum(r["response_ns"] for r in timings),
                "service_cycle_total_ns": sum(r["service_cycle_ns"] for r in timings),
                "episode_span_ns": arm["requests"][-1]["service_cycle_end_ns"] - arm["requests"][0]["request_start_ns"],
                "setup_ns": arm["setup_finished_ns"] - arm["setup_start_ns"],
                "copies": {k: sum(r[k] for r in timings) for k in checks.COPY_KEYS},
                "first_request_by_model": {key: trace.index(key) for key in contract.MODELS}}
    def boundaries():
        require(baseline["spec"] == spec and baseline["initial_resident_models"] == [], "baseline scope/start differs")
        require(baseline["immutable_host_images_unchanged"] is True, "baseline backing changed")
        require([r["model"] for r in baseline["setup"]] == list(contract.MODELS), "baseline cold roster incomplete")
        require(baseline["final"]["resident_models"] == [], "baseline remains resident")
        checks.baseline_inventory(baseline["final"]["inventories"], [])
        checks.memory(baseline["final"]["resources"], gpu=True)
        require(public["schema"] == scope.SCHEMA and public["client_visible_gpus"] == 0
            and public["client_cuda_initialized"] is False, "public profile/client changed")
        checks.memory(public["client_memory"])
        fp = public["fingerprints"]
        require(set(fp) == set(contract.MODELS) and len(set(fp.values())) == 3, "missing/aliased fingerprints")
        require(public["observed_footprint_bytes"] == contract.footprints("djinn"), "cold footprint differs")
        require([r["model"] for r in public["setup"]] == list(contract.MODELS), "public cold roster incomplete")
        for row in public["setup"]:
            require(row["before"]["registrations"] == row["after"]["registrations"] == {}, "setup retirement missing")
            require(set(row["registered"]["registrations"]) == {fp[row["model"]]}, "setup registration missing")
            for observation in (row["before"], row["registered"], row["after"]):
                checks.memory(observation["memory"])
        instances = {k: public["warm_start"]["models"][v]["instance"] for k, v in fp.items()}
        checks.public_inventory(public["warm_start"], [], fp, instances)
        checks.public_inventory(public["final"], [], fp, instances)
        require(len(public["final"]["loads"]) == 3 and len(worker["loads"]) == 3, "checkpoint loads differ")
        owners_complete(public, worker, trace)
        return "200 exact owners/forwards; prepared host models; empty initial/final residency; explicit closes"
    check("complete_setup_final_and_owner_set", boundaries)
    return {"schema": scope.SCHEMA, "qualified": bool(results) and all(v["passed"] for v in results),
        "checks": results, "summaries": summaries, "publication_statistics": False,
        "scope": "one stand-in Zipf pilot; public wire versus native worker endpoints; cold/first-kernel costs explicit"}


def sealed_arm(path, native=False, arm=None):
    manifest = verify(path)
    source = read(path / "source_manifest.json")["files"]
    boundary_rows = read(path / "source_boundary.json")["files"]
    boundary = {v["file"]: v for v in boundary_rows}
    names = {v["file"] for v in source}
    require(len(names) == len(source) and len(boundary) == len(boundary_rows) == len(source)
        and set(boundary) == names and source, "source boundary incomplete/duplicate")
    require(all(digest(path / v["file"]) == v["sha256"] == boundary[v["file"]]["live_sha256"]
        and v["original"] == boundary[v["file"]]["original"] for v in source), "source changed")
    spec = read(path / ("protocol.json" if (path / "protocol.json").is_file() else "spec.json"))
    if native:
        scope.native_compatible(spec)
    else:
        require(spec == scope.protocol(), "arm prospective trace/profile differs")
        require({"executed_source/OSDI_Evaluation/resubmission_replay/switching_pilot/" + name
            for name in ("pilot.py", "protocol.py", "ledger.py")} <= names, "new adapter sources not captured")
    reused = {"executed_source/OSDI_Evaluation/resubmission_replay/switching_compare/" + name
        for name in (("baseline.py", "contract.py") if native or arm == "baseline" else ("public.py", "contract.py"))}
    if not native:
        reused.add("executed_source/OSDI_Evaluation/resubmission_replay/switching_policy/policy.py")
    if arm == "public":
        reused |= {"executed_source/djinn/" + name for name in ("server/model_turnover.py",
            "server/model_cache_v23.py", "server/server.py", "server/hybrid_executor.py",
            "backend/runtime/ring_buffer.py", "backend/runtime/weight_hooks.py")}
    require(reused <= names, "reused driver/runtime sources missing")
    guard = read(path.parent / (path.name + ".guard.status.json"))
    require(guard["returncode"] == 0 and guard["failure"] is None and guard["final_gpu_census"] == [], "guard failure")
    invocation = read(path / "source_manifest.json")["invocation"]
    command = guard["command"]
    require("--out" in invocation and "--out" in command
        and invocation[invocation.index("--out") + 1] == command[command.index("--out") + 1]
        and Path(command[command.index("--out") + 1]).name == path.name, "guard/capture identity differs")
    driver = ("OSDI_Evaluation/resubmission_replay/switching_compare/baseline.py" if native else
              "OSDI_Evaluation/resubmission_replay/switching_pilot/pilot.py")
    positions = [index for index, item in enumerate(command) if item.endswith(driver)]
    role = "reference" if native else arm
    require(len(positions) == 1 and command[positions[0] + 1] == role
        and invocation[0].endswith(driver) and invocation[1] == role, "guard driver/role differs")
    census = [json.loads(v) for v in (path.parent / (path.name + ".guard.census.jsonl")).read_text().splitlines()]
    require(len(census) >= 2 and all(v["foreign"] == [] for v in census), "GPU contamination or missing census")
    return {"files": len(manifest["files"]), "gpu_samples": len(census)}


def evaluate(native_dir, baseline_dir, public_dir):
    import torch
    torch.set_num_threads(1)
    paths = [Path(native_dir), Path(baseline_dir), Path(public_dir)]
    extra = []
    for index, path in enumerate(paths):
        try:
            value = sealed_arm(path, native=index == 0, arm=None if index == 0 else ("baseline" if index == 1 else "public"))
            extra.append({"name": path.name + ".seal_source_guard", "passed": True, "detail": value})
        except Exception as exc:
            extra.append({"name": path.name + ".seal_source_guard", "passed": False, "detail": repr(exc)})
    try:
        artifact = read(paths[2] / "copy_ledger.json")
        sender = read(paths[2] / "observer_delta_sender.json")
        worker = read(paths[2] / "worker_trace.json")
        restored = ledger.resolver(artifact)(read(paths[2] / "result.json"))
        require(artifact["events"] == worker["copies"], "saved ledger differs from independent worker copy record")
        require(sender["listener_restored"] is True and sender["sha256"] == artifact["sha256"]
            and sender["worker"] == artifact["worker"] and sender["frames"] == artifact["frames"]
            and sender["transmitted_copy_events"] == artifact["transmitted_copy_events"] == len(worker["copies"])
            and sender["final_count"] == len(worker["copies"]), "sender/receiver append-only histories differ")
        require(artifact["worker"] == [restored["final"]["worker_pid"], restored["final"]["worker_start_ticks"]], "ledger worker differs")
        tail = read(paths[2] / "client_tail.json")
        checks.memory(tail["memory"])
        require(tail["failure"] is None and tail["monotonic_ns"] > restored["final"]["monotonic_ns"], "client serialization failure/unknown tail")
        extra.append({"name": "lossless_observer_transport_and_ledger", "passed": True,
            "detail": {"actual_copy_events": len(worker["copies"]), "frames": artifact["frames"],
                "logical_full_history_events_without_delta": sender["logical_full_history_events_without_delta"]}})
        native = read(paths[0] / "reference.json")
        values = [checks.load_logits(paths[0], native["models"][k]["logits_file"]) for k in contract.MODELS]
        require(all(not torch.equal(a, b) for index, a in enumerate(values) for b in values[index + 1:]), "native endpoint does not distinguish roster")
        result = audit(native, read(paths[1] / "result.json"), restored, worker, *paths)
    except Exception as exc:
        result = {"schema": scope.SCHEMA, "checks": [{"name": "capture_records", "passed": False, "detail": repr(exc)}], "summaries": {}}
    result["checks"] = extra + result["checks"]
    result["qualified"] = bool(result["checks"]) and all(v["passed"] for v in result["checks"])
    if not result["qualified"]:
        result["unqualified_summaries"] = result.get("summaries", {})
        result["summaries"] = {}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "baseline", "public", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    # Preserve the reused comparison and policy helpers as well as this adapter.
    from OSDI_Evaluation.resubmission_replay.switching_pilot.pilot import sources as source_paths
    out = snapshot(args.out, extra=source_paths())
    before_inputs = {str(path): digest(path / "manifest.json") for path in (args.native, args.baseline, args.public)}
    result = evaluate(args.native, args.baseline, args.public)
    sources = read(out / "source_manifest.json")["files"]
    boundary = [{"file": v["file"], "original": v["original"], "live_sha256": digest(v["original"])} for v in sources]
    unchanged = all(v["sha256"] == b["live_sha256"] for v, b in zip(sources, boundary))
    unchanged &= all(digest(Path(path) / "manifest.json") == value for path, value in before_inputs.items())
    result["checks"].append({"name": "reducer_sources_and_inputs_unchanged", "passed": unchanged})
    result["qualified"] &= unchanged
    if not result["qualified"] and result.get("summaries"):
        result["unqualified_summaries"], result["summaries"] = result["summaries"], {}
    write_json(out / "source_boundary.json", {"files": boundary})
    write_json(out / "reduction.json", result)
    write_json(out / "input_manifests.json", before_inputs)
    seal(out)
    print(json.dumps({"qualified": result["qualified"], "checks": len(result["checks"]),
        "failures": [v for v in result["checks"] if not v["passed"]]}))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
