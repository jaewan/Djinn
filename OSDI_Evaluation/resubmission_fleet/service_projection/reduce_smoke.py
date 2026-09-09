"""Independent CPU reduction of the ten-call R9-U public smoke.

Delivered output, physical lifecycle observations and monitoring are separate
gates. Driver exit zero and acquisition-complete flags cannot grant approval.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fleet_common import MODEL, REVISION, REPO, KV_BYTES_PER_TOKEN, capture, digest, identity, seal, verify, write_json
from r9s_histories import extract_reference
from r9s_oracle import reduce_scores

MODE = "qwen2_last_position_v1"
VOCAB = 152_064
CALL_LABELS = ("ordinary_v0", "ordinary_v1", "optin_v0", "optin_v1",
               "g1_ordinary", "g1_optin", "eos_ordinary", "eos_optin", "forward_0", "forward_1")
NATIVE = REPO / "artifacts/resubmission/20260908_r9s/native_workload_8192_v2"
ORACLE = REPO / "artifacts/resubmission/20260908_r9s/fp32_native_workload_8192_v2"
SCOPE = ("One known case, ten public calls: bounded output/plumbing/lifecycle qualification. "
         "G1/EOS/ordinary-forward pairs are local bypass checks, not new FP32 qualifications. "
         "Parking requires an aggregate live-allocator fall plus identified host KV and no device KV; "
         "this does not attribute the entire fall to KV or establish driver-level reuse. "
         "No service speedup, resident capacity, large-pool monitoring, pressure reuse or C2/C3 claim.")


def _object(value):
    return value if type(value) is dict else {}


def _tokens(value, length=None):
    return (type(value) is list and bool(value) and (length is None or len(value) == length)
            and all(type(t) is int and 0 <= t < VOCAB for t in value))


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _ordered(*values):
    return all(_number(v) for v in values) and all(a <= b for a, b in zip(values, values[1:]))


def _plain_equal(left, right):
    try:
        return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return False


def _tensor(value, shape):
    return (torch.is_tensor(value) and value.device.type == "cpu" and value.layout == torch.strided
            and value.dtype == torch.float32 and list(value.shape) == shape
            and bool(torch.isfinite(value).all()))


def _shape(value, expected):
    return type(value) is list and all(type(v) is int for v in value) and value == expected


def _kv_paths(value, path=""):
    hits = []
    if type(value) is dict:
        for key, item in value.items():
            child = path + "/" + str(key)
            if key in {"past_key_values", "past_key_value", "pkv", "kv_cache"}:
                hits.append(child)
            hits.extend(_kv_paths(item, child))
    elif type(value) in (list, tuple):
        for index, item in enumerate(value):
            hits.extend(_kv_paths(item, path + "/" + str(index)))
    return hits


def _projection(generation, kind, opted_in, input_length):
    if not opted_in:
        return "projection" not in generation
    projection = _object(generation.get("projection"))
    long = kind == "long"
    expected = {"head_calls": 2 if long else 1, "full_projection_calls": 1,
                "final_projection_calls": 1 if long else 0,
                "input_positions": input_length + 1 if long else input_length,
                "projected_positions": 2 if long else input_length}
    reason = (None if long else "G1 returns full input-position logits" if kind == "g1"
              else "EOS stopping can return full input-position logits at G1")
    return (projection.get("schema") == "generation-projection/1" and projection.get("mode") == MODE
            and projection.get("enabled") is True and projection.get("first_full_reason") == reason
            and all(type(projection.get(k)) is int and projection[k] == v for k, v in expected.items()))


def _monitor_checks(status):
    data = _object(status)
    queries = data.get("queries")
    complete = type(queries) is list and len(queries) >= 2
    valid_queries = complete and all(
        type(q) is dict and q.get("status") == "ok" and q.get("error") is None
        and type(q.get("processes")) is list
        and _number(q.get("duration_s")) and 0 <= q["duration_s"] <= 5
        for q in queries)
    return {
        "monitor_reported_valid": data.get("valid_capture") is True,
        "monitor_no_failure": data.get("failure") is None and data.get("failures") == [],
        "monitor_driver_exit": type(data.get("returncode")) is int and data["returncode"] == 0,
        "monitor_queries": bool(valid_queries and queries[0].get("phase") == "preflight"
                                and queries[-1].get("phase") == "final"
                                and queries[0]["processes"] == queries[-1]["processes"] == []),
        "monitor_final_gpu_empty": data.get("final_gpu_census") == [],
        "monitor_owned_absent": _object(data.get("owned_process_cleanup")).get("after") == [],
        "monitor_queries_reaped": data.get("census_processes_remaining") == [],
        "monitor_frozen_query_bound": _object(data.get("bounds")).get("query_timeout") == 5,
    }


def reduce_smoke(report, tensor_loader, native_reference, native_tensor_loader, fp32_scores, *,
                 monitor_status=None, exit_record=None, input_record=None, protocol=None, worker_final=None):
    """Reduce supplied raw objects without mutating them or running a model.

Loaders accept a relative filename and return the actual stored tensor/tree.
Filesystem/source-manifest verification is a CLI/caller obligation; the result
explicitly reports it as unverified until that outer binding is performed.
"""
    checks, errors, calls, loaded, numerical, parking = {}, [], {}, {}, [], []

    def check(name, value):
        checks[name] = bool(value)
        if not value:
            errors.append(name)
        return bool(value)

    def load(loader, name, label):
        safe = (type(name) is str and name and not Path(name).is_absolute()
                and ".." not in Path(name).parts and len(Path(name).parts) == 1)
        if not check(label + ".file_name", safe):
            return None
        try:
            return loader(name)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
            check(label + ".load", False)
            errors.append(label + ": " + str(exc))
            return None

    data, source = _object(report), _object(native_reference)
    inputs, selected_protocol = _object(input_record), _object(protocol)
    rows = data.get("rows") if type(data.get("rows")) is list else []
    labels = [r.get("label") if type(r) is dict else None for r in rows]
    check("schema", data.get("schema") == "r9u-public-smoke/1")
    check("ten_unique_offered_calls", labels == list(CALL_LABELS))
    check("protocol_inventory", selected_protocol.get("schema") == "r9u-public-smoke-protocol/1"
          and selected_protocol.get("offered_calls") == list(CALL_LABELS)
          and selected_protocol.get("projection_mode") == MODE)
    check("client_gpu_free", type(data.get("client_visible_gpus")) is int
          and data["client_visible_gpus"] == 0 and data.get("client_cuda_initialized") is False)
    check("no_recorded_acquisition_failure", not any(data.get(k) for k in
          ("failure", "cleanup_errors", "journal_errors")))
    fixture = _object(source.get("fixture"))
    cases = [c for c in fixture.get("rows", []) if type(c) is dict and c.get("id") == "r9r-s000"]
    case = cases[0] if len(cases) == 1 else {}
    case_ok = _tokens(case.get("prompt_ids"), 8192) and _tokens(case.get("tool_ids"), 8)
    check("original_long_case", case_ok and _plain_equal(data.get("case"), case)
          and data.get("case_sha256") == identity(case) and _plain_equal(inputs.get("case"), case)
          and inputs.get("reference_fixture_sha256") == identity(fixture)
          and inputs.get("model") == MODEL and inputs.get("revision") == REVISION)
    run_id = data.get("run_id")
    check("run_identity", type(run_id) is str and bool(re.fullmatch("[a-f0-9]{12}", run_id))
          and inputs.get("run_id") == run_id)
    check("declared_forward_shape", _shape(data.get("expected_forward_shape"), [1, 32, VOCAB]))
    try:
        reference_histories = extract_reference(fixture, source)
        source_gate = reduce_scores(reference_histories, fp32_scores)
        check("independent_reference_and_scores", source_gate["qualified"] is True)
    except (ValueError, TypeError, KeyError) as exc:
        source_gate = {"qualified": False, "error": str(exc)}
        check("independent_reference_and_scores", False)
    reference_rows = {(r.get("id"), r.get("visit")): r for r in source.get("rows", []) if type(r) is dict}
    scorebook = defaultdict(list)
    for score in _object(fp32_scores).get("rows", []):
        if type(score) is dict:
            scorebook[(score.get("prefix_sha256"), score.get("target_id"))].append(score)

    indexed = {label: next((r for r in rows if type(r) is dict and r.get("label") == label), {})
               for label in CALL_LABELS}
    sessions, decoded_files = {}, []
    prompt, tool = case.get("prompt_ids", []), case.get("tool_ids", [])
    previous_end = None
    for label in CALL_LABELS:
        row = _object(indexed[label])
        if label.startswith(("ordinary_v", "optin_v")):
            kind, arm, visit = "long", label.split("_v")[0], int(label[-1])
            owner = arm
        elif label.startswith("forward_"):
            kind, arm, visit, owner = "forward", "ordinary", 0, label
        else:
            kind, arm = label.split("_")
            visit, owner = 0, label
        sid = f"r9u-{run_id}-{owner}"
        sessions[sid] = kind
        opted_in = arm == "optin"
        base = label + "."
        check(base + "identity", row.get("id") == sid and row.get("kind") == kind
              and row.get("arm") == arm and type(row.get("visit")) is int and row["visit"] == visit)
        check(base + "received", row.get("attempted") is True and row.get("response_received") is True
              and not any(row.get(k) for k in ("error", "failure", "evidence_error", "lifecycle_errors")))
        check(base + "call_timing", _ordered(row.get("submitted_at"), row.get("response_at"), row.get("ended_at"))
              and (previous_end is None or _ordered(previous_end, row.get("submitted_at"))))
        previous_end = row.get("ended_at")
        full = list(prompt) if kind == "long" else list(prompt[:32])
        sent = list(full)
        if kind == "long" and visit:
            first = _object(indexed[arm + "_v0"].get("generation"))
            first_ids = first.get("generated_ids") if _tokens(first.get("generated_ids"), 2) else []
            full = list(prompt) + first_ids + list(tool)
            sent = first_ids[-1:] + list(tool)
        check(base + "own_actual_input_history", _tokens(row.get("sent_ids")) and row["sent_ids"] == sent
              and _tokens(row.get("full_prompt_ids")) and row["full_prompt_ids"] == full)
        hints = _object(row.get("hints"))
        check(base + "requested_mode", hints.get("session_id") == sid
              and (hints.get("generation_projection") == MODE if opted_in else "generation_projection" not in hints))
        expected_shape = [1, 1 if kind == "long" else 32, VOCAB]
        value = load(tensor_loader, row.get("returned_tensor"), base + "returned")
        loaded[label] = value
        check(base + "returned_file", row.get("returned_tensor") == label + "-returned.pt")
        tensor_ok = check(base + "finite_full_payload", _tensor(value, expected_shape))
        check(base + "payload_metadata", _shape(row.get("result_shape"), expected_shape)
              and row.get("result_dtype") == "torch.float32")
        records = row.get("decoded_responses")
        one = type(records) is list and len(records) == 1 and type(records[0]) is dict
        check(base + "one_actual_decoded_response", one)
        record = records[0] if one else {}
        decoded_files.append(record.get("file"))
        decoded = load(tensor_loader, record.get("file"), base + "decoded")
        decoded_ok = type(decoded) in (tuple, list) and len(decoded) == 4 and type(decoded[1]) is dict
        check(base + "decoded_tuple", decoded_ok)
        decoded_metrics = decoded[1] if decoded_ok else {}
        check(base + "decoded_success", decoded_ok and decoded[2] == record.get("status") == "success"
              and decoded[3] == record.get("message") and record.get("label") == label)
        check(base + "decoded_tensor_matches_client", decoded_ok and tensor_ok
              and _tensor(decoded[0], expected_shape) and torch.equal(decoded[0], value))
        check(base + "wire_receipt", type(record.get("wire_bytes")) is int and record["wire_bytes"] > 0
              and type(record.get("wire_sha256")) is str
              and bool(re.fullmatch("[a-f0-9]{64}", record["wire_sha256"])))
        check(base + "no_kv_in_actual_decoded_tree", decoded_ok and not _kv_paths(decoded))
        metrics = _object(row.get("metrics"))
        check(base + "no_kv_in_client_tree", not _kv_paths(metrics))
        generation = _object(row.get("generation"))
        if kind == "forward":
            check(base + "ordinary_forward_contract", not hints.get("use_generate")
                  and not hints.get("generation_response") and row.get("generation") is None
                  and metrics.get("generation") is None and decoded_metrics.get("generation") is None
                  and "generation_projection" not in metrics and "generation_projection" not in decoded_metrics)
        else:
            count, requested = (2, 2) if kind == "long" else (1, 1 if kind == "g1" else 2)
            generated = generation.get("generated_ids")
            ids_ok = _tokens(generated, count)
            check(base + "generation_from_actual_decoder", _plain_equal(generation, metrics.get("generation"))
                  and _plain_equal(generation, decoded_metrics.get("generation"))
                  and _plain_equal(row.get("generated_ids"), generated))
            check(base + "generation_boundary", ids_ok and generation.get("contract") == "generation/1"
                  and type(generation.get("generated_token_count")) is int and generation["generated_token_count"] == count
                  and type(generation.get("requested_new_tokens")) is int and generation["requested_new_tokens"] == requested
                  and type(generation.get("cached_generated_tokens")) is int and generation["cached_generated_tokens"] == count - 1
                  and _tokens(generation.get("pending_suffix"), 1) and generation["pending_suffix"] == generated[-1:])
            check(base + "requested_generation", hints.get("use_generate") is True
                  and hints.get("generation_response") is True and hints.get("do_sample") is False
                  and type(hints.get("max_new_tokens")) is int and hints["max_new_tokens"] == requested
                  and hints.get("stop_on_eos") is (kind == "eos"))
            check(base + "actual_projection_or_bypass", _projection(generation, kind, opted_in, len(sent)))
            check(base + "payload_argmax", ids_ok and tensor_ok and int(value[0, -1].argmax()) == generated[-1])
            if kind == "eos":
                seed = _object(indexed["g1_ordinary"].get("generation")).get("generated_ids")
                forced = seed[0] if _tokens(seed, 1) else None
                check(base + "real_first_token_eos_before_cap", ids_ok and generated == [forced]
                      and type(hints.get("eos_token_id")) is int and hints["eos_token_id"] == forced
                      and generation.get("stop_on_eos") is True and generation.get("stop_reason") == "eos"
                      and type(generation.get("eos_position")) is int and generation["eos_position"] == 0
                      and generation.get("eos_token_ids") == [forced] and count < requested)
            else:
                check(base + "fixed_budget_stop", generation.get("stop_on_eos") is False
                      and generation.get("stop_reason") == "max_new_tokens")
            if kind == "long":
                expected = _object(reference_rows.get(("r9r-s000", visit)))
                native_value = load(native_tensor_loader, f"r9r-s000-v{visit}-cached-logits.pt", base + "native")
                check(base + "independent_native_tokens_and_prefix", ids_ok
                      and generated == expected.get("generated_ids") and full == expected.get("prompt_ids"))
                check(base + "entire_independent_native_vector", tensor_ok and _tensor(native_value, [VOCAB])
                      and torch.equal(value.reshape(VOCAB), native_value))
                for step in range(2):
                    token = generated[step] if ids_ok else None
                    prefix = identity(full + generated[:step]) if ids_ok else None
                    witnesses = scorebook.get((prefix, token), [])
                    regrets = [s["max_logit"] - s["selected_logit"] for s in witnesses
                               if _number(s.get("max_logit")) and _number(s.get("selected_logit"))]
                    valid = bool(witnesses) and len(regrets) == len(witnesses) and all(0 <= r <= .05 for r in regrets)
                    check(base + f"fp32_actual_prefix_token_{step}", valid)
                    numerical.append(dict(label=label, step=step, prefix_sha256=prefix, chosen=token,
                                          reused_witness_count=len(witnesses), max_regret_nats=max(regrets) if regrets else None))
        calls[label] = {"session_id": sid, "kind": kind, "arm": arm, "visit": visit,
                        "payload_shape": list(value.shape) if torch.is_tensor(value) else None}

    check("unique_decoded_files", len(decoded_files) == 10 and all(type(f) is str for f in decoded_files)
          and len(set(decoded_files)) == 10)
    for left, right in (("g1_ordinary", "g1_optin"), ("eos_ordinary", "eos_optin"), ("forward_0", "forward_1")):
        a, b = loaded.get(left), loaded.get(right)
        check(f"pair.{left}.{right}.entire_tensor", _tensor(a, [1, 32, VOCAB])
              and _tensor(b, [1, 32, VOCAB]) and torch.equal(a, b))
        if not left.startswith("forward"):
            check(f"pair.{left}.{right}.ids", _plain_equal(indexed[left].get("generated_ids"), indexed[right].get("generated_ids")))

    # Physical observations are required independently of phase/close ACKs.
    observations = _object(data.get("observations"))
    phases = data.get("phases") if type(data.get("phases")) is list else []
    expected_phases = [(f"r9u-{run_id}-{arm}", phase) for arm in ("ordinary", "optin") for phase in ("IO_WAIT", "COMPUTE")]
    check("lifecycle.phase_inventory", [(p.get("id"), p.get("phase")) for p in phases if type(p) is dict] == expected_phases)
    check("lifecycle.phase_acks", len(phases) == 4 and all(type(p) is dict and p.get("ack") is True
          and not p.get("error") and _ordered(p.get("started_at"), p.get("ended_at")) for p in phases))
    closed = _object(data.get("close"))
    check("lifecycle.all_distinct_sessions_closed", set(closed) == set(sessions) and len(sessions) == 8)

    def empty(tag, observed=None):
        item = _object(observations.get(tag)) if observed is None else _object(observed)
        return check("lifecycle." + tag + ".empty", item.get("sessions") == {} and item.get("host_mappings") == {})

    def placed(sid, tag, length, parked=False):
        item = _object(observations.get(sid + ":" + tag))
        owned, host = _object(item.get("sessions")), _object(item.get("host_mappings"))
        state = _object(owned.get(sid))
        expected_bytes = length * KV_BYTES_PER_TOKEN
        good = (set(owned) == {sid} and type(state.get("device_bytes")) is int
                and state["device_bytes"] == (0 if parked else expected_bytes)
                and state.get("kv_resident") is (not parked) and state.get("is_swapped") is parked
                and (state.get("cache_len") is None if parked else
                     type(state.get("cache_len")) is int and state["cache_len"] == length)
                and (host == {sid: expected_bytes} if parked else host == {}))
        check("lifecycle." + sid + ":" + tag + ".placement", good)
        return item.get("t")

    empty("before")
    empty("final")
    empty("worker_final", worker_final)
    for sid, kind in sessions.items():
        reply = _object(closed.get(sid))
        check("lifecycle." + sid + ".close_ack", reply.get("status") == "success" and reply.get("session_id") == sid)
        empty(sid + ":closed")
        end = _object(observations.get(sid + ":closed")).get("t")
        if kind == "long":
            arm = "optin" if sid.endswith("-optin") else "ordinary"
            first, second = indexed[arm + "_v0"], indexed[arm + "_v1"]
            t_first = placed(sid, "first", 8193)
            t_park = placed(sid, "parked", 8193, True)
            t_restored = placed(sid, "restored", 8193)
            t_continued = placed(sid, "continued", 8203)
            first_allocated = _object(observations.get(sid + ":first")).get("cuda_allocated")
            parked_allocated = _object(observations.get(sid + ":parked")).get("cuda_allocated")
            counts_valid = (type(first_allocated) is int and type(parked_allocated) is int
                            and first_allocated >= 0 and parked_allocated >= 0)
            drop = first_allocated - parked_allocated if counts_valid else None
            # The pinned model owns 28 layers * 2 KV tensors * 4 heads * 128
            # dimensions * 2 bytes per token. Every 8193-token tensor is also
            # allocator-aligned. With no intervening generation, parking must
            # remove at least these live CUDA allocations. Other transient
            # cleanup may add to the aggregate drop; reserved/free is not used.
            check("lifecycle." + sid + ".live_allocator_drop", counts_valid
                  and drop >= 8193 * KV_BYTES_PER_TOKEN)
            parking.append(dict(session_id=sid, first_cuda_allocated=first_allocated,
                                parked_cuda_allocated=parked_allocated, aggregate_live_drop_bytes=drop,
                                identified_host_kv_bytes=8193 * KV_BYTES_PER_TOKEN,
                                driver_reuse_proven=False))
            phase_rows = [_object(next((p for p in phases if type(p) is dict and p.get("id") == sid and p.get("phase") == phase), {}))
                          for phase in ("IO_WAIT", "COMPUTE")]
            check("lifecycle." + sid + ".ordering", _ordered(first.get("response_at"), t_first,
                  phase_rows[0].get("started_at"), phase_rows[0].get("ended_at"), t_park,
                  phase_rows[1].get("started_at"), phase_rows[1].get("ended_at"), t_restored,
                  second.get("submitted_at"), second.get("response_at"), t_continued, end))
        else:
            label = next(label for label, call in calls.items() if call["session_id"] == sid)
            observed_time = (_object(observations.get(sid + ":forward")).get("t") if kind == "forward"
                             else placed(sid, "generated", 32))
            check("lifecycle." + sid + ".ordering", _ordered(indexed[label].get("response_at"), observed_time, end))
    executions = _object(worker_final).get("executions")
    check("worker.actual_execution_inventory", type(executions) is list and len(executions) == 10
          and [e.get("id") if type(e) is dict else None for e in executions] == [calls[label]["session_id"] for label in CALL_LABELS])
    check("worker.pinned_source_and_success", type(executions) is list and len(executions) == 10 and all(
        type(e) is dict and e.get("dtype") == "torch.float16" and e.get("revision") == REVISION
        and e.get("attention") == "sdpa" and e.get("success") is True and _ordered(e.get("started"), e.get("ended"))
        for e in executions))
    exits = _object(exit_record)
    process_checks = {"client_exit_zero": type(exits.get("client")) is int and exits["client"] == 0,
                      "worker_exit_zero": type(exits.get("worker")) is int and exits["worker"] == 0,
                      "no_driver_failure": exits.get("failure") is None and exits.get("cleanup_errors") == []}
    monitor_checks = _monitor_checks(monitor_status)
    valid_output = all(v for k, v in checks.items() if not k.startswith(("lifecycle.", "worker.")))
    valid_lifecycle = all(v for k, v in checks.items() if k.startswith(("lifecycle.", "worker.")))
    return dict(schema="r9u-public-smoke-reduction/1", qualified=all(checks.values()) and all(process_checks.values()) and all(monitor_checks.values()),
                output_contract_valid=valid_output, lifecycle_valid=valid_lifecycle,
                process_exit_valid=all(process_checks.values()), monitor_valid=all(monitor_checks.values()),
                offered_calls=10, observed_calls=len(rows), checks=checks, errors=errors,
                process_checks=process_checks, monitor_checks=monitor_checks, monitor_status=monitor_status,
                source_gate=source_gate, source_manifests_verified=False, calls=calls, numerical=numerical,
                parking=parking, scope=SCOPE)


def _read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    outer = args.capture.resolve()
    out = capture(args.out.resolve(), extra=[*HERE.glob("*.py"), *HERE.glob("*.md")])
    try:
        acquisition = outer / "acquisition"
        roots = (outer, acquisition, NATIVE, ORACLE)
        for root in roots:
            verify(root)
        before = {str(root): digest(root / "manifest.json") for root in roots}
        source = _read(NATIVE / "reference.json")
        input_record = _read(acquisition / "input.json")
        status = _read(outer / "worker.status.json")
        outer_result = _read(outer / "result.json")

        def tensor_loader(directory):
            def load(name):
                target = (directory / name).resolve()
                if target.parent != directory.resolve():
                    raise ValueError("tensor path escapes capture")
                return torch.load(target, map_location="cpu", weights_only=True)
            return load

        result = reduce_smoke(_read(acquisition / "client_report.json"), tensor_loader(acquisition),
            source, tensor_loader(NATIVE), _read(ORACLE / "scores.json"), monitor_status=status,
            exit_record=_read(acquisition / "exit.json"), input_record=input_record,
            protocol=_read(acquisition / "protocol.json"), worker_final=_read(acquisition / "worker_final.json"))
        source_checks = {"outer_monitor_matches_raw": outer_result.get("monitor") == status,
                         "captured_runtime_unchanged": _read(outer / "source_check.json").get("unchanged") is True,
                         "native_manifest_bound": input_record.get("reference_manifest_sha256") == before[str(NATIVE)],
                         "native_path_bound": input_record.get("reference") == str(NATIVE.resolve())}
        for root in roots:
            verify(root)
        source_checks["sources_still_sealed"] = all(digest(Path(root) / "manifest.json") == sha for root, sha in before.items())
        result.update(source_manifests_verified=all(source_checks.values()), source_checks=source_checks,
                      source_manifests=before, acquisition_path=str(acquisition))
        result["qualified"] = result["qualified"] and result["source_manifests_verified"]
        write_json(out / "reduction.json", result)
        return 0 if result["qualified"] else 2
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        write_json(out / "failure.json", {"error": repr(exc), "scope": SCOPE})
        return 2
    finally:
        seal(out)


if __name__ == "__main__":
    raise SystemExit(main())
