"""R9-AC entry point, public-path acquisition adapters and independent reduction.

All substitutions below are explicitly scoped to this harness process and
restored in finally blocks. No old harness file or runtime source is modified.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, verify, write_json
from OSDI_Evaluation.resubmission_replay.execution_attribution import protocol as scope
from OSDI_Evaluation.resubmission_replay.switching_compare import contract, execution_mode_probe, overhead_probe, public


def normalize_report(report):
    """Preserve every acquired row, classify by the prospective eight visits."""
    rows = report.get("warmup", []) + report.get("requests", [])
    result = {key: value for key, value in report.items() if key not in {"warmup", "requests"}}
    result.update(warmup=[], requests=[], profiles=[], unexpected_visits=[])
    groups = {"warmup": "warmup", "timing": "requests", "profile": "profiles"}
    for index, row in enumerate(rows):
        if index >= len(scope.VISITS):
            result["unexpected_visits"].append(row)
            continue
        phase, selected = scope.VISITS[index]
        result[groups[phase]].append({**row, "ordinal": index, "phase": phase, "loop": selected})
    return result


async def client(out):
    # Reuse the real ghost-client/wire/complete-response/close path. Capture its
    # original result separately, then emit this new schema's canonical phases.
    original = overhead_probe.write_json
    def write_client(path, value):
        if Path(path) == out / "result.json":
            original(out / "client_raw_result.json", value)
            value = normalize_report(value)
        return original(path, value)
    overhead_probe.write_json = write_client
    try:
        return await overhead_probe.client(out, workflow=scope.workflow())
    finally:
        overhead_probe.write_json = original


def environment_snapshot(torch):
    names = {"CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG",
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTORCH_CUDA_ALLOC_CONF",
        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "PYTHONPATH", "R9AC_EXECUTION_ATTRIBUTION",
        "R9AB_OVERHEAD_DIAGNOSTIC", "R9AB_EXECUTION_MODE_DIAGNOSTIC"}
    names.update(scope.protocol()["worker_environment"])
    value = {"monotonic_ns": time.monotonic_ns(), "pid": os.getpid(),
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(), "load_average": list(os.getloadavg()),
        "environment": {name: os.environ.get(name) for name in sorted(names)},
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "memory": public.process_memory()}
    commands = {
        "hardware": ["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total,pstate,clocks.sm,clocks.mem,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
        "processes": ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name,used_memory", "--format=csv,noheader,nounits"],
    }
    for name, command in commands.items():
        try:
            answer = subprocess.run(command, capture_output=True, text=True, timeout=15)
            value[name] = {"argv": command, "returncode": answer.returncode,
                "stdout": answer.stdout, "stderr": answer.stderr}
        except Exception as exc:
            value[name] = {"argv": command, "error": repr(exc)}
    return value


async def worker(out):
    import torch
    from OSDI_Evaluation.resubmission_replay.execution_attribution.control import ExecutionAttributionControl
    if os.environ.get("R9AC_EXECUTION_ATTRIBUTION") != "1":
        raise RuntimeError("explicit R9-AC worker profile required")
    scope.validate(json.loads((out / "diagnostic_spec.json").read_text()))
    original = execution_mode_probe.ExecutionModeControl
    created = []
    def factory(torch_module, hybrid_module):
        instance = ExecutionAttributionControl(torch_module, hybrid_module, out=out)
        created.append(instance)
        return instance
    tensor_methods_before = (torch.Tensor.to, torch.Tensor.copy_)
    execution_mode_probe.ExecutionModeControl = factory
    write_json(out / "environment_before.json", environment_snapshot(torch))
    try:
        await public.worker(out)
    finally:
        execution_mode_probe.ExecutionModeControl = original
        # Also cover a failure before the reused worker reaches its own finally.
        # Controls contain callables/metadata, not a retained model or tensor.
        for instance in created:
            instance.close()
        write_json(out / "environment_after.json", environment_snapshot(torch))
        write_json(out / "attribution_seam_restored.json", {
            "restored": execution_mode_probe.ExecutionModeControl is original,
            "controls_created": len(created),
            "generation_function_restored": bool(created) and all(
                instance.hybrid.run_generation_loop is instance.original for instance in created),
            "tensor_methods_restored": torch.Tensor.to is tensor_methods_before[0]
                and torch.Tensor.copy_ is tensor_methods_before[1],
            "runtime_source_edited": False, "context_spans_await": False})


def _copy_off(value):
    return (value["to_is_original"] is True and value["copy_is_original"] is True
        and value["to_is_observer"] is False and value["copy_is_observer"] is False
        and value["current_to_id"] == value["original_to_id"] != value["observed_to_id"]
        and value["current_copy_id"] == value["original_copy_id"] != value["observed_copy_id"])


def _callable(value, selected):
    suffix = ("djinn/server/hybrid_executor.py" if selected == "production"
              else "OSDI_Evaluation/resubmission_replay/switching_compare/baseline.py")
    return (value["filename"].endswith(suffix)
        and value["qualname"] == ("run_generation_loop" if selected == "production" else "ordinary_greedy")
        and type(value["object_id"]) is int and value["object_id"] > 0
        and type(value["first_line"]) is int and value["first_line"] > 0
        and isinstance(value["source_sha256"], str) and len(value["source_sha256"]) == 64)


def reduce_capture(report, trace, native, spec, load_tensor, load_profile):
    """Fail closed on missing CUDA evidence; profiled visits never enter timings."""
    import torch
    checks, errors = {}, {}
    def check(name, function):
        try:
            checks[name] = bool(function())
        except Exception as exc:
            checks[name], errors[name] = False, repr(exc)
    def equal(a, b):
        return (torch.is_tensor(a) and torch.is_tensor(b)
            and list(a.shape) == list(b.shape) == [1, 1, 50257]
            and torch.isfinite(a).all().item() and torch.isfinite(b).all().item()
            and torch.equal(a.float(), b.float()))
    rows = report.get("warmup", []) + report.get("requests", []) + report.get("profiles", [])
    loops = trace.get("diagnostic_generation_loops", [])
    fp, expected = report.get("fingerprint"), native["models"]["A"]
    check("prospective_scope", lambda: spec == scope.protocol() and report["schema"] == scope.SCHEMA)
    check("public_completed_gpu_free", lambda: report["completed"] is True
        and report["client_visible_gpus"] == 0 and report["client_cuda_initialized"] is False)
    check("native_reference", lambda: native["completed"] is True
        and all(expected[k] == v for k, v in contract.protocol()["models"]["A"].items())
        and expected["generated_ids"] == expected["repeat_ids"] and len(expected["generated_ids"]) == 50
        and equal(load_tensor("reference/" + expected["logits_file"]),
                  load_tensor("reference/" + expected["repeat_logits_file"])))
    check("exact_eight_visit_history", lambda: len(report["warmup"]) == 2 and len(report["requests"]) == 4
        and len(report["profiles"]) == 2 and report["unexpected_visits"] == []
        and [(r["phase"], r["loop"]) for r in rows] == list(scope.VISITS)
        and [r["ordinal"] for r in rows] == list(range(8)) and len(loops) == len(trace["forwards"]) == 8
        and len(trace["loads"]) == 1 and trace["loads"][0]["name"] == "gpt2" and trace["lifecycle"] == []
        and len({r["owner"] for r in rows}) == 8)
    check("ordered_visits", lambda: all(a["after"]["monotonic_ns"] < b["mode_ack"]["monotonic_ns"]
        for a, b in zip(rows, rows[1:])))
    check("copy_observer_off", lambda: len(trace["diagnostic_observer_events"]) == 1
        and report["copy_observer_ack"] == trace["diagnostic_observer_events"][0]
        and report["copy_observer_ack"]["enabled"] is False
        and _copy_off(report["copy_observer_ack"]["method_identity"]))
    check("mode_command_history", lambda: [e["epoch"] for e in trace["diagnostic_execution_mode_events"]] == list(range(1, 9))
        and [(e["phase"], e["loop"]) for e in trace["diagnostic_execution_mode_events"]] == list(scope.VISITS)
        and all(e["fingerprint"] == fp for e in trace["diagnostic_execution_mode_events"]))
    check("same_parameters_context_stream", lambda: len(loops) == 8
        and all(e["parameter_requires_grad"] == loops[0]["parameter_requires_grad"] for e in loops)
        and all(e["stream"] == loops[0]["stream"] and e["stream"]["device"] == "cuda:0"
            and type(e["stream"]["cuda_stream"]) is int and e["stream"]["cuda_stream"] > 0
            and set(e["parameter_requires_grad"]) == contract.expected_parameter_names("A") - {"lm_head.weight"}
            and e["parameter_count"] == 148 and e["requires_grad_count"] == sum(e["parameter_requires_grad"].values())
            and all(type(v) is bool for v in e["parameter_requires_grad"].values())
            and e["model_instance"] == loops[0]["model_instance"]
            and e["torch_num_threads"] == 1
            and e["actual_grad_enabled"] is False and e["actual_inference_mode"] is False
            and e["restored_grad_enabled"] is False and e["restored_inference_mode"] is False
            and e["parameter_flags_unchanged"] is True and e["model_forward_restored"] is True for e in loops))
    for index, row in enumerate(rows):
        prefix = f"visit_{index}_"
        event = next((e for e in loops if e.get("owner") == row.get("owner")), {})
        forward = next((e for e in trace["forwards"] if e.get("owner") == row.get("owner")), {})
        check(prefix + "native_output", lambda r=row: r["generated_ids"] == expected["generated_ids"]
            and equal(load_tensor(r["logits_file"]), load_tensor("reference/" + expected["logits_file"])))
        check(prefix + "public_contract", lambda r=row: r["input_ids"] == contract.INPUT_IDS
            and r["hints"] == public.generation_hints(contract.protocol(), r["owner"])
            and r["generation"]["contract"] == "generation/1"
            and r["generation"]["generated_ids"] == r["generated_ids"]
            and r["generation"]["generated_token_count"] == r["generation"]["requested_new_tokens"] == 50
            and r["generation"]["stop_on_eos"] is False and r["generation"]["stop_reason"] == "max_new_tokens"
            and r["generation"]["pending_suffix"] == r["generated_ids"][-1:]
            and r["generation"]["cached_generated_tokens"] == 49)
        check(prefix + "wire_and_close", lambda r=row: r["complete_decoded_response"]["message_type"] == 6
            and r["complete_decoded_response"]["status"] == "success"
            and r["complete_decoded_response"]["metrics"]["generation"] == r["generation"]
            and r["complete_decoded_response"]["metrics"]["session_id"] == r["owner"]
            and equal(load_tensor(r["complete_decoded_response"]["result"]["tensor_file"]), load_tensor(r["logits_file"]))
            and r["close"]["status"] == "success" and r["close"]["session_id"] == r["owner"] == r["returned_session_id"])
        check(prefix + "resident_and_clean", lambda r=row: overhead_probe._resident(r["after"], fp)
            and all(type(r["after"]["memory"][k]) is int for k in ("rss_bytes", "peak_rss_bytes"))
            and 0 < r["after"]["memory"]["rss_bytes"] <= r["after"]["memory"]["peak_rss_bytes"] <= contract.HOST_BUDGET)
        check(prefix + "copy_unknown_and_actual_off", lambda r=row, f=forward:
            r["copy_observer"] is False and r["copy_observation_status"] == "UNEVALUATED"
            and all(o["diagnostic_copy_observer"] is False and _copy_off(o["diagnostic_method_identity"])
                and o["copy_observation_status"] == "UNEVALUATED" and o["copy_totals"]
                and all(v is None for v in o["copy_totals"].values()) for o in (r["before"], r["after"]))
            and f["diagnostic_copy_observer"] is False and _copy_off(f["diagnostic_method_identity"]))
        check(prefix + "actual_selected_body", lambda r=row, e=event:
            e["success"] is True and e["loop"] == r["loop"] and e["phase"] == r["phase"]
            and e["ordinal"] == r["ordinal"] and e["epoch"] == r["mode_ack"]["epoch"]
            and r["mode_ack"] in trace["diagnostic_execution_mode_events"]
            and r["ordinary_body"] is (r["loop"] == "ordinary")
            and e["enabled"] is r["ordinary_body"]
            and _callable(e["executed_callable"], r["loop"])
            and e["executed_callable"] == e["loop_identity"]["selected_callable"]
            and all(o["diagnostic_execution_mode"] is r["ordinary_body"]
                and o["diagnostic_execution_epoch"] == e["epoch"]
                and o["diagnostic_loop_identity"]["installed_is_wrapper"] is True
                and o["diagnostic_loop_identity"]["current_id"] == o["diagnostic_loop_identity"]["wrapper_id"]
                and o["diagnostic_loop_identity"]["selected_callable"] == e["executed_callable"]
                for o in (r["before"], r["after"])))
        check(prefix + "fifty_actual_forwards", lambda e=event: len(e["forwards"]) == 50
            and [f["ordinal"] for f in e["forwards"]] == list(range(50))
            and [f["input_shape"] for f in e["forwards"]] == [[1, 23]] + [[1, 1]] * 49
            and [f["cache_present"] for f in e["forwards"]] == [False] + [True] * 49
            and all(f["success"] is True and f["grad_enabled"] is False and f["inference_mode"] is False
                and f["stream"] == e["stream"] and f["input_dtype"] == "torch.int64"
                and f["torch_num_threads"] == 1
                and f["input_device"] == "cuda:0" and f["logits_dtype"] == "torch.float16"
                and f["logits_shape"] == [1, 23 if f["ordinal"] == 0 else 1, 50257]
                and e["body_start_ns"] <= f["start_ns"] < f["end_ns"] <= e["body_end_ns"] for f in e["forwards"]))
        check(prefix + "cache_boundary", lambda e=event: len(e["returned_cache"]) == 24
            and all(v["shape"] == [1, 12, 72, 64] and v["device"] == "cuda:0"
                    and v["dtype"] == "torch.float16" and v["inference"] is False for v in e["returned_cache"]))
        check(prefix + "intervals", lambda r=row, e=event, f=forward:
            r["mode_ack"]["monotonic_ns"] < r["before"]["monotonic_ns"] < r["request_start_ns"]
            <= f["start_ns"] <= e["start_ns"] <= e["body_start_ns"] < e["body_end_ns"] <= e["end_ns"]
            <= f["end_ns"] <= r["output_received_ns"] < r["close_ack_ns"] <= r["service_cycle_end_ns"]
            < r["after"]["monotonic_ns"] and f["success"] is True
            and ((r["loop"] == "production" and e["adapter_start_ns"] is None and e["adapter_end_ns"] is None)
                or (r["loop"] == "ordinary" and e["adapter_start_ns"] == e["body_end_ns"]
                    <= e["adapter_end_ns"] <= e["end_ns"])))
        check(prefix + "profile_scope", lambda r=row, e=event:
            e["profiled"] is (r["phase"] == "profile")
            and ((r["phase"] == "profile") == ("profile" in e)))
        if index:
            check(prefix + "binding_unchanged", lambda r=row:
                overhead_probe._binding_signature(r["before"], fp)
                == overhead_probe._binding_signature(rows[0]["after"], fp)
                == overhead_probe._binding_signature(r["after"], fp))
    for selected in ("production", "ordinary"):
        event = next((e for e in loops if e.get("phase") == "profile" and e.get("loop") == selected), {})
        def profile_valid(e=event):
            evidence = load_profile(e["profile"]["directory"])
            data = evidence["metadata"]
            function = e["executed_callable"]
            body_calls = [f for f in evidence["python"]["functions"]
                if f["file"] == function["filename"] and f["line"] == function["first_line"]]
            other_loop = "ordinary" if e["loop"] == "production" else "production"
            other_function = next(item["executed_callable"] for item in loops if item["loop"] == other_loop)
            other_calls = [f for f in evidence["python"]["functions"]
                if f["file"] == other_function["filename"] and f["line"] == other_function["first_line"]]
            return (e["profile"]["activities"] == data["activities"] == ["CPU", "CUDA"]
                and data["timing_eligible"] is False and data["python_profile"] is True
                and data["operator_groups"] > 0 and data["python_functions"] > 0
                and data["cuda_device_event_count"] == len(evidence["device"]["events"]) > 0
                and evidence["files_verified"] is True and evidence["chrome_cuda_events"] > 0
                and evidence["operators"]["operators"]
                and len(body_calls) == 1 and body_calls[0]["total_calls"] == 1 and not other_calls)
        check(f"profile_{selected}_cuda_python_available", profile_valid)
    timing = {}
    if all(checks.values()):
        for selected in ("production", "ordinary"):
            chosen = [r for r in report["requests"] if r["loop"] == selected]
            timing[selected] = {"response_ms": [], "worker_ms": [], "loop_with_contract_ms": [],
                "body_ms": [], "adapter_ms": []}
            for row in chosen:
                event = next(e for e in loops if e["owner"] == row["owner"])
                forward = next(e for e in trace["forwards"] if e["owner"] == row["owner"])
                timing[selected]["response_ms"].append((row["output_received_ns"] - row["request_start_ns"]) / 1e6)
                timing[selected]["worker_ms"].append((forward["end_ns"] - forward["start_ns"]) / 1e6)
                timing[selected]["loop_with_contract_ms"].append((event["end_ns"] - event["start_ns"]) / 1e6)
                timing[selected]["body_ms"].append((event["body_end_ns"] - event["body_start_ns"]) / 1e6)
                timing[selected]["adapter_ms"].append(None if selected == "production" else
                    (event["adapter_end_ns"] - event["adapter_start_ns"]) / 1e6)
        timing["interpretation"] = "four unprofiled diagnostic visits only; production body includes accounting, ordinary body does not"
    return {"schema": scope.SCHEMA, "qualified": bool(checks) and all(checks.values()),
        "checks": checks, "errors": errors, "pass_count": sum(checks.values()),
        "fail_count": len(checks) - sum(checks.values()), "timing": timing,
        "copy_evidence": "UNEVALUATED", "profile_times_are_performance_evidence": False}


def load_profile(out, name):
    directory = out / name
    if not directory.resolve().is_relative_to(out.resolve()):
        raise ValueError("profile path escapes capture")
    metadata = json.loads((directory / "profile.json").read_text())
    actual = {p.name for p in directory.iterdir() if p.is_file() and p.name != "profile.json"}
    entries = metadata["files"]
    verified = bool(entries) and len(entries) == len(actual) and {e["file"] for e in entries} == actual
    for entry in entries:
        path = directory / entry["file"]
        verified &= (path.resolve().is_relative_to(directory.resolve()) and path.is_file()
            and path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"])
    chrome = json.loads((directory / "trace.json").read_text())
    return {"metadata": metadata, "files_verified": verified,
        "operators": json.loads((directory / "operators.json").read_text()),
        "python": json.loads((directory / "python.json").read_text()),
        "device": json.loads((directory / "device_events.json").read_text()),
        "chrome_cuda_events": sum(1 for e in chrome["traceEvents"]
            if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"})}


def reduce(out):
    import torch
    verify(out / "reference")
    trace = json.loads((out / "worker_trace.json").read_text())
    value = reduce_capture(json.loads((out / "result.json").read_text()), trace,
        json.loads((out / "reference/reference.json").read_text()),
        json.loads((out / "diagnostic_spec.json").read_text()),
        lambda name: torch.load(out / name, map_location="cpu", weights_only=True),
        lambda name: load_profile(out, name))
    manifest = json.loads((out / "source_manifest.json").read_text())["files"]
    boundary = json.loads((out / "source_boundary.json").read_text())["files"]
    source_ok = len(manifest) == len(boundary) and bool(manifest) and all(
        a["file"] == b["file"] and a["original"] == b["original"]
        and a["sha256"] == b["live_sha256"] == digest(out / a["file"])
        for a, b in zip(manifest, boundary))
    sources = {e["original"]: e for e in manifest}
    actual_callable_sources = all(e["executed_callable"]["filename"] in sources
        and sources[e["executed_callable"]["filename"]]["sha256"] == e["executed_callable"]["source_sha256"]
        for e in trace["diagnostic_generation_loops"])
    own_sources = all(str(Path(__file__).parent / name) in sources
        for name in ("probe.py", "control.py", "protocol.py"))
    identity = json.loads((out / "reference_identity.json").read_text())
    reference_ok = identity["original_manifest_sha256"] == identity["copied_manifest_sha256"] == digest(out / "reference/manifest.json")
    seam = json.loads((out / "attribution_seam_restored.json").read_text())
    extra = {"captured_sources_unchanged": source_ok and own_sources and actual_callable_sources,
        "native_seal_identity": reference_ok, "harness_seam_restored": seam["restored"] is True
            and seam["controls_created"] == 1 and seam["generation_function_restored"] is True
            and seam["tensor_methods_restored"] is True}
    for phase in ("before", "after"):
        environment = json.loads((out / f"environment_{phase}.json").read_text())
        extra[f"hardware_environment_{phase}"] = (environment["hardware"].get("returncode") == 0
            and bool(environment["hardware"]["stdout"]) and environment["processes"].get("returncode") == 0
            and environment["memory"]["peak_rss_bytes"] <= contract.HOST_BUDGET)
    value["checks"].update(extra)
    value["pass_count"], value["fail_count"] = sum(value["checks"].values()), len(value["checks"]) - sum(value["checks"].values())
    value["qualified"] = all(value["checks"].values())
    return value


def run(out, reference):
    original = overhead_probe.snapshot
    def own_snapshot(destination, extra=()):
        return original(destination, extra=list(extra) + list(Path(__file__).parent.glob("*.py"))
                        + list(Path(__file__).parent.glob("*.md")))
    overhead_probe.snapshot = own_snapshot
    try:
        return overhead_probe.run(out, reference, entrypoint=__file__, spec_builder=scope.protocol,
            capture_reducer=reduce, extra_environment={"R9AB_EXECUTION_MODE_DIAGNOSTIC": "1",
                                                     "R9AC_EXECUTION_ATTRIBUTION": "1"})
    finally:
        overhead_probe.snapshot = original


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("run", "worker", "client", "reduce", "dry-run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args(argv)
    if args.role == "dry-run":
        print(json.dumps({"gpu_executed": False, "spec": scope.protocol()}))
        return 0
    if args.role == "run":
        if not args.i_have_gpu_approval or args.reference is None:
            raise RuntimeError("run requires --i-have-gpu-approval, --reference and external run_guarded.py")
        return run(args.out, args.reference)
    if args.role == "worker":
        asyncio.run(worker(args.out))
        return 0
    if args.role == "client":
        return asyncio.run(client(args.out))
    verify(args.out)
    value = reduce(args.out)
    print(json.dumps(value, indent=2))
    return 0 if value["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
