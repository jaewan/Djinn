"""Isolate no_grad versus inference_mode inside the synchronous generation call.

Copy observers stay OFF. No parameter requires_grad flag is changed. Returned
cache tensors may be inference tensors; this qualifies fresh, explicitly closed
G50 sessions, NOT arbitrary later mutation/restoration of those tensors.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, verify
from OSDI_Evaluation.resubmission_replay.switching_compare import contract, overhead_probe, public

SCHEMA = "r9ab-execution-mode-discriminator/1"
MODES = [False, True, True, False]


class ExecutionModeControl:
    """Harness-only synchronous wrapper. No Torch context spans an await."""
    def __init__(self, torch_module, hybrid_module):
        self.torch, self.hybrid = torch_module, hybrid_module
        self.original = hybrid_module.run_generation_loop
        self.enabled, self.epoch, self.owner = False, 0, None
        self.events, self.loops = [], []

        def observed_loop(model, gpu_inputs, generation_params):
            if not self.owner:
                raise RuntimeError("generation diagnostic requires the current public owner")
            torch = self.torch
            previous_inference, previous_grad = torch.is_inference_mode_enabled(), torch.is_grad_enabled()
            event = {"owner": self.owner, "enabled": self.enabled, "epoch": self.epoch,
                "start_ns": time.monotonic_ns(), "model_instance": id(model),
                "caller_inference_mode": previous_inference, "caller_grad_enabled": previous_grad,
                "loop_identity": self.loop_identity()}
            self.loops.append(event)
            try:
                # Original production loop itself is @no_grad. The surrounding
                # HybridExecutor also enters no_grad before calling this wrapper.
                # Only the True arm additionally disables view/version tracking.
                with torch.inference_mode() if self.enabled else nullcontext():
                    event["actual_inference_mode"] = torch.is_inference_mode_enabled()
                    event["actual_grad_enabled"] = torch.is_grad_enabled()
                    flags = {name: bool(p.requires_grad) for name, p in model.named_parameters()}
                    event["parameter_requires_grad"] = flags
                    event["parameter_count"] = len(flags)
                    event["requires_grad_count"] = sum(flags.values())
                    result = self.original(model, gpu_inputs, generation_params)
                    cache = result.get("past_key_values")
                    values = []
                    def inspect_cache(value):
                        if torch.is_tensor(value):
                            values.append(bool(value.is_inference()))
                        elif isinstance(value, (list, tuple)):
                            for item in value:
                                inspect_cache(item)
                        elif value is not None:
                            raise TypeError("unqualified diagnostic cache representation")
                    inspect_cache(cache)
                    event["returned_cache_tensors"] = len(values)
                    event["returned_inference_cache_tensors"] = sum(values)
                    event["success"] = True
                    return result
            except BaseException as exc:
                event.update(success=False, error=repr(exc))
                raise
            finally:
                event["end_ns"] = time.monotonic_ns()
                event["restored_inference_mode"] = torch.is_inference_mode_enabled()
                event["restored_grad_enabled"] = torch.is_grad_enabled()

        self.wrapper = observed_loop
        hybrid_module.run_generation_loop = self.wrapper

    def loop_identity(self):
        current = self.hybrid.run_generation_loop
        return {"installed_is_wrapper": current is self.wrapper,
            "current_id": id(current), "wrapper_id": id(self.wrapper), "original_id": id(self.original),
            "synchronous": True}

    def set_mode(self, command, assert_quiescent):
        if (not isinstance(command, dict) or set(command) != {"op", "enabled", "fingerprint"}
                or command["op"] != "execution_mode" or type(command["enabled"]) is not bool
                or not isinstance(command["fingerprint"], str) or not command["fingerprint"]):
            raise ValueError("explicit execution_mode boolean and fingerprint required")
        assert_quiescent()
        if self.owner is not None:
            raise RuntimeError("cannot change execution mode during a request")
        self.enabled = command["enabled"]
        self.epoch += 1
        event = {"schema": SCHEMA, "enabled": self.enabled, "epoch": self.epoch,
            "fingerprint": command["fingerprint"], "monotonic_ns": time.monotonic_ns(),
            "loop_identity": self.loop_identity()}
        self.events.append(event)
        return dict(event)

    def close(self):
        self.hybrid.run_generation_loop = self.original


def diagnostic_spec():
    return {"schema": SCHEMA, "model": "A", "warmup_inference_mode": False,
        "measured_modes": list(MODES), "generated_tokens": 50, "copy_observer": False,
        "intervention": "synchronous production generation call inference_mode only",
        "parameter_requires_grad_changed": False, "torch_context_spans_await": False,
        "runtime_source_changed": False, "publication_statistics": False,
        "supported_history": "fresh G50 session, return outputs, explicit close; no retained-cache mutation claim"}


def workflow():
    return {"schema": SCHEMA, "variable": "inference_mode", "command": "execution_mode",
        "modes": [False] + MODES, "copy_observer_always_off": True}


def reduce_capture(report, trace, native, spec, load_tensor):
    import torch
    checks, errors = {}, {}
    def check(name, function):
        try:
            checks[name] = bool(function())
        except Exception as exc:
            checks[name] = False
            errors[name] = repr(exc)
    def equal(a, b):
        return (torch.is_tensor(a) and torch.is_tensor(b) and list(a.shape) == list(b.shape) == [1, 1, 50257]
            and torch.isfinite(a).all().item() and torch.isfinite(b).all().item() and torch.equal(a.float(), b.float()))
    def original_copy_methods(value):
        return (value["to_is_original"] is True and value["copy_is_original"] is True
            and value["to_is_observer"] is False and value["copy_is_observer"] is False
            and value["current_to_id"] == value["original_to_id"] != value["observed_to_id"]
            and value["current_copy_id"] == value["original_copy_id"] != value["observed_copy_id"])
    def wrapped_loop(value):
        return (value["installed_is_wrapper"] is True and value["synchronous"] is True
            and value["current_id"] == value["wrapper_id"] != value["original_id"])
    fp = report.get("fingerprint")
    expected = native["models"]["A"]
    rows = report.get("warmup", []) + report.get("requests", [])
    loops = trace.get("diagnostic_generation_loops", [])
    check("new_scope", lambda: report["schema"] == SCHEMA and spec == diagnostic_spec())
    check("completed_gpu_free", lambda: report["completed"] is True
          and report["client_visible_gpus"] == 0 and report["client_cuda_initialized"] is False)
    check("native_independent", lambda: native["completed"] is True
          and all(expected[k] == v for k, v in contract.protocol()["models"]["A"].items())
          and expected["generated_ids"] == expected["repeat_ids"] and len(expected["generated_ids"]) == 50
          and equal(load_tensor("reference/" + expected["logits_file"]),
                    load_tensor("reference/" + expected["repeat_logits_file"])))
    check("exact_history", lambda: len(report["warmup"]) == 1 and len(rows) == 5
          and [r["inference_mode"] for r in rows] == [False] + MODES
          and len(trace["loads"]) == 1 and trace["loads"][0]["name"] == "gpt2"
          and trace["lifecycle"] == [] and len(trace["forwards"]) == len(loops) == 5
          and all(a["after"]["monotonic_ns"] < b["mode_ack"]["monotonic_ns"] for a, b in zip(rows, rows[1:])))
    check("copy_observer_off_entire_history", lambda: len(trace["diagnostic_observer_events"]) == 1
          and report["copy_observer_ack"] == trace["diagnostic_observer_events"][0]
          and report["copy_observer_ack"]["enabled"] is False
          and original_copy_methods(report["copy_observer_ack"]["method_identity"]))
    check("mode_command_history", lambda:
          [e["enabled"] for e in trace["diagnostic_execution_mode_events"]] == [False] + MODES
          and [e["epoch"] for e in trace["diagnostic_execution_mode_events"]] == list(range(1, 6))
          and all(e["fingerprint"] == fp for e in trace["diagnostic_execution_mode_events"]))
    check("parameter_flags_unchanged", lambda: len(loops) == 5
          and all(e["parameter_requires_grad"] == loops[0]["parameter_requires_grad"] for e in loops)
          and all(set(e["parameter_requires_grad"]) == contract.expected_parameter_names("A") - {"lm_head.weight"}
              and e["parameter_count"] == 148 and e["requires_grad_count"] == sum(e["parameter_requires_grad"].values())
              and all(type(v) is bool for v in e["parameter_requires_grad"].values()) for e in loops))
    for index, row in enumerate(rows):
        prefix = f"visit_{index}_"
        check(prefix + "native_output", lambda row=row: row["generated_ids"] == expected["generated_ids"]
              and equal(load_tensor(row["logits_file"]), load_tensor("reference/" + expected["logits_file"])))
        check(prefix + "complete_generation", lambda row=row:
              row["generation"]["contract"] == "generation/1"
              and row["generation"]["generated_ids"] == row["generated_ids"]
              and row["generation"]["generated_token_count"] == row["generation"]["requested_new_tokens"] == 50
              and row["generation"]["stop_on_eos"] is False and row["generation"]["stop_reason"] == "max_new_tokens"
              and row["generation"]["cached_generated_tokens"] == 49
              and row["generation"]["pending_suffix"] == row["generated_ids"][-1:]
              and row["input_ids"] == contract.INPUT_IDS
              and row["hints"] == public.generation_hints(contract.protocol(), row["owner"]))
        check(prefix + "wire_and_close", lambda row=row: row["complete_decoded_response"]["status"] == "success"
              and row["complete_decoded_response"]["message_type"] == 6
              and row["complete_decoded_response"]["metrics"]["generation"] == row["generation"]
              and row["complete_decoded_response"]["metrics"]["session_id"] == row["owner"]
              and equal(load_tensor(row["complete_decoded_response"]["result"]["tensor_file"]), load_tensor(row["logits_file"]))
              and row["close"]["status"] == "success"
              and row["close"]["session_id"] == row["returned_session_id"] == row["owner"])
        check(prefix + "physical_resident_cleanup", lambda row=row: overhead_probe._resident(row["after"], fp)
              and type(row["after"]["memory"]["rss_bytes"]) is int
              and 0 < row["after"]["memory"]["rss_bytes"] <= row["after"]["memory"]["peak_rss_bytes"] <= contract.HOST_BUDGET)
        check(prefix + "timing", lambda row=row:
              all(type(row[k]) is int and row[k] > 0 for k in
                  ("request_start_ns", "output_received_ns", "close_ack_ns", "service_cycle_end_ns"))
              and row["mode_ack"]["monotonic_ns"] < row["before"]["monotonic_ns"] < row["request_start_ns"]
              < row["output_received_ns"] < row["close_ack_ns"] <= row["service_cycle_end_ns"] < row["after"]["monotonic_ns"])
        check(prefix + "observer_disabled_actual", lambda row=row: row["copy_observer"] is False
              and row["copy_observation_status"] == "UNEVALUATED"
              and all(obs["diagnostic_copy_observer"] is False and obs["copy_observation_status"] == "UNEVALUATED"
                  and original_copy_methods(obs["diagnostic_method_identity"])
                  and obs["copy_totals"] and all(v is None for v in obs["copy_totals"].values())
                  for obs in (row["before"], row["after"]))
              and len([f for f in trace["forwards"] if f["owner"] == row["owner"] and f["success"]
                  and f["diagnostic_copy_observer"] is False and original_copy_methods(f["diagnostic_method_identity"])]) == 1)
        check(prefix + "execution_mode_actual", lambda row=row:
              row["mode_ack"] in trace["diagnostic_execution_mode_events"]
              and row["mode_ack"]["enabled"] is row["inference_mode"]
              and all(obs["diagnostic_execution_mode"] is row["inference_mode"]
                  and obs["diagnostic_execution_epoch"] == row["mode_ack"]["epoch"]
                  and wrapped_loop(obs["diagnostic_loop_identity"]) for obs in (row["before"], row["after"]))
              and len([e for e in loops if e["owner"] == row["owner"] and e["success"]
                  and e["epoch"] == row["mode_ack"]["epoch"] and e["enabled"] is row["inference_mode"]
                  and e["actual_inference_mode"] is row["inference_mode"] and e["actual_grad_enabled"] is False
                  and e["caller_inference_mode"] is False and e["restored_inference_mode"] is False
                  and e["caller_grad_enabled"] is False and e["restored_grad_enabled"] is False
                  and e["returned_cache_tensors"] == 24
                  and e["returned_inference_cache_tensors"] == (24 if row["inference_mode"] else 0)
                  and wrapped_loop(e["loop_identity"])
                  and row["request_start_ns"] <= e["start_ns"] < e["end_ns"] <= row["output_received_ns"]]) == 1)
        if index:
            check(prefix + "same_resident_bindings", lambda row=row:
                  overhead_probe._binding_signature(row["before"], fp)
                  == overhead_probe._binding_signature(report["warmup"][0]["after"], fp)
                  == overhead_probe._binding_signature(row["after"], fp))
    timing = {}
    if all(checks.values()):
        for mode in (False, True):
            selected = [r for r in report["requests"] if r["inference_mode"] is mode]
            timing["inference_mode" if mode else "no_grad"] = {
                "response_ms": [(r["output_received_ns"] - r["request_start_ns"]) / 1e6 for r in selected],
                "worker_ms": [next((f["end_ns"] - f["start_ns"]) / 1e6 for f in trace["forwards"] if f["owner"] == r["owner"]) for r in selected],
                "generation_loop_ms": [next((e["end_ns"] - e["start_ns"]) / 1e6 for e in loops if e["owner"] == r["owner"]) for r in selected]}
        timing["parameter_requires_grad_count"] = loops[0]["requires_grad_count"]
    return {"schema": SCHEMA, "qualified": bool(checks) and all(checks.values()), "checks": checks,
        "pass_count": sum(checks.values()), "fail_count": len(checks) - sum(checks.values()),
        "errors": errors, "timing": timing, "copy_evidence": "UNEVALUATED",
        "scope": "single diagnostic, no publication statistics or retained-cache mutation qualification"}


def reduce(out):
    import torch
    verify(out / "reference")
    result = reduce_capture(json.loads((out / "result.json").read_text()),
        json.loads((out / "worker_trace.json").read_text()),
        json.loads((out / "reference/reference.json").read_text()),
        json.loads((out / "diagnostic_spec.json").read_text()),
        lambda name: torch.load(out / name, map_location="cpu", weights_only=True))
    source = json.loads((out / "source_manifest.json").read_text())["files"]
    boundary = json.loads((out / "source_boundary.json").read_text())["files"]
    source_ok = bool(source) and len(source) == len(boundary) and all(a["file"] == b["file"]
        and a["original"] == b["original"] and a["sha256"] == b["live_sha256"] == digest(out / a["file"])
        for a, b in zip(source, boundary))
    identity = json.loads((out / "reference_identity.json").read_text())
    native_ok = identity["original_manifest_sha256"] == identity["copied_manifest_sha256"] == digest(out / "reference/manifest.json")
    result["checks"].update(captured_source_unchanged=source_ok, native_manifest_identity=native_ok)
    result["pass_count"] += int(source_ok) + int(native_ok)
    result["fail_count"] += int(not source_ok) + int(not native_ok)
    result["qualified"] &= source_ok and native_ok
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("run", "worker", "client", "reduce", "dry-run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args(argv)
    if args.role == "dry-run":
        print(json.dumps({"gpu_executed": False, "spec": diagnostic_spec()}))
        return 0
    if args.role == "run":
        if not args.i_have_gpu_approval or args.reference is None:
            raise RuntimeError("run requires --i-have-gpu-approval, --reference and external run_guarded.py")
        return overhead_probe.run(args.out, args.reference, entrypoint=__file__, spec_builder=diagnostic_spec,
            capture_reducer=reduce, extra_environment={"R9AB_EXECUTION_MODE_DIAGNOSTIC": "1"})
    if args.role == "worker":
        if os.environ.get("R9AB_EXECUTION_MODE_DIAGNOSTIC") != "1":
            raise RuntimeError("explicit execution-mode profile required")
        asyncio.run(public.worker(args.out))
        return 0
    if args.role == "client":
        return asyncio.run(overhead_probe.client(args.out, workflow=workflow()))
    verify(args.out)
    result = reduce(args.out)
    print(json.dumps(result, indent=2))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
