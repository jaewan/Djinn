"""Observer-only public G50 discriminator, not a switching/performance campaign.

One resident model, one recorded untimed warmup, then ON/OFF/OFF/ON. The ONLY
intervention restores the original Tensor.to/copy_ functions in one worker.
No inference-mode change, runtime rewrite, admission bypass, or new tolerance.
Copies while OFF are UNEVALUATED, never evidence of zero movement.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, verify, write_json
from OSDI_Evaluation.resubmission_replay.switching_compare import contract, public

SCHEMA = "r9ab-copy-observer-discriminator/1"
MODES = [True, False, False, True]


class CopyObserverControl:
    """Harness-only switch; worker invokes it under its real quiescence guard."""
    def __init__(self, torch_module, original_to, original_copy, observed_to, observed_copy):
        self.tensor = torch_module.Tensor
        self.original = (original_to, original_copy)
        self.observed = (observed_to, observed_copy)
        self.enabled, self.epoch, self.events = True, 0, []

    def method_identity(self):
        return {"to_is_original": self.tensor.to is self.original[0],
            "copy_is_original": self.tensor.copy_ is self.original[1],
            "to_is_observer": self.tensor.to is self.observed[0],
            "copy_is_observer": self.tensor.copy_ is self.observed[1],
            "current_to_id": id(self.tensor.to), "current_copy_id": id(self.tensor.copy_),
            "original_to_id": id(self.original[0]), "original_copy_id": id(self.original[1]),
            "observed_to_id": id(self.observed[0]), "observed_copy_id": id(self.observed[1])}

    def set_mode(self, command, assert_quiescent):
        if (not isinstance(command, dict)
                or set(command) != {"op", "enabled", "fingerprint"}
                or command["op"] != "copy_observer"
                or type(command["enabled"]) is not bool
                or not isinstance(command["fingerprint"], str) or not command["fingerprint"]):
            raise ValueError("explicit copy_observer boolean and model fingerprint required")
        assert_quiescent()  # Failure must occur BEFORE touching either function.
        enabled = command["enabled"]
        to, copy = self.observed if enabled else self.original
        self.tensor.to, self.tensor.copy_ = to, copy
        self.enabled = enabled
        self.epoch += 1
        event = {"schema": SCHEMA, "epoch": self.epoch, "enabled": enabled,
            "fingerprint": command["fingerprint"], "monotonic_ns": time.monotonic_ns(),
            "method_identity": self.method_identity(),
            "copy_observation_status": "ON" if enabled else "UNEVALUATED"}
        self.events.append(event)
        return dict(event)


def diagnostic_spec():
    return {"schema": SCHEMA, "model": "A", "warmup_copy_observer": True,
        "measured_modes": list(MODES), "generated_tokens": 50,
        "intervention": "Tensor.to and Tensor.copy_ observer wrappers only",
        "inference_mode_changed": False, "runtime_source_changed": False,
        "copy_observation_off": "UNEVALUATED", "publication_statistics": False}


def _binding_signature(observation, fingerprint):
    model = observation["models"][fingerprint]
    fields = ("name", "shape", "dtype", "bytes", "device", "storage", "pointer", "ring_bound", "pinned")
    return {"pid": observation["worker_pid"], "start_ticks": observation["worker_start_ticks"],
        "ring_storage": observation["ring_storage"], "ring_base": observation["ring_base_pointer"],
        "registration": observation["registrations"][fingerprint],
        "instance": model["instance"], "name": model["name"], "revision": model["revision"],
        "parameters": [{k: item[k] for k in fields} for item in model["parameters"]],
        "buffers": [{k: item[k] for k in (*fields, "persistent")} for item in model["buffers"]]}


def _resident(observation, fingerprint):
    expected = contract.MODELS["A"]
    model = observation["models"][fingerprint]
    reg = observation["registrations"][fingerprint]
    params, buffers = model["parameters"], model["buffers"]
    base = observation["ring_base_pointer"]
    expected_buffers = contract.expected_buffer_inventory("A")
    return (observation["cached_fingerprints"] == [fingerprint]
        and list(observation["registrations"]) == [fingerprint]
        and observation["ring_capacity_bytes"] == contract.GPU_WEIGHT_BUDGET
        and observation["text_capacity_bytes"] == contract.GPU_WEIGHT_BUDGET
        and model["name"] == expected["model_id"] and model["revision"] == expected["revision"]
        and model["attention"] == "eager" and model["retired_marker"] is False
        and reg["aligned_footprint_bytes"] == expected["expected_ring_bytes"]
        and reg["streamed_bytes"] == 0 and reg["streaming_slot_count"] == 0
        and len(params) == len(contract.expected_parameter_names("A"))
        and {p["name"] for p in params} == contract.expected_parameter_names("A")
        and all(p["device"] == "cuda:0" and p["ring_bound"] and p["dtype"] == "torch.float16"
            and base + reg["allocation_start"] <= p["pointer"]
            and p["pointer"] + p["bytes"] <= base + reg["allocation_end"] for p in params)
        and len(buffers) == len(expected_buffers) and {b["name"] for b in buffers} == set(expected_buffers)
        and all(b["device"] == "cuda:0" and all(b[k] == value
            for k, value in expected_buffers[b["name"]].items()) for b in buffers)
        and observation["live_state_entries"] == 0 and observation["kv_sessions"] == []
        and all(s["state"] == "cleaned" and not s["reference_count"] and not s["cleanup_in_progress"]
                and not s["refs"] for s in observation["sessions"].values()))


def reduce_capture(report, trace, native, spec, load_tensor):
    """Independent numerical, boundary and intervention checks; no tolerance fit."""
    import torch
    checks, errors = {}, {}
    def check(name, function):
        try:
            checks[name] = bool(function())
        except Exception as exc:
            checks[name] = False
            errors[name] = repr(exc)
    def equal(left, right):
        return (torch.is_tensor(left) and torch.is_tensor(right)
            and list(left.shape) == list(right.shape) == contract.protocol()["logits_shape"]
            and torch.isfinite(left).all().item() and torch.isfinite(right).all().item()
            and torch.equal(left.float(), right.float()))
    def method_matches(value, enabled):
        return (value["to_is_original"] is (not enabled) and value["copy_is_original"] is (not enabled)
            and value["to_is_observer"] is enabled and value["copy_is_observer"] is enabled
            and value["current_to_id"] == value["observed_to_id" if enabled else "original_to_id"]
            and value["current_copy_id"] == value["observed_copy_id" if enabled else "original_copy_id"]
            and value["original_to_id"] != value["observed_to_id"]
            and value["original_copy_id"] != value["observed_copy_id"])
    expected = native["models"]["A"]
    fp = report.get("fingerprint")
    check("diagnostic_not_switching_campaign", lambda: report["schema"] == SCHEMA and spec == diagnostic_spec())
    check("completed_gpu_free", lambda: report["completed"] and report["client_visible_gpus"] == 0
          and report["client_cuda_initialized"] is False)
    check("independent_native", lambda: native["completed"] is True
          and all(expected[k] == v for k, v in contract.protocol()["models"]["A"].items())
          and expected["generated_ids"] == expected["repeat_ids"]
          and len(expected["generated_ids"]) == 50
          and equal(load_tensor("reference/" + expected["logits_file"]),
                    load_tensor("reference/" + expected["repeat_logits_file"])))
    check("warmup_then_exact_reversed_pairs", lambda: len(report["warmup"]) == 1
          and [r["copy_observer"] for r in report["requests"]] == MODES
          and report["warmup"][0]["copy_observer"] is True)
    check("one_worker_one_load_no_turnover", lambda: len(trace["loads"]) == 1
          and trace["loads"][0]["name"] == contract.MODELS["A"]["model_id"]
          and trace["lifecycle"] == [] and trace["diagnostic_profile"] is True
          and len(trace["forwards"]) == 5)
    check("exact_intervention_history", lambda:
          [e["enabled"] for e in trace["diagnostic_observer_events"]] == [True] + MODES
          and [e["epoch"] for e in trace["diagnostic_observer_events"]] == list(range(1, 6))
          and all(e["fingerprint"] == fp for e in trace["diagnostic_observer_events"]))
    rows = report.get("warmup", []) + report.get("requests", [])
    check("ordered_visits", lambda: all(a["after"]["monotonic_ns"] < b["mode_ack"]["monotonic_ns"]
          for a, b in zip(rows, rows[1:])))
    for index, row in enumerate(rows):
        prefix = f"visit_{index}_"
        check(prefix + "exact_output", lambda row=row: row["generated_ids"] == expected["generated_ids"]
              and equal(load_tensor(row["logits_file"]), load_tensor("reference/" + expected["logits_file"])))
        check(prefix + "generation_contract", lambda row=row:
              row["generation"]["contract"] == "generation/1"
              and row["generation"]["generated_ids"] == row["generated_ids"]
              and row["generation"]["generated_token_count"] == row["generation"]["requested_new_tokens"] == 50
              and row["generation"]["stop_on_eos"] is False
              and row["generation"]["stop_reason"] == "max_new_tokens"
              and row["generation"]["pending_suffix"] == row["generated_ids"][-1:]
              and row["generation"]["cached_generated_tokens"] == 49)
        check(prefix + "complete_wire_response", lambda row=row:
              row["complete_decoded_response"]["message_type"] == 6
              and row["complete_decoded_response"]["status"] == "success"
              and row["complete_decoded_response"]["metrics"]["generation"] == row["generation"]
              and row["complete_decoded_response"]["metrics"]["session_id"] == row["owner"]
              and equal(load_tensor(row["complete_decoded_response"]["result"]["tensor_file"]),
                        load_tensor(row["logits_file"]))
              and row["input_ids"] == contract.INPUT_IDS
              and row["hints"] == public.generation_hints(contract.protocol(), row["owner"]))
        check(prefix + "session_closed", lambda row=row: row["close"]["status"] == "success"
              and row["owner"] == row["returned_session_id"] == row["close"]["session_id"]
              and _resident(row["after"], fp))
        check(prefix + "ordered_boundaries", lambda row=row:
              all(type(row[k]) is int and row[k] > 0 for k in
                  ("request_start_ns", "output_received_ns", "close_ack_ns", "service_cycle_end_ns"))
              and row["mode_ack"]["monotonic_ns"] < row["before"]["monotonic_ns"] < row["request_start_ns"] < row["output_received_ns"]
              < row["close_ack_ns"] <= row["service_cycle_end_ns"] < row["after"]["monotonic_ns"])
        check(prefix + "intervention_observed", lambda row=row:
              row["mode_ack"]["enabled"] is row["copy_observer"]
              and row["mode_ack"] in trace["diagnostic_observer_events"]
              and row["before"]["diagnostic_copy_observer"] is row["copy_observer"]
              and row["after"]["diagnostic_copy_observer"] is row["copy_observer"]
              and row["after"]["diagnostic_observer_epoch"] == row["mode_ack"]["epoch"]
              and method_matches(row["mode_ack"]["method_identity"], row["copy_observer"])
              and method_matches(row["before"]["diagnostic_method_identity"], row["copy_observer"])
              and method_matches(row["after"]["diagnostic_method_identity"], row["copy_observer"])
              and len([f for f in trace["forwards"] if f["owner"] == row["owner"]
                   and f["diagnostic_copy_observer"] is row["copy_observer"]
                   and f["diagnostic_observer_epoch"] == row["mode_ack"]["epoch"]
                   and method_matches(f["diagnostic_method_identity"], row["copy_observer"])
                   and f["success"] and row["request_start_ns"] <= f["start_ns"] < f["end_ns"] <= row["output_received_ns"]]) == 1)
        check(prefix + "disabled_is_unknown_not_zero", lambda row=row: row["copy_observer"] or (
              row["after"]["copy_observation_status"] == "UNEVALUATED"
              and row["copy_observation_status"] == "UNEVALUATED"
              and row["after"]["copy_totals"] and all(v is None for v in row["after"]["copy_totals"].values())))
        check(prefix + "host_cap", lambda row=row:
              type(row["after"]["memory"]["peak_rss_bytes"]) is int
              and type(row["after"]["memory"]["rss_bytes"]) is int
              and 0 < row["after"]["memory"]["rss_bytes"] <= row["after"]["memory"]["peak_rss_bytes"]
              and
              row["after"]["memory"]["peak_rss_bytes"] <= contract.HOST_BUDGET)
        if index > 0:
            check(prefix + "unchanged_binding", lambda row=row:
                  _binding_signature(row["before"], fp) == _binding_signature(report["warmup"][0]["after"], fp)
                  == _binding_signature(row["after"], fp))
    summary = {}
    if all(checks.values()):
        for enabled in (True, False):
            selected = [r for r in report["requests"] if r["copy_observer"] is enabled]
            label = "on" if enabled else "off"
            summary[label] = {"response_ms": [(r["output_received_ns"] - r["request_start_ns"]) / 1e6 for r in selected],
                "worker_ms": [next((f["end_ns"] - f["start_ns"]) / 1e6 for f in trace["forwards"]
                                   if f["owner"] == r["owner"]) for r in selected]}
        summary["interpretation"] = "one within-worker diagnostic; no confidence interval or production speedup claim"
    return {"schema": SCHEMA, "qualified": bool(checks) and all(checks.values()),
        "pass_count": sum(checks.values()), "fail_count": len(checks) - sum(checks.values()),
        "checks": checks, "errors": errors, "timing": summary,
        "off_phase_copy_evidence": "UNEVALUATED"}


async def client(out, *, workflow=None):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    from djinn.wire.transport.protocol import MessageType
    from multiprocessing.connection import Client
    frozen = public.frozen_protocol(out)
    workflow = workflow or {"schema": SCHEMA, "variable": "copy_observer",
        "command": "copy_observer", "modes": [True] + MODES, "copy_observer_always_off": False}
    if torch.cuda.device_count() or torch.cuda.is_initialized():
        raise RuntimeError("diagnostic client must be GPU-free")
    initialization = await djinn.init_async(server_address=f"127.0.0.1:{public.PORTS['data']}",
        auto_connect=True, intercept_huggingface=True)
    if initialization.get("status") != "success":
        raise RuntimeError("client initialization failed")
    manager, identity = get_model_manager(), frozen["models"]["A"]
    ghost = transformers.AutoModelForCausalLM.from_pretrained(identity["model_id"], revision=identity["revision"])
    connection = Client(("127.0.0.1", public.PORTS["observer"]), authkey=public.AUTH)
    raw, report = [], {"schema": workflow["schema"], "completed": False, "warmup": [], "requests": [],
        "client_visible_gpus": torch.cuda.device_count(), "client_cuda_initialized": torch.cuda.is_initialized()}
    coordinator, original_send = manager.coordinator, manager.coordinator._send_tcp_request
    async def send(address, kind, payload, *args, **kwargs):
        response = await original_send(address, kind, payload, *args, **kwargs)
        if kind == MessageType.EXECUTE_MODEL:
            raw.append(response)
        return response
    coordinator._send_tcp_request = send
    def observe(command="stats"):
        connection.send(command)
        result = connection.recv()
        if not result["ok"]:
            raise RuntimeError(result["error"])
        return result["result"]
    try:
        fp = await manager.register_model(ghost)
        report["fingerprint"] = fp
        if workflow["copy_observer_always_off"]:
            report["copy_observer_ack"] = observe({"op": "copy_observer", "enabled": False, "fingerprint": fp})
        for index, enabled in enumerate(workflow["modes"]):
            copies_enabled = False if workflow["copy_observer_always_off"] else enabled
            row = {"ordinal": index - 1, workflow["variable"]: enabled, "copy_observer": copies_enabled,
                   "copy_observation_status": "ON" if copies_enabled else "UNEVALUATED"}
            (report["warmup"] if index == 0 else report["requests"]).append(row)
            row["mode_ack"] = observe({"op": workflow["command"], "enabled": enabled, "fingerprint": fp})
            row["before"] = observe()
            owner = f"r9ab-observer-{index}"
            row.update(owner=owner, input_ids=identity["input_ids"], hints=public.generation_hints(frozen, owner))
            before_raw = len(raw)
            row["request_start_ns"] = time.monotonic_ns()
            result, metrics = await manager.execute_model(ghost,
                {"input_ids": torch.tensor([identity["input_ids"]])}, hints=row["hints"], return_metrics=True)
            row["output_received_ns"] = time.monotonic_ns()
            row["returned_session_id"] = metrics.get("session_id")
            if row["returned_session_id"] != owner and row["returned_session_id"]:
                row["unexpected_owner_close"] = await djinn.close_session_async(row["returned_session_id"])
            row["close"] = await djinn.close_session_async(owner)
            row["close_ack_ns"] = time.monotonic_ns()
            row["service_cycle_end_ns"] = time.monotonic_ns()
            if row["close"].get("status") != "success" or row["returned_session_id"] != owner:
                raise RuntimeError("session identity/close failed")
            if len(raw) != before_raw + 1 or not torch.is_tensor(result):
                raise RuntimeError("one complete tensor response required")
            kind, payload = raw[-1]
            value, wire_metrics, status, message = ModelExecutionSerializer.deserialize_execute_response(payload)
            row["complete_decoded_response"] = public._encode_complete({"message_type": int(kind),
                "status": status, "metrics": wire_metrics, "message": message, "result": value}, out, f"wire_{index}")
            row["logits_file"] = f"public_{index}.pt"
            torch.save(result.detach().cpu(), out / row["logits_file"])
            row.update(metrics=metrics, generation=metrics["generation"], generated_ids=metrics["generation"]["generated_ids"])
            row["after"] = observe()
            with (out / "events.jsonl").open("a") as log:
                log.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps({"visit": index, workflow["variable"]: enabled}), flush=True)
        report["completed"] = True
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        report["client_cuda_initialized"] = torch.cuda.is_initialized()
        write_json(out / "result.json", report)
        coordinator._send_tcp_request = original_send
        try:
            observe("stop")
        finally:
            connection.close()
    return 0 if report["completed"] else 2


def reduce(out):
    import torch
    verify(out / "reference")
    result = reduce_capture(json.loads((out / "result.json").read_text()),
        json.loads((out / "worker_trace.json").read_text()),
        json.loads((out / "reference/reference.json").read_text()),
        json.loads((out / "diagnostic_spec.json").read_text()),
        lambda name: torch.load(out / name, map_location="cpu", weights_only=True))
    manifest = json.loads((out / "source_manifest.json").read_text())["files"]
    boundary = json.loads((out / "source_boundary.json").read_text())["files"]
    unchanged = (len(manifest) == len(boundary) and bool(manifest)
        and all(a["file"] == b["file"] and a["original"] == b["original"]
            and a["sha256"] == b["live_sha256"] == digest(out / a["file"])
            for a, b in zip(manifest, boundary)))
    result["checks"]["captured_source_unchanged"] = unchanged
    result["pass_count"] += int(unchanged)
    result["fail_count"] += int(not unchanged)
    result["qualified"] &= unchanged
    identity = json.loads((out / "reference_identity.json").read_text())
    reference_intact = identity["original_manifest_sha256"] == identity["copied_manifest_sha256"] == digest(out / "reference/manifest.json")
    result["checks"]["native_manifest_identity"] = reference_intact
    result["pass_count"] += int(reference_intact)
    result["fail_count"] += int(not reference_intact)
    result["qualified"] &= reference_intact
    return result


def run(out, reference, *, entrypoint=None, spec_builder=None, capture_reducer=None, extra_environment=None):
    entrypoint = __file__ if entrypoint is None else entrypoint
    spec_builder = diagnostic_spec if spec_builder is None else spec_builder
    capture_reducer = reduce if capture_reducer is None else capture_reducer
    verify(reference)
    contract.load_protocol(reference / "spec.json")
    if out.exists():
        raise RuntimeError("fresh diagnostic capture required")
    for port in public.PORTS.values():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    snapshot(out, extra=list(Path(__file__).parent.glob("*.py")) + list((REPO / "djinn").rglob("*.py")))
    shutil.copytree(reference, out / "reference")
    verify(out / "reference")
    write_json(out / "reference_identity.json", {"original": str(reference.resolve()),
        "original_manifest_sha256": digest(reference / "manifest.json"),
        "copied_manifest_sha256": digest(out / "reference/manifest.json")})
    write_json(out / "protocol.json", contract.protocol())
    write_json(out / "diagnostic_spec.json", spec_builder())
    env = dict(os.environ, PYTHONPATH=str(REPO), GENIE_CONTROL_PORT=str(public.PORTS["control"]),
        GENIE_DATA_PORT=str(public.PORTS["data"]), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
        R9AB_OVERHEAD_DIAGNOSTIC="1", **contract.protocol()["worker_environment"])
    env.update(extra_environment or {})
    child, exits, code = None, {}, 2
    try:
        with (out / "worker.log").open("x") as log:
            child = subprocess.Popen([sys.executable, "-B", str(entrypoint), "worker", "--out", str(out)],
                env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 180
            while not (out / "ready.json").exists():
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("diagnostic worker startup failed")
                time.sleep(.1)
            with (out / "client.log").open("x") as log_client:
                acquired = subprocess.run([sys.executable, "-B", str(entrypoint), "client", "--out", str(out)],
                    env=dict(env, CUDA_VISIBLE_DEVICES="", GENIE_CONTROL_PORT=str(public.PORTS["client_control"]),
                        GENIE_DATA_PORT=str(public.PORTS["client_data"])), stdout=log_client,
                    stderr=subprocess.STDOUT, timeout=300)
            exits["client"] = acquired.returncode
            child.wait(timeout=60)
            exits["worker"] = child.returncode
            public.capture_source_boundary(out)
            if acquired.returncode == 0 and child.returncode == 0:
                result = capture_reducer(out)
                write_json(out / "reduction.json", result)
                code = 0 if result["qualified"] else 2
    except BaseException as exc:
        write_json(out / "run_failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        if not (out / "source_boundary.json").exists():
            public.capture_source_boundary(out)
        write_json(out / "exit.json", {**exits, "code": code})
        seal(out)
    return code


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
        return run(args.out, args.reference)
    if args.role == "worker":
        if os.environ.get("R9AB_OVERHEAD_DIAGNOSTIC") != "1":
            raise RuntimeError("diagnostic worker requires explicit profile")
        asyncio.run(public.worker(args.out))
        return 0
    if args.role == "client":
        return asyncio.run(client(args.out))
    verify(args.out)
    result = reduce(args.out)
    print(json.dumps(result, indent=2))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
