"""CPU-only control/reducer discrimination, not a model performance result."""
import ast
import asyncio
import copy
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

from OSDI_Evaluation.resubmission_replay.switching_compare import contract, overhead_probe as probe, public


def method_identity(enabled):
    return {"to_is_original": not enabled, "copy_is_original": not enabled,
        "to_is_observer": enabled, "copy_is_observer": enabled,
        "current_to_id": 3 if enabled else 1, "current_copy_id": 4 if enabled else 2,
        "original_to_id": 1, "original_copy_id": 2, "observed_to_id": 3, "observed_copy_id": 4}


def fixture():
    identity, fp, base = contract.protocol()["models"]["A"], "fingerprint", 1000000
    tensor = torch.arange(50257, dtype=torch.float32).reshape(1, 1, -1)
    tensors = {"reference/a.pt": tensor, "reference/b.pt": tensor.clone()}
    native = {"completed": True, "models": {"A": {**identity,
        "generated_ids": [123] * 50, "repeat_ids": [123] * 50,
        "logits_file": "a.pt", "repeat_logits_file": "b.pt"}}}
    params = [{"name": name, "shape": [1], "dtype": "torch.float16", "bytes": 2,
        "device": "cuda:0", "storage": 7, "pointer": base + 2 * i,
        "ring_bound": True, "pinned": False}
        for i, name in enumerate(sorted(contract.expected_parameter_names("A")))]
    buffers = [{**item, "device": "cuda:0", "storage": 20 + i,
        "pointer": 2 * base + i * 1024**2, "ring_bound": False, "pinned": False}
        for i, item in enumerate(contract.expected_buffer_inventory("A").values())]
    observed = {"worker_pid": 88, "worker_start_ticks": 9, "ring_storage": 7,
        "ring_base_pointer": base, "ring_capacity_bytes": contract.GPU_WEIGHT_BUDGET,
        "text_capacity_bytes": contract.GPU_WEIGHT_BUDGET, "cached_fingerprints": [fp],
        "registrations": {fp: {"allocation_start": 0, "allocation_end": identity["expected_ring_bytes"],
            "aligned_footprint_bytes": identity["expected_ring_bytes"], "streamed_bytes": 0,
            "streaming_slot_count": 0}},
        "models": {fp: {"instance": 11, "name": identity["model_id"], "revision": identity["revision"],
            "attention": "eager", "retired_marker": False, "parameters": params, "buffers": buffers}},
        "live_state_entries": 0, "kv_sessions": [], "sessions": {},
        "memory": {"rss_bytes": 1000, "peak_rss_bytes": 2000}}
    report = {"schema": probe.SCHEMA, "completed": True, "client_visible_gpus": 0,
        "client_cuda_initialized": False, "fingerprint": fp, "warmup": [], "requests": []}
    trace = {"loads": [{"name": identity["model_id"]}], "lifecycle": [], "diagnostic_profile": True,
             "forwards": [], "diagnostic_observer_events": []}
    for index, enabled in enumerate([True] + probe.MODES):
        t, owner = 1000 * (index + 1), f"owner-{index}"
        mode = {"schema": probe.SCHEMA, "epoch": index + 1, "enabled": enabled,
            "fingerprint": fp, "monotonic_ns": t, "method_identity": method_identity(enabled),
            "copy_observation_status": "ON" if enabled else "UNEVALUATED"}
        generation = {"contract": "generation/1", "generated_ids": [123] * 50,
            "generated_token_count": 50, "requested_new_tokens": 50, "stop_on_eos": False,
            "stop_reason": "max_new_tokens", "pending_suffix": [123], "cached_generated_tokens": 49}
        after = copy.deepcopy(observed)
        after.update(monotonic_ns=t + 900, diagnostic_copy_observer=enabled,
            diagnostic_observer_epoch=index + 1, diagnostic_method_identity=method_identity(enabled),
            copy_observation_status="ON" if enabled else "UNEVALUATED",
            copy_totals={"weight_h2d_bytes": 0 if enabled else None})
        before = copy.deepcopy(after)
        before["monotonic_ns"] = t + 100
        row = {"owner": owner, "returned_session_id": owner, "generation": generation,
            "copy_observer": enabled, "copy_observation_status": "ON" if enabled else "UNEVALUATED",
            "mode_ack": mode, "before": before, "after": after, "generated_ids": [123] * 50,
            "logits_file": f"p{index}.pt", "close": {"status": "success", "session_id": owner},
            "input_ids": identity["input_ids"], "hints": public.generation_hints(contract.protocol(), owner),
            "request_start_ns": t + 200, "output_received_ns": t + 700,
            "close_ack_ns": t + 750, "service_cycle_end_ns": t + 800,
            "complete_decoded_response": {"message_type": 6, "status": "success",
                "result": {"tensor_file": f"wire{index}.pt"}, "metrics": {"generation": generation, "session_id": owner}}}
        (report["warmup"] if index == 0 else report["requests"]).append(row)
        tensors[row["logits_file"]] = tensor.clone()
        tensors[f"wire{index}.pt"] = tensor.clone()
        trace["diagnostic_observer_events"].append(mode)
        trace["forwards"].append({"owner": owner, "success": True,
            "start_ns": t + 300, "end_ns": t + 600, "diagnostic_copy_observer": enabled,
            "diagnostic_observer_epoch": index + 1, "diagnostic_method_identity": method_identity(enabled)})
    return report, trace, native, tensors


class ControlTests(unittest.TestCase):
    def controller(self):
        target = SimpleNamespace(Tensor=SimpleNamespace())
        original_to, original_copy = object(), object()
        observed_to, observed_copy = object(), object()
        target.Tensor.to, target.Tensor.copy_ = observed_to, observed_copy
        control = probe.CopyObserverControl(target, original_to, original_copy, observed_to, observed_copy)
        return target, control

    def test_off_replaces_both_functions_with_exact_originals(self):
        target, control = self.controller()
        calls = []
        receipt = control.set_mode({"op": "copy_observer", "enabled": False, "fingerprint": "fp"},
                                   lambda: calls.append("guard"))
        self.assertEqual(calls, ["guard"])
        self.assertIs(target.Tensor.to, control.original[0])
        self.assertIs(target.Tensor.copy_, control.original[1])
        self.assertEqual(receipt["copy_observation_status"], "UNEVALUATED")
        self.assertTrue(receipt["method_identity"]["to_is_original"])
        control.set_mode({"op": "copy_observer", "enabled": True, "fingerprint": "fp"}, lambda: None)
        self.assertIs(target.Tensor.to, control.observed[0])
        self.assertIs(target.Tensor.copy_, control.observed[1])
        self.assertEqual(control.epoch, 2)

    def test_recomputed_identity_detects_a_noop_or_external_patch(self):
        target, control = self.controller()
        control.set_mode({"op": "copy_observer", "enabled": False, "fingerprint": "fp"}, lambda: None)
        target.Tensor.to = control.observed[0]
        self.assertFalse(control.method_identity()["to_is_original"])
        self.assertTrue(control.method_identity()["to_is_observer"])

    def test_busy_guard_cannot_partially_toggle(self):
        target, control = self.controller()
        def busy():
            raise RuntimeError("busy")
        with self.assertRaises(RuntimeError):
            control.set_mode({"op": "copy_observer", "enabled": False, "fingerprint": "fp"}, busy)
        self.assertIs(target.Tensor.to, control.observed[0])
        self.assertIs(target.Tensor.copy_, control.observed[1])
        self.assertEqual(control.events, [])

    def test_malformed_or_truthy_non_boolean_mode_refuses(self):
        _, control = self.controller()
        for bad in (0, 1, "false", None):
            with self.assertRaises(ValueError):
                control.set_mode({"op": "copy_observer", "enabled": bad, "fingerprint": "fp"}, lambda: None)
        with self.assertRaises(ValueError):
            control.set_mode({"op": "inference_mode", "enabled": True, "fingerprint": "fp"}, lambda: None)

    def test_actual_worker_observer_rejects_command_when_profile_is_disabled(self):
        tree = ast.parse(inspect.getsource(public.worker))
        observe = next(node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef) and node.name == "observe")
        module = ast.Module(body=[observe], type_ignores=[])
        namespace = {"observer_toggle": None}
        exec(compile(ast.fix_missing_locations(module), "actual_public_observer", "exec"), namespace)
        with self.assertRaisesRegex(ValueError, "disabled"):
            asyncio.run(namespace["observe"]({"op": "copy_observer", "enabled": False, "fingerprint": "fp"}))


class ReductionTests(unittest.TestCase):
    def reduced(self, report, trace, native, tensors):
        return probe.reduce_capture(report, trace, native, probe.diagnostic_spec(), tensors.__getitem__)

    def test_complete_fixture_discriminates_and_reports_vectors_only(self):
        result = self.reduced(*fixture())
        self.assertTrue(result["qualified"], result)
        self.assertEqual(len(result["timing"]["on"]["response_ms"]), 2)
        self.assertEqual(len(result["timing"]["off"]["worker_ms"]), 2)
        self.assertEqual(result["off_phase_copy_evidence"], "UNEVALUATED")

    def test_twelve_evidence_mutations_fail(self):
        for mutation in ("wrong_tokens", "wrong_logits", "missing_row", "wrong_close_owner", "bad_wire",
                         "off_counts_zero", "missing_parameter", "bad_pointer", "method_noop", "negative_rss",
                         "backward_time", "worker_flag_mismatch"):
            with self.subTest(mutation=mutation):
                report, trace, native, tensors = fixture()
                row = report["requests"][1]
                fp = report["fingerprint"]
                if mutation == "wrong_tokens": row["generated_ids"] = [456] * 50
                elif mutation == "wrong_logits": tensors[row["logits_file"]] = tensors[row["logits_file"]] + 1
                elif mutation == "missing_row": report["requests"].pop()
                elif mutation == "wrong_close_owner": row["close"]["session_id"] = "wrong"
                elif mutation == "bad_wire": row["complete_decoded_response"]["status"] = "error"
                elif mutation == "off_counts_zero": row["after"]["copy_totals"]["weight_h2d_bytes"] = 0
                elif mutation == "missing_parameter": row["after"]["models"][fp]["parameters"].pop()
                elif mutation == "bad_pointer": row["after"]["models"][fp]["parameters"][0]["pointer"] = 0
                elif mutation == "method_noop": row["before"]["diagnostic_method_identity"]["current_to_id"] = 3
                elif mutation == "negative_rss": row["after"]["memory"]["rss_bytes"] = -1
                elif mutation == "backward_time": row["mode_ack"]["monotonic_ns"] = 1
                elif mutation == "worker_flag_mismatch": trace["forwards"][2]["diagnostic_copy_observer"] = True
                self.assertFalse(self.reduced(report, trace, native, tensors)["qualified"])

    def test_reference_repetition_disagreement_refuses(self):
        report, trace, native, tensors = fixture()
        native["models"]["A"]["repeat_ids"][0] = 0
        self.assertFalse(self.reduced(report, trace, native, tensors)["qualified"])

    def test_dry_run_creates_no_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "new"
            result = subprocess.run([sys.executable, "-B", probe.__file__, "dry-run", "--out", str(out)],
                capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(json.loads(result.stdout)["gpu_executed"])
            self.assertFalse(out.exists())

    def test_launch_requires_approval_and_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "new"
            result = subprocess.run([sys.executable, "-B", probe.__file__, "run", "--out", str(out)],
                capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=60)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--i-have-gpu-approval", result.stderr)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
