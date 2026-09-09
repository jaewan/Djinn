"""CPU proof of synchronous mode scope and fail-closed diagnostic reduction."""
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

from OSDI_Evaluation.resubmission_replay.switching_compare import contract, execution_mode_probe as probe
from OSDI_Evaluation.resubmission_replay.switching_compare.test_overhead_probe import fixture as copy_fixture, method_identity


def loop_identity():
    return {"installed_is_wrapper": True, "current_id": 22, "wrapper_id": 22,
            "original_id": 21, "synchronous": True}


def fixture():
    report, trace, native, tensors = copy_fixture()
    report["schema"] = probe.SCHEMA
    copy_ack = {"enabled": False, "epoch": 1, "method_identity": method_identity(False)}
    report["copy_observer_ack"] = copy_ack
    trace["diagnostic_observer_events"] = [copy_ack]
    trace["diagnostic_execution_mode_events"], trace["diagnostic_generation_loops"] = [], []
    rows = report["warmup"] + report["requests"]
    for index, (row, mode) in enumerate(zip(rows, [False] + probe.MODES)):
        row.update(inference_mode=mode, copy_observer=False, copy_observation_status="UNEVALUATED")
        row["mode_ack"] = {"schema": probe.SCHEMA, "enabled": mode, "epoch": index + 1,
            "fingerprint": report["fingerprint"], "monotonic_ns": row["mode_ack"]["monotonic_ns"],
            "loop_identity": loop_identity()}
        trace["diagnostic_execution_mode_events"].append(row["mode_ack"])
        for obs in (row["before"], row["after"]):
            obs.update(diagnostic_copy_observer=False, copy_observation_status="UNEVALUATED",
                diagnostic_method_identity=method_identity(False), copy_totals={"weight_h2d_bytes": None},
                diagnostic_execution_mode=mode, diagnostic_execution_epoch=index + 1,
                diagnostic_loop_identity=loop_identity())
        trace["forwards"][index].update(diagnostic_copy_observer=False,
                                       diagnostic_method_identity=method_identity(False))
        flags = {name: True for name in sorted(contract.expected_parameter_names("A") - {"lm_head.weight"})}
        trace["diagnostic_generation_loops"].append({"owner": row["owner"], "enabled": mode,
            "epoch": index + 1, "success": True, "actual_inference_mode": mode, "actual_grad_enabled": False,
            "caller_inference_mode": False, "restored_inference_mode": False,
            "caller_grad_enabled": False, "restored_grad_enabled": False,
            "parameter_count": 148, "requires_grad_count": 148, "parameter_requires_grad": flags,
            "returned_cache_tensors": 24, "returned_inference_cache_tensors": 24 if mode else 0,
            "loop_identity": loop_identity(), "start_ns": row["request_start_ns"] + 1,
            "end_ns": row["output_received_ns"] - 1})
    return report, trace, native, tensors


class ModeScopeTests(unittest.TestCase):
    def test_actual_production_loop_scope_restored_and_parameter_flags_preserved(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        from djinn.server.hybrid_executor import run_generation_loop
        torch.set_num_threads(1)
        torch.manual_seed(5)
        model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=8,
            n_positions=32, vocab_size=19, eos_token_id=18)).eval()
        inputs = {"input_ids": torch.tensor([[1, 2, 3]])}
        params = {"max_new_tokens": 3, "do_sample": False, "stop_on_eos": False}
        module = SimpleNamespace(run_generation_loop=run_generation_loop)
        control = probe.ExecutionModeControl(torch, module)
        original_flags = {name: p.requires_grad for name, p in model.named_parameters()}
        outputs = []
        try:
            self.assertFalse(inspect.iscoroutinefunction(control.wrapper))
            for mode in (False, True, False):
                control.set_mode({"op": "execution_mode", "enabled": mode, "fingerprint": "fp"}, lambda: None)
                control.owner = "cpu-owner"
                with torch.no_grad():
                    outputs.append(module.run_generation_loop(model, inputs, params))
                    self.assertFalse(torch.is_inference_mode_enabled())
                    self.assertFalse(torch.is_grad_enabled())
                control.owner = None
                event = control.loops[-1]
                self.assertIs(event["actual_inference_mode"], mode)
                self.assertIs(event["actual_grad_enabled"], False)
                self.assertEqual(event["returned_inference_cache_tensors"], 2 if mode else 0)
                self.assertEqual({name: p.requires_grad for name, p in model.named_parameters()}, original_flags)
            for value in outputs[1:]:
                self.assertTrue(torch.equal(value["generated_ids"], outputs[0]["generated_ids"]))
                self.assertTrue(torch.equal(value["logits"], outputs[0]["logits"]))
        finally:
            control.close()
        self.assertIs(module.run_generation_loop, run_generation_loop)
        self.assertFalse(torch.cuda.is_initialized())

    def test_throwing_call_restores_context_and_records_failure(self):
        def throws(*args):
            self.assertTrue(torch.is_inference_mode_enabled())
            raise ValueError("injected")
        module = SimpleNamespace(run_generation_loop=throws)
        control = probe.ExecutionModeControl(torch, module)
        control.set_mode({"op": "execution_mode", "enabled": True, "fingerprint": "fp"}, lambda: None)
        control.owner = "owner"
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "injected"):
                module.run_generation_loop(torch.nn.Linear(2, 2), {}, {})
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertFalse(torch.is_grad_enabled())
        self.assertFalse(control.loops[-1]["success"])
        self.assertFalse(control.loops[-1]["restored_inference_mode"])
        control.close()

    def test_busy_guard_and_live_owner_prevent_mode_change(self):
        module = SimpleNamespace(run_generation_loop=lambda *args: None)
        control = probe.ExecutionModeControl(torch, module)
        command = {"op": "execution_mode", "enabled": True, "fingerprint": "fp"}
        def busy():
            raise RuntimeError("busy")
        with self.assertRaises(RuntimeError):
            control.set_mode(command, busy)
        self.assertFalse(control.enabled)
        control.owner = "active"
        with self.assertRaises(RuntimeError):
            control.set_mode(command, lambda: None)
        self.assertEqual(control.events, [])
        control.close()

    def test_unknown_or_non_boolean_mode_refuses(self):
        control = probe.ExecutionModeControl(torch, SimpleNamespace(run_generation_loop=lambda *args: None))
        for mode in (1, 0, "True", None):
            with self.assertRaises(ValueError):
                control.set_mode({"op": "execution_mode", "enabled": mode, "fingerprint": "fp"}, lambda: None)
        control.close()


class ReductionTests(unittest.TestCase):
    def reduced(self, report, trace, native, tensors):
        return probe.reduce_capture(report, trace, native, probe.diagnostic_spec(), tensors.__getitem__)

    def test_complete_fixture_preserves_parameter_factor_and_reports_vectors(self):
        result = self.reduced(*fixture())
        self.assertTrue(result["qualified"], result)
        self.assertEqual(result["timing"]["parameter_requires_grad_count"], 148)
        self.assertEqual(len(result["timing"]["inference_mode"]["worker_ms"]), 2)
        self.assertEqual(result["copy_evidence"], "UNEVALUATED")

    def test_twelve_mutations_cannot_launder_failed_mode_or_output(self):
        for mutation in ("mode_ack_only", "changed_parameter_flag", "context_leaked", "grad_enabled",
                         "wrong_output", "wrong_wire", "off_not_actual", "missing_loop", "wrong_close",
                         "bad_order", "outside_model_range", "zero_cache"):
            with self.subTest(mutation=mutation):
                report, trace, native, tensors = fixture()
                row, event = report["requests"][1], trace["diagnostic_generation_loops"][2]
                if mutation == "mode_ack_only": event["actual_inference_mode"] = False
                elif mutation == "changed_parameter_flag":
                    event["parameter_requires_grad"]["transformer.wte.weight"] = False
                    event["requires_grad_count"] -= 1
                elif mutation == "context_leaked": event["restored_inference_mode"] = True
                elif mutation == "grad_enabled": event["actual_grad_enabled"] = True
                elif mutation == "wrong_output": row["generated_ids"] = []
                elif mutation == "wrong_wire": row["complete_decoded_response"]["status"] = "error"
                elif mutation == "off_not_actual": row["before"]["diagnostic_method_identity"]["current_to_id"] = 3
                elif mutation == "missing_loop": trace["diagnostic_generation_loops"].pop()
                elif mutation == "wrong_close": row["close"]["session_id"] = "other"
                elif mutation == "bad_order": row["request_start_ns"] = row["output_received_ns"]
                elif mutation == "outside_model_range": row["after"]["models"][report["fingerprint"]]["parameters"][0]["pointer"] = 0
                elif mutation == "zero_cache": event["returned_cache_tensors"] = 0
                self.assertFalse(self.reduced(report, trace, native, tensors)["qualified"])

    def test_workflow_is_explicit_and_keeps_copy_observer_off(self):
        value = probe.workflow()
        self.assertEqual(value["modes"], [False, False, True, True, False])
        self.assertTrue(value["copy_observer_always_off"])
        self.assertEqual(value["variable"], "inference_mode")

    def test_dry_run_and_missing_approval_allocate_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "new"
            for role in ("dry-run", "run"):
                child = subprocess.run([sys.executable, "-B", probe.__file__, role, "--out", str(out)],
                    capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=60)
                if role == "dry-run":
                    self.assertEqual(child.returncode, 0, child.stderr)
                    self.assertFalse(json.loads(child.stdout)["gpu_executed"])
                else:
                    self.assertNotEqual(child.returncode, 0)
                    self.assertIn("--i-have-gpu-approval", child.stderr)
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
