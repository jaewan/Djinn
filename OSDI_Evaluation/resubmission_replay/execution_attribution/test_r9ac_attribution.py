"""CPU-only production/independent-body control and evidence mutations."""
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
from unittest import mock

import torch

from OSDI_Evaluation.resubmission_replay.execution_attribution import control, probe, protocol as scope
from OSDI_Evaluation.resubmission_replay.switching_compare import baseline, contract, execution_mode_probe, overhead_probe, public
from OSDI_Evaluation.resubmission_replay.switching_compare.test_overhead_probe import fixture as old_fixture, method_identity


def callable_value(selected):
    return {"filename": str(probe.REPO / ("djinn/server/hybrid_executor.py" if selected == "production"
        else "OSDI_Evaluation/resubmission_replay/switching_compare/baseline.py")),
        "qualname": "run_generation_loop" if selected == "production" else "ordinary_greedy",
        "object_id": 81 if selected == "production" else 82, "first_line": 115 if selected == "production" else 302,
        "source_sha256": "a" * 64, "unwrapped_object_id": 91 if selected == "production" else 82}


def fixture():
    old, _, native, tensors = old_fixture()
    report = {key: value for key, value in old.items() if key not in {"warmup", "requests"}}
    report.update(schema=scope.SCHEMA, warmup=[], requests=[], profiles=[], unexpected_visits=[])
    off_ack = {"enabled": False, "epoch": 1, "method_identity": method_identity(False)}
    report["copy_observer_ack"] = off_ack
    trace = {"loads": [{"name": "gpt2"}], "lifecycle": [], "forwards": [],
        "diagnostic_generation_loops": [], "diagnostic_execution_mode_events": [],
        "diagnostic_observer_events": [off_ack]}
    profiles, fp = {}, report["fingerprint"]
    prototype = old["warmup"][0]
    stream = {"device": "cuda:0", "cuda_stream": 333}
    for index, (phase, selected) in enumerate(scope.VISITS):
        row, t, owner = copy.deepcopy(prototype), 100000 * (index + 1), f"owner-{index}"
        chosen = selected == "ordinary"
        function = callable_value(selected)
        identity = {"installed_is_wrapper": True, "current_id": 19, "wrapper_id": 19,
            "original_id": 81, "synchronous": True, "selected": selected,
            "selected_callable": function, "selected_is_baseline_unwrapped": True}
        ack = {"schema": scope.SCHEMA, "enabled": chosen, "loop": selected, "phase": phase,
            "ordinal": index, "epoch": index + 1, "fingerprint": fp, "monotonic_ns": t,
            "loop_identity": identity}
        row.update(ordinal=index, phase=phase, loop=selected, ordinary_body=chosen,
            copy_observer=False, copy_observation_status="UNEVALUATED", mode_ack=ack,
            owner=owner, returned_session_id=owner, close={"status": "success", "session_id": owner},
            hints=public.generation_hints(contract.protocol(), owner), logits_file=f"p{index}.pt",
            request_start_ns=t + 200, output_received_ns=t + 90000,
            close_ack_ns=t + 91000, service_cycle_end_ns=t + 92000)
        row["complete_decoded_response"]["metrics"]["session_id"] = owner
        row["complete_decoded_response"]["result"]["tensor_file"] = f"wire{index}.pt"
        for which, offset in (("before", 100), ("after", 99000)):
            row[which].update(monotonic_ns=t + offset, diagnostic_copy_observer=False,
                diagnostic_method_identity=method_identity(False), copy_observation_status="UNEVALUATED",
                copy_totals={"weight_h2d_bytes": None}, diagnostic_execution_mode=chosen,
                diagnostic_execution_epoch=index + 1, diagnostic_loop_identity=identity)
        tensors[f"p{index}.pt"] = tensors[prototype["logits_file"]].clone()
        tensors[f"wire{index}.pt"] = tensors[prototype["logits_file"]].clone()
        report[{"warmup": "warmup", "timing": "requests", "profile": "profiles"}[phase]].append(row)
        trace["diagnostic_execution_mode_events"].append(ack)
        trace["forwards"].append({"owner": owner, "success": True, "start_ns": t + 210,
            "end_ns": t + 89000, "diagnostic_copy_observer": False,
            "diagnostic_method_identity": method_identity(False)})
        flags = {name: True for name in sorted(contract.expected_parameter_names("A") - {"lm_head.weight"})}
        event = {"owner": owner, "epoch": index + 1, "ordinal": index, "phase": phase, "loop": selected,
            "enabled": chosen, "model_instance": 11, "stream": stream,
            "torch_num_threads": 1,
            "actual_grad_enabled": False, "actual_inference_mode": False,
            "restored_grad_enabled": False, "restored_inference_mode": False,
            "parameter_requires_grad": flags, "parameter_count": 148, "requires_grad_count": 148,
            "parameter_flags_unchanged": True, "model_forward_restored": True,
            "loop_identity": identity, "executed_callable": function, "profiled": phase == "profile",
            "start_ns": t + 220, "end_ns": t + 88000, "body_start_ns": t + 230,
            "body_end_ns": t + 70000, "adapter_start_ns": t + 70000 if chosen else None,
            "adapter_end_ns": t + 71000 if chosen else None, "success": True,
            "forwards": [{"ordinal": i, "input_shape": [1, 23 if i == 0 else 1],
                "input_device": "cuda:0", "input_dtype": "torch.int64", "cache_present": i > 0,
                "stream": stream, "grad_enabled": False, "inference_mode": False, "success": True,
                "torch_num_threads": 1,
                "logits_shape": [1, 23 if i == 0 else 1, 50257], "logits_dtype": "torch.float16",
                "start_ns": t + 240 + i * 1000, "end_ns": t + 250 + i * 1000} for i in range(50)],
            "returned_cache": [{"shape": [1, 12, 72, 64], "device": "cuda:0",
                "dtype": "torch.float16", "inference": False} for _ in range(24)]}
        if phase == "profile":
            name = f"profiles/{index}_{selected}"
            metadata = {"activities": ["CPU", "CUDA"], "timing_eligible": False,
                "python_profile": True, "operator_groups": 2, "python_functions": 2, "cuda_device_event_count": 1}
            event["profile"] = {"directory": name, **metadata}
            profiles[name] = {"metadata": metadata, "files_verified": True,
                "chrome_cuda_events": 1, "operators": {"operators": [{"name": "aten::mm"}]},
                "device": {"events": [{"name": "kernel"}]},
                "python": {"functions": [{"file": function["filename"], "line": function["first_line"],
                                          "total_calls": 1}]}}
        trace["diagnostic_generation_loops"].append(event)
    return report, trace, native, tensors, profiles


class ActualControlTests(unittest.TestCase):
    def test_real_production_and_unwrapped_independent_loops_same_no_grad(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        from djinn.server import hybrid_executor
        torch.set_num_threads(1)
        torch.manual_seed(17)
        model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=8,
            n_positions=96, vocab_size=8192, eos_token_id=8191)).eval()
        module = SimpleNamespace(run_generation_loop=hybrid_executor.run_generation_loop,
            _resolve_eos_ids=hybrid_executor._resolve_eos_ids,
            eos_position_from_sequence=hybrid_executor.eos_position_from_sequence)
        params = {"max_new_tokens": 50, "do_sample": False, "stop_on_eos": False}
        inputs = {"input_ids": torch.tensor([contract.INPUT_IDS])}
        original = model.forward
        flags = {name: p.requires_grad for name, p in model.named_parameters()}
        with tempfile.TemporaryDirectory() as directory:
            selected = control.ExecutionAttributionControl(torch, module, out=directory)
            outputs = []
            try:
                self.assertIs(selected.ordinary, baseline.ordinary_greedy.__wrapped__)
                self.assertFalse(inspect.iscoroutinefunction(selected.wrapper))
                for index, ordinary in enumerate((False, True)):
                    selected.set_mode({"op": "execution_mode", "enabled": ordinary, "fingerprint": "fp"}, lambda: None)
                    selected.owner = f"owner-{index}"
                    # An independent Python call observer distinguishes equal-
                    # output loops. A dispatch mutation calling production in
                    # both arms fails these counts even if all outputs match.
                    code_p = inspect.unwrap(hybrid_executor.run_generation_loop).__code__
                    code_b = baseline.ordinary_greedy.__wrapped__.__code__
                    actual_calls = {"production": 0, "ordinary": 0}
                    def called(frame, event, arg):
                        if event == "call":
                            if frame.f_code is code_p:
                                actual_calls["production"] += 1
                            elif frame.f_code is code_b:
                                actual_calls["ordinary"] += 1
                    previous = sys.getprofile()
                    try:
                        sys.setprofile(called)
                        with torch.no_grad():
                            outputs.append(module.run_generation_loop(model, inputs, params))
                            self.assertFalse(torch.is_grad_enabled())
                            self.assertFalse(torch.is_inference_mode_enabled())
                    finally:
                        sys.setprofile(previous)
                    self.assertEqual(actual_calls, {"production": int(not ordinary), "ordinary": int(ordinary)})
                    selected.owner = None
                    event = selected.loops[-1]
                    self.assertEqual(len(event["forwards"]), 50)
                    self.assertTrue(all(not f["grad_enabled"] and not f["inference_mode"] for f in event["forwards"]))
                    self.assertTrue(event["model_forward_restored"])
                    self.assertEqual(model.forward, original)
                    self.assertEqual({name: p.requires_grad for name, p in model.named_parameters()}, flags)
                    self.assertEqual([v["shape"][-2] for v in event["returned_cache"]], [72, 72])
                for key in ("generated_ids", "logits", "pending_suffix"):
                    self.assertTrue(torch.equal(outputs[0][key], outputs[1][key]), key)
                for key in ("generated_token_count", "cached_generated_tokens", "stop_reason", "eos_position"):
                    self.assertEqual(outputs[0][key], outputs[1][key])
                native_ids, native_logits = baseline.independent_hf_reference(model, inputs["input_ids"], 50)
                self.assertTrue(torch.equal(outputs[0]["generated_ids"], native_ids))
                self.assertTrue(torch.equal(outputs[0]["logits"].float(), native_logits))
            finally:
                selected.close()
            self.assertIs(module.run_generation_loop, hybrid_executor.run_generation_loop)
        self.assertFalse(torch.cuda.is_initialized())

    def test_busy_invalid_out_of_order_duplicate_selection_refuses(self):
        module = SimpleNamespace(run_generation_loop=lambda *args: None)
        selected = control.ExecutionAttributionControl(torch, module, out="unused")
        command = {"op": "execution_mode", "enabled": False, "fingerprint": "fp"}
        def busy():
            raise RuntimeError("busy")
        try:
            with self.assertRaisesRegex(RuntimeError, "busy"):
                selected.set_mode(command, busy)
            for bad in (None, 0, 1, "False"):
                with self.assertRaises(ValueError):
                    selected.set_mode({**command, "enabled": bad}, lambda: None)
            with self.assertRaisesRegex(ValueError, "order"):
                selected.set_mode({**command, "enabled": True}, lambda: None)
            self.assertEqual(selected.epoch, 0)
            selected.set_mode(command, lambda: None)
            with self.assertRaisesRegex(RuntimeError, "did not execute"):
                selected.set_mode({**command, "enabled": True}, lambda: None)
        finally:
            selected.close()

    def test_profile_exports_cpu_python_and_reports_cuda_unavailable_honestly(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "profile"
            def calculation():
                return torch.relu(torch.ones(4))
            output, metadata = control.collect_profile(torch, target, calculation, use_cuda=False)
            self.assertTrue(torch.equal(output, torch.ones(4)))
            self.assertEqual(metadata["activities"], ["CPU"])
            self.assertEqual(metadata["cuda_device_event_count"], 0)
            self.assertFalse(metadata["timing_eligible"])
            loaded = probe.load_profile(Path(directory), "profile")
            self.assertTrue(loaded["files_verified"])
            self.assertIn("including user annotations", loaded["device"]["interpretation"])
            self.assertIn("not kernel-only or GPU busy time", loaded["device"]["interpretation"])
            self.assertGreater(metadata["operator_groups"], 0)
            self.assertGreater(metadata["python_functions"], 0)
            self.assertEqual(loaded["chrome_cuda_events"], 0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_profile_failure_preserves_python_trace_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "failed"
            def fail():
                raise RuntimeError("injected-profile")
            with self.assertRaisesRegex(RuntimeError, "injected-profile"):
                control.collect_profile(torch, target, fail, use_cuda=False)
            self.assertTrue((target / "python.pstats").is_file())
            self.assertIn("injected-profile", (target / "failure.json").read_text())

    def test_no_inference_or_grad_context_allowed(self):
        selected = control.ExecutionAttributionControl(torch,
            SimpleNamespace(run_generation_loop=lambda *args: None), out="unused")
        try:
            selected.set_mode({"op": "execution_mode", "enabled": False, "fingerprint": "fp"}, lambda: None)
            selected.owner = "owner"
            with self.assertRaisesRegex(RuntimeError, "no_grad"):
                selected.wrapper(None, {}, {})
            with torch.inference_mode(), self.assertRaisesRegex(RuntimeError, "no_grad"):
                selected.wrapper(None, {}, {})
        finally:
            selected.close()

    def test_worker_startup_failure_restores_installed_callable_and_class(self):
        module = SimpleNamespace(run_generation_loop=lambda *args: None)
        original_function = module.run_generation_loop
        original_class = execution_mode_probe.ExecutionModeControl
        async def fail_after_install(out):
            execution_mode_probe.ExecutionModeControl(torch, module)
            self.assertIsNot(module.run_generation_loop, original_function)
            raise RuntimeError("startup-failed")
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            probe.write_json(out / "diagnostic_spec.json", scope.protocol())
            with mock.patch.dict(os.environ, {"R9AC_EXECUTION_ATTRIBUTION": "1"}), \
                 mock.patch.object(probe, "environment_snapshot", return_value={"test": "CPU"}), \
                 mock.patch.object(public, "worker", fail_after_install):
                with self.assertRaisesRegex(RuntimeError, "startup-failed"):
                    asyncio.run(probe.worker(out))
            restored = json.loads((out / "attribution_seam_restored.json").read_text())
            self.assertTrue(restored["generation_function_restored"])
            self.assertTrue(restored["tensor_methods_restored"])
            self.assertTrue(restored["restored"])
        self.assertIs(module.run_generation_loop, original_function)
        self.assertIs(execution_mode_probe.ExecutionModeControl, original_class)


class ReductionTests(unittest.TestCase):
    def reduced(self, report, trace, native, tensors, profiles):
        return probe.reduce_capture(report, trace, native, scope.protocol(), tensors.__getitem__, profiles.__getitem__)

    def test_valid_capture_has_only_four_unprofiled_timing_points(self):
        result = self.reduced(*fixture())
        self.assertTrue(result["qualified"], result)
        self.assertEqual(len(result["timing"]["production"]["response_ms"]), 2)
        self.assertEqual(len(result["timing"]["ordinary"]["response_ms"]), 2)
        self.assertFalse(result["profile_times_are_performance_evidence"])
        self.assertEqual(result["copy_evidence"], "UNEVALUATED")

    def test_twenty_four_mutations_fail_control_outputs_resources_and_profile(self):
        mutations = ("wrong_ids", "wrong_logits", "missing_visit", "wrong_close", "wrong_wire", "wrong_input",
            "wrong_actual_body", "wrong_ack", "missing_forward", "wrong_forward_shape", "wrong_forward_stream",
            "grad_enabled", "inference_enabled", "changed_parameter_flag", "changed_binding", "live_cache",
            "bad_cache_length", "copy_observer_on", "copy_unknown_zero", "profile_missing_cuda", "profile_wrong_body",
            "profile_timing", "profile_missing", "profile_unsealed")
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                report, trace, native, tensors, profiles = fixture()
                row, event = report["requests"][1], trace["diagnostic_generation_loops"][3]
                profile_event = trace["diagnostic_generation_loops"][7]
                profile = profiles[profile_event["profile"]["directory"]]
                if mutation == "wrong_ids": row["generated_ids"] = []
                elif mutation == "wrong_logits": tensors[row["logits_file"]] += 1
                elif mutation == "missing_visit": report["requests"].pop()
                elif mutation == "wrong_close": row["close"]["session_id"] = "other"
                elif mutation == "wrong_wire": row["complete_decoded_response"]["status"] = "error"
                elif mutation == "wrong_input": row["input_ids"] = [1]
                elif mutation == "wrong_actual_body": event["executed_callable"] = callable_value("production")
                elif mutation == "wrong_ack": row["mode_ack"]["epoch"] = 100
                elif mutation == "missing_forward": event["forwards"].pop()
                elif mutation == "wrong_forward_shape": event["forwards"][1]["input_shape"] = [1, 23]
                elif mutation == "wrong_forward_stream": event["forwards"][1]["stream"] = {"device": "cuda:0", "cuda_stream": 444}
                elif mutation == "grad_enabled": event["forwards"][1]["grad_enabled"] = True
                elif mutation == "inference_enabled": event["actual_inference_mode"] = True
                elif mutation == "changed_parameter_flag": event["parameter_requires_grad"]["transformer.wte.weight"] = False
                elif mutation == "changed_binding": row["after"]["models"][report["fingerprint"]]["parameters"][0]["pointer"] = 0
                elif mutation == "live_cache": row["after"]["kv_sessions"] = ["unclosed"]
                elif mutation == "bad_cache_length": event["returned_cache"][0]["shape"][-2] = 71
                elif mutation == "copy_observer_on": row["before"]["diagnostic_method_identity"]["current_to_id"] = 3
                elif mutation == "copy_unknown_zero": row["after"]["copy_totals"]["weight_h2d_bytes"] = 0
                elif mutation == "profile_missing_cuda": profile["device"]["events"] = []
                elif mutation == "profile_wrong_body": profile["python"]["functions"][0]["file"] = "another.py"
                elif mutation == "profile_timing": profile["metadata"]["timing_eligible"] = True
                elif mutation == "profile_missing": del profile_event["profile"]
                elif mutation == "profile_unsealed": profile["files_verified"] = False
                self.assertFalse(self.reduced(report, trace, native, tensors, profiles)["qualified"], mutation)

    def test_profile_phases_cannot_enter_timing_subset(self):
        report, trace, native, tensors, profiles = fixture()
        report["requests"].append(report["profiles"].pop())
        self.assertFalse(self.reduced(report, trace, native, tensors, profiles)["qualified"])

    def test_normalization_preserves_partial_failure_and_every_row(self):
        raw = {"schema": scope.SCHEMA, "completed": False, "error": "stopped",
            "warmup": [{"owner": "a"}], "requests": [{"owner": "b"}, {"owner": "c"}]}
        output = probe.normalize_report(raw)
        self.assertFalse(output["completed"])
        self.assertEqual(output["error"], "stopped")
        self.assertEqual([r["owner"] for r in output["warmup"]], ["a", "b"])
        self.assertEqual([r["owner"] for r in output["requests"]], ["c"])
        self.assertEqual(raw["warmup"], [{"owner": "a"}])

    def test_new_snapshot_seam_adds_sources_and_restores_on_failure(self):
        original = overhead_probe.snapshot
        captured = {}
        def snap(destination, extra=()):
            captured["extra"] = list(extra)
        def fake_run(*args, **kwargs):
            overhead_probe.snapshot("out", extra=[Path("inherited.py")])
            raise RuntimeError("injected-acquisition")
        with mock.patch.object(overhead_probe, "snapshot", snap), mock.patch.object(overhead_probe, "run", fake_run):
            with self.assertRaisesRegex(RuntimeError, "injected-acquisition"):
                probe.run(Path("out"), Path("reference"))
            self.assertIs(overhead_probe.snapshot, snap)
        self.assertIs(overhead_probe.snapshot, original)
        self.assertIn(Path(probe.__file__), captured["extra"])
        self.assertIn(Path(control.__file__), captured["extra"])

    def test_dry_run_and_unapproved_run_do_not_create_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "fresh"
            for role in ("dry-run", "run"):
                result = subprocess.run([sys.executable, "-B", probe.__file__, role, "--out", str(out)],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=60)
                if role == "dry-run":
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertFalse(json.loads(result.stdout)["gpu_executed"])
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("--i-have-gpu-approval", result.stderr)
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
