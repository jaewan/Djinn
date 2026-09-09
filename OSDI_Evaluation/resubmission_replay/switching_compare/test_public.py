"""CPU driver/control tests; fake observations are NOT GPU qualification."""
import asyncio
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from OSDI_Evaluation.resubmission_replay.switching_compare import contract, public
from OSDI_Evaluation.resubmission_replay.switching_policy import policy


class FakePublicWorker:
    """Actual serializers around a fake worker; no CUDA or model weights."""
    def __init__(self, *, broken_close=False, duplicate_response=False, wrong_owner=False):
        self.spec = contract.protocol()
        self.registrations, self.fingerprints, self.loads = {}, {}, []
        self.copies = []
        self.counts = {f"{role}_{direction}_bytes": 0 for role in ("weight", "buffer")
                       for direction in ("h2d", "d2h")}
        self.broken_close, self.duplicate_response = broken_close, duplicate_response
        self.wrong_owner, self.closed = wrong_owner, []
        self.coordinator = SimpleNamespace(_address_for=lambda _: "127.0.0.1:unused",
                                          _send_tcp_request=self.send)
        self.manager = SimpleNamespace(coordinator=self.coordinator, register_model=self.register,
                                       execute_model=self.execute)

    def stats(self):
        return {"memory": {"peak_rss_bytes": 1}, "cached_fingerprints": sorted(self.registrations),
                "registrations": copy.deepcopy(self.registrations), "copy_totals": dict(self.counts),
                "copy_count": len(self.copies), "copy_events": list(self.copies)}

    def record_copy(self, direction, size):
        begin = time.monotonic_ns()
        self.counts[f"weight_{direction}_bytes"] += size
        self.copies.append({"role": "weight", "direction": direction, "bytes": size,
            "start_ns": begin, "end_ns": time.monotonic_ns(), "completion": "synthetic CPU test"})

    def connection(self):
        worker = self
        class Connection:
            def send(self, value):
                self.command = value
            def recv(self):
                return {"ok": True, "result": {"stopped": True} if self.command == "stop" else worker.stats()}
            def close(self):
                pass
        return Connection()

    def activate(self, key):
        size = self.spec["models"][key]["expected_ring_bytes"]
        start = public.fitting_offset(self.registrations, size, self.spec["ring_capacity_bytes"])
        if start is None:
            raise RuntimeError("fake ring capacity exceeded")
        self.registrations[key] = {"allocation_start": start, "allocation_end": start + size}
        self.record_copy("h2d", size)

    async def register(self, ghost):
        key = next(k for k, value in self.spec["models"].items() if value["model_id"] == ghost.name)
        self.loads.append(key)
        self.activate(key)
        self.fingerprints[key] = key
        return key

    async def send(self, address, kind, payload):
        from djinn.core.secure_serializer import SecureSerializer
        from djinn.core.model_execution_serializer import ModelExecutionSerializer
        from djinn.wire.transport.protocol import MessageType
        if kind == MessageType.REGISTER_MODEL:
            request = SecureSerializer.deserialize_request(payload)
            key = request["fingerprint"]
            if request["model_cache_action"] == "retire":
                del self.registrations[key]
                self.record_copy("d2h", self.spec["models"][key]["expected_weight_bytes"])
            else:
                self.activate(key)
            return MessageType.REGISTER_MODEL, SecureSerializer.serialize_response({"status": "success"})
        key = payload.decode()
        generated = [100 + ord(key)] * 50
        metrics = {"session_id": "wrong-owner" if self.wrong_owner else self.current_owner,
            "generation": {"contract": "generation/1", "generated_ids": generated,
            "generated_token_count": 50, "requested_new_tokens": 50,
            "stop_on_eos": False, "stop_reason": "max_new_tokens", "eos_position": None,
            "eos_token_ids": [50256], "pending_suffix": generated[-1:], "cached_generated_tokens": 49},
            "never_drop_this_field": {"nested": [False, 0, "raw"]}}
        value = torch.full((1, 1, 50257), float(ord(key)), dtype=torch.float16)
        return MessageType.EXECUTE_MODEL, ModelExecutionSerializer.serialize_execute_response(value, metrics)

    async def execute(self, ghost, inputs, hints, return_metrics):
        from djinn.core.model_execution_serializer import ModelExecutionSerializer
        from djinn.wire.transport.protocol import MessageType
        key = next(k for k, value in self.spec["models"].items() if value["model_id"] == ghost.name)
        if key not in self.registrations:
            raise RuntimeError("model is not resident")
        self.current_owner = hints["session_id"]
        kind, payload = await self.coordinator._send_tcp_request("unused", MessageType.EXECUTE_MODEL, key.encode())
        if self.duplicate_response:
            await self.coordinator._send_tcp_request("unused", MessageType.EXECUTE_MODEL, key.encode())
        value, metrics, status, message = ModelExecutionSerializer.deserialize_execute_response(payload)
        return value, metrics

    async def close(self, owner):
        self.closed.append(owner)
        return {"status": "error" if self.broken_close else "success", "session_id": owner}


class PublicDriverTests(unittest.TestCase):
    def test_hints_preserve_fifty_and_falsy_options_without_mask(self):
        hints = public.generation_hints(contract.protocol(), "owner")
        self.assertEqual(hints["max_new_tokens"], 50)
        self.assertIs(hints["stop_on_eos"], False)
        self.assertIs(hints["do_sample"], False)
        self.assertNotIn("attention_mask", hints)
        self.assertEqual(public.input_ids_for(contract.protocol(), "B"), contract.INPUT_IDS)

    def test_first_fit_uses_observed_holes(self):
        rows = {"A": {"allocation_start": 32, "allocation_end": 64},
                "B": {"allocation_start": 96, "allocation_end": 128}}
        self.assertEqual(public.fitting_offset(rows, 32, 128), 0)
        self.assertIsNone(public.fitting_offset(rows, 48, 128))
        del rows["A"]
        self.assertEqual(public.fitting_offset(rows, 80, 128), 0)

    def test_first_fit_aligns_after_non_aligned_end(self):
        rows = {"A": {"allocation_start": 0, "allocation_end": 17}}
        self.assertEqual(public.fitting_offset(rows, 16, 48), 32)
        self.assertIsNone(public.fitting_offset(rows, 17, 48))
        rows["B"] = {"allocation_start": 48, "allocation_end": 63}
        self.assertEqual(public.fitting_offset(rows, 16, 80), 32)

    def test_invalid_or_overlapping_observations_refuse(self):
        for rows in ({"a": {"allocation_start": -1, "allocation_end": 8}},
                     {"a": {"allocation_start": 0, "allocation_end": 32},
                      "b": {"allocation_start": 16, "allocation_end": 48}}):
            with self.assertRaises(ValueError):
                public.fitting_offset(rows, 64, 128)
        with self.assertRaises(ValueError):
            public.fitting_offset({}, 0, 128)

    def test_real_lru_selector_respects_recency(self):
        registrations = {"fa": {"allocation_start": 0, "allocation_end": 16},
                         "fc": {"allocation_start": 16, "allocation_end": 32}}
        self.assertEqual(public.choose_victim(registrations, {"A": 0, "C": 1},
            {"A": "fa", "C": "fc"}, 48), "A")
        self.assertEqual(public.choose_victim(registrations, {"A": 2, "C": 1},
            {"A": "fa", "C": "fc"}, 48), "C")

    def test_complete_encoder_preserves_nested_and_every_tensor(self):
        value = {"result": torch.ones(2), "kv": {"hidden": torch.zeros(1)},
                 "metrics": {"flags": [False, 0, None]}}
        with tempfile.TemporaryDirectory() as directory:
            result = public._encode_complete(value, Path(directory), "wire")
            self.assertEqual(result["metrics"], value["metrics"])
            self.assertTrue((Path(directory) / result["kv"]["hidden"]["tensor_file"]).is_file())
            self.assertEqual(len(list(Path(directory).glob("*.pt"))), 2)

    def test_unknown_response_type_is_not_summarized_away(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TypeError):
                public._encode_complete({"bad": object()}, Path(directory), "wire")

    def drive(self, directory, worker):
        out = Path(directory)
        (out / "protocol.json").write_text(json.dumps(contract.protocol()))
        async def initialized(**kwargs):
            return {"status": "success"}
        with patch("djinn.init_async", initialized), \
             patch("djinn.close_session_async", worker.close), \
             patch("djinn.core.enhanced_model_manager.get_model_manager", return_value=worker.manager), \
             patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=lambda name, revision: SimpleNamespace(name=name)), \
             patch.object(public, "Client", return_value=worker.connection()), \
             patch("torch.cuda.device_count", return_value=0), \
             patch("torch.cuda.is_initialized", return_value=False):
            code = asyncio.run(public.client(out))
        return code, json.loads((out / "result.json").read_text())

    def test_actual_client_control_flow_runs_twelve_typed_wire_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = FakePublicWorker()
            code, result = self.drive(directory, worker)
            self.assertEqual(code, 0, result.get("traceback"))
            self.assertEqual(worker.loads, ["A", "B", "C"])
            self.assertEqual(len(result["requests"]), 12)
            summary = policy.audit_lru_history(contract.TRACE, contract.footprints("djinn"),
                contract.GPU_WEIGHT_BUDGET, result["requests"], "contiguous")
            self.assertGreater(summary["hits"], 0)
            self.assertGreater(summary["evictions"], 0)
            self.assertFalse(result["warm_start"]["registrations"])
            self.assertFalse(result["final"]["registrations"])
            for row in result["requests"]:
                self.assertEqual(len(row["generated_ids"]), 50)
                self.assertEqual(row["complete_decoded_response"]["metrics"]["never_drop_this_field"],
                                 {"nested": [False, 0, "raw"]})
                self.assertLess(row["request_start_ns"], row["output_received_ns"])
                self.assertLess(row["output_received_ns"], row["close_ack_ns"])
                self.assertLessEqual(row["close_ack_ns"], row["service_cycle_end_ns"])
                self.assertTrue(row["close_success"])
                policy.validate_completed_request(row, {"model": row["model"],
                    "revision": row["revision"], "input_ids": row["input_ids"],
                    "generated_ids": row["generated_ids"]})
                if row["hit"]:
                    self.assertEqual(row["weight_h2d_bytes"], 0)

    def test_close_failure_is_preserved_and_stops_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            code, result = self.drive(directory, FakePublicWorker(broken_close=True))
            self.assertEqual(code, 2)
            self.assertFalse(result["completed"])
            self.assertIn("explicit session close failed", result["error"])
            self.assertEqual(len(result["requests"]), 1)
            self.assertFalse(result["requests"][0]["close_success"])

    def test_duplicate_execute_response_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            code, result = self.drive(directory, FakePublicWorker(duplicate_response=True))
            self.assertEqual(code, 2)
            self.assertIn("one complete execution response", result["error"])

    def test_wrong_owner_is_closed_and_cannot_qualify(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = FakePublicWorker(wrong_owner=True)
            code, result = self.drive(directory, worker)
            self.assertEqual(code, 2)
            self.assertIn("session identity differed", result["error"])
            self.assertIn("wrong-owner", worker.closed)
            self.assertIn("r9ab-000-A", worker.closed)

    def test_dry_run_is_cpu_only_and_creates_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "capture"
            child = subprocess.run([sys.executable, "-B", str(public.HERE / "public.py"),
                "dry-run", "--out", str(out)], capture_output=True, text=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=60)
            self.assertEqual(child.returncode, 0, child.stderr)
            self.assertFalse(json.loads(child.stdout)["gpu_executed"])
            self.assertFalse(out.exists())

    def test_launch_without_approval_refuses_before_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "capture"
            child = subprocess.run([sys.executable, "-B", str(public.HERE / "public.py"),
                "run", "--out", str(out)], capture_output=True, text=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=60)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn("--i-have-gpu-approval", child.stderr)
            self.assertFalse(out.exists())

    def test_foreign_bare_contract_module_does_not_replace_qualified_spec(self):
        command = ("import sys,types; sys.modules['contract']=types.ModuleType('wrong_contract'); "
            "from OSDI_Evaluation.resubmission_replay.switching_compare import public; "
            "print(public.load_protocol.__module__)")
        child = subprocess.run([sys.executable, "-B", "-c", command], cwd=public.REPO,
            capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=60)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertIn("switching_compare.contract", child.stdout)


if __name__ == "__main__":
    unittest.main()
