"""CPU control-flow/iteration tests, explicitly not simulated GPU qualification."""
import asyncio
import copy
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from OSDI_Evaluation.resubmission_replay.switching_compare import contract, public
from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger, pilot, protocol as scope, reduce
from OSDI_Evaluation.resubmission_replay.switching_policy.policy import plan_lru


def generation(key):
    ids = [{"A": 1, "B": 2, "C": 3}[key]] * 50
    return {"contract": "generation/1", "generated_ids": ids,
        "generated_token_count": 50, "requested_new_tokens": 50,
        "stop_on_eos": False, "stop_reason": "max_new_tokens", "eos_token_ids": [50256],
        "eos_position": None, "pending_suffix": ids[-1:], "cached_generated_tokens": 49}


class ActualClientFlowTests(unittest.TestCase):
    def run_client(self, broken_close=False):
        import torch
        import transformers
        import djinn
        import djinn.core.enhanced_model_manager as managers
        from djinn.core.secure_serializer import SecureSerializer
        from djinn.core.model_execution_serializer import ModelExecutionSerializer
        from djinn.wire.transport.protocol import MessageType

        spec = scope.protocol()
        spec["trace"] = ["A", "C", "A", "B"]
        registrations, active, closed, operations, loaded = {}, set(), [], [], []
        counters = {"forwards": 0}
        result = torch.zeros((1, 1, 50257), dtype=torch.float16)
        encoder = ledger.Encoder()
        def bind(key):
            fp, size = "fp-" + key, contract.MODELS[key]["expected_ring_bytes"]
            offset = public.fitting_offset(registrations, size, contract.GPU_WEIGHT_BUDGET)
            if offset is None: raise RuntimeError("fake capacity refusal")
            registrations[fp] = {"allocation_start": offset, "allocation_end": offset + size}
        async def send(address, kind, payload, *args, **kwargs):
            if kind == MessageType.REGISTER_MODEL:
                action, key = payload["model_cache_action"], payload["fingerprint"][-1]
                operations.append((action, key, tuple(active)))
                if active:
                    return kind, {"status": "error", "reason": "unclosed session blocks turnover"}
                if action == "retire": registrations.pop("fp-" + key)
                else: bind(key)
                return kind, {"status": "success"}
            key, owner = payload["model"], payload["owner"]
            active.add(owner)
            counters["forwards"] += 1
            metrics = {"session_id": owner, "generation": generation(key)}
            return kind, (result, metrics, "success", None)
        coordinator = SimpleNamespace(_send_tcp_request=send, _address_for=lambda _: "mock")
        async def register(ghost):
            loaded.append(ghost.key)
            bind(ghost.key)
            return "fp-" + ghost.key
        async def execute(ghost, inputs, hints, return_metrics):
            kind, payload = await coordinator._send_tcp_request("mock", MessageType.EXECUTE_MODEL,
                {"model": ghost.key, "owner": hints["session_id"]})
            return payload[:2]
        manager = SimpleNamespace(coordinator=coordinator, register_model=register, execute_model=execute)
        async def close(owner):
            closed.append(owner)
            if not broken_close: active.remove(owner)
            return {"status": "success", "session_id": owner}
        def stats():
            return {"worker_pid": 123, "worker_start_ticks": 456,
                "copy_count": 0, "copy_events": [], "copy_totals": dict.fromkeys(ledger.TOTAL_KEYS, 0),
                "memory": {"rss_bytes": 1024, "peak_rss_bytes": 2048},
                "registrations": copy.deepcopy(registrations), "cached_fingerprints": list(registrations),
                "models": {}, "loads": list(loaded), "sessions": list(active),
                "forward_count": counters["forwards"], "monotonic_ns": time.monotonic_ns()}
        class Connection:
            def send(self, command): self.command = command
            def recv(self):
                value = encoder.snapshot(stats()) if self.command == "stats" else {"stopped": True}
                return {"ok": True, "result": value}
            def close(self): pass
        reverse = {value["model_id"]: key for key, value in spec["models"].items()}
        originals = public.Client, public.json, public.write_json, public.load_protocol
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            out = Path(directory)
            stack.enter_context(mock.patch.object(scope, "load_protocol", return_value=spec))
            stack.enter_context(mock.patch.object(public, "Client", side_effect=lambda *a, **k: Connection()))
            stack.enter_context(mock.patch.object(djinn, "init_async", new=mock.AsyncMock(return_value={"status": "success"})))
            stack.enter_context(mock.patch.object(djinn, "close_session_async", side_effect=close))
            stack.enter_context(mock.patch.object(managers, "get_model_manager", return_value=manager))
            stack.enter_context(mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained",
                side_effect=lambda name, **kw: SimpleNamespace(key=reverse[name])))
            stack.enter_context(mock.patch.object(SecureSerializer, "serialize_request", side_effect=lambda x: x))
            stack.enter_context(mock.patch.object(SecureSerializer, "deserialize_response", side_effect=lambda x: x))
            stack.enter_context(mock.patch.object(ModelExecutionSerializer, "deserialize_execute_response", side_effect=lambda x: x))
            code = asyncio.run(pilot.client(out))
            saved = json.loads((out / "result.json").read_text())
            tail = json.loads((out / "client_tail.json").read_text())
            evidence = json.loads((out / "copy_ledger.json").read_text())
            ledger.resolver(evidence)(saved)
        self.assertIs(coordinator._send_tcp_request, send)
        self.assertEqual((public.Client, public.json, public.write_json, public.load_protocol), originals)
        self.assertEqual(loaded, ["A", "B", "C"])
        self.assertGreater(tail["memory"]["peak_rss_bytes"], 0)
        self.assertIsNone(tail["failure"])
        self.assertFalse(torch.cuda.is_initialized())
        return code, saved, operations, closed, active

    def test_real_inherited_client_algorithm_closes_before_two_victims(self):
        code, report, operations, closed, active = self.run_client()
        self.assertEqual(code, 0)
        self.assertTrue(report["completed"])
        self.assertEqual([r["model"] for r in report["requests"]], ["A", "C", "A", "B"])
        self.assertEqual(report["requests"][-1]["evicted"], ["C", "A"])
        self.assertTrue(all(not owners for _, _, owners in operations))
        self.assertEqual(closed, scope.expected_owners(["A", "C", "A", "B"]))
        self.assertEqual(active, set())

    def test_noop_close_is_not_laundered_into_completed_client_flow(self):
        code, report, operations, closed, active = self.run_client(broken_close=True)
        self.assertEqual(code, 2)
        self.assertFalse(report["completed"])
        self.assertIn("unclosed session", report["error"])
        self.assertTrue(active)


def synthetic_records():
    """Only metadata for iteration tests; physical inventory is tested separately."""
    spec = scope.protocol()
    native = {"completed": True, "models": {}}
    fp = {key: "fp-" + key for key in contract.MODELS}
    for key, identity in spec["models"].items():
        ids = generation(key)["generated_ids"]
        native["models"][key] = {**identity, "dtype": "torch.float16", "generated_ids": ids,
            "repeat_ids": ids, "eos_token_ids": [50256], "logits_file": key, "repeat_logits_file": key,
            "outputs": [{"generated_ids": ids, "final_logits": key}] * 2}
    arms = []
    for name, placement in (("baseline", "packed"), ("public", "contiguous")):
        footprint = contract.footprints("baseline" if name == "baseline" else "djinn")
        rows = plan_lru(spec["trace"], footprint, contract.GPU_WEIGHT_BUDGET, placement)
        for i, row in enumerate(rows):
            key, start = row["model"], 1000 + i * 100
            counts = {"weight_h2d_bytes": 0 if row["hit"] else footprint[key],
                "buffer_h2d_bytes": 0 if row["hit"] else contract.MODELS[key]["expected_aux_bytes"],
                "weight_d2h_bytes": sum(contract.MODELS[k]["expected_weight_bytes"] for k in row["evicted"]) if name == "public" else 0,
                "buffer_d2h_bytes": sum(contract.MODELS[k]["expected_aux_bytes"] for k in row["evicted"]) if name == "public" else 0}
            gen, owner = generation(key), scope.expected_owners()[i]
            row.update(**counts, **gen, revision=spec["models"][key]["revision"], input_ids=spec["models"][key]["input_ids"],
                setup_finished_ns=100, request_start_ns=start, output_received_ns=start + 50,
                close_ack_ns=start + 60, service_cycle_end_ns=start + 70, close_success=True,
                logits_file=key, operations=[{"kind": "forward", "role": "generation", "start_ns": start + 30, "end_ns": start + 50},
                    {"kind": "close", "role": "session_close", "start_ns": start + 51, "end_ns": start + 60}])
            for direction, role in (("h2d", "activation"), ("d2h", "victim_retirement")):
                if counts["weight_" + direction + "_bytes"]:
                    row["operations"].append({"kind": direction, "role": role, "start_ns": start + 1, "end_ns": start + 2})
            if name == "baseline":
                row.update(inventories=[], resources={}, session_cleanup={"observed_tensor_objects_before_close": 1,
                    "tensor_objects_still_alive_after_close": 0, "ids_is_none": True, "logits_is_none": True, "cache_is_none": True})
            else:
                metrics = {"generation": gen, "session_id": owner}
                common = {"loads": [1, 2, 3], "worker_pid": 123, "worker_start_ticks": 456}
                row.update(owner=owner, returned_session_id=owner, hints={"session_id": owner}, metrics=metrics,
                    generation=gen, fingerprint=fp[key],
                    before={**common, "forward_count": i, "monotonic_ns": start - 1},
                    after={**common, "forward_count": i + 1, "monotonic_ns": start + 71,
                        "registrations": {fp[key]: {"allocation_start": row["offset"]}}},
                    close={"status": "success", "session_id": owner, "closed": {
                        "kv_bytes": 72 * contract.MODELS[key]["n_layer"] * contract.MODELS[key]["n_embd"] * 4,
                        "persistent_states": 0, "pending_refs": 0, "pending_executions_cancelled": 0}},
                    complete_decoded_response={"message_type": 6, "status": "success", "metrics": metrics,
                        "result": {"tensor_file": key, "shape": [1, 1, 50257], "dtype": "torch.float16"}})
        arm = {"completed": True, "setup_start_ns": 10, "setup_finished_ns": 100, "requests": rows,
            "setup": [{"model": key} for key in contract.MODELS]}
        if name == "baseline":
            arm.update(spec=spec, initial_resident_models=[], immutable_host_images_unchanged=True,
                final={"resident_models": [], "inventories": [], "resources": {}})
        else:
            arm.update(schema=scope.SCHEMA, client_visible_gpus=0, client_cuda_initialized=False, client_memory={},
                fingerprints=fp, observed_footprint_bytes=footprint,
                warm_start={"worker_pid": 123, "worker_start_ticks": 456,
                    "models": {fp[key]: {"instance": key} for key in fp}},
                final={"loads": [1, 2, 3], "sessions": dict.fromkeys(scope.expected_owners()), "forward_count": 200})
            for row in arm["setup"]:
                row.update(before={"registrations": {}, "memory": {}}, after={"registrations": {}, "memory": {}},
                    registered={"registrations": {fp[row["model"]]: {}}, "memory": {}})
        arms.append(arm)
    worker = {"loads": [1, 2, 3], "forwards": [{"owner": owner, "success": True} for owner in scope.expected_owners()]}
    return native, *arms, worker


class DynamicReductionTests(unittest.TestCase):
    def audit(self, records, wrong_last_logit=False):
        loads = []
        def load(directory, filename):
            loads.append((str(directory), filename))
            return filename
        def equal(left, right):
            if left != right: raise ValueError("synthetic full-output sentinel differs")
        with ExitStack() as stack:
            for name in ("public_inventory", "baseline_inventory", "memory"):
                stack.enter_context(mock.patch.object(reduce.checks, name, return_value=None))
            stack.enter_context(mock.patch.object(reduce.checks, "transfer_totals",
                side_effect=lambda row, **kw: {k: row[k] for k in ledger.TOTAL_KEYS}))
            result = reduce.audit(*records, Path("native"), Path("baseline"), Path("public"),
                load_logits=load, compare_logits=equal)
        return result, loads

    def test_all400_rows_and600_arm_endpoints_are_audited(self):
        result, loads = self.audit(synthetic_records())
        self.assertTrue(result["qualified"], [r for r in result["checks"] if not r["passed"]])
        self.assertEqual(sum(".request_" in r["name"] for r in result["checks"]), 400)
        self.assertEqual(sum(d == "baseline" for d, _ in loads), 200)
        self.assertEqual(sum(d == "public" for d, _ in loads), 400)
        self.assertEqual(result["summaries"]["public"]["history"]["hits"], 116)
        self.assertEqual(result["summaries"]["baseline"]["history"]["hits"], 150)

    def test_late_missing_duplicate_close_numeric_and_token_errors_fail(self):
        for mutation in ("missing", "duplicate_owner", "close_owner", "numeric", "tokens", "extra_final"):
            with self.subTest(mutation=mutation):
                records = synthetic_records()
                row = records[2]["requests"][-1]
                if mutation == "missing": records[1]["requests"].pop()
                elif mutation == "duplicate_owner": row["owner"] = records[2]["requests"][0]["owner"]
                elif mutation == "close_owner": row["close"]["session_id"] = "foreign"
                elif mutation == "numeric": row["logits_file"] = "wrong"
                elif mutation == "tokens": row["generated_ids"] = [12345] * 50
                else: records[2]["final"]["sessions"]["foreign"] = None
                result, _ = self.audit(records)
                self.assertFalse(result["qualified"])


if __name__ == "__main__":
    unittest.main()
