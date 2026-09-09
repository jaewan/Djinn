"""CPU tests of the real new driver flow; fake transport is not GPU evidence."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import public, protocol


class FakeTransport:
    def __init__(self, scope, fault=None):
        self.scope, self.fault = scope, fault
        self.records, self.log = {}, []
        self.parked, self.missing, self.closed = False, False, []
        self.count = 0

    async def execute(self, owner, *, ids=None, **request):
        op = request["op"]
        event = {"index": len(self.log), "owner": owner, "request": request,
            "success": False, "visits": []}
        self.log.append(event)
        if op == "capture":
            self.count += 1
            handle = {"schema": "recipient-continuation/1", "id": str(self.count)}
            self.records[handle["id"]] = {"owner": owner, "role": request["role"], "handle": handle}
            meta = {"continuation": {"handle": handle}}
            visits = [f"block:{i}" for i in range(40)]
        else:
            record = self.records.get(request["handle"]["id"])
            reason = "missing checkpoint" if record is None else "foreign owner" if record["owner"] != owner else "missing backing" if self.missing else None
            if reason and self.fault != "control_success":
                raise ValueError("CONTINUATION_REFUSED: " + reason)
            if self.parked: raise ValueError("not restored")
            meta = {}
            visits = [f"block:{i}" for i in range(10, 40)]
        event.update(success=True, visits=visits + ["final_norm", "lm_head"])
        value = torch.arange(128, dtype=torch.float32).expand(*self.scope["expected_output_shape"]).clone()
        if self.fault == "truncated": value = value[:, :, :-1]
        if self.fault == "wrong_dtype": value = value.half()
        if self.fault == "nonfinite": value[0, 0, 0] = float("nan")
        return value, {"session_id": "wrong" if self.fault == "response_owner" else owner, **meta}

    async def phase(self, owner, phase):
        if phase == "IO_WAIT" and self.fault != "noop_park": self.parked = True
        if phase == "COMPUTE": self.parked = False
        return True

    def observe(self, owner, *, stage):
        records = [deepcopy(r) for r in self.records.values() if r["owner"] == owner]
        members = [{"owner": owner, "residency": "parked" if self.parked else "resident"}] if records else []
        if self.fault == "empty_backing" and stage == "parked": members = []
        return {"owner": owner, "stage": stage, "records": records, "members": members,
            "session_present": bool(records), "arena_present": bool(records),
            "lease": None if not records else {"session_id": owner, "state": "active"},
            "last_execution": deepcopy(self.log[-1]) if self.log else None}

    def events(self, start):
        return {"event_count": len(self.log), "events": deepcopy(self.log[start:])}

    def drop_backing(self, owner, handle):
        self.missing = True
        return {"owner": owner, "handle": handle, "state_id": "member1", "released": True}

    async def close(self, owner):
        self.closed.append(owner)
        if self.fault != "close_leak":
            self.records = {h:r for h,r in self.records.items() if r["owner"] != owner}
        return {"status": "success", "session_id": "wrong" if self.fault == "close_owner" else owner}


class FlowTests(unittest.TestCase):
    def test_full_flow_and_exact_output_delivery(self):
        scope = protocol.small_scope()
        with TemporaryDirectory() as directory:
            transport = FakeTransport(scope)
            row = asyncio.run(public.run_case(scope, transport, directory, 10))
            self.assertTrue(row["completed"], row)
            self.assertEqual(list(row["outputs"]), ["public_"+name for name in
                ("capture", "donor_capture", "identity", "donor", "identity_after")])
            self.assertEqual([e["operation"] for e in row["lifecycle"]],
                ["capture", "donor_capture", "park", "restore", "identity", "donor", "identity_after", "close"])
            self.assertEqual([c["name"] for c in row["controls"]], ["foreign_owner", "missing_backing", "stale_handle"])
            self.assertTrue(all(not c["output_produced"] and all(not e["visits"] for e in c["worker_events"]) for c in row["controls"]))
            for output in row["outputs"].values():
                tensor = torch.load(Path(directory)/output["tensor_file"], weights_only=True)
                self.assertEqual(list(tensor.shape), [1, 128, 128])
                self.assertTrue(torch.equal(tensor[0, 0], torch.arange(128, dtype=torch.float32)))
                self.assertLess(output["cpu_materialized_ns"], output["evidence_durable_ns"])
            self.assertEqual(len(list(Path(directory).glob("*.pt"))), 5)
            self.assertFalse(transport.records)
            self.assertEqual(transport.closed.count(row["owner"]), 2)
            self.assertEqual(json.loads((Path(directory)/"cut-10.json").read_text())["completed"], True)

    def test_driver_rejects_and_preserves_failed_histories(self):
        for fault in ("truncated", "wrong_dtype", "nonfinite", "response_owner", "noop_park",
                      "empty_backing", "close_owner", "close_leak", "control_success"):
            with self.subTest(fault=fault), TemporaryDirectory() as directory:
                transport = FakeTransport(protocol.small_scope(), fault)
                row = asyncio.run(public.run_case(transport.scope, transport, directory, 10))
                self.assertFalse(row["completed"], row)
                self.assertTrue((Path(directory)/"cut-10.json").is_file())
                self.assertIn(row["owner"], transport.closed)

    def test_output_file_cannot_overwrite_previous_attempt(self):
        with TemporaryDirectory() as directory:
            value = torch.ones(1, 2, 3)
            original = public.write_output(directory, "fixed", value)
            with self.assertRaises(FileExistsError): public.write_output(directory, "fixed", value+1)
            self.assertEqual(original["sha256"], protocol.digest(Path(directory)/"fixed.pt"))


class ObservationTests(unittest.TestCase):
    def test_local_ghost_none_revision_survives_real_coordinator_serialization(self):
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.support import prepare_small
        from djinn.core.coordinator import DjinnCoordinator
        from djinn.core.fingerprint_policy import FingerprintPolicy
        from djinn.core.secure_serializer import SecureSerializer
        from djinn.wire.transport.protocol import MessageType
        sent = []
        async def send(_address, _type, encoded):
            sent.append(SecureSerializer.deserialize_request(encoded))
            return MessageType.REGISTER_MODEL, SecureSerializer.serialize_response({"status": "success"})
        coordinator = SimpleNamespace(_get_server_address=lambda: "127.0.0.1:unused", _send_tcp_request=send)
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "HUGGINGFACE_HUB_TOKEN": ""}):
            scope = prepare_small(Path(directory)/"prepared")
            ghost = public.make_ghost(scope)
            self.assertFalse(list(ghost.parameters()))
            self.assertFalse(list(ghost.buffers()))
            self.assertIsNone(ghost._djinn_ghost_metadata["revision"])
            with patch("huggingface_hub.model_info", side_effect=RuntimeError("no network allowed")):
                fingerprint, metadata = FingerprintPolicy().compute_fingerprint(ghost, model_id=scope["model"]["model_id"])
            asyncio.run(DjinnCoordinator.register_remote_model(coordinator, fingerprint, ghost))
            self.assertEqual(sent[0]["model_id"], scope["model"]["snapshot"])
            self.assertIsNone(sent[0]["revision"])
            self.assertTrue(sent[0]["ghost"])
            self.assertEqual(sent[0]["weight_ids"], [])
            self.assertNotIn("hf_access_token", sent[0])
            self.assertFalse(torch.cuda.is_initialized())

    def test_real_cpu_store_lifetime_observation_no_mocked_GPU_claim(self):
        from OSDI_Evaluation.resubmission_replay.whitebox_13b import protocol as cpu_protocol
        from OSDI_Evaluation.resubmission_replay.whitebox_13b.run_cpu import model_from_scope
        from djinn.server.continuation_executor import ContinuationExecutor
        from djinn.server.persistent_state_store import PersistentStateStore
        from djinn.server.session_manager import SessionManager
        model = model_from_scope(cpu_protocol.tiny_protocol())
        owner = "test-owner"
        arenas = {}
        vmu = SimpleNamespace(data_segment=SimpleNamespace(sessions=arenas), default_session_arena_bytes=1024,
            reserve_session_arena=lambda name, size: arenas.update({name: size}),
            free_session_data=lambda name: arenas.pop(name, None))
        manager = SessionManager(vmu=vmu, heartbeat_timeout_secs=300, monitor_interval_secs=60)
        self.addCleanup(manager.close)
        manager.create_session(session_id=owner)
        manager.accept_epoch(owner, 8)
        store = PersistentStateStore(device="cpu", host_capacity_bytes=64*1024**2, session_manager=manager)
        executor = ContinuationExecutor(store); store._continuation_executor = executor
        manager.register_cleanup_callback(executor.release_session_metadata)
        observer = public.StateObserver(store, manager)
        inputs = {"input_ids": torch.tensor([[1,4,9,2,8,3,10]]), "attention_mask": torch.ones(1,7,dtype=torch.long),
            "position_ids": torch.arange(7).unsqueeze(0)}
        with torch.no_grad():
            for role in ("recipient", "donor"):
                output, meta = executor.execute(model, inputs, owner=owner, fingerprint="fixture", request={
                    "schema":"recipient-continuation/1", "op":"capture", "cut":9, "role":role})
                del output, meta
        captured = observer.snapshot(owner, stage="captured")
        self.assertEqual(captured["physical_scope"], "CPU_test_not_GPU")
        self.assertGreater(captured["initial_device_tensor_refs"]["observed_count"], 0)
        self.assertEqual(len(captured["records"]), 2)
        store.park_session(owner)
        parked = observer.snapshot(owner, stage="parked")
        self.assertTrue(all(m["device_tensor"] is None and m["host_tensor"] is not None for m in parked["members"]))
        self.assertEqual(parked["initial_device_tensor_refs"]["surviving_count"], 0)
        store.restore_session(owner)
        restored = observer.snapshot(owner, stage="restored")
        self.assertFalse(restored["authoritative_host_members"])
        self.assertEqual([m["content_sha256"] for m in captured["members"]], [m["content_sha256"] for m in restored["members"]])
        manager.kill_session(owner)
        gc.collect()
        closed = observer.snapshot(owner, stage="closed")
        self.assertFalse(closed["members"])
        self.assertTrue(closed["session_present"])
        self.assertEqual(closed["lease"]["state"], "cleaned")
        self.assertEqual(closed["lease"]["epoch"], 8)
        self.assertTrue(public.no_live_session(closed))
        self.assertEqual(public.lease_inventory(manager), {owner: closed["lease"]})
        self.assertFalse(closed["arena_present"])
        self.assertEqual(closed["all_observed_tensor_refs"]["surviving_count"], 0)
        for key, value in (("state", "active"), ("state", "idle"), ("state", "dead"),
                ("references", 1), ("references", False), ("reference_ids", ["leftover"]),
                ("reference_count", {"leftover": 1}), ("cleanup_in_progress", True),
                ("is_alive", True), ("epoch", -1), ("epoch", True)):
            with self.subTest(lease_field=key, value=value):
                changed = deepcopy(closed)
                changed["lease"][key] = value
                self.assertFalse(public.no_live_session(changed))
        missing_epoch = deepcopy(closed)
        del missing_epoch["lease"]["epoch"]
        self.assertFalse(public.no_live_session(missing_epoch))
        manager.create_session(session_id=owner)
        self.assertEqual(manager.sessions[owner].epoch, 8)
        self.assertFalse(public.no_live_session(observer.snapshot(owner, stage="reincarnated")))
        manager.kill_session(owner)
        self.assertFalse(torch.cuda.is_initialized())

    def test_resource_caps_and_unknown_metrics_fail(self):
        scope = protocol.small_scope()
        good = {"rss_bytes": 100, "peak_rss_bytes": 200, "cuda_allocated_bytes": 100,
            "cuda_peak_allocated_bytes": 200, "driver_free_bytes": 8*1024**3}
        public.check_resources(scope, good)
        for key,value in (("peak_rss_bytes", 9*1024**3), ("cuda_peak_allocated_bytes", 5*1024**3),
                          ("driver_free_bytes", 1), ("rss_bytes", 0)):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                public.check_resources(scope, {**good, key:value})
        with self.assertRaises(KeyError): public.check_resources(scope, {})

    def test_private_roles_and_unmaterialized_scope_refuse_before_GPU(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"scope.json"
            path.write_text(json.dumps(protocol.small_scope()))
            with self.assertRaises(ValueError): public.main(["run", "--scope", str(path), "--out", str(Path(directory)/"out")])
            self.assertFalse((Path(directory)/"out").exists())
            self.assertFalse(torch.cuda.is_initialized())

    def test_port_refusal_preserves_failed_capture_without_starting_worker(self):
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import support
        scope = protocol.small_scope()
        with TemporaryDirectory() as directory:
            out = Path(directory)/"capture"
            with patch.object(public, "load_scope", return_value=scope), \
                    patch.object(public, "preflight_ports", side_effect=OSError("address already in use")), \
                    patch.object(support, "snapshot", side_effect=lambda path, **_kw: Path(path).mkdir()), \
                    patch.object(support, "source_boundary", return_value={"unchanged": True}), \
                    patch.object(protocol, "validate_scope"), \
                    patch("OSDI_Evaluation.resubmission_continuation.evidence.seal") as seal, \
                    patch.object(public.subprocess, "Popen") as spawn:
                self.assertEqual(public.run(Path(directory)/"scope.json", out), 2)
            self.assertFalse(spawn.called)
            self.assertIn("address already in use", json.loads((out/"run_failure.json").read_text())["error"])
            self.assertTrue((out/"source_boundary.json").is_file())
            self.assertTrue((out/"checkpoint_boundary.json").is_file())
            seal.assert_called_once_with(out)
            self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
