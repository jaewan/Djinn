"""CPU controls for the new public bridge, not GPU or timing qualification."""
from __future__ import annotations

import asyncio
import ast
import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import djinn_arm


class RegistrationObserverTests(unittest.TestCase):
    def test_observer_preserves_registration_identity_and_refusal(self):
        # Execute the actual nested observer in isolation: its surrounding worker
        # requires CUDA, but forwarding registration authority must be CPU-testable.
        tree = ast.parse(Path(djinn_arm.__file__).read_text())
        wrapper = next(node for node in ast.walk(tree)
                       if isinstance(node, ast.FunctionDef) and node.name == 'registered')
        calls, rows = [], []
        identity, cache, model = object(), object(), SimpleNamespace(state_dict=lambda: {})
        def original(*args, **kwargs):
            calls.append((args, kwargs))
            return False
        namespace = dict(time=SimpleNamespace(monotonic_ns=lambda: 1),
                         resources=lambda: {'driver_free_bytes': 100}, registrations=rows,
                         torch=torch, base={}, before_vmu={'driver_total_bytes': 100,
                         'driver_free_bytes': 100}, vmu_policy=lambda *a, **kw: {},
                         original_register=original)
        exec(compile(ast.Module(body=[wrapper], type_ignores=[]), djinn_arm.__file__, 'exec'), namespace)
        self.assertIs(namespace['registered'](cache, 'fp', model, 'model',
                      registration_identity=identity), False)
        self.assertEqual(calls[0][0], (cache, 'fp', model, 'model'))
        self.assertIs(calls[0][1]['registration_identity'], identity)
        self.assertIs(rows[0]['success'], False)


class Block(torch.nn.Module):
    def forward(self, hidden, *, use_cache=False):
        return (hidden + 1,)


class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([Block(), Block()])
        self.model.norm = torch.nn.Identity()
        self.lm_head = torch.nn.Identity()


def executor_fixture():
    class Executor:
        calls = []

        async def execute_with_lazy_outputs(self, model, inputs, *args, **kwargs):
            self.calls.append(inputs)
            if inputs.get("refuse"):
                raise ValueError("CONTINUATION_REFUSED: missing checkpoint")
            await asyncio.sleep(0)
            with torch.no_grad():
                hidden = inputs["hidden"]
                for block in model.model.layers:
                    hidden = block(hidden, use_cache=False)[0]
                return model.lm_head(model.model.norm(hidden))
    return Executor


class InstrumentationTests(unittest.TestCase):
    def test_original_method_really_restored_and_qualification_is_separate(self):
        cls, model = executor_fixture(), Fixture()
        original = cls.execute_with_lazy_outputs
        observer = djinn_arm.ExecutionInstrumentation(cls, torch_module=torch)
        self.addCleanup(observer.restore)
        inputs = {"hidden": torch.ones(1, 3, 4), "_continuation": {"op": "forward"}}
        async def run():
            native = await cls().execute_with_lazy_outputs(model, inputs, session_id="owner")
            first = observer.set_mode("qualification")
            self.assertTrue(first["actual"]["method_is_qualification"])
            qualified = await cls().execute_with_lazy_outputs(model, inputs, session_id="owner")
            second = observer.set_mode("timing")
            self.assertTrue(second["actual"]["method_is_original"])
            self.assertIs(cls.execute_with_lazy_outputs, original)
            observer.begin_episode("pilot-1", "timed-owner")
            timed = await cls().execute_with_lazy_outputs(model, inputs, session_id="timed-owner")
            observer.end_episode("pilot-1", "timed-owner")
            return native, qualified, timed
        native, qualified, timed = asyncio.run(run())
        self.assertTrue(torch.equal(native, qualified))
        self.assertTrue(torch.equal(native, timed))
        self.assertEqual(len(observer.events), 1)
        event = observer.events[0]
        self.assertEqual(event["visits"], ["block:0", "block:1", "final_norm", "lm_head"])
        self.assertEqual([c["use_cache"] for c in event["forward_contexts"]], [False, False])
        self.assertTrue(all(c["stream"] is None and not c["grad_enabled"] for c in event["forward_contexts"]))
        self.assertEqual(observer.active_hooks, 0)
        self.assertTrue(all(not module._forward_pre_hooks for module in model.modules()))
        self.assertFalse(torch.cuda.is_initialized())

    def test_refused_request_records_real_exception_without_model_work(self):
        cls, model = executor_fixture(), Fixture()
        observer = djinn_arm.ExecutionInstrumentation(cls, torch_module=torch)
        self.addCleanup(observer.restore)
        observer.set_mode("qualification")
        with self.assertRaisesRegex(ValueError, "CONTINUATION_REFUSED"):
            asyncio.run(cls().execute_with_lazy_outputs(model,
                {"refuse": True, "_continuation": {"op": "resume", "handle": "valid-previous-handle"}},
                session_id="foreign-owner"))
        event = observer.events[0]
        self.assertFalse(event["success"])
        self.assertFalse(event["output_produced"])
        self.assertEqual(event["exception_type"], "ValueError")
        self.assertEqual(event["visits"], [])
        self.assertEqual(event["owner"], "foreign-owner")
        self.assertEqual(observer.active_hooks, 0)
        self.assertTrue(all(not module._forward_pre_hooks for module in model.modules()))

    def test_open_episode_refuses_intrusive_changes_and_wrong_close(self):
        cls = executor_fixture()
        observer = djinn_arm.ExecutionInstrumentation(cls, torch_module=torch)
        self.addCleanup(observer.restore)
        observer.begin_episode("pilot-1", "owner")
        for fn in (lambda: observer.set_mode("qualification"), observer.require_quiescent,
                   lambda: observer.begin_episode("pilot-2", "owner2")):
            with self.subTest(operation=fn), self.assertRaises(RuntimeError): fn()
        for identity, owner in (("pilot-2", "owner"), ("pilot-1", "other")):
            with self.subTest(identity=identity, owner=owner), self.assertRaises(ValueError):
                observer.end_episode(identity, owner)
        observer.end_episode("pilot-1", "owner")
        for identity, owner in (("pilot-1", "other"), ("pilot-2", "owner")):
            with self.subTest(reuse=(identity, owner)), self.assertRaises(ValueError):
                observer.begin_episode(identity, owner)
        self.assertEqual(observer.episodes[0]["begin_actual"]["qualification_event_count"], 0)
        self.assertEqual(observer.episodes[0]["end_actual"]["qualification_event_count"], 0)

    def test_callable_flags_are_not_only_mode_ack(self):
        cls = executor_fixture()
        observer = djinn_arm.ExecutionInstrumentation(cls, torch_module=torch)
        observer.set_mode("qualification")
        cls.execute_with_lazy_outputs = observer.original
        actual = observer.actual()
        self.assertEqual(actual["requested_mode"], "qualification")
        self.assertTrue(actual["method_is_original"])
        with self.assertRaisesRegex(RuntimeError, "outside"):
            observer.set_mode("timing")
        observer.restore()
        async def foreign(*_args, **_kwargs): pass
        cls.execute_with_lazy_outputs = foreign
        with self.assertRaisesRegex(RuntimeError, "foreign"):
            observer.restore()
        self.assertIs(cls.execute_with_lazy_outputs, foreign)
        cls.execute_with_lazy_outputs = observer.original

    def test_active_qualification_request_cannot_switch_instrumentation(self):
        entered = asyncio.Event()
        release = asyncio.Event()
        class Executor:
            async def execute_with_lazy_outputs(self, *_args, **_kwargs):
                entered.set()
                await release.wait()
                return torch.zeros(1)
        observer = djinn_arm.ExecutionInstrumentation(Executor, torch_module=torch)
        self.addCleanup(observer.restore)
        observer.set_mode("qualification")
        async def run():
            task = asyncio.create_task(Executor().execute_with_lazy_outputs(Fixture(), {}, session_id="owner"))
            await entered.wait()
            with self.assertRaisesRegex(RuntimeError, "active"):
                observer.set_mode("timing")
            release.set()
            await task
        asyncio.run(run())
        observer.set_mode("timing")
        self.assertEqual(observer.active_calls, 0)

    def test_bad_mode_and_unqualified_episode_refuse(self):
        cls = executor_fixture()
        observer = djinn_arm.ExecutionInstrumentation(cls, torch_module=torch)
        self.addCleanup(observer.restore)
        for value in (None, True, "off", [], 0):
            with self.subTest(mode=value), self.assertRaises(ValueError): observer.set_mode(value)
        observer.set_mode("qualification")
        with self.assertRaises(RuntimeError): observer.begin_episode("pilot", "owner")
        observer.set_mode("timing")
        for identity, owner in ((None, "owner"), ("pilot", ""), (True, "owner")):
            with self.subTest(identity=identity, owner=owner), self.assertRaises(ValueError):
                observer.begin_episode(identity, owner)


class FakeObserverConnection:
    def __init__(self, *, timeout=False, refused=False):
        self.sent, self.closed = [], False
        self.timeout, self.refused = timeout, refused

    def send(self, command): self.sent.append(command)
    def poll(self, timeout): return not self.timeout
    def recv(self):
        return {"ok": not self.refused, "result": {"command": self.sent[-1]}}
    def close(self): self.closed = True


class FakeApplicationTransport:
    def __init__(self): self.calls = []

    async def execute(self, owner, *, ids=None, **request):
        self.calls.append(("execute", owner, ids, request))
        return torch.arange(12, dtype=torch.float32).reshape(1, 3, 4), {"session_id": owner}

    async def phase(self, owner, phase):
        self.calls.append(("phase", owner, phase))
        return True

    async def close(self, owner):
        self.calls.append(("close", owner))
        return {"status": "success", "session_id": owner}


class ConnectionTests(unittest.TestCase):
    def test_application_flow_does_not_issue_diagnostics_or_write_outputs(self):
        transport, observer = FakeApplicationTransport(), FakeObserverConnection()
        connection = djinn_arm.PublicConnection(transport, observer, timeout_s=1, setup={"fixture": True})
        async def run():
            value, metrics = await connection.execute("owner", ids=[1, 2, 3], op="capture", cut=9, role="recipient")
            await connection.phase("owner", "IO_WAIT")
            await connection.phase("owner", "COMPUTE")
            receipt = await connection.close("owner")
            return value, metrics, receipt
        value, metrics, receipt = asyncio.run(run())
        self.assertTrue(torch.equal(value, torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)))
        self.assertEqual(metrics["session_id"], "owner")
        self.assertEqual(receipt["status"], "success")
        self.assertEqual(observer.sent, [])
        self.assertEqual([row[0] for row in transport.calls], ["execute", "phase", "phase", "close"])

    def test_diagnostics_have_explicit_commands_and_shutdown_closes(self):
        observer = FakeObserverConnection()
        connection = djinn_arm.PublicConnection(FakeApplicationTransport(), observer, timeout_s=1, setup={})
        connection.set_mode("qualification")
        connection.observe("owner", stage="captured")
        connection.events(3)
        connection.drop_backing("owner", {"id": "valid"})
        connection.set_mode("timing")
        connection.begin_episode("pilot", "owner")
        connection.end_episode("pilot", "owner")
        asyncio.run(connection.shutdown())
        asyncio.run(connection.shutdown())
        self.assertEqual([row["op"] for row in observer.sent],
            ["mode", "stats", "events", "drop_backing", "mode", "begin_episode", "end_episode", "stop"])
        self.assertTrue(observer.closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            connection.observe("owner", stage="closed")

    def test_observer_refusal_or_timeout_cannot_become_success(self):
        for kwargs, error in (({"refused": True}, RuntimeError), ({"timeout": True}, TimeoutError)):
            with self.subTest(kwargs=kwargs):
                observer = FakeObserverConnection(**kwargs)
                connection = djinn_arm.PublicConnection(FakeApplicationTransport(), observer, timeout_s=.01, setup={})
                with self.assertRaises(error): connection.set_mode("timing")
                with self.assertRaises(error): asyncio.run(connection.shutdown())
                self.assertTrue(observer.closed)


class ProductionCpuFlowTests(unittest.TestCase):
    def test_actual_transport_and_continuation_body_across_observer_modes(self):
        """Real runtime/body and client adapter, in-process CPU (not real wire)."""
        from OSDI_Evaluation.resubmission_replay.whitebox_13b import protocol as cpu_protocol
        from OSDI_Evaluation.resubmission_replay.whitebox_13b.run_cpu import model_from_scope
        from OSDI_Evaluation.resubmission_replay.whitebox_13b.adapters import DjinnTransport
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.public import StateObserver, no_live_session
        from djinn.server.continuation_executor import ContinuationExecutor
        from djinn.server.persistent_state_store import PersistentStateStore
        from djinn.server.session_manager import SessionManager

        scope = cpu_protocol.tiny_protocol()
        model = model_from_scope(scope)
        arenas = {}
        def free_session_data(name, *, authority):
            # This fixture creates legacy, unprotected sessions. Production now
            # explicitly supplies the authority keyword even for that route.
            self.assertIsNone(authority)
            arenas.pop(name, None)
        vmu = SimpleNamespace(data_segment=SimpleNamespace(sessions=arenas), default_session_arena_bytes=1024,
            reserve_session_arena=lambda name, size: arenas.update({name: size}),
            free_session_data=free_session_data)
        sessions = SessionManager(vmu=vmu, heartbeat_timeout_secs=300, monitor_interval_secs=60)
        self.addCleanup(sessions.close)
        store = PersistentStateStore(device="cpu", host_capacity_bytes=16*1024**2, session_manager=sessions)
        production = ContinuationExecutor(store)
        store._continuation_executor = production
        sessions.register_cleanup_callback(production.release_session_metadata)
        state = StateObserver(store, sessions)

        class CpuExecutor:
            async def execute_with_lazy_outputs(self, model, inputs, *, session_id):
                sessions.create_session(session_id=session_id)
                output, metadata = production.execute(model, {k: v for k, v in inputs.items() if k != "_continuation"},
                    owner=session_id, fingerprint="actual-cpu-fixture", request=inputs["_continuation"])
                # This in-process transport fixture represents normal complete
                # logits extraction; it does not pretend to test serialization.
                if hasattr(output, "logits"): output = output.logits
                elif isinstance(output, dict): output = output["logits"]
                return output, metadata

        class Manager:
            async def execute_model(self, selected_model, inputs, *, hints, return_metrics):
                value, continuation = await CpuExecutor().execute_with_lazy_outputs(selected_model,
                    {**inputs, "_continuation": hints["continuation"]}, session_id=hints["session_id"])
                return value, {"session_id": hints["session_id"], "continuation": continuation}

        async def phase(kind, *, session_id):
            if kind == "IO_WAIT": store.park_session(session_id)
            elif kind == "COMPUTE": store.restore_session(session_id)
            else: raise ValueError(kind)
            return True

        async def close(owner):
            sessions.kill_session(owner)
            return {"status": "success", "session_id": owner}

        controller = djinn_arm.ExecutionInstrumentation(CpuExecutor, torch_module=torch)
        self.addCleanup(controller.restore)
        transport = DjinnTransport(Manager(), model, scope, phase=phase, close=close,
            observe=lambda owner, stage: state.snapshot(owner, stage=stage))
        endpoint = djinn_arm.PublicConnection(transport, FakeObserverConnection(), timeout_s=1, setup={"transport": "CPU_inprocess_mock"})

        async def episode(owner, mode):
            controller.set_mode(mode)
            values = []
            if mode == "timing": controller.begin_episode(owner, owner)
            value, meta = await endpoint.execute(owner, ids=scope["inputs"]["recipient_ids"], op="capture", cut=9, role="recipient")
            values.append(value); recipient = meta["continuation"]["handle"]
            value, meta = await endpoint.execute(owner, ids=scope["inputs"]["donor_ids"], op="capture", cut=9, role="donor")
            values.append(value); donor = meta["continuation"]["handle"]
            captured = state.snapshot(owner, stage="captured") if mode == "qualification" else None
            await endpoint.phase(owner, "IO_WAIT")
            if mode == "qualification":
                parked = state.snapshot(owner, stage="parked")
                self.assertEqual(parked["physical_scope"], "CPU_test_not_GPU")
                self.assertEqual(parked["initial_device_tensor_refs"]["surviving_count"], 0)
                self.assertTrue(parked["authoritative_host_members"])
            await endpoint.phase(owner, "COMPUTE")
            if mode == "qualification":
                restored = state.snapshot(owner, stage="restored")
                self.assertEqual([m["content_sha256"] for m in captured["members"]],
                    [m["content_sha256"] for m in restored["members"]])
            for update in ("identity", "donor_all_channels", "identity"):
                value, _ = await endpoint.execute(owner, op="resume", handle=recipient, update=update,
                    **({"donor": donor} if update != "identity" else {}))
                values.append(value)
            await endpoint.close(owner)
            if mode == "timing": controller.end_episode(owner, owner)
            gc.collect()
            final = state.snapshot(owner, stage="closed")
            self.assertTrue(no_live_session(final))
            self.assertEqual(final["members"], [])
            self.assertEqual(final["all_observed_tensor_refs"]["surviving_count"], 0)
            return values

        qualified = asyncio.run(episode("qualified-owner", "qualification"))
        self.assertEqual(len(controller.events), 5)
        self.assertEqual(controller.events[0]["visits"], [f"block:{i}" for i in range(40)] + ["final_norm", "lm_head"])
        self.assertEqual(controller.events[2]["visits"], [f"block:{i}" for i in range(10, 40)] + ["final_norm", "lm_head"])
        timed = asyncio.run(episode("timed-owner", "timing"))
        self.assertEqual(len(controller.events), 5)
        for before, after in zip(qualified, timed): self.assertTrue(torch.equal(before, after))
        self.assertTrue(torch.equal(timed[0], timed[2]))
        self.assertTrue(torch.equal(timed[0], timed[4]))
        self.assertFalse(torch.equal(timed[2], timed[3]))
        self.assertTrue(all(not module._forward_pre_hooks and not module._forward_hooks for module in model.modules()))
        self.assertFalse(torch.cuda.is_initialized())


class ReceiptBoundGhostTests(unittest.TestCase):
    def test_actual_small_ghost_uses_fresh_receipt_not_repeated_payload_hashes(self):
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.support import prepare_small
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import protocol, support
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = prepare_small(root / "checkpoint")
            base["launch"]["selected_cuts"] = list(protocol.CUTS)
            base["expected_saved_output_count"] = 75
            references = {"native_capture": str(root / "not_a_reference_capture"),
                "native_manifest_sha256": "0"*64, "base_scope_sha256": protocol.fingerprint(base),
                "audit_capture": str(root / "not_an_audit_capture"), "audit_manifest_sha256": "0"*64}
            spec = protocol.make_spec(base, references)
            out = root / "receipt"; out.mkdir()
            receipt_path, receipt = support.issue_receipt(spec, out)
            env = {"HF_HUB_OFFLINE": "1", "R9AG_RECEIPT_PATH": str(receipt_path.resolve()),
                "R9AG_RECEIPT_SHA256": protocol.fingerprint(receipt)}
            with patch.dict(os.environ, env), patch.object(protocol.af, "checkpoint_inventory",
                    side_effect=AssertionError("child must not rescan checkpoint payloads")):
                ghost = djinn_arm.make_ghost(spec, receipt_path)
                self.assertTrue(ghost._djinn_ghost_metadata["ghost"])
                self.assertIsNone(ghost._djinn_ghost_metadata["revision"])
                self.assertIsNone(ghost.config._commit_hash)
                self.assertEqual(list(ghost.parameters()), [])
                self.assertEqual(list(ghost.buffers()), [])
                with patch.dict(os.environ, {"R9AG_RECEIPT_SHA256": "1"*64}), self.assertRaisesRegex(ValueError, "exact acquisition"):
                    djinn_arm.make_ghost(spec, receipt_path)
                with patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}), self.assertRaisesRegex(RuntimeError, "offline"):
                    djinn_arm.make_ghost(spec, receipt_path)
            self.assertFalse(torch.cuda.is_initialized())

    def test_invalid_receipt_refuses_before_worker_or_client_gpu_operations(self):
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import support
        with patch.object(support, "validate_child", side_effect=ValueError("unbound acquisition")), \
                patch.object(torch.cuda, "mem_get_info", side_effect=AssertionError("GPU operation before validation")):
            with self.assertRaisesRegex(ValueError, "unbound"):
                asyncio.run(djinn_arm.worker({}, "/unused", "/unused"))
            with self.assertRaisesRegex(ValueError, "unbound"):
                asyncio.run(djinn_arm.connect({}, "/unused", "/unused"))


if __name__ == "__main__":
    unittest.main()
