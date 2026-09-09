"""Real client algorithm + production CPU executor through explicitly fake wire."""
import asyncio
from pathlib import Path
import tempfile
import unittest
import weakref

import torch

from OSDI_Evaluation.resubmission_replay.whitebox_13b import acquire, adapters, protocol
from OSDI_Evaluation.resubmission_replay.whitebox_13b.test_whitebox13b_acquire import tiny_model
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.persistent_state_store import PersistentStateStore


class FakeWire:
    """No RPC, pinning, CUDA or real server is represented by these fixtures."""
    def __init__(self, model, scope, mutation=None):
        self.model, self.scope, self.mutation = model, scope, mutation
        self.store = PersistentStateStore(device="cpu", host_capacity_bytes=16*1024**2)
        self.executor = ContinuationExecutor(self.store)
        self.requests, self.phases, self.closes = [], [], []
        self.changed = False

    async def execute_model(self, model, inputs, *, hints, return_metrics):
        self.requests.append({"inputs": inputs, "hints": hints})
        owner, request = hints["session_id"], hints["continuation"]
        if request["op"] == "resume" and not self.changed:
            self.changed = True
            if self.mutation == "foreign": owner = "foreign-" + owner
            elif self.mutation == "stale": self.executor.release_session_metadata(owner)
        result, meta = self.executor.execute(model, inputs, owner=owner,
            fingerprint=adapters.fingerprint(self.scope), request=request)
        logits = result.logits if hasattr(result, "logits") else result["logits"]
        if self.mutation == "truncated": logits = logits[:, -1:, :]
        metrics = {"session_id": "foreign" if self.mutation == "response_owner" else owner, "continuation": meta}
        return logits.cpu(), metrics

    async def phase(self, phase, *, session_id):
        self.phases.append(phase)
        if self.mutation == "noop_park" and phase == "IO_WAIT": return True
        if phase == "IO_WAIT": self.store.park_session(session_id)
        else: self.store.restore_session(session_id)
        if self.mutation == "missing_backing" and phase == "IO_WAIT":
            key = next(iter(self.store._entries))
            self.store.release(state_id=key, session_id=session_id)
        return True

    async def close(self, owner):
        self.closes.append(owner)
        if self.mutation != "close_leak":
            self.executor.release_session_metadata(owner)
            self.store.release_session(owner)
        return {"status": "success", "session_id": "foreign" if self.mutation == "close_owner" else owner}

    def observe(self, owner):
        value = adapters.snapshot_production(self.executor, owner)
        value["session_present"] = bool(value["records"])
        return value


class FlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.scope, cls.model = protocol.tiny_protocol(), tiny_model()

    def invoke(self, mutation=None, cut=10):
        fake = FakeWire(self.model, self.scope, mutation)
        transport = adapters.DjinnTransport(fake, self.model, self.scope,
            phase=fake.phase, close=fake.close, observe=fake.observe)
        values = {}
        def sink(stage, value):
            values[stage] = value.clone()
            return "in-memory-test-only:" + stage
        result = asyncio.run(acquire.run_public_case(self.scope, transport, cut, output_sink=sink))
        return result, fake, values

    def test_normal_api_hints_phase_order_full_outputs_and_cleanup(self):
        for cut in (1, 10, 20, 30, 39):
            with self.subTest(cut=cut):
                result, fake, values = self.invoke(cut=cut)
                self.assertTrue(result["completed"], result)
                self.assertEqual([e["operation"] for e in result["events"]],
                    ["capture", "donor_capture", "IO_WAIT", "COMPUTE", "identity", "donor", "identity_after", "close"])
                self.assertEqual(fake.phases, ["IO_WAIT", "COMPUTE"])
                self.assertEqual(fake.closes, [result["owner"]])
                self.assertFalse(fake.executor._records or fake.store._entries)
                self.assertTrue(torch.equal(values["identity"], values["identity_after"]))
                self.assertFalse(torch.allclose(values["identity"], values["donor"], atol=1e-6, rtol=1e-5))
                for request in fake.requests:
                    self.assertEqual(request["hints"]["session_id"], result["owner"])
                    self.assertEqual(request["hints"]["execution_phase"], "generic")
                    self.assertEqual(request["hints"]["continuation"]["schema"], "recipient-continuation/1")
                for request in fake.requests[:2]:
                    self.assertEqual(request["hints"]["continuation"]["cut"], cut - 1)
                    self.assertEqual(request["inputs"]["attention_mask"].tolist(), [[1]*7])
                    self.assertEqual(request["inputs"]["position_ids"].tolist(), [list(range(7))])
                self.assertTrue(all(not req["inputs"] for req in fake.requests[2:]))
        self.assertFalse(torch.cuda.is_initialized())

    def test_foreign_stale_missing_backing_wrong_close_and_noop_ack_fail(self):
        for mutation in ("foreign", "stale", "missing_backing", "close_owner", "close_leak", "noop_park", "truncated", "response_owner"):
            with self.subTest(mutation=mutation):
                result, fake, _ = self.invoke(mutation)
                self.assertFalse(result["completed"], mutation)
                self.assertTrue(result.get("error") or result.get("close_error"))
                self.assertEqual(fake.closes, [result["owner"]])
                # The intentionally leaky negative control is cleaned only by
                # this test teardown; it was correctly NOT a successful close.
                fake.executor.release_session_metadata(result["owner"])
                fake.store.release_session(result["owner"])

    def invoke_with_output_lifetime_observer(self, *, retain_output=False):
        class LifetimeWire(FakeWire):
            def __init__(self, *args):
                super().__init__(*args)
                self.output_refs = []
            def check_released(self):
                if any(ref() is not None for ref in self.output_refs):
                    raise RuntimeError("previous full output remains live")
            async def execute_model(self, *args, **kwargs):
                self.check_released()
                value, meta = await super().execute_model(*args, **kwargs)
                self.output_refs.append(weakref.ref(value))
                return value, meta
            async def phase(self, *args, **kwargs):
                self.check_released()
                return await super().phase(*args, **kwargs)
        fake = LifetimeWire(self.model, self.scope)
        transport = adapters.DjinnTransport(fake, self.model, self.scope,
            phase=fake.phase, close=fake.close, observe=fake.observe)
        held, stages = [], []
        def sink(stage, value):
            self.assertIs(fake.output_refs[-1](), value)
            stages.append(stage)
            if retain_output:
                held.append(value)
            return "lifetime-observer-only:" + stage
        result = asyncio.run(acquire.run_public_case(self.scope, transport, 10, output_sink=sink))
        return result, fake, held, stages

    def test_public_delivered_outputs_die_before_next_call_or_phase(self):
        result, fake, held, stages = self.invoke_with_output_lifetime_observer()
        self.assertTrue(result["completed"], result)
        self.assertEqual(stages, ["capture", "donor_capture", "identity", "donor", "identity_after"])
        self.assertEqual(len(fake.output_refs), 5)
        self.assertTrue(all(ref() is None for ref in fake.output_refs))
        self.assertFalse(held or fake.store._entries or fake.executor._records)

    def test_output_lifetime_observer_rejects_a_real_retained_tensor(self):
        result, fake, held, stages = self.invoke_with_output_lifetime_observer(retain_output=True)
        self.assertFalse(result["completed"])
        self.assertIn("previous full output remains live", result["error"])
        self.assertEqual(stages, ["capture"])
        self.assertEqual(len(held), 1)
        self.assertIs(fake.output_refs[0](), held[0])
        held.clear()
        self.assertTrue(all(ref() is None for ref in fake.output_refs))
        self.assertFalse(fake.store._entries or fake.executor._records)


if __name__ == "__main__":
    unittest.main()
