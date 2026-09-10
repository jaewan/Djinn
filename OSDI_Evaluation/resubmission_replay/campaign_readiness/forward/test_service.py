"""Focused real CPU tensor lifetime and unchanged-estimator controls."""
import asyncio
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import pytest
import torch

from . import service as s
from .test_protocol import scope_fixture


async def request_fixture(tmp_path, *, dtype=torch.float16, fault=None, calls=7):
    # Large CPU outputs exercise ownership; no actual model/worker is claimed.
    spec = dict(model="gpt2", mode="instrumented", contract_sha256="a" * 64,
        models={"gpt2": dict(model_id="gpt2", revision="a" * 40, forward_input_ids=list(range(128)),
            config=dict(vocab_size=8192), output_dtype=str(dtype))})
    slot, report, refs, closed = s.ReplySlot(), dict(requests=[]), [], []
    current = {}

    class WirePayload(bytearray):
        """Weakrefable stand-in for distinct complete serializer-owned bytes."""

    class Manager:
        async def execute_model(self, model, inputs, *, hints, return_metrics):
            assert all(ref() is None for ref in refs), "prior large reply/output survives next call"
            assert set(inputs) == {"input_ids", "attention_mask", "position_ids"}
            assert inputs["attention_mask"].tolist() == [[1] * 128]
            assert inputs["position_ids"].tolist() == [list(range(128))]
            output = torch.arange(128 * 8192, dtype=torch.int32).remainder(100).to(dtype).reshape(1, 128, 8192)
            refs.append(weakref.ref(output))
            current["output"] = weakref.ref(output)
            current["metrics"] = dict(session_id=hints["session_id"])
            if fault == "wrong_owner": current["metrics"]["session_id"] = "foreign"
            if fault != "missing":
                payload = WirePayload(b"W" * (4 * 1024**2))
                refs.append(weakref.ref(payload))
                slot.put((6, payload))
            if fault == "duplicate": slot.put((6, b"duplicate"))
            if fault == "execute_error": raise RuntimeError("execute failed")
            return (output[:, :1] if fault == "shape" else output), current["metrics"]

    async def close(owner):
        closed.append(owner)
        return dict(status="error" if fault == "close" else "success", session_id=owner)

    def decode(payload):
        assert len(payload) == 4 * 1024**2 and payload[0] == ord("W")
        output = current["output"]()
        return (output + 1 if fault == "values" else output), current["metrics"], "success", None

    try:
        for ordinal in range(calls):
            await s.drive_request(tmp_path, spec, ordinal, "measured", manager=Manager(), model=object(),
                slot=slot, decode=decode, close_session=close, torch=torch, report=report)
        assert all(ref() is None for ref in refs)
        return report, slot, closed
    except BaseException:
        assert closed, "close must be attempted even on execution failure"
        assert report["requests"], "failed request cannot disappear"
        raise


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_repeated_large_cpu_outputs_released_before_next_call(tmp_path, dtype):
    report, slot, closed = asyncio.run(request_fixture(tmp_path, dtype=dtype))
    assert slot.stats() == dict(received=7, consumed=7, pending=0, peak_pending=1)
    assert len(closed) == 7
    assert len(list(tmp_path.glob("*.pt"))) == len(list(tmp_path.glob("*.wire"))) == 7
    for row in report["requests"]:
        assert row["output_received_ns"] <= row["close_start_ns"] <= row["close_end_ns"] <= row["capture_start_ns"] <= row["capture_end_ns"]
        assert row["decoded_public_full_value_equality"]
        assert row["complete_decoded_response"]["result"]["tensor_file"] == row["logits_file"]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "shape", "values", "wrong_owner", "close", "execute_error"])
def test_real_request_driver_refuses_and_attempts_close(tmp_path, fault):
    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(request_fixture(tmp_path, fault=fault, calls=1))


def test_slot_rejects_missing_and_duplicate():
    slot = s.ReplySlot()
    with pytest.raises(RuntimeError, match="missing"):
        slot.take()
    slot.put((6, b"first"))
    with pytest.raises(RuntimeError, match="duplicate"):
        slot.put((6, b"second"))
    assert slot.take() == (6, b"first")


def test_raw_reply_retention_mutation_is_detected(tmp_path, monkeypatch):
    original = s.capture_reply
    leaked = []
    def retained(out, stem, slot, *args):
        leaked.append(slot.pending)
        return original(out, stem, slot, *args)
    monkeypatch.setattr(s, "capture_reply", retained)
    with pytest.raises(AssertionError, match="prior large reply/output survives"):
        asyncio.run(request_fixture(tmp_path, calls=2))
    assert len(leaked) == 1


def test_real_estimator_zero_and_default_capacity_are_nonvacuous():
    from djinn.server.meta_simulator import MetaSimulator
    model = torch.nn.Linear(4, 8)
    inputs = {"input_ids": torch.zeros(1, 128, dtype=torch.long)}
    original = (MetaSimulator.__init__, MetaSimulator.get_plan, MetaSimulator._simulate_on_meta)
    probes = []
    for capacity in (0, 1000):
        probe = s.PlanCacheProbe(capacity)
        with probe.installed(MetaSimulator):
            simulator = MetaSimulator()
            for index in range(3):
                probe.owner = str(index)
                plan = simulator.get_plan(model, inputs, None)
                probe.consume(index, SimpleNamespace(plan_summary=plan.semantic_summary))
        probes.append(probe)
        assert all(row["success"] for row in probe.estimates)
        assert all(row["consumed"] for row in probe.calls)
    assert [len(probe.estimates) for probe in probes] == [3, 1]
    assert [probe.calls[-1]["after"]["hits"] for probe in probes] == [0, 2]
    assert probes[0].calls[-1]["after"]["evictions"] == 3
    assert probes[1].calls[-1]["after"]["cache_size"] == 1
    assert probes[1].calls[-1]["capacity"] == 1000
    assert (MetaSimulator.__init__, MetaSimulator.get_plan, MetaSimulator._simulate_on_meta) == original


def test_estimator_failure_and_unconsumed_plan_cannot_imply_hit():
    from djinn.server.meta_simulator import MetaSimulator, MemoryEstimationError
    probe = s.PlanCacheProbe(1000)
    with probe.installed(MetaSimulator):
        simulator = MetaSimulator()
        with patch.object(simulator, "_plan_allocations", side_effect=RuntimeError("failure")):
            for _ in range(2):
                with pytest.raises(MemoryEstimationError):
                    simulator.get_plan(torch.nn.Linear(2, 2), {}, None)
    assert len(probe.estimates) == 2 and not any(row["success"] for row in probe.estimates)
    assert not any(row["consumed"] for row in probe.calls)
    assert probe.calls[-1]["after"]["hits"] == probe.calls[-1]["after"]["cache_size"] == 0


def test_guard_and_exact_qualification_required_before_capture(tmp_path):
    spec = scope_fixture(tmp_path, mode="lean")
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="guard"):
            s.launch_gate(spec, "public")
    with patch.dict(os.environ, dict(R9AI_GUARD=s.p.fingerprint(spec), HF_HUB_CACHE=str(tmp_path)), clear=True):
        with pytest.raises(RuntimeError, match="instrumented control"):
            s.launch_gate(spec, "public")


def test_scope_adapters_restore_on_error_and_reject_changed_file(tmp_path):
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    spec = scope_fixture(tmp_path)
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(spec))
    original = public.load_protocol
    with pytest.raises(RuntimeError, match="injected"):
        with s.actual.configured(spec):
            assert public.load_protocol(path) == spec
            changed = copy.deepcopy(spec)
            changed["model"] = "phi2"
            path.write_text(json.dumps(changed))
            with pytest.raises(ValueError, match="scope changed"):
                public.load_protocol(path)
            raise RuntimeError("injected")
    assert public.load_protocol is original


def test_producer_source_excludes_mutable_other_lane_and_own_reader():
    names = {str(path.relative_to(s.REPO)) for path in s.source_files()}
    prefix = "OSDI_Evaluation/resubmission_replay/campaign_readiness/"
    assert {prefix + name for name in ("guard.py", "__init__.py", "forward/service.py", "forward/protocol.py")} <= names
    assert not any(name.startswith(prefix + "switching/") or name.startswith(prefix + "forward/reduce") for name in names)


def test_worker_adapters_restore_when_inherited_startup_raises(tmp_path, monkeypatch):
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    from djinn.server.model_cache_v23 import ModelCacheV23
    from djinn.server.server import DjinnServer
    from djinn.server.hybrid_executor import HybridExecutor
    spec = scope_fixture(tmp_path, mode="lean")
    (tmp_path / "protocol.json").write_text(json.dumps(spec))
    original = (torch.Tensor.to, torch.Tensor.copy_, ModelCacheV23.retire_ring_model,
                ModelCacheV23.reactivate_ring_model, DjinnServer._load_registration_model_sync,
                HybridExecutor.execute_with_lazy_outputs)
    async def startup_failure(out):
        torch.Tensor.to = lambda *a, **k: None
        ModelCacheV23.retire_ring_model = lambda *a, **k: None
        raise RuntimeError("inherited startup failed")
    monkeypatch.setattr(public, "worker", startup_failure)
    monkeypatch.setattr(s.actual, "assert_guard", lambda spec: None)
    with pytest.raises(RuntimeError, match="inherited startup failed"):
        asyncio.run(s.child("_worker", tmp_path))
    assert (torch.Tensor.to, torch.Tensor.copy_, ModelCacheV23.retire_ring_model,
            ModelCacheV23.reactivate_ring_model, DjinnServer._load_registration_model_sync,
            HybridExecutor.execute_with_lazy_outputs) == original
