"""Actual client histories over a tiny CPU TCP service, not GPU timings.

The intentionally shortened fixture does not pass the actual-model scope
validator. It exercises the shared client and actual retained service/framing
without claiming that these local test durations are performance evidence.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import socket
import time
import weakref

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import protocol as af_protocol
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import client, protocol, retained, support


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=40, num_attention_heads=4, num_key_value_heads=4,
        pretraining_tp=1, max_position_embeddings=4096, attention_dropout=0.0,
        use_cache=False, tie_word_embeddings=False)
    config._attn_implementation = "eager"
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        value = LlamaForCausalLM(config).eval().to(torch.float16)
    return value


def short_spec(mode):
    base = af_protocol.small_scope(cuts=protocol.CUTS)
    ids = [1, 3, 10, 17, 24, 31, 38]
    base["inputs"].update(recipient_ids=ids, donor_ids=ids[:-1] + [39],
        attention_mask=[1]*7, position_ids=list(range(7)))
    base.update(sequence_length=7, expected_output_shape=[1, 7, 128])
    return {"base_scope": base, "mode": mode, "selected_cuts": list(protocol.CUTS),
        "warmup_cuts": [10] if mode == "pilot" else [],
        "history": list(protocol.HISTORY), "output_stages": list(protocol.STAGES),
        "test_scope": "short_CPU_TCP_fixture_not_GPU_or_launch_qualified"}


class ObservedTransport:
    """Test-only call/weakref spy around the real byte-transport adapter."""
    def __init__(self, transport):
        self.transport = transport
        self.log, self.output_refs, self.close_alive = [], [], []
        self.open_episode = False

    async def execute(self, owner, *, ids=None, **request):
        self.log.append({"kind": "execute", "owner": owner, "request": deepcopy(request), "at_ns": time.monotonic_ns()})
        output, metadata = await self.transport.execute(owner, ids=ids, **request)
        self.output_refs.append(weakref.ref(output))
        return output, metadata

    async def phase(self, owner, phase):
        self.log.append({"kind": "phase", "owner": owner, "phase": phase, "at_ns": time.monotonic_ns()})
        return await self.transport.phase(owner, phase)

    async def close(self, owner):
        self.close_alive.append(sum(ref() is not None for ref in self.output_refs))
        self.log.append({"kind": "close", "owner": owner, "at_ns": time.monotonic_ns()})
        return await self.transport.close(owner)

    def diagnostic(self, command):
        op = command["op"]
        if self.open_episode and op != "end_episode":
            pytest.fail("client issued a diagnostic inside the pilot episode: " + op)
        self.log.append({"kind": "diagnostic", "command": deepcopy(command), "at_ns": time.monotonic_ns()})
        value = self.transport.diagnostic(command)
        if op == "begin_episode": self.open_episode = True
        if op == "end_episode": self.open_episode = False
        return value

    def disconnect(self): self.transport.disconnect()


@contextmanager
def served(spec, model, arm):
    """Actual TCP framing; only model device/geometry are the CPU fixture."""
    service = retained.Service(model, spec, arm)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(10)
    def serve():
        server_socket, _ = listener.accept()
        with server_socket:
            server_socket.settimeout(10)
            server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            retained.serve_connection(server_socket, service)
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(serve)
    connected = socket.create_connection(listener.getsockname(), timeout=10)
    connected.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    transport = ObservedTransport(retained.Transport(connected, spec))
    try:
        yield transport, service
        transport.diagnostic({"op": "stop"})
        future.result(timeout=10)
    finally:
        transport.disconnect()
        listener.close()
        pool.shutdown(wait=True, cancel_futures=True)


def independent_full_outputs(model, spec):
    inputs = spec["base_scope"]["inputs"]
    with torch.no_grad():
        outputs = {}
        for role in ("recipient", "donor"):
            outputs[role] = model(input_ids=torch.tensor([inputs[role + "_ids"]]),
                attention_mask=torch.tensor([inputs["attention_mask"]]),
                position_ids=torch.tensor([inputs["position_ids"]]), use_cache=False,
                return_dict=True).logits
    return outputs


@pytest.mark.parametrize("mode", ["qualify", "pilot"])
@pytest.mark.parametrize("arm", ["retained", "recompute"])
def test_actual_common_client_episode_tcp_and_postclose_evidence(tmp_path, model, mode, arm, monkeypatch):
    spec = short_spec(mode)
    expected = independent_full_outputs(model, spec)
    original_save = client.save_output
    with served(spec, model, arm) as (transport, service):
        transport.diagnostic({"op": "mode", "mode": mode})
        def save(out, name, value, metadata):
            assert not service.policy.states, "evidence write started before owner close"
            assert service.episode is None, "evidence write started before pilot ended"
            assert len(transport.output_refs) == 5
            assert all(ref() is not None for ref in transport.output_refs), "outputs were not all retained until close"
            return original_save(out, name, value, metadata)
        monkeypatch.setattr(client, "save_output", save)
        row = asyncio.run(client.episode(spec, transport, tmp_path, 10))
        assert row["completed"]
        assert [call["operation"] for call in row["calls"]] == protocol.HISTORY
        assert list(row["outputs"]) == protocol.STAGES
        assert row["resources"]["retained_output_count"] == 5
        assert row["resources"]["retained_output_tensor_bytes"] == 5*1*7*128*4
        assert transport.close_alive == [5]
        assert all(ref() is None for ref in transport.output_refs)
        assert row["close_completed_ns"] == row["calls"][-1]["end_ns"]
        assert row["close_completed_ns"] < row["durable_after_close_ns"]
        for stage, metadata in row["outputs"].items():
            value = torch.load(tmp_path / metadata["tensor_file"], weights_only=True)
            target = expected["donor" if stage in {"donor_capture", "donor"} else "recipient"]
            assert torch.equal(value, target)
            assert metadata["evidence_started_ns"] >= row["close_completed_ns"]
            assert metadata["evidence_durable_ns"] <= row["durable_after_close_ns"]
        assert not torch.equal(expected["recipient"], expected["donor"])
        if mode == "pilot":
            assert row["states"] == {}
            assert service.events == []
            diagnostics = [r["command"]["op"] for r in transport.log if r["kind"] == "diagnostic"]
            assert diagnostics == ["mode", "begin_episode", "end_episode"]
            assert service.execute is service.original
        else:
            assert list(row["states"]) == ["captured", "parked", "restored", "identity", "donor", "identity_after", "closed"]
            assert len(service.events) == 5
            full = [f"block:{i}" for i in range(40)] + ["final_norm", "lm_head"]
            suffix = [f"block:{i}" for i in range(10, 40)] + ["final_norm", "lm_head"]
            for index, event in enumerate(service.events):
                assert event["visits"] == (suffix if arm == "retained" and index > 1 else full)
        assert json.loads((tmp_path / (row["owner"] + ".json")).read_text())["completed"] is True
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("arm", ["retained", "recompute"])
def test_actual_client_controls_tcp_refusals_use_valid_capture(tmp_path, model, arm):
    spec = short_spec("qualify")
    with served(spec, model, arm) as (transport, service):
        transport.diagnostic({"op": "mode", "mode": "qualify"})
        row = asyncio.run(client.controls(spec, transport, tmp_path, 10))
        assert [c["name"] for c in row["controls"]] == ["foreign_owner", "missing_backing", "stale_handle"]
        assert row["handle"] == row["positive_capture"]["metrics"]["continuation"]["handle"]
        assert row["fault"]["released"] is True
        assert len(service.events) == 4
        assert service.events[0]["success"] and service.events[0]["visits"]
        for control, event in zip(row["controls"], service.events[1:]):
            assert control["handle"] == row["handle"]
            assert not control["output_produced"] and control["exception_type"]
            assert event["visits"] == [] and not event["success"]
            assert control["worker_events"] == [event]
        assert row["closed_state"]["records"] == []
        assert not service.policy.states
        assert row["positive_capture"]["output"]["tensor_file"]


def test_pilot_warmup_owner_and_outputs_are_separate(tmp_path, model):
    spec = short_spec("pilot")
    with served(spec, model, "retained") as (transport, service):
        warmup = asyncio.run(client.episode(spec, transport, tmp_path, 10, warmup=True))
        # Reset only the test spy, not service state or the actual client.
        transport.output_refs.clear()
        measured = asyncio.run(client.episode(spec, transport, tmp_path, 10, warmup=False))
        assert warmup["owner"] != measured["owner"]
        assert warmup["warmup"] is True and measured["warmup"] is False
        assert warmup["close_completed_ns"] < measured["start_ns"]
        assert set(o["tensor_file"] for o in warmup["outputs"].values()).isdisjoint(
            o["tensor_file"] for o in measured["outputs"].values())
        assert len(service.episodes) == 2 and not service.policy.states
        assert service.events == []


@pytest.mark.parametrize("fault", ["shape", "dtype", "owner"])
def test_failed_endpoint_preserves_bad_cpu_tensor_only_after_close(tmp_path, model, fault, monkeypatch):
    spec = short_spec("pilot")
    original_save = client.save_output
    with served(spec, model, "retained") as (transport, service):
        execute = transport.execute
        async def corrupted(owner, *, ids=None, **request):
            value, metrics = await execute(owner, ids=ids, **request)
            if fault == "shape": value = value[:, :, :-1].contiguous()
            elif fault == "dtype": value = value.half()
            else: metrics = {**metrics, "session_id": "foreign-response"}
            return value, metrics
        monkeypatch.setattr(transport, "execute", corrupted)
        def save(out, name, value, metadata):
            assert not service.policy.states and service.episode is None
            assert metadata["failed_episode"] is True
            return original_save(out, name, value, metadata)
        monkeypatch.setattr(client, "save_output", save)
        with pytest.raises(ValueError, match="endpoint/owner"):
            asyncio.run(client.episode(spec, transport, tmp_path, 10))
        owner = support.owner_name(spec, 10)
        row = json.loads((tmp_path / (owner + ".json")).read_text())
        assert not row["completed"]
        assert list(row["failed_outputs"]) == ["capture"]
        bad = row["failed_outputs"]["capture"]
        value = torch.load(tmp_path / bad["tensor_file"], weights_only=True)
        assert value.shape == (1, 7, 127 if fault == "shape" else 128)
        assert value.dtype == (torch.float16 if fault == "dtype" else torch.float32)
        assert not service.policy.states and service.episode is None


def test_durable_write_failure_retains_all_five_failed_outputs(tmp_path, model, monkeypatch):
    spec = short_spec("pilot")
    original_save = client.save_output
    with served(spec, model, "retained") as (transport, service):
        attempted = []
        def save(out, name, value, metadata):
            assert not service.policy.states and service.episode is None
            attempted.append(name)
            if "_FAILED_" not in name: raise OSError("injected durable write failure")
            return original_save(out, name, value, metadata)
        monkeypatch.setattr(client, "save_output", save)
        with pytest.raises(OSError, match="injected durable"):
            asyncio.run(client.episode(spec, transport, tmp_path, 10))
        row = json.loads((tmp_path / (support.owner_name(spec, 10) + ".json")).read_text())
        assert not row["completed"]
        assert len(attempted) == 6
        assert list(row["failed_outputs"]) == protocol.STAGES
        assert all((tmp_path / value["tensor_file"]).is_file() for value in row["failed_outputs"].values())
        assert len(row["calls"]) == 8 and row["close_completed_ns"] is not None


def test_nonfinite_evidence_is_preserved_and_independent_gate_rejects(tmp_path, model, monkeypatch):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.reduce import finite_output
    spec = short_spec("pilot")
    with served(spec, model, "retained") as (transport, service):
        execute = transport.execute
        async def corrupted(owner, *, ids=None, **request):
            value, metrics = await execute(owner, ids=ids, **request)
            if request.get("role") == "recipient": value[0, 0, 0] = float("nan")
            return value, metrics
        monkeypatch.setattr(transport, "execute", corrupted)
        row = asyncio.run(client.episode(spec, transport, tmp_path, 10))
        # Acquisition completion is deliberately not the independent output gate.
        assert row["completed"]
        value = torch.load(tmp_path / row["outputs"]["capture"]["tensor_file"], weights_only=True)
        assert torch.isnan(value[0, 0, 0])
        with pytest.raises(ValueError, match="finite"):
            finite_output(value, spec["base_scope"]["expected_output_shape"])
