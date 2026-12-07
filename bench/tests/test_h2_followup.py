"""CPU qualification of the retained owner, real wire framing, and the admission driver."""
import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.wire.response_framing import write_bounded_response
from djinn.wire.transport.protocol import MessageType
from factual_patch.native import Refused
from runners.h2_followup import FollowupRunner, fingerprint, parked_ticket, wait_budget
from runners.hf import tiny_llama
from runners.native_retained import H2Owner
from h2.reference import fired, visible_digest


def test_native_read_preference_requires_completed_exact_receipts():
    from runners.native_retained import NativeReadOrder
    order = NativeReadOrder()
    op = MessageType.EXECUTE_MODEL
    patch = dict(state_id="cell", session_id="s", expected_version=0)
    def message(epoch=1, version=0):
        return Codec.serialize_execute_request("llama3-8b", {"input_ids": torch.tensor([[1]])},
            extra_metadata=dict(session_id="s", epoch=epoch, kv_probe=True,
                                activation_directives={"patch": [dict(patch, expected_version=version)]}))
    frame = message()
    assert not order.ready(op, frame)
    order.publish("s", 1, [dict(state_id="cell", version=0)])
    assert order.ready(op, frame)
    assert not order.ready(op, message(epoch=2)) and not order.ready(op, message(version=1))
    assert not order.ready(MessageType.CLOSE_SESSION, frame) and not order.ready(op, frame[:10])
    order.forget("s")
    assert not order.ready(op, frame)


@pytest.mark.parametrize("policy", ["compact", "recompute"])
def test_native_wire_matches_independent_patched_row_and_prefix_is_immutable(policy):
    model = tiny_llama("wire")
    budget = 1 << 20
    owner = H2Owner(model, policy, budget, budget, 4096)
    sid = "t00"
    ids = torch.tensor([[5, 3, 13, 42, 44]])
    clean = torch.tensor([[8, 9, 1]])
    patched = torch.tensor([[1, 17, 19]])
    pos = [0, 1, 2]
    with torch.inference_mode():
        prefix = fired(model, ids, None).past_key_values
        if hasattr(prefix, "to_legacy_cache"):
            prefix = prefix.to_legacy_cache()
        rows = {}
        expected_clean = fired(model, clean, prefix, donor=rows).logits
        expected_patch = fired(model, patched, prefix, patch=[(1, rows[1])]).logits

    async def check():
        op = MessageType.EXECUTE_MODEL
        async def handle(reader, writer):
            try:
                for _ in range(6):
                    h = await reader.readexactly(9)
                    data = await reader.readexactly(int.from_bytes(h[1:], "big"))
                    await write_bounded_response(writer, h[0], owner.dispatch_sync(h[0], data))
            finally:
                writer.close()
                await writer.wait_closed()
        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection("127.0.0.1", server.sockets[0].getsockname()[1])
            async def send(x, extra):
                b = Codec.serialize_execute_request("llama3-8b", {"input_ids": x}, extra_metadata=dict(session_id=sid, epoch=1, **extra))
                writer.write(bytes([op]) + len(b).to_bytes(8, "big") + b)
                await writer.drain()
                h = await reader.readexactly(9)
                assert h[0] == op
                return Codec.deserialize_execute_response(await reader.readexactly(int.from_bytes(h[1:], "big")))
            assert (await send(ids, {}))[2] == "success"
            cap = dict(session_id=sid, module="model.layers.1", state_id="handle", positions=pos, expected_version=-1)
            visible, metrics, status, msg = await send(clean, dict(kv_probe=True, activation_directives={"capture": [cap]}))
            assert status == "success", (metrics, msg)
            assert metrics["activation_captures"][0]["version"] == 0
            assert fingerprint(visible, 512) == visible_digest(expected_clean)
            ticket = owner.phase(dict(session_id=sid, epoch=1, phase="IO_WAIT"))["kv_placement"]["ticket"]
            with pytest.raises(Refused):
                owner.phase(dict(session_id=sid, epoch=1, phase="COMPUTE", kv_ticket=dict(ticket, park_id="old")))
            owner.phase(dict(session_id=sid, epoch=1, phase="COMPUTE", kv_ticket=ticket))
            # Force actual eviction and restoration with a bounded host arena.
            owner.park_prefix(next(iter(owner.prefixes.values())))
            assert owner.kv_pool.used < budget
            for version in (0, 4, 0):
                d = dict(cap, expected_version=version)
                value, metrics, status, _ = await send(patched, dict(kv_probe=True, activation_directives={"patch": [d]}))
                if version == 0:
                    assert status == "success"
                    assert metrics["activation_reads"][0]["version"] == 0
                    assert fingerprint(value, 512) == visible_digest(expected_patch)
                else:
                    assert metrics["error_code"] == "STATE_VERSION_CONFLICT"
            _, metrics, _, _ = await send(patched, dict(kv_probe=True, activation_directives={"patch": [dict(cap, expected_version=0,state_id="absent")]}))
            assert metrics["error_code"] == "STATE_NOT_FOUND"
            writer.close()
            await writer.wait_closed()
    asyncio.run(check())


def test_bounded_time_uses_original_ready():
    assert wait_budget(5, 5) == .020
    assert 0 < wait_budget(5, 5.18) < .002
    assert wait_budget(5, 5.3) == 0


def test_partial_park_only_consumes_confirmed_placement():
    ticket = {"park_id": "bound"}
    assert parked_ticket({"status": "error", "progress": {"kv_placement": {"outcome": "moved", "ticket": ticket}}}) == ticket
    assert parked_ticket({"status": "error", "progress": {"kv_placement": {"outcome": "indeterminate", "ticket": ticket}}}) is None


@pytest.mark.parametrize("has_slack,expected_signals", [(True, 2), (False, 1)])
def test_refused_compute_never_sends_model_request(has_slack, expected_signals):
    class Fake(FollowupRunner):
        def event(self, *args, **kw):
            pass
        async def signal(self, unit, phase):
            self.calls.append(phase)
            return {"status": "error", "code": "RESOURCE_EXHAUSTED"}
        async def exchange(self, *args):
            raise AssertionError("rejected COMPUTE acquired a forward")
        def _finish(self, unit, status, end, **kw):
            self.terminal.append((status, kw))
    async def check():
        runner = object.__new__(Fake)
        runner.mode, runner.phase_tail, runner.prefixed = "wait", {}, {"t"}
        runner.calls, runner.terminal, runner.clock = [], [], lambda: 3.0
        unit = SimpleNamespace(tid="t", index=1, ready=3 if has_slack else 1, tenant={"model":"llama3-8b","rng_seed":1},
                line={"kind":"step","step":1,"capture":"patch_clean","input_tokens":2,"stateful_prefix_tokens":8,"hook_layer":0,"span":1})
        await runner._step(unit)
        await runner.phase_tail["t"]
        assert runner.calls == ["COMPUTE"] * expected_signals + ["IO_WAIT"]
        assert len(runner.terminal) == 1 and runner.terminal[0][0] == "refused"
    asyncio.run(check())

@pytest.mark.parametrize("mode,phase_code,expected_policy,launches", [
    ("on_refusal", "RESOURCE_EXHAUSTED", "parked_read", 1),
    ("on_refusal", "STALE_PARK_TICKET", None, 0),
    ("wait", "RESOURCE_EXHAUSTED", None, 0),
    ("observe", "RESOURCE_EXHAUSTED", None, 1),
    ("parked_read", None, "parked_read", 1),
    ("joined", None, "joined", 1)])
def test_action_preserves_ticket_and_executes_at_most_once(mode,phase_code,expected_policy,launches):
    ticket = {"park_id":"trusted"}
    class Driver(FollowupRunner):
        def event(self, *args, **kw):
            pass
        async def signal(self, unit, phase):
            if phase == "IO_WAIT":
                return {"status":"ok"}
            assert phase_code is not None, "combined action must skip separate restore"
            return {"status":"error","code":phase_code}
        async def exchange(self, _, inputs, meta):
            self.metadata.append(meta)
            patch = meta["activation_directives"]["patch"][0]
            assert patch["expected_version"] == 7
            read = {"activation_reads":[{"state_id":patch["state_id"],"version":7}]}
            if expected_policy:
                assert meta["stage_options"]["parked_probe"] == {"ticket":ticket,"mode":expected_policy}
                read["parked_probe"] = {"mode":expected_policy,"ticket":{"park_id":"new"}}
            return torch.zeros(1,1,128256), read, "success", None
        def _finish(self, unit, status, end, **kw):
            self.terminal.append(status)
    async def check():
        runner=object.__new__(Driver)
        runner.mode, runner.phase_tail, runner.prefixed = mode, {}, {"t"}
        runner.tickets["t"] = ticket
        runner.versions, runner.clock, runner.metadata, runner.terminal = {("t","t-clean-0"):7}, lambda:3.0, [], []
        unit=SimpleNamespace(tid="t",index=1,ready=1,tenant={"model":"llama3-8b","rng_seed":1},
                line={"kind":"step","step":1,"capture":"patch_clean","input_tokens":2,"stateful_prefix_tokens":8,"hook_layer":0,"span":1})
        await runner._step(unit)
        if runner.phase_tail:
            await runner.phase_tail["t"]
        assert len(runner.metadata) == launches
        assert runner.terminal == ["ok" if launches else "refused"]
        if expected_policy:
            assert runner.tickets["t"] == {"park_id":"new"}
    asyncio.run(check())


def test_fixed_arrivals_keep_wall_clock_even_when_prior_answer_is_late():
    from h2.open_arrivals import FixedArrivalRunner
    d=object.__new__(FixedArrivalRunner)
    d._heap, d._seq, d.t_end = [], 0, 10
    d.units={"t":[{"think_before_s":g} for g in (0,2,3,8)]}
    d.schedule("t",0,1)
    assert [(s[0],s[3]) for s in d._heap] == [(1,0),(3,1),(6,2)]
    d.write=lambda r: None
    unit=SimpleNamespace(tid="t",index=0,kind="step",ready=1)
    d._pos, d.clock = {"t": 0}, lambda: 9
    d.inflight={("t",0):unit}
    d.complete(unit,"ok",9)
    assert [(s[0],s[3]) for s in d._heap] == [(1,0),(3,1),(6,2)]


@pytest.mark.parametrize("outer,msg,expected", [
    ("REQUEST_ADMISSION_REFUSED","REQUEST_LIFETIME_SESSION_BUSY","REQUEST_LIFETIME_SESSION_BUSY"),
    ("REQUEST_ADMISSION_REFUSED","REQUEST_LIFETIME_DUPLICATE","REQUEST_ADMISSION_REFUSED"),
    ("REQUEST_ADMISSION_REFUSED","worker shutdown has stopped admission","REQUEST_ADMISSION_REFUSED"),
    ("REQUEST_ADMISSION_REFUSED","unexpected REQUEST_LIFETIME_SESSION_BUSY","REQUEST_ADMISSION_REFUSED"),
    ("SESSION_STATE_LOST","REQUEST_LIFETIME_SESSION_BUSY","SESSION_STATE_LOST")])
def test_wrapped_prehold_refusal_is_precise(outer,msg,expected):
    from runners.h2_followup import Refusal
    assert Refusal(outer,msg).code == expected


def test_native_layer_child_registers_and_returns_exact_logits_over_the_h100_runner(tmp_path):
    import json
    import os
    from h2.paths import RUNTIME

    class CPUChild(FollowupRunner):
        def worker_command(self, command, env):
            env["CUDA_VISIBLE_DEVICES"] = ""
            return [*super().worker_command(command, env), "--device", "cpu"]

    snapshot = tmp_path / "snapshot"
    model = tiny_llama("wire-child", max_pos=64)
    model.save_pretrained(snapshot)
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps(dict(kind="header", duration_s=1, models={"llama3-8b": str(snapshot)})) + "\n")
    runner = CPUChild(trace, tmp_path / "result", dict(
        source=str(RUNTIME), mode="native-layer", worker_cpus=str(min(os.sched_getaffinity(0)))))
    prefix, suffix = torch.tensor([[1, 7, 5]]), torch.tensor([[3, 2]])
    with torch.inference_mode():
        kv = fired(model, prefix, None).past_key_values
        if hasattr(kv, "to_legacy_cache"):
            kv = kv.to_legacy_cache()
        expected = visible_digest(fired(model, suffix, kv).logits)

    async def check():
        await runner._prefill_prefix("t", "llama3-8b", prefix[0].tolist())
        result, _, status, message = await runner.exchange("llama3-8b", {"input_ids": suffix},
            dict(session_id="t", epoch=1, kv_probe=True, logits_reduction="last_token"))
        assert status == "success", message
        assert fingerprint(result, model.config.vocab_size) == expected

    runner.setup()
    try:
        assert runner.manifest["study"] == "native-retained-v1"
        assert runner.env_record["DJINN_PERSISTENT_HOST_CAPACITY_GB"] == "0.5"
        asyncio.run_coroutine_threadsafe(check(), runner.loop).result(timeout=20)
    finally:
        runner.teardown()
    report = json.loads((tmp_path / "resource-report-final.json").read_text())
    assert report["native"]["work"]["device_layer_reads"] == 1


@pytest.mark.parametrize("arm,gate,scratch", [
    ("observe", False, False), ("observe-enabled", True, False),
    ("parked_read", True, False), ("parked-layered", True, True)])
def test_receipted_arm_keeps_h100_worker_settings(monkeypatch, tmp_path, arm, gate, scratch):
    from runners.djinn.runner import DjinnRunner, worker_environment

    def inspect_launch(runner):
        env = worker_environment("/source", tmp_path, persistent_host_gb=runner.config["persistent_host_gb"])
        assert runner.worker_command(["worker"], env) == ["worker"]
        assert (env.get("DJINN_PARKED_PROBE") == "1") is gate
        assert (env.get("DJINN_PROBE_LAYER_KV") == "1") is scratch

    monkeypatch.setattr(DjinnRunner, "setup", inspect_launch)
    trace = tmp_path / "trace.jsonl"
    trace.write_text('{"kind":"header","duration_s":1,"models":{}}\n')
    runner = FollowupRunner(trace, tmp_path / "result", {"mode": arm})
    runner.setup()
    runner.teardown()
