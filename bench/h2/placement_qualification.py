"""Exercise neutral SDK reads, a partial joined repark, and recovery without its reply body."""
import asyncio
import json
import os
import socket
import struct
import time

import torch

from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.core.model_step_client import ModelStepClientError
from djinn.wire.transport.protocol import MessageType
from h2.paths import BASE, RUNTIME
from runners.base import Unit
from runners.h2_followup import FollowupRunner, fingerprint, parked_ticket
from runners.ndif_style.runner import patch_layers
from workload.models import MODELS
from workload.trace import clamp_ids, sha256, unit_ids


def discard_reply(port, payload):
    with socket.create_connection(("127.0.0.1", port), timeout=60) as sock:
        sock.sendall(bytes([MessageType.EXECUTE_MODEL]) + struct.pack(">Q", len(payload)) + payload)
        if sock.recv(1) != bytes([MessageType.EXECUTE_MODEL]):
            raise ValueError("joined request did not reach its reply")
        # Close before reading the length or payload. Recovery has no new ticket.


async def qualify(runner, trace):
    tid = "t00"
    tenant = runner.tenants[tid]
    model = tenant["model"]
    vocab = runner._vocab(model)
    clean, patch = runner.units[tid][:2]
    unit = Unit(patch, tenant, runner.clock())
    oracle = [json.loads(s) for s in (BASE / "oracle" / trace.name).read_text().splitlines()]
    assert oracle[0]["trace_sha256"] == sha256(trace)
    expected = next(r for r in oracle if r.get("tenant") == tid and r.get("step") == patch["step"])
    await runner.attempt(Unit(clean, tenant, runner.clock()), True)
    initial = parked_ticket(await runner.phase_tail.pop(tid))
    client = runner.prefix_clients[tid]
    version = client.version
    assert initial["content_version"] == version == 1
    ids = clamp_ids(unit_ids(tenant, patch, vocab), vocab)
    inputs = {"input_ids": torch.tensor([ids])}
    patches = []
    for layer in patch_layers(patch, MODELS[model]["layers"]):
        state = f"{tid}-clean-{layer}"
        patches.append(dict(module=f"model.layers.{layer}", session_id=tid, state_id=state,
                            expected_version=runner.versions[tid, state], positions=list(range(len(ids)))))
    meta = dict(session_id=tid, epoch=client.epoch, session_prompt="delta", execution_phase="prefill",
                kv_probe=True, logits_reduction="last_token", activation_directives={"patch": patches})
    identity = dict(worker_epoch=client.worker_epoch, version=version)

    def verify(value, metrics, path):
        row = fingerprint(value, vocab)
        assert all(row[k] == expected[k] for k in row)
        assert metrics["probe_kv_mode"] == path
        assert sorted((r["state_id"], r["version"]) for r in metrics["activation_reads"]) == sorted(
            (p["state_id"], p["expected_version"]) for p in patches)
        return row

    async def sdk_read(path):
        value, metrics = await client.read_logits(model, version, ids, patches=patches)
        assert metrics["kv_read"] == identity
        return dict(row=verify(value, metrics, path), mode=path,
                    ticket=(metrics.get("parked_probe") or {}).get("ticket"))

    parked = await sdk_read("host_layer_scratch")
    assert parked["ticket"] == initial
    errors = []
    for requested, handles, code in (
        (version + 1, patches, "KV_READ_VERSION_CONFLICT"),
        (version, [dict(p, expected_version=p["expected_version"] + 1) for p in patches], "STATE_VERSION_CONFLICT"),
    ):
        try:
            await client.read_logits(model, requested, ids, patches=handles)
        except ModelStepClientError as exc:
            assert exc.code == code, (exc.code, code)
            errors.append(code)
        else:
            raise AssertionError(f"worker accepted {code}")

    def explicit(mode, ticket):
        return dict(meta, stage_options={"parked_probe": dict(mode=mode, ticket=ticket)})

    latencies = {"auto": [], "forced": []}
    for pair in range(13):
        for route in (("auto", "forced") if pair % 2 == 0 else ("forced", "auto")):
            request = dict(meta, kv_read=identity) if route == "auto" else explicit("parked_read", initial)
            start = time.perf_counter()
            value, metrics, status, message = await runner.exchange(model, inputs, request)
            elapsed_ms = (time.perf_counter() - start) * 1000
            assert status == "success", message
            verify(value, metrics, "host_layer_scratch")
            assert metrics["parked_probe"]["ticket"] == initial
            if pair:
                latencies[route].append(elapsed_ms)

    value, metrics, status, _ = await runner.exchange(model, inputs, explicit("joined", initial))
    assert status == "error" and value is None and metrics["error_code"] == "PARKED_PROBE_REPARK_FAILED"
    receipt = metrics["parked_probe"]
    phase = receipt["repark"]
    successor = parked_ticket(phase)
    assert phase["code"] == "PHASE_TRANSITION_PARTIAL" and phase["progress"]["persistent_state"]["failed_states"] > 0
    assert receipt["output_in_reply"] is False and "answer_ready" in receipt
    assert successor == receipt["ticket"] and successor["park_id"] != initial["park_id"]
    assert successor["incarnation"] == initial["incarnation"] and successor["content_version"] == version
    value, metrics, status, _ = await runner.exchange(model, inputs, explicit("parked_read", initial))
    assert status == "error" and value is None and metrics["error_code"] == "STALE_PARK_TICKET"
    payload = ModelExecutionSerializer.serialize_execute_request(model, inputs, extra_metadata=explicit("joined", successor))
    await asyncio.to_thread(discard_reply, runner.client_port, payload)
    recovered = parked_ticket(await runner.signal(unit, "IO_WAIT"))
    assert recovered and recovered["park_id"] not in {initial["park_id"], successor["park_id"]}
    assert recovered["incarnation"] == initial["incarnation"] and recovered["content_version"] == version
    assert (await sdk_read("host_layer_scratch"))["ticket"] == recovered
    assert (await runner.signal(unit, "COMPUTE"))["status"] == "ok"
    resident = await sdk_read("layer_scratch")
    return dict(manifest=runner.manifest, trace=sha256(trace), parked=parked, resident=resident, refused=errors,
                joined_partial=receipt, recovered_after_lost_reply=recovered, paired_latency_ms=latencies)


if __name__ == "__main__":
    if os.environ.get("NSWEEP_LOCKED") != "1":
        raise RuntimeError("use the H2 GPU lock")
    target = BASE / "placement-wire"
    target.mkdir()
    trace = BASE / "traces/n2_qual.jsonl"
    # Deliberately allow less than one 4 MiB capture in host memory.
    runner = FollowupRunner(trace, target / "unused", dict(source=str(RUNTIME), mode="auto", host_pool_gb=2.0,
                            persistent_host_gb=0.001, probe=True, text_cap_gb=15.05, hbm_margin_gb=1.0,
                            capture_return_max_bytes=256 << 20))
    runner.setup()
    try:
        result = asyncio.run_coroutine_threadsafe(qualify(runner, trace), runner.loop).result(240)
        (target / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        runner.teardown()
