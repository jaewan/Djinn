import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

FLEET = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FLEET / "service_projection"), str(FLEET / "quick_pilot"), str(FLEET)]
import public_smoke as legacy
from djinn.core.coordinator import DjinnCoordinator
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.wire import owned_response as wire
from OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement.test_owned_capture import peer
from OSDI_Evaluation.resubmission_fleet.merged_replay.observer import DecodedCapture, SCHEMA


def observer(tmp_path):
    events = []
    journal = SimpleNamespace(emit=lambda *args, **kwargs: events.append((args, kwargs)))
    return DecodedCapture(tmp_path, journal), events


@pytest.mark.asyncio
async def test_reproduce_legacy_observer_misses_owning_rpc(tmp_path, monkeypatch):
    monkeypatch.delenv("DJINN_TRAFFIC_RECEIPTS_PATH", raising=False)
    capture = legacy.DecodedCapture(tmp_path, SimpleNamespace(emit=lambda *a, **k: None))
    capture.active_label = "s000_v0"
    with capture.installed():
        async with peer(Codec.serialize_execute_response(torch.ones(1))) as address:
            _, response = await object.__new__(DjinnCoordinator)._send_tcp_request(address, 6, b"request")
    assert isinstance(response, wire.OwnedModelResponse)
    assert capture.records == []  # Reproduces the real missing-observation defect.


@pytest.mark.asyncio
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
async def test_actual_coordinator_captured_before_return(tmp_path, monkeypatch, dtype):
    monkeypatch.delenv("DJINN_TRAFFIC_RECEIPTS_PATH", raising=False)
    capture, events = observer(tmp_path)
    capture.active_label = "s000_v0"
    original = wire.request_owned_model
    tensor = torch.ones((1, 1, 32), dtype=dtype)
    body = Codec.serialize_execute_response(tensor, {"generation": {"generated_ids": [1, 2]}})
    with capture.installed():
        async with peer(body) as address:
            kind, response = await object.__new__(DjinnCoordinator)._send_tcp_request(address, 6, b"request")
        assert len(capture.records) == len(events) == 1
        response.result.zero_()
    record = capture.records[0]
    saved = torch.load(tmp_path / record["file"], weights_only=True)
    assert torch.equal(saved[0], tensor) and kind == 6
    assert record["wire_sha256"] == hashlib.sha256(body).hexdigest()
    assert record["wire_bytes"] == len(body) and record["observer_schema"] == SCHEMA
    assert record["receive_hashing"] and record["kv_scan_complete"] and record["kv_hits"] == []
    assert wire.request_owned_model is original


@pytest.mark.asyncio
@pytest.mark.parametrize("label", [None, "../escape", "", "a/b"])
async def test_unoffered_labels_refuse_before_socket(tmp_path, label):
    capture, _ = observer(tmp_path)
    capture.active_label = label
    with capture.installed(), pytest.raises(RuntimeError, match="safe offered"):
        await wire.request_owned_model("not-an-address", b"request")
    assert not capture.records and not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_duplicate_refused_before_second_send(tmp_path):
    capture, _ = observer(tmp_path)
    capture.active_label = "one"
    with capture.installed():
        async with peer(Codec.serialize_execute_response(torch.ones(1))) as address:
            await wire.request_owned_model(address, b"request")
        with pytest.raises(RuntimeError, match="duplicate"):
            await wire.request_owned_model("not-an-address", b"request")


@pytest.mark.asyncio
async def test_truncated_frame_preserves_failure_and_restores(tmp_path):
    capture, events = observer(tmp_path)
    capture.active_label = "one"
    original = wire.request_owned_model
    with pytest.raises(EOFError):
        with capture.installed():
            async with peer(Codec.serialize_execute_response(torch.ones(1)), truncate=True) as address:
                await wire.request_owned_model(address, b"request")
    assert not capture.records and not events and wire.request_owned_model is original


@pytest.mark.asyncio
async def test_all_metadata_is_scanned_for_kv(tmp_path):
    capture, _ = observer(tmp_path)
    capture.active_label = "one"
    with capture.installed():
        body = Codec.serialize_execute_response(torch.ones(1), {"past_key_values": "forbidden"})
        async with peer(body) as address:
            await wire.request_owned_model(address, b"request")
    assert capture.records[0]["kv_hits"]
