from __future__ import annotations

import os
import json
import socket
import threading

import pytest
import torch

from OSDI_Evaluation.actor_substitution.adapters.actor import ActorAdapter
from OSDI_Evaluation.actor_substitution import actor_endpoint
from OSDI_Evaluation.actor_substitution.contract import BackendFailure


@pytest.fixture
def actor(tmp_path):
    value = ActorAdapter(work_dir=tmp_path)
    yield value
    value.shutdown()


def seed(actor):
    actor.open("A")
    actor.open("B")
    w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    shared, capability = actor.publish_shared("A", w)
    attached = actor.attach("B", capability)
    x = actor.private_clone("B", attached)
    return w, attached, x


def test_endpoint_live_view_snapshot_fault_and_stale_token(actor):
    w, shared, x = seed(actor)
    assert actor.description["pid"] != os.getpid()
    assert not actor.description["cuda_initialized"]
    assert actor.description["imported_djinn_modules"] == []
    start = json.loads((actor.work_dir / "actor_provenance_start.json").read_text())
    assert start["independent_worker"]
    assert start["worker"]["pid"] != start["driver"]["pid"]
    v = actor.view("B", x, "transpose")
    snapshot = actor.observe("B", v)
    actor.mutate("B", [(x, 1)])
    stale = actor.stale_mutation("B", x, 0)
    assert stale["outcome"] == "known_uncommitted" and stale["code"] == "StaleVersion"
    actor.park("B")
    with pytest.raises(BackendFailure, match="InjectedAfterWrite"):
        actor.mutate("B", [(v, 2)], fault="after_write")
    evidence = actor.fault_evidence()
    assert evidence["fault_id"]
    assert any(event["name"] == "tentative_write" for event in evidence["events"])
    assert torch.equal(actor.observe("B", v), (w + 1).t())
    assert torch.equal(snapshot, w.t())
    actor.release("B", x)
    actor.park("B")
    actor.mutate("B", [(v, 1)])
    assert torch.equal(actor.observe("B", v), (w + 2).t())
    actor.close("A")
    assert torch.equal(actor.observe("B", shared), w)
    actor.close("B")
    assert actor.inventory()["unique_backing_bytes"] == 0
    assert actor.inventory()["backings"] == 0
    assert actor.inventory()["backing_records"] == []


def test_independent_close_waits_for_actual_tentative_work(actor):
    w, _, x = seed(actor)
    report = actor.close_during_mutation("B", x)
    assert report["outcome"] == "success"
    assert report["pre_release"]["close_pending"]
    assert not report["pre_release"]["cleanup_terminal"]
    names = {event["name"]: event["t_ns"] for event in report["events"]}
    sequence = ["work_issued", "close_submitted", "barrier_released", "completion_known",
                "commit", "custody_released", "close_accepted", "cleanup_terminal"]
    assert all(names[left] < names[right] for left, right in zip(sequence, sequence[1:]))
    assert report["inventory_at_pause"]["staging_bytes"] == w.numel() * 4
    assert report["close_confirmed"]


@pytest.mark.parametrize("failure", [RuntimeError, BrokenPipeError])
def test_real_postcommit_response_failure_is_unknown_not_rollback(monkeypatch, failure):
    server = actor_endpoint.ActorServer(("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    core = server.core
    authority = core.open("A")
    w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    shared, _ = core.publish_shared("A", w, authority=authority)
    x = core.private_clone("A", shared, authority=authority)
    actual_send = actor_endpoint.send_frame
    failed = []

    def fail_success_response(connection, metadata, payload=b""):
        if metadata.get("ok") and not failed:
            failed.append(True)
            raise failure("test response failure after real mutation commit")
        return actual_send(connection, metadata, payload)

    monkeypatch.setattr(actor_endpoint, "send_frame", fail_success_response)
    try:
        with socket.create_connection(server.server_address, timeout=10) as connection:
            actual_send(connection, dict(op="mutate", owner="A", authority=authority,
                                         writes=[(x, 1)]))
            response, _ = actor_endpoint.receive_frame(connection)
        assert failed
        assert response["ok"] is False
        assert response["category"] == "unknown"
        assert response["code"] == failure.__name__
        assert torch.equal(core.observe("A", x, authority=authority), w + 1)
        assert core.metadata("A", x, authority=authority)["version"] == 1
    finally:
        server.shutdown()
        thread.join(timeout=10)
        server.server_close()


@pytest.mark.parametrize("abandon", [False, True])
def test_actual_response_custody_survives_close_and_drains(actor, abandon):
    w, _, x = seed(actor)
    report = actor.delivery_during_close("B", x, abandon=abandon)
    assert report["response_charged_at_pause"] > 0
    assert report["response_charged_after_close_while_paused"] > 0
    assert report["response_charged_after"] == 0
    assert report["close_confirmed"]
    assert report["outcome"] == ("delivery_abandoned" if abandon else "success")
    if abandon:
        assert report["delivered"] is None
    else:
        assert torch.equal(report["delivered"], w)
    names = {event["name"]: event["t_ns"] for event in report["events"]}
    sequence = ["response_custody_acquired", "close_submitted", "cleanup_terminal",
                "barrier_released", "response_terminal"]
    assert all(names[left] < names[right] for left, right in zip(sequence, sequence[1:]))


def test_open_empty_owner_is_not_reported_as_drained(actor):
    actor.open("empty")
    value = actor.inventory()
    assert value["owners"] == value["sessions"] == 1
    assert value["owners_with_handles"] == value["handles"] == 0
    actor.close("empty")
    assert actor.inventory()["owners"] == 0
    report = actor.evidence()
    assert report["independent_worker"]
