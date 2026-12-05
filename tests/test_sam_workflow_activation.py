"""Test rollout selection across service and predictor publication boundaries."""

import json
import socket
from threading import Event, Thread

import pytest

from tests.test_sam2_edit_recovery_workers import Predictor, request
from tests.test_sam2_edit_recovery_workers import worker_factory as worker_factory


def new_predictor():
    return Predictor(), None


@pytest.fixture
def service(worker_factory):
    from workflow_service import WorkflowService

    worker = worker_factory("djinn")
    service = WorkflowService(worker, allow_overlap=True)
    try:
        yield worker, service
    finally:
        service.close()


def opening(sid, **extra):
    return dict(request("open", "open", {"video": "alice"}), session_id=sid, **extra)


def reply(flow):
    value, last = flow.replies.get(timeout=5)
    assert last
    return value


def test_open_requiring_failed_activation_refuses_before_and_after_failure(service):
    worker, service = service
    old = worker.generation_status()["current"]
    loading, fail = Event(), Event()

    def broken():
        loading.set()
        if fail.wait(5):
            raise ValueError("checkpoint failed")
        raise TimeoutError("test did not release loader")

    rollout = service.request_reload(factory=broken)
    assert loading.wait(5)
    queued = service.submit([opening("queued", activation_ticket=rollout.ticket)])
    fail.set()
    with pytest.raises(ValueError, match="checkpoint failed"):
        rollout.result(5)
    assert reply(queued)["code"] == "reload_failed"
    late = service.submit([opening("late", activation_ticket=rollout.ticket)])
    assert reply(late)["code"] == "reload_failed"
    assert not worker.generation_status()["session_generations"]
    assert reply(service.submit([opening("legacy")]))["status"] == "ok"
    assert worker.generation_status()["session_generations"] == {"legacy": old}


def test_superseded_activation_can_replay_only_a_pinned_open(service):
    worker, service = service
    previous = service.request_reload(factory=new_predictor)
    older_scope = previous.result(5)
    original = opening("pinned", activation_ticket=previous.ticket)
    committed = reply(service.submit([original]))
    assert committed["status"] == "ok"
    replacement = service.request_reload(factory=new_predictor)
    new_scope = replacement.result(5)
    assert new_scope != older_scope
    assert reply(service.submit([original])) == committed
    late = service.submit([opening("late", activation_ticket=previous.ticket)])
    assert reply(late)["code"] == "activation_unavailable"
    pinned = service.submit([dict(original, activation_ticket=replacement.ticket)])
    assert reply(pinned)["code"] == "activation_unavailable"
    assert worker.generation_status()["session_generations"] == {"pinned": older_scope}
    assert reply(service.submit([opening("new", activation_ticket=replacement.ticket)]))["status"] == "ok"
    assert worker.generation_status()["session_generations"] == {"pinned": older_scope, "new": new_scope}


def test_required_scope_is_checked_against_a_concurrent_direct_publication(service):
    worker, service = service
    rollout = service.request_reload(factory=new_predictor)
    earlier = rollout.result(5)
    execute = service.execute

    def supersede_between_ticket_check_and_pin(req):
        assert req["_required_generation"] == earlier
        worker.reload_predictor(new_predictor)
        return execute(req)

    service.execute = supersede_between_ticket_check_and_pin
    late = service.submit([opening("late", activation_ticket=rollout.ticket)])
    assert reply(late)["code"] == "activation_unavailable"
    assert not worker.generation_status()["session_generations"]


def test_only_the_service_can_resolve_tickets(service):
    worker, service = service
    rollout = service.request_reload(factory=new_predictor)
    scope = rollout.result(5)
    assert worker.handle(opening("direct", activation_ticket=rollout.ticket))["code"] == "activation_unavailable"
    with pytest.raises(ValueError, match="generation scope"):
        service.submit([opening("forged", _required_generation=scope)])
    with pytest.raises(ValueError, match="activation ticket"):
        service.submit([dict(request("close", "close", {}), activation_ticket=rollout.ticket)])
    rejected = service.submit([opening("unknown", activation_ticket="0" * 32)])
    assert reply(rejected)["code"] == "activation_unavailable"
    assert not worker.generation_status()["session_generations"]


def test_invalid_reopen_cannot_block_close_required_to_publish(worker_factory):
    from workflow_service import WorkflowService

    worker = worker_factory("djinn")
    scheduler = WorkflowService(worker, allow_overlap=False)
    try:
        assert worker.handle(opening("alice"))["status"] == "ok"
        rollout = scheduler.request_reload(factory=new_predictor)
        reopen = scheduler.submit([opening("alice", activation_ticket=rollout.ticket)])
        close = scheduler.submit([request("close", "close", {})])
        assert reply(reopen)["code"] == "activation_unavailable"
        assert reply(close)["status"] == "ok"
        published = rollout.result(5)
        entrant = scheduler.submit([opening("entrant", activation_ticket=rollout.ticket)])
        assert reply(entrant)["status"] == "ok"
        assert worker.generation_status()["session_generations"] == {"entrant": published}
    finally:
        scheduler.close()


@pytest.mark.parametrize("batch", [False, True])
def test_socket_open_keeps_required_generation_after_failed_rollout(service, batch):
    from serve import Handler, Server

    worker, scheduler = service
    with Server(("127.0.0.1", 0), Handler) as server:
        server.worker, server.hooks = worker, worker.hooks
        server.device, server.benchmark, server.workflows = "cpu", False, scheduler
        listener = Thread(target=server.serve_forever, daemon=True)
        listener.start()

        def offer(step):
            body = {"op": "workflow", "steps": [step]} if batch else step
            with socket.create_connection(server.server_address, timeout=5) as conn:
                conn.sendall(json.dumps(body).encode() + b"\n")
                with conn.makefile("rb") as stream:
                    result = json.loads(stream.readline())
                    assert not stream.read(1)
                    return result

        def broken():
            raise ValueError("bad model")

        try:
            failed = scheduler.request_reload(factory=broken)
            with pytest.raises(ValueError, match="bad model"):
                failed.result(5)
            assert offer(opening("failed", activation_ticket=failed.ticket))["code"] == "reload_failed"
            live = scheduler.request_reload(factory=new_predictor)
            assert offer(opening("active", activation_ticket=live.ticket))["status"] == "ok"
            assert worker.generation_status()["session_generations"] == {"active": live.result(5)}
            fake = opening("forged", _required_generation=live.result(5))
            assert offer(fake)["status"] == "error"
        finally:
            server.shutdown()
            listener.join()
