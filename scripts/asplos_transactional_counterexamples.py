"""Deterministic CPU characterization of the current non-transactional API.

Unsafe current behavior is evidence only when labeled
``counterexample_reproduced``. This harness does not repair or certify Tier 1.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import struct
import sys
import tempfile
import textwrap
import threading
import time
import types
from pathlib import Path

import torch

from djinn.core.secure_serializer import SecureSerializer
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.server import DjinnServer
from djinn.server.session_manager import SessionManager
from djinn.server.worker_supervisor import WorkerSupervisor
from djinn.wire.transport.protocol import MessageType


def canonical_digest(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class History:
    def __init__(self, name: str, *, session_id: str, state_id: str = "state-0"):
        self.name = name
        self.session_id = session_id
        self.state_id = state_id
        self.events: list[dict] = []
        self._lock = threading.Lock()

    def emit(
        self,
        operation_kind: str,
        phase: str,
        *,
        execution_id: str | None = None,
        request_digest: str | None = None,
        response=None,
        details: dict | None = None,
    ) -> None:
        with self._lock:
            self.events.append(
                {
                    "history_index": len(self.events),
                    "timestamp_monotonic_ns": time.monotonic_ns(),
                    "history": self.name,
                    "session_id": self.session_id,
                    "state_id": self.state_id,
                    "execution_id": execution_id,
                    "operation_kind": operation_kind,
                    "request_digest": request_digest,
                    "phase": phase,
                    "response": response,
                    "details": details or {},
                }
            )


def _minimal_server(run, *, retention: float = 60.0) -> DjinnServer:
    server = object.__new__(DjinnServer)
    server._pending_tasks = {}
    server._task_results = {}
    server._task_lock = asyncio.Lock()
    server.execution_result_retention_seconds = retention
    server._run_with_qos = types.MethodType(run, server)
    return server


def lost_update_history() -> dict:
    history = History("lost_update", session_id="lost-update")
    store = PersistentStateStore(device=torch.device("cpu"), session_manager=None)
    store.persist(
        state_id=history.state_id,
        session_id=history.session_id,
        tensor=torch.tensor([0], dtype=torch.int64),
    )
    both_read = threading.Barrier(3)
    b_written = threading.Event()
    errors = []

    def client(name: str):
        try:
            history.emit("read_modify_write", "invocation", details={"client": name})
            value = store.read(state_id=history.state_id, session_id=history.session_id)
            history.emit(
                "read_modify_write", "compute_start", details={"client": name, "read": int(value.item())}
            )
            candidate = value + 1
            history.emit(
                "read_modify_write", "compute_finish", details={"client": name, "candidate": int(candidate.item())}
            )
            both_read.wait()
            if name == "A":
                b_written.wait()
            store.write(
                state_id=history.state_id,
                session_id=history.session_id,
                tensor=candidate,
            )
            history.emit("read_modify_write", "publication", details={"client": name})
            if name == "B":
                b_written.set()
        except BaseException as exc:  # pragma: no cover - defensive evidence
            errors.append(repr(exc))

    threads = [threading.Thread(target=client, args=(name,)) for name in ("A", "B")]
    for thread in threads:
        thread.start()
    both_read.wait()
    for thread in threads:
        thread.join(timeout=10)
    final = int(store.read(state_id=history.state_id, session_id=history.session_id).item())
    store.release(state_id=history.state_id, session_id=history.session_id)
    history.emit("cleanup", "cleanup", details={"entries": store.stats()["entries"]})
    reproduced = not errors and final == 1
    return {
        "name": history.name,
        "outcome": "counterexample_reproduced" if reproduced else "invariant_satisfied",
        "desired_invariant": "two successful increments from one version cannot both publish",
        "observed": {"initial": 0, "successful_writers": 2, "final": final, "errors": errors},
        "minimal_mechanism": "version/CAS",
        "events": history.events,
    }


async def retry_collision_history() -> dict:
    history = History("retry_collision", session_id="retry-collision")
    run_started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def run(_self, request):
        calls.append(request["payload"])
        history.emit(
            "async_execute", "compute_start", execution_id=request["execution_id"],
            request_digest=request["request_digest"], details={"payload": request["payload"]},
        )
        run_started.set()
        await release.wait()
        history.emit("async_execute", "compute_finish", execution_id=request["execution_id"])
        return {"status": "success", "result": request["payload"]}

    server = _minimal_server(run)
    first_payload = {"value": 1}
    second_payload = {"value": 2}
    first = {
        "_async_mode": True,
        "session_id": history.session_id,
        "execution_id": "exec-collision",
        "payload": first_payload,
        "request_digest": canonical_digest(first_payload),
    }
    second = {**first, "payload": second_payload, "request_digest": canonical_digest(second_payload)}
    history.emit("async_execute", "invocation", execution_id=first["execution_id"], request_digest=first["request_digest"])
    first_response = await server._handle_execute_model(first)
    await run_started.wait()
    history.emit("async_execute", "admission", execution_id=first["execution_id"], response=first_response)
    history.emit("async_execute", "invocation", execution_id=second["execution_id"], request_digest=second["request_digest"])
    collision_response = await server._handle_execute_model(second)
    history.emit("async_execute", "admission", execution_id=second["execution_id"], response=collision_response)
    release.set()
    await server._pending_tasks[(history.session_id, first["execution_id"])]
    replay = await server._handle_execute_model(second)
    history.emit("async_execute", "publication", execution_id=second["execution_id"], response=replay)
    reproduced = (
        first["request_digest"] != second["request_digest"]
        and collision_response.get("status") == "queued"
        and replay.get("result") == first_payload
        and calls == [first_payload]
    )
    return {
        "name": history.name,
        "outcome": "counterexample_reproduced" if reproduced else "invariant_satisfied",
        "desired_invariant": "same operation ID with a different digest returns typed conflict",
        "observed": {"calls": calls, "collision_response": collision_response, "replay": replay},
        "minimal_mechanism": "digest-bound receipt",
        "events": history.events,
    }


async def read_mutates_identity_history() -> dict:
    import djinn.server.server as server_module

    history = History("read_mutates_identity", session_id="query-created-session")
    manager = SessionManager(vmu=None, heartbeat_timeout_secs=60, monitor_interval_secs=60)
    original = server_module.get_session_manager
    server_module.get_session_manager = lambda: manager
    try:
        async def unused(_self, _request):  # pragma: no cover
            raise AssertionError("query unexpectedly executed work")

        server = _minimal_server(unused)
        request = {
            "session_id": history.session_id,
            "execution_id": "unknown-execution",
            "epoch": 7,
        }
        digest = canonical_digest(request)
        history.emit("query_result", "invocation", execution_id=request["execution_id"], request_digest=digest)
        response = await server._handle_query_result(request)
        info = manager.get_session_info(history.session_id)
        history.emit("query_result", "publication", execution_id=request["execution_id"], response=response, details={"session_info": info})
        reproduced = bool(info and info["epoch"] == 7)
        manager.kill_session(history.session_id)
        history.emit("cleanup", "cleanup", details={"state": manager.get_session_info(history.session_id)["state"]})
    finally:
        server_module.get_session_manager = original
        manager.close()
    return {
        "name": history.name,
        "outcome": "counterexample_reproduced" if reproduced else "invariant_satisfied",
        "desired_invariant": "unknown result query is read-only and cannot create or advance a session",
        "observed": {"response": response, "session_info_after_query": info},
        "minimal_mechanism": "no-query-mutation rule",
        "events": history.events,
    }


async def epochless_gap_history() -> dict:
    history = History("epochless_strict_mode_gap", session_id="epochless-session")
    calls = 0

    async def run(_self, _request):
        nonlocal calls
        calls += 1
        history.emit("stateful_execute", "compute_start")
        history.emit("stateful_execute", "compute_finish")
        return {"status": "success", "result": 1}

    server = _minimal_server(run)
    request = {"session_id": history.session_id, "state_affecting": True}
    history.emit("stateful_execute", "invocation", request_digest=canonical_digest(request))
    response = await server._handle_execute_model(request)
    history.emit("stateful_execute", "publication", response=response)
    reproduced = response.get("status") == "success" and calls == 1
    return {
        "name": history.name,
        "outcome": "counterexample_reproduced" if reproduced else "invariant_satisfied",
        "desired_invariant": "strict state-affecting requests require an epoch",
        "observed": {"accepted": reproduced, "response": response, "calls": calls},
        "minimal_mechanism": "mandatory epoch",
        "events": history.events,
    }


async def admission_only_fence_history() -> dict:
    import djinn.server.server as server_module

    history = History("admission_only_fence", session_id="fenced-inflight")
    manager = SessionManager(vmu=None, heartbeat_timeout_secs=60, monitor_interval_secs=60)
    original = server_module.get_session_manager
    server_module.get_session_manager = lambda: manager
    admitted = asyncio.Event()
    release = asyncio.Event()
    try:
        async def run(_self, _request):
            history.emit("stateful_execute", "admission", details={"epoch": 1})
            admitted.set()
            await release.wait()
            history.emit("stateful_execute", "compute_finish", details={"epoch": 1})
            return {"status": "success", "published_epoch": 1}

        server = _minimal_server(run)
        request = {"session_id": history.session_id, "epoch": 1}
        history.emit("stateful_execute", "invocation", request_digest=canonical_digest(request))
        task = asyncio.create_task(server._handle_execute_model(request))
        await admitted.wait()
        fence = await server._handle_fence({"session_id": history.session_id, "epoch": 2})
        history.emit("fence", "fence", response=fence, details={"epoch": 2})
        release.set()
        response = await task
        history.emit("stateful_execute", "publication", response=response, details={"current_epoch": 2})
        reproduced = response.get("status") == "success" and response.get("published_epoch") == 1
        manager.kill_session(history.session_id)
    finally:
        server_module.get_session_manager = original
        manager.close()
    return {
        "name": history.name,
        "outcome": "counterexample_reproduced" if reproduced else "invariant_satisfied",
        "desired_invariant": "a completed fence prevents older admitted operations from publishing afterward",
        "observed": {"fence": fence, "operation_response": response},
        "minimal_mechanism": "commit-time epoch check",
        "events": history.events,
    }


def close_versus_borrow_history() -> dict:
    history = History("close_lease_versus_borrow", session_id="borrow-close")
    store = PersistentStateStore(device=torch.device("cpu"), session_manager=None)
    store.persist(
        state_id=history.state_id,
        session_id=history.session_id,
        tensor=torch.tensor([41], dtype=torch.int64),
    )
    borrowed_live = threading.Event()
    release_use = threading.Event()
    close_started = threading.Event()
    close_finished = threading.Event()
    result = {}

    def borrower():
        with store.borrow_for_execution(
            state_id=history.state_id,
            session_id=history.session_id,
        ) as tensor:
            history.emit("borrow", "compute_start")
            borrowed_live.set()
            release_use.wait()
            result["value_before_close_ack"] = int((tensor + 1).item())
            history.emit("borrow", "compute_finish", details=result)

    def closer():
        close_started.set()
        result["released_states"] = store.release_session(history.session_id)
        close_finished.set()

    thread = threading.Thread(target=borrower)
    thread.start()
    borrowed_live.wait()
    close_thread = threading.Thread(target=closer)
    close_thread.start()
    close_started.wait()
    close_blocked_on_borrow = not close_finished.wait(timeout=0.1)
    history.emit(
        "close",
        "drain_wait",
        details={"blocked_on_live_borrow": close_blocked_on_borrow},
    )
    release_use.set()
    thread.join(timeout=10)
    close_thread.join(timeout=10)
    history.emit(
        "close",
        "close",
        response={"released_states": result.get("released_states")},
        details={"entries": store.stats()["entries"]},
    )
    history.emit("cleanup", "cleanup", details={"entries": store.stats()["entries"]})
    reproduced = not (
        close_blocked_on_borrow
        and result.get("released_states") == 1
        and result.get("value_before_close_ack") == 42
        and close_finished.is_set()
    )
    return {
        "name": history.name,
        "outcome": "counterexample_reproduced" if reproduced else "invariant_satisfied",
        "desired_invariant": "close or lease cleanup drains admitted borrows before release acknowledgement",
        "observed": {"close_blocked_on_borrow": close_blocked_on_borrow, **result},
        "minimal_mechanism": "operation pin/drain",
        "events": history.events,
    }


async def receipt_expiry_history() -> dict:
    history = History("receipt_expiry_and_id_reuse", session_id="receipt-expiry")
    calls = 0
    expiry_release = asyncio.Event()
    expired = asyncio.Event()

    async def run(_self, request):
        nonlocal calls
        calls += 1
        history.emit("async_execute", "compute_start", execution_id=request["execution_id"], details={"call": calls})
        history.emit("async_execute", "compute_finish", execution_id=request["execution_id"], details={"call": calls})
        return {"status": "success", "result": calls}

    async def controlled_cleanup(self, execution_key):
        await expiry_release.wait()
        async with self._task_lock:
            self._pending_tasks.pop(execution_key, None)
            self._task_results.pop(execution_key, None)
        history.emit("retention", "expiry", execution_id=execution_key[1])
        expired.set()

    server = _minimal_server(run)
    server._cleanup_task = types.MethodType(controlled_cleanup, server)
    request = {
        "_async_mode": True,
        "session_id": history.session_id,
        "execution_id": "reused-after-expiry",
    }
    history.emit("async_execute", "invocation", execution_id=request["execution_id"], request_digest=canonical_digest(request))
    await server._handle_execute_model(request)
    await server._pending_tasks[(history.session_id, request["execution_id"])]
    expiry_release.set()
    await expired.wait()
    history.emit("async_execute", "invocation", execution_id=request["execution_id"], request_digest=canonical_digest(request), details={"retry": True})
    retry = await server._handle_execute_model(request)
    await server._pending_tasks[(history.session_id, request["execution_id"])]
    history.emit("async_execute", "publication", execution_id=request["execution_id"], response=retry, details={"calls": calls})
    reproduced = calls == 2
    return {
        "name": history.name,
        "outcome": "counterexample_reproduced" if reproduced else "invariant_satisfied",
        "desired_invariant": "an expired full receipt leaves a tombstone preventing delayed re-execution",
        "observed": {"executions": calls, "retry_response": retry},
        "minimal_mechanism": "tombstone",
        "events": history.events,
    }


_FAKE_WORKER = r"""
import asyncio, os, struct

async def handle(reader, writer):
    try:
        header = await reader.readexactly(9)
        length = struct.unpack('>Q', header[1:])[0]
        payload = await reader.readexactly(length)
        if payload == b'die-after-admission':
            os._exit(17)
        response = b'ok:' + payload
        writer.write(bytes([header[0]]) + struct.pack('>Q', len(response)) + response)
        await writer.drain()
    finally:
        writer.close()

async def main():
    server = await asyncio.start_server(handle, '127.0.0.1', int(os.environ['GENIE_DATA_PORT']))
    await server.serve_forever()

asyncio.run(main())
"""


async def _supervisor_request(port: int, payload: bytes):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(bytes([MessageType.GET_CAPABILITIES]) + struct.pack(">Q", len(payload)) + payload)
    await writer.drain()
    kind = (await reader.readexactly(1))[0]
    length = struct.unpack(">Q", await reader.readexactly(8))[0]
    body = await reader.readexactly(length)
    writer.close()
    await writer.wait_closed()
    return kind, body


async def generation_loss_history() -> dict:
    history = History("generation_loss", session_id="generation-loss")

    async def run(_self, _request):
        return {"status": "success", "receipt": "live-generation-receipt"}

    live_server = _minimal_server(run)
    live_request = {
        "_async_mode": True,
        "session_id": history.session_id,
        "execution_id": "reply-lost-live",
    }
    await live_server._handle_execute_model(live_request)  # deliberately discard reply
    await live_server._pending_tasks[(history.session_id, live_request["execution_id"])]
    queried = await live_server._handle_query_result(live_request)
    history.emit("query_result", "publication", execution_id=live_request["execution_id"], response=queried, details={"initial_reply_discarded": True})

    with tempfile.TemporaryDirectory(prefix="djinn-generation-loss-") as directory:
        script = Path(directory) / "fake_worker.py"
        script.write_text(textwrap.dedent(_FAKE_WORKER))
        supervisor = WorkerSupervisor(
            public_host="127.0.0.1",
            public_port=0,
            child_arguments=[],
            child_command=[sys.executable, str(script)],
            startup_timeout=5,
            request_timeout=5,
        )
        await supervisor.start()
        public_port = supervisor._server.sockets[0].getsockname()[1]
        generation = supervisor.generation
        try:
            history.emit("worker_request", "admission", details={"generation": generation.number})
            kind, body = await _supervisor_request(public_port, b"die-after-admission")
            failure = SecureSerializer.deserialize_response(body)
            history.emit("worker_request", "publication", response=failure)
        finally:
            await supervisor.close()

    satisfied = (
        queried.get("receipt") == "live-generation-receipt"
        and kind == int(MessageType.ERROR)
        and failure.get("code") == "WORKER_GENERATION_FAILED"
        and failure.get("session_survived") is False
    )
    return {
        "name": history.name,
        "outcome": "invariant_satisfied" if satisfied else "counterexample_reproduced",
        "desired_invariant": "live reply loss is queryable; worker loss is typed and never claims durable recovery",
        "observed": {"live_query": queried, "worker_loss": failure},
        "minimal_mechanism": "typed generation loss (present for supervised worker path)",
        "events": history.events,
    }


async def run_all() -> dict:
    histories = [
        lost_update_history(),
        await retry_collision_history(),
        await read_mutates_identity_history(),
        await epochless_gap_history(),
        await admission_only_fence_history(),
        close_versus_borrow_history(),
        await receipt_expiry_history(),
        await generation_loss_history(),
    ]
    for item in histories:
        item["reference_model"] = {
            "contract": "generation-scoped single-state Tier 1 invariant named in desired_invariant",
            "accepted": item["outcome"] == "invariant_satisfied",
        }
    blockers = [
        {
            "history": item["name"],
            "outcome": item["outcome"],
            "failed_invariant": item["desired_invariant"],
            "minimal_future_mechanism": item["minimal_mechanism"],
        }
        for item in histories
    ]
    return {
        "schema": "djinn.transactional-counterexamples/v1",
        "protocol": "experiments/asplos_transactional_counterexamples_protocol_v1.md",
        "interpretation": (
            "counterexample_reproduced means the current API violates the desired Tier 1 invariant; "
            "it is not a passing transactional result"
        ),
        "histories": histories,
        "blocker_matrix": blockers,
        "counts": {
            "histories": len(histories),
            "counterexamples_reproduced": sum(item["outcome"] == "counterexample_reproduced" for item in histories),
            "invariants_satisfied": sum(item["outcome"] == "invariant_satisfied" for item in histories),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    report = asyncio.run(run_all())
    if args.report:
        output = Path(args.report)
    elif "DJINN_RECORDED_ARTIFACT_DIR" in os.environ:
        output = Path(os.environ["DJINN_RECORDED_ARTIFACT_DIR"]) / "application" / "transactional_counterexamples.json"
    else:
        output = Path("artifacts/asplos/transactional_counterexamples_scratch.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing existing report: {output}")
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
