"""Evaluation observers and pause/raise hooks around unchanged production code.

The control plane accepts scalar barrier commands and returns scalar metadata.
It never holds a tensor, response body, lease, request hold, or backend task.
Runtime/supervisor references are weak; original production owners own lifetime.
"""
from __future__ import annotations

import asyncio
import contextvars
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time
import weakref


_request = contextvars.ContextVar("actor_study_request", default=None)
_delivery = contextvars.ContextVar("actor_study_delivery", default=None)
_OUTCOME_FIELDS = (
    "status", "error", "error_type", "outcome_schema", "commit_state", "completion_state",
    "placement_state", "worker_health", "request_consumed", "group_committed",
    "outcome_identity", "close_schema", "close_disposition", "close_identity",
)


def safe_outcome(response):
    return {key: response[key] for key in _OUTCOME_FIELDS if key in response}


def process_evidence(role, expected_checkout=None):
    """Read already imported module origins; do not import optional dependencies."""
    checkout = Path(expected_checkout or os.environ.get(
        "DJINN_ACTOR_STUDY_REPOSITORY", Path(__file__).resolve().parents[2])).resolve()
    modules = dict(sys.modules)
    origins = {}
    for name, module in modules.items():
        if name == "djinn" or name.startswith(("djinn.", "OSDI_Evaluation.actor_substitution")):
            origin = getattr(module, "__file__", None)
            origins[name] = str(Path(origin).resolve()) if origin is not None else None
    wrong = []
    for name, origin in origins.items():
        if origin is None:
            continue  # namespace-only modules have no source file
        package = "djinn" if name == "djinn" or name.startswith("djinn.") else "OSDI_Evaluation"
        if not Path(origin).is_relative_to(checkout / package):
            wrong.append({"module": name, "path": origin})
    dependencies = {}
    for name in ("torch", "numpy", "pytest"):
        module = modules.get(name)
        if module is not None:
            dependencies[name] = {"version": getattr(module, "__version__", None),
                                  "path": getattr(module, "__file__", None)}
    return dict(role=role, pid=os.getpid(), sampled_ns=time.monotonic_ns(),
                executable=sys.executable, executable_resolved=str(Path(sys.executable).resolve()),
                python_version=sys.version, expected_checkout=str(checkout), cwd=os.getcwd(),
                dependencies=dependencies, module_origins=origins, wrong_checkout=wrong,
                cuda_initialized=(bool(modules["torch"].cuda.is_initialized())
                                  if "torch" in modules else None),
                environment={key: os.environ.get(key) for key in (
                    "CUDA_VISIBLE_DEVICES", "DJINN_DEPLOYMENT_PROFILE", "DJINN_REQUEST_LIFETIME_V1",
                    "DJINN_REMOTE_TENSOR", "DJINN_SERIALIZE_GPU_EXECUTION",
                    "DJINN_REMOTE_TENSOR_MAX_BYTES", "DJINN_REMOTE_TENSOR_WORKER_BYTES",
                    "DJINN_REMOTE_TENSOR_HOST_BYTES", "DJINN_HOST_PAYLOAD_LIMIT_BYTES",
                    "DJINN_SESSION_LEASE_TIMEOUT_SECONDS", "DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS")})


class HookState:
    def __init__(self, directory, role):
        self.directory, self.role = Path(directory), role
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.events = []
        self.arm = None
        self.release = threading.Event()
        self.runtime_ref = lambda: None
        self.supervisor_ref = lambda: None
        self.log = (self.directory / f"{role}-events.jsonl").open("a", buffering=1)

    def event(self, name, **fields):
        if os.environ.get("DJINN_ACTOR_CLEAN_TIMING") == "1":
            return None
        row = dict(name=name, t_ns=time.monotonic_ns(), pid=os.getpid(), role=self.role, **fields)
        # Reject unexpected object ownership instead of retaining repr/object.
        encoded = json.dumps(row, allow_nan=False)
        with self.lock:
            if len(self.events) >= 20000:
                raise RuntimeError("evaluation scalar event bound exceeded")
            self.events.append(json.loads(encoded))
            self.log.write(encoded + "\n")
        return row

    def consume(self, kind, session_id):
        with self.lock:
            if (self.arm is None or self.arm["kind"] != kind
                    or self.arm["session_id"] != session_id):
                return None
            result, self.arm = self.arm, None
            return result

    def command(self, value):
        if value.get("command") == "release":
            self.event("barrier_released", session_id=value["session_id"])
            self.release.set()
            return {"released": True}
        if value.get("command") != "arm":
            raise ValueError("only arm/release barrier commands are allowed")
        if set(value) - {"command", "kind", "session_id", "action", "fault_id"} or not {
                "command", "kind", "session_id", "action"}.issubset(value):
            raise ValueError("invalid scalar barrier command")
        if (value["kind"] not in ("write", "delivery")
                or value["action"] not in ("pause", "raise", "abandon")
                or not isinstance(value["session_id"], str)):
            raise ValueError("invalid barrier selection")
        if "fault_id" in value and not isinstance(value["fault_id"], str):
            raise ValueError("fault identity must be scalar text")
        with self.lock:
            if self.arm is not None:
                raise ValueError("barrier already armed")
            self.release.clear()
            self.arm = dict(value)
        return {"armed": True}

    def snapshot(self):
        result = {"pid": os.getpid(), "role": self.role}
        runtime = self.runtime_ref()
        if runtime is not None:
            inventory = runtime.inventory()
            result["inventory"] = inventory
            if inventory.get("complete"):
                # All observations are copied into scalar fields while locked.
                # No tensor/reference escapes this synchronous read.
                with runtime.manager.lock, runtime.lock:
                    result["sessions"] = {
                        sid: {"epoch": record.lease.epoch,
                              "state": record.lease.state.value,
                              "hard_revoked": record.lease.hard_revoked,
                              "resource_borrows": record.lease.resource_borrows,
                              "handles": {
                                  handle: {"backing_id": storage,
                                           "shape": list(value.shape),
                                           "stride": list(value.stride()),
                                           "offset": value.storage_offset(),
                                           "version": record.versions[storage],
                                           "immutable": storage in record.shared,
                                           "parked": storage in runtime.residency.parked}
                                  for handle, (storage, value) in record.handles.items()}}
                        for sid, record in runtime.sessions.items()}
                    result["authority"] = {
                        sid: {"epoch": lease.epoch, "state": lease.state.value,
                              "hard_revoked": lease.hard_revoked,
                              "resource_borrows": lease.resource_borrows}
                        for sid, lease in runtime.manager.sessions.items()}
                    result["authority_tombstones"] = sum(
                        lease.state.value == "cleaned" for lease in runtime.manager.sessions.values())
                result["region_cache"] = runtime.region_plan_cache.stats()
            from djinn.backend.runtime import host_memory
            if host_memory._budget is not None:
                result["host_budget"] = host_memory._budget.snapshot()
        supervisor = self.supervisor_ref()
        if supervisor is not None:
            result["response_charge"] = supervisor.response_budget.used
            result["response_peak_charge"] = supervisor.response_budget.peak
            result["control_charge"] = supervisor.control_budget.used
            result["ingress_charge"] = supervisor.request_budget.used
            generation = supervisor.generation
            if generation is not None:
                result["generation"] = generation.number
                result["worker_pid"] = generation.process.pid
        with self.lock:
            result["events"] = list(self.events)
        observer = getattr(self, "gpu_observer", None)
        if observer is not None:
            result["gpu_diagnostic"] = observer.snapshot()
        return result

    def start_control(self):
        state = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def respond(self, payload, status=200):
                body = json.dumps(payload, allow_nan=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path not in ("/snapshot", "/evidence", "/profile"):
                    return self.respond({"error": "unknown observation"}, 404)
                try:
                    if self.path == "/profile":
                        from djinn.core.remote_tensor_profile import flush
                        self.respond(flush(5))
                    elif self.path == "/evidence":
                        evidence = process_evidence(state.role)
                        path = state.directory / f"{state.role}-module-origins-{evidence['sampled_ns']}.json"
                        path.write_text(json.dumps(evidence, indent=2) + "\n")
                        self.respond(evidence)
                    else:
                        self.respond(state.snapshot())
                except Exception as error:
                    self.respond({"error": str(error), "type": type(error).__name__}, 500)

            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if self.path != "/control" or not 0 < length <= 4096:
                        raise ValueError("invalid bounded control request")
                    self.respond(state.command(json.loads(self.rfile.read(length))))
                except Exception as error:
                    self.respond({"error": str(error), "type": type(error).__name__}, 400)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True,
                         name=f"study-{self.role}-scalars").start()
        path = self.directory / f"{self.role}-control.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(pid=os.getpid(), port=server.server_port, role=self.role)))
        temporary.replace(path)


def install_worker(state):
    import djinn.server.remote_tensor_runtime as module
    from djinn.server.session_manager import SessionManager
    from djinn.server.server import DjinnServer

    initialize = module.RemoteTensorRuntime.__init__

    def initialized(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        state.runtime_ref = weakref.ref(self)

    module.RemoteTensorRuntime.__init__ = initialized
    if os.environ.get("DJINN_ACTOR_CLEAN_TIMING") == "1":
        return
    original_handle = module.RemoteTensorRuntime.handle

    async def handled(self, request):
        identity = dict(session_id=request.get("session_id"), op=request.get("op"),
                        sequence=request.get("sequence"))
        token = _request.set(identity)
        try:
            response = await original_handle(self, request)
            state.event("request_outcome", **identity, outcome=safe_outcome(response))
            if response.get("commit_state") == "uncommitted" and "error" in response:
                state.event("known_uncommitted", **identity)
            return response
        finally:
            _request.reset(token)

    module.RemoteTensorRuntime.handle = handled
    prepare = module.RemoteTensorRuntime._prepare

    def prepared(self, record, request, **kwargs):
        value = prepare(self, record, request, **kwargs)
        if not value.write_set:
            return value
        operation = value.operation
        sid = record.lease.session_id

        def operate():
            result = operation()
            armed = state.consume("write", sid)
            if armed is not None:
                identity = dict(_request.get() or {}, session_id=sid)
                state.event("work_issued", **identity, boundary="after_native_write_before_publication",
                            fault_id=armed.get("fault_id"))
                state.event("tentative_write", **identity, boundary="after_actual_native_write",
                            fault_id=armed.get("fault_id"))
                if armed["action"] == "raise":
                    state.event("fault_injected", **identity, fault_id=armed.get("fault_id"),
                                boundary="after_actual_native_write")
                    raise RuntimeError("ACTOR_STUDY_POST_WRITE_FAILURE")
                state.event("write_paused", session_id=sid)
                if not state.release.wait(10):
                    raise TimeoutError("evaluation post-write barrier watchdog")
            return result

        return replace(value, operation=operate)

    module.RemoteTensorRuntime._prepare = prepared
    completion = module.run_completion_safe

    async def completed(operation, synchronize, **kwargs):
        identity = dict(_request.get() or {})

        def joined():
            synchronize()
            state.event("completion_known", **identity)

        return await completion(operation, joined, **kwargs)

    module.run_completion_safe = completed
    publish = module.install_publication

    def published(runtime, record, publication):
        response = publish(runtime, record, publication)
        state.event("commit", **dict(_request.get() or {}))
        return response

    module.install_publication = published
    admit = SessionManager.admit_request

    def admitted(self, *args, **kwargs):
        hold = admit(self, *args, **kwargs)
        state.event("request_admitted", session_id=hold.lease.session_id, request_id=hold.request_id)
        return hold

    SessionManager.admit_request = admitted
    release = SessionManager.release_request_hold

    def released(self, hold):
        sid, request_id = hold.lease.session_id, hold.request_id
        result = release(self, hold)
        state.event("custody_released", session_id=sid, request_id=request_id,
                    released=hold.released)
        return result

    SessionManager.release_request_hold = released
    begin_close = SessionManager.begin_close

    def began(self, lease, *args, **kwargs):
        result = begin_close(self, lease, *args, **kwargs)
        state.event("close_accepted", session_id=lease.session_id,
                    hard_revoked=lease.hard_revoked, state=lease.state.value)
        return result

    SessionManager.begin_close = began
    remote = DjinnServer._handle_remote_tensor

    async def dispatched(self, request):
        response = await remote(self, request)
        if request.get("op") == "close":
            outcome = safe_outcome(response)
            state.event("close_outcome", session_id=request.get("session_id"), outcome=outcome)
            if response.get("close_disposition") == "cleaned":
                state.event("cleanup_terminal", session_id=request.get("session_id"))
        return response

    DjinnServer._handle_remote_tensor = dispatched


def install_supervisor(state, launcher_module):
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.server.worker_supervisor import WorkerSupervisor
    import sys

    initialize = WorkerSupervisor.__init__

    def initialized(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        state.supervisor_ref = weakref.ref(self)
        if self.child_command is None:
            self.child_command = [sys.executable, "-m", launcher_module, *self.child_arguments]

    WorkerSupervisor.__init__ = initialized
    if os.environ.get("DJINN_ACTOR_CLEAN_TIMING") == "1":
        return
    write = WorkerSupervisor._write_completed_reply

    async def written(writer, response, *, standard=True):
        metadata = SecureSerializer.peek_metadata(response, offset=9) if standard else None
        identity = (metadata or {}).get("outcome_identity", {})
        sid = identity.get("session_id")
        # Selection inspects only metadata. Discard even inline-payload metadata
        # before pausing; the original transport caller owns the actual frame.
        del metadata, identity
        armed = state.consume("delivery", sid)
        if armed is not None:
            supervisor = state.supervisor_ref()
            charge = supervisor.response_budget.used
            del supervisor
            _delivery.set(dict(session_id=sid, abandoned=armed["action"] == "abandon"))
            state.event("response_custody_acquired", session_id=sid,
                        charged_bytes=charge, frame_bytes=len(response), custodian="production_supervisor")
            if not await asyncio.to_thread(state.release.wait, 10):
                raise TimeoutError("evaluation delivery barrier watchdog")
            if armed["action"] == "abandon":
                raise BrokenPipeError("ACTOR_STUDY_DELIVERY_ABANDONED")
        return await write(writer, response, standard=standard)

    WorkerSupervisor._write_completed_reply = staticmethod(written)
    connection = WorkerSupervisor._handle_connection

    async def connected(self, *args, **kwargs):
        token = _delivery.set(None)
        try:
            return await connection(self, *args, **kwargs)
        finally:
            delivered = _delivery.get()
            if delivered is not None:
                state.event("response_terminal", **delivered,
                            charged_bytes_after=self.response_budget.used)
            _delivery.reset(token)

    WorkerSupervisor._handle_connection = connected
