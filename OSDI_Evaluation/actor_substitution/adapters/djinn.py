"""Thin facade over the real Djinn supervisor/private-worker public endpoint."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

import torch

from ..contract import BackendFailure, require


class DjinnAdapter:
    def __init__(self, device="cpu", work_dir=Path("."), timeout=10):
        if device not in ("cpu", "cuda:0"):
            raise ValueError("evaluation supports cpu or cuda:0 only")
        self.timeout = timeout
        self.device = device
        self.work_dir = Path(work_dir) / ("managed-" + uuid.uuid4().hex[:12])
        self.work_dir.mkdir(parents=True)
        self.sessions = {}
        self.closed = set()
        self.local_events = []
        self._last_fault = None
        self._controls = {}
        self.process = None
        self._log = (self.work_dir / "endpoint.log").open("w")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        self.address = f"127.0.0.1:{port}"
        command = [sys.executable, "-m", "OSDI_Evaluation.actor_substitution.managed_worker",
                   "--host", "127.0.0.1", "--port", str(port),
                   "--profile", "managed-tensor-v1", "--gpu", "-1" if device == "cpu" else "0", "--log-level", "warning"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1" if device == "cpu" else "0", PYTHONUNBUFFERED="1",
                   DJINN_ACTOR_STUDY_DIRECTORY=str(self.work_dir.resolve()),
                   DJINN_ACTOR_STUDY_REPOSITORY=str(Path(__file__).resolve().parents[3]),
                   DJINN_REQUEST_LIFETIME_V1="1", DJINN_REMOTE_TENSOR="1",
                   DJINN_SERIALIZE_GPU_EXECUTION="1", DJINN_REMOTE_REGION_EXECUTOR="off",
                   DJINN_REMOTE_TENSOR_SEGMENTED_RESPONSE="1",
                   DJINN_REMOTE_TENSOR_MAX_BYTES=str(16 * 1024**2),
                   DJINN_REMOTE_TENSOR_WORKER_BYTES=str(64 * 1024**2),
                   DJINN_REMOTE_TENSOR_HOST_BYTES=str(128 * 1024**2),
                   DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(128 * 1024**2),
                   DJINN_SESSION_LEASE_TIMEOUT_SECONDS="300",
                   DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS="30")
        if device != "cpu":
            # Same tensor-only VMU policy as shared_tensor/serve.py --lazy-vmu-text.
            env.update(GENIE_VMU_TEXT_CAP_GB="0.25", GENIE_VMU_LAZY_TEXT_BACKING="true")
        self.process = subprocess.Popen(command, env=env, stdout=self._log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        (self.work_dir / "process.json").write_text(json.dumps(dict(
            command=command, driver_pid=os.getpid(), supervisor_pid=self.process.pid,
            address=self.address, device=device,
            environment={key: env[key] for key in env if key.startswith(("DJINN_", "GENIE_"))
                         or key == "CUDA_VISIBLE_DEVICES"}), indent=2))
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"managed launcher exited {self.process.returncode}; {self.work_dir}")
                paths = {role: self.work_dir / f"{role}-control.json"
                         for role in ("worker", "supervisor")}
                if all(path.exists() for path in paths.values()):
                    self._controls = {role: json.loads(path.read_text()) for role, path in paths.items()}
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=.2):
                            pass
                        break
                    except OSError:
                        pass
                time.sleep(.05)
            else:
                raise TimeoutError("managed endpoint startup deadline")
            self.runtime_evidence("startup")
        except BaseException:
            self.shutdown()
            raise

    def _control(self, role, value=None, *, observation="snapshot"):
        info = self._controls[role]
        path = observation if value is None else "control"
        data = None if value is None else json.dumps(value).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{info['port']}/{path}", data=data,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        if "error" in result:
            raise RuntimeError(f"evaluation control failed: {result}")
        return result

    def _sample(self, role):
        return self._control(role)

    def runtime_evidence(self, label="snapshot"):
        """Persist passive actual-import records for all three endpoint roles."""
        from ..managed_hooks import process_evidence
        checkout = Path(__file__).resolve().parents[3]
        evidence = {"driver": process_evidence("driver", checkout)}
        evidence.update({role: self._control(role, observation="evidence")
                         for role in ("worker", "supervisor")})
        stamp = time.monotonic_ns()
        if not isinstance(label, str) or not label.replace("_", "").replace("-", "").isalnum():
            raise ValueError("evidence label must be simple text")
        path = self.work_dir / f"module-origins-{label}-{stamp}.json"
        path.write_text(json.dumps(evidence, indent=2) + "\n")
        for role, row in evidence.items():
            require(row["expected_checkout"] == str(checkout), f"{role} checkout identity changed")
            require(not row["wrong_checkout"], f"{role} imported modules from another checkout")
            if self.device == "cpu" or role == "driver":
                require(row["cuda_initialized"] is False, f"{role} unexpectedly initialized CUDA")
        return evidence

    def _event(self, name, **fields):
        row = dict(name=name, t_ns=time.monotonic_ns(), pid=os.getpid(), role="driver", **fields)
        self.local_events.append(row)
        with (self.work_dir / "driver-events.jsonl").open("a") as output:
            output.write(json.dumps(row) + "\n")
        return row

    def _events(self, since=0, sid=None):
        rows = list(self.local_events)
        for role in ("worker", "supervisor"):
            rows.extend(self._sample(role)["events"])
        return sorted((row for row in rows if row["t_ns"] >= since
                       and (sid is None or row.get("session_id") == sid)), key=lambda row: row["t_ns"])

    def _wait(self, predicate, description):
        deadline = time.monotonic() + self.timeout
        while True:
            result = predicate()
            if result:
                return result
            if time.monotonic() >= deadline:
                raise BackendFailure("timeout", "WATCHDOG", description)
            time.sleep(.01)

    def _wait_event(self, role, name, sid, since):
        return self._wait(lambda: next((row for row in self._sample(role)["events"]
                                        if row["name"] == name and row.get("session_id") == sid
                                        and row["t_ns"] >= since), None), name)

    def _raw_outcome(self, sid, sequence=None):
        rows = self._sample("worker")["events"]
        return next((row["outcome"] for row in reversed(rows)
                     if row["name"] == "request_outcome" and row.get("session_id") == sid
                     and (sequence is None or row.get("sequence") == sequence)), {})

    @staticmethod
    def _category(raw):
        if (type(raw) is dict and raw.get("status") == "error"
                and raw.get("request_consumed") is True
                and raw.get("commit_state") == "uncommitted"
                and raw.get("worker_health") == "usable"
                and raw.get("completion_state") in ("not_launched", "completed")
                and raw.get("placement_state") in ("unchanged", "completed", "partial")):
            detail = str(raw.get("error", "")).lower()
            return "revoked_known_uncommitted" if "revok" in detail else "known_uncommitted"
        return "unknown"

    def _invoke(self, owner, function):
        session = self.sessions[owner]
        sequence = session._sequence
        try:
            return function()
        except BackendFailure:
            raise
        except Exception as error:
            raw = self._raw_outcome(session.session_id, sequence)
            # A malformed/lost frontend acknowledgement still fences further
            # frontend work. Passive worker telemetry cannot repair that state.
            category = "unknown" if session._ambiguous else self._category(raw)
            if isinstance(error, TimeoutError):
                category = "timeout"
            code = type(error).__name__ if session._ambiguous else raw.get("error_type", type(error).__name__)
            detail = str(error) if session._ambiguous else raw.get("error", str(error))
            raise BackendFailure(category, code, detail) from error

    def open(self, owner):
        from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
        if owner in self.sessions:
            raise ValueError("duplicate facade owner")
        self.sessions[owner] = RemoteTensorSession(self.address, timeout=self.timeout,
                                                   expected_max_bytes=16 * 1024**2,
                                                   expected_profile="managed-tensor-v1")
        require(self.sessions[owner].execution_device == self.device, "managed endpoint changed device")

    def publish_shared(self, owner, value):
        return self._invoke(owner, lambda: self.sessions[owner].publish_immutable(value))

    def attach(self, owner, capability):
        return self._invoke(owner, lambda: self.sessions[owner].attach_shared(capability))

    def private_clone(self, owner, handle):
        return self._invoke(owner, lambda: torch.ops.aten.clone.default(handle))

    def view(self, owner, handle, kind, start=None, stop=None):
        if kind == "transpose":
            return self._invoke(owner, lambda: torch.ops.aten.t.default(handle))
        if kind == "row_slice":
            return self._invoke(owner, lambda: torch.ops.aten.slice.Tensor(handle, 0, start, stop, 1))
        raise ValueError("unknown frozen view kind")

    def _group(self, owner, writes, *, stale=None):
        """Translate explicit in-place writes to the existing public group wire API.

        No adapter stages storage or implements aliasing. In-place group results
        bind back to existing handles in production; only acknowledged version
        metadata is copied into the ordinary frontend session.
        """
        from djinn.core.operator_identity import identity_from_callable
        from djinn.core.remote_tensor_contract import encode_tree
        session = self.sessions[owner]
        with session._lock:
            versions = dict(session._versions)
            if stale is not None:
                handle, version = stale
                versions[handle.storage_id] = version
            nodes = [dict(operator=identity_from_callable(torch.ops.aten.add_.Tensor).to_dict(),
                          args=encode_tree((handle, delta), lambda value: value.handle_id),
                          kwargs=encode_tree({}, lambda value: value.handle_id),
                          outputs=["group:" + uuid.uuid4().hex]) for handle, delta in writes]
            response = session._call("group", nodes=nodes, expected_versions=versions)
            require(response.get("group_committed") is True, "group commit proof missing")
            session._versions.update(response["versions"])
            return response

    def mutate(self, owner, writes, *, fault=None):
        if fault is not None:
            if fault != "after_write":
                raise ValueError("unknown frozen fault")
            session = self.sessions[owner]
            self._last_fault = dict(fault_id=uuid.uuid4().hex, session_id=session.session_id,
                                    sequence=session._sequence, since=time.monotonic_ns())
            self._control("worker", dict(command="arm", kind="write", action="raise",
                                         session_id=session.session_id,
                                         fault_id=self._last_fault["fault_id"]))
        # Ordinary private operations include the production frontend's capture
        # work. Only the shared-write negative control uses raw wire so that the
        # real backend, rather than frontend meta validation, refuses the write.
        if any(handle.storage_id.startswith("shared:") for handle, _ in writes):
            return self._invoke(owner, lambda: self._group(owner, writes))

        # Evaluation-only causal variant. The normal production eager route must
        # satisfy the same fault/ownership controls before timing is admissible.
        if os.environ.get("DJINN_ACTOR_SINGLE_WRITE_EAGER") == "1" and len(writes) == 1:
            handle, delta = writes[0]
            return self._invoke(owner, lambda: torch.ops.aten.add_.Tensor(handle, delta))

        def captured_group():
            with self.sessions[owner].group():
                for handle, delta in writes:
                    torch.ops.aten.add_.Tensor(handle, delta)

        return self._invoke(owner, captured_group)

    def fault_evidence(self):
        require(self._last_fault is not None, "no managed fault has been injected")
        identity = self._last_fault
        rows = self._sample("worker")["events"]
        events = [row for row in rows if row["t_ns"] >= identity["since"]
                  and row.get("session_id") == identity["session_id"]
                  and row.get("sequence") == identity["sequence"]]
        issued = [row for row in events if row["name"] == "work_issued"
                  and row.get("fault_id") == identity["fault_id"]]
        # A prior dependency restore has its own real fence. It belongs to the
        # full request trace, not the actual write/fault/completion interval.
        start = issued[0]["t_ns"] if len(issued) == 1 else identity["since"]
        return dict(fault_id=identity["fault_id"], events=[row for row in events if row["t_ns"] >= start],
                    request_events=events,
                    raw_backend_outcome=self._raw_outcome(identity["session_id"], identity["sequence"]))

    def stale_mutation(self, owner, handle, expected_version, delta=1):
        session = self.sessions[owner]
        sequence, start = session._sequence, time.monotonic_ns()
        try:
            self._invoke(owner, lambda: self._group(owner, [(handle, delta)], stale=(handle, expected_version)))
            outcome = "success"
        except BackendFailure as failure:
            outcome = failure.category
        return dict(outcome=outcome, raw_backend_outcome=self._raw_outcome(session.session_id, sequence),
                    events=self._events(start, session.session_id))

    def observe(self, owner, handle):
        return self._invoke(owner, lambda: self.sessions[owner].materialize(handle))

    def release(self, owner, handle):
        return self._invoke(owner, lambda: self.sessions[owner].release(handle))

    def park(self, owner):
        return self._invoke(owner, self.sessions[owner].park)

    def close(self, owner):
        result = self._invoke(owner, self.sessions[owner].close)
        self.closed.add(owner)
        return result

    def metadata(self, owner, handle):
        sid = self.sessions[owner].session_id
        def complete_sample():
            sample = self._sample("worker")
            return sample if sample.get("inventory", {}).get("complete") else None
        sample = self._wait(complete_sample, "passive managed inventory incomplete")
        try:
            return sample["sessions"][sid]["handles"][handle.handle_id]
        except KeyError as error:
            raise BackendFailure("known_uncommitted", "STALE_HANDLE", "backend handle absent") from error

    def inventory(self):
        worker, supervisor = self._sample("worker"), self._sample("supervisor")
        inventory = worker.get("inventory")
        if inventory is None:
            totals, sessions = {}, {}
        else:
            require(inventory.get("complete"), "managed inventory busy/incomplete")
            totals, sessions = inventory["totals"], worker["sessions"]
        category = worker.get("host_budget", {}).get("categories", {}).get("remote_tensor_output", {})
        worker_response = sum(category.get(key, 0) for key in
                              ("pending_bytes", "owned_storage_bytes", "quota_reserved_bytes"))
        supervisor_response = supervisor["response_charge"]
        backings = totals.get("physical_storages", 0)
        return dict(owners=len(sessions), handles=sum(len(row["handles"]) for row in sessions.values()),
                    backings=backings, unique_backing_count=backings,
                    unique_backing_bytes=totals.get("physical_bytes", 0),
                    resident_bytes=totals.get("resident_bytes", 0), parked_bytes=totals.get("parked_bytes", 0),
                    pending_response_bytes=worker_response + supervisor_response,
                    worker_response_charge=worker_response, supervisor_response_charge=supervisor_response,
                    authority_tombstones=worker.get("authority_tombstones", 0),
                    staging_copy_bytes=None, movement_copy_bytes=None, snapshot_copy_bytes=None,
                    persistent_inventory=inventory, region_cache=worker.get("region_cache"),
                    worker_pid=worker["pid"], supervisor_pid=supervisor["pid"],
                    supervisor_generation=supervisor.get("generation"),
                    scope="production supervisor/private-worker CPU endpoint")

    def _close_request(self, owner):
        from djinn.core.remote_tensor_contract import SCHEMA, CLOSE_SCHEMA
        session = self.sessions[owner]
        return dict(schema=SCHEMA, close_schema=CLOSE_SCHEMA, op="close",
                    session_id=session.session_id, epoch=session.epoch, **session._credentials)

    def _independent_close(self, request):
        from djinn.core.remote_tensor_contract import validate_close_outcome, response_max_bytes
        from djinn.core.secure_serializer import SecureSerializer
        from djinn.frontend.core.remote_tensor_rpc import _exchange
        self._event("close_submitted", session_id=request["session_id"])
        response, _, _ = _exchange(self.address, SecureSerializer.serialize_request(request), self.timeout,
                                    max_response=response_max_bytes(16 * 1024**2, "close"))
        validate_close_outcome(response, request, request["worker_epoch"])
        return {key: response[key] for key in ("status", "close_disposition", "close_identity")}

    def close_during_mutation(self, owner, handle, delta=1):
        session = self.sessions[owner]
        sid, sequence, start = session.session_id, session._sequence, time.monotonic_ns()
        close_request = self._close_request(owner)
        self._control("worker", dict(command="arm", kind="write", action="pause", session_id=sid))
        with ThreadPoolExecutor(2) as pool:
            operation = pool.submit(self.mutate, owner, [(handle, delta)])
            closer = None
            try:
                self._wait_event("worker", "write_paused", sid, start)
                closer = pool.submit(self._independent_close, close_request)
                self._wait_event("worker", "close_accepted", sid, start)
                sample = self._sample("worker")
                pre_release = dict(close_pending=not closer.done(),
                                   cleanup_terminal=sample["authority"][sid]["state"] == "cleaned",
                                   authority=sample["authority"][sid], inventory=self.inventory())
            finally:
                self._control("worker", dict(command="release", session_id=sid))
            try:
                operation.result(timeout=self.timeout)
                outcome = "success"
            except BackendFailure as failure:
                outcome = failure.category
            close_raw = closer.result(timeout=self.timeout)
        raw = self._raw_outcome(sid, sequence)
        events = self._events(start, sid)
        # The independent close already established cleanup. This ordinary
        # idempotent frontend close only disposes renewal/local wrappers.
        self.close(owner)
        return dict(events=events, pre_release=pre_release,
                    outcome=outcome, close_confirmed=close_raw["close_disposition"] == "cleaned",
                    raw_backend_outcome=raw, raw_close_outcome=close_raw, final_inventory=self.inventory())

    def delivery_during_close(self, owner, handle, *, abandon=False):
        session = self.sessions[owner]
        sid, sequence, start = session.session_id, session._sequence, time.monotonic_ns()
        close_request = self._close_request(owner)
        self._control("supervisor", dict(command="arm", kind="delivery",
                                         action="abandon" if abandon else "pause", session_id=sid))
        with ThreadPoolExecutor(2) as pool:
            operation = pool.submit(self.observe, owner, handle)
            closer = None
            try:
                custody = self._wait_event("supervisor", "response_custody_acquired", sid, start)
                closer = pool.submit(self._independent_close, close_request)
                self._wait_event("worker", "close_accepted", sid, start)
                # This managed route has detached delivery: exercise its real
                # close overlap, and observe charge after actual close proof.
                close_raw = closer.result(timeout=self.timeout)
                sample = self._sample("worker")
                pre_release = dict(close_pending=not closer.done(),
                                   cleanup_terminal=sample["authority"][sid]["state"] == "cleaned",
                                   inventory=self.inventory())
                require(pre_release["inventory"]["pending_response_bytes"] > 0,
                        "response custody disappeared during close")
                charge_after_close = pre_release["inventory"]["pending_response_bytes"]
            finally:
                self._control("supervisor", dict(command="release", session_id=sid))
            try:
                delivered = operation.result(timeout=self.timeout)
                outcome = "success"
            except BackendFailure as failure:
                if not abandon:
                    raise
                delivered, outcome = None, "delivery_abandoned"
                transport_error = dict(category=failure.category, code=failure.code, detail=failure.detail)
            close_raw = closer.result(timeout=self.timeout)
        terminal = self._wait_event("supervisor", "response_terminal", sid, start)
        require(bool(terminal["abandoned"]) == abandon, "actual response terminal mode differs")
        self._wait(lambda: self.inventory()["pending_response_bytes"] == 0, "response charge drain")
        events = self._events(start, sid)
        self.close(owner)
        report = dict(events=events, pre_release=pre_release, outcome=outcome,
                      close_confirmed=close_raw["close_disposition"] == "cleaned",
                      raw_backend_outcome=self._raw_outcome(sid, sequence), raw_close_outcome=close_raw,
                      response_charged_at_pause=custody["charged_bytes"],
                      response_charged_after_close_while_paused=charge_after_close,
                      response_charged_after=self.inventory()["pending_response_bytes"], delivered=delivered,
                      final_inventory=self.inventory())
        if abandon:
            report["raw_transport_error"] = transport_error
        return report

    def shutdown(self):
        for owner in list(self.sessions):
            if owner not in self.closed:
                try:
                    self.close(owner)
                except Exception:
                    # Failure remains in raw endpoint logs; process termination
                    # is run teardown, never reported as semantic final drain.
                    self.sessions[owner].dispose()
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
                # The production child starts its own session. Kill only the
                # exact child PID recorded by this run's control handshake.
                child = self._controls.get("worker", {}).get("pid")
                if child is not None:
                    try:
                        os.kill(child, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
        self._log.close()
