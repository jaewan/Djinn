"""Translation-only facade for the independent process-separated actor endpoint."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch

from ..actor_endpoint import receive_frame, send_frame
from ..contract import BackendFailure


class ActorAdapter:
    def __init__(self, device="cpu", work_dir=Path("."), timeout=10):
        self.timeout = timeout
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.authorities = {}
        self._closed = False
        status = self.work_dir / "actor_endpoint.json"
        if status.exists():
            raise ValueError(f"endpoint status already exists: {status}")
        self._log = (self.work_dir / "actor_endpoint.log").open("w")
        root = Path(__file__).resolve().parents[3]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "" if device == "cpu" else "0"
        env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
        self.process = subprocess.Popen(
            [sys.executable, "-m", "OSDI_Evaluation.actor_substitution.actor_endpoint",
             "--status", str(status.resolve()), "--device", device, "--timeout", str(timeout)],
            cwd=root, env=env, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 60
        try:
            while not status.exists():
                if self.process.poll() is not None:
                    raise RuntimeError(f"actor endpoint exited; see {self._log.name}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("actor endpoint startup")
                time.sleep(0.02)
            self.endpoint = json.loads(status.read_text())
            self.address = self.endpoint["host"], self.endpoint["port"]
            self.description = self._call("ping")
            if self.description["pid"] == os.getpid():
                raise RuntimeError("actor endpoint is not a separate process")
            self.evidence("start")
        except BaseException:
            self.process.terminate()
            self.process.wait(timeout=10)
            self._log.close()
            raise

    def _call(self, op, *, owner=None, payload=b"", **fields):
        request = dict(op=op, **fields)
        if owner is not None:
            request.update(owner=owner, authority=self.authorities.get(owner))
        try:
            with socket.create_connection(self.address, timeout=self.timeout) as connection:
                connection.settimeout(self.timeout)
                send_frame(connection, request, payload)
                response, body = receive_frame(connection)
        except (TimeoutError, socket.timeout) as error:
            raise BackendFailure("timeout", type(error).__name__, str(error)) from None
        except (EOFError, ConnectionError) as error:
            raise BackendFailure("unknown", type(error).__name__, str(error)) from None
        if not response["ok"]:
            raise BackendFailure(response["category"], response["code"], response.get("detail", ""))
        if op == "observe":
            # The receiver owns this independent CPU allocation after transport.
            return torch.frombuffer(body, dtype=torch.float32).reshape(response["result"]["shape"]).clone()
        return response["result"]

    def open(self, owner):
        self.authorities[owner] = self._call("open", owner=owner)

    def publish_shared(self, owner, value):
        if type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != torch.float32 or not value.is_contiguous():
            raise ValueError("publish_shared requires contiguous CPU float32 input")
        return tuple(self._call("publish_shared", owner=owner, shape=list(value.shape),
                                payload=value.detach().numpy().tobytes(order="C")))

    def attach(self, owner, capability):
        return self._call("attach", owner=owner, capability=capability)

    def private_clone(self, owner, handle):
        return self._call("private_clone", owner=owner, handle=handle)

    def view(self, owner, handle, kind, start=None, stop=None):
        return self._call("view", owner=owner, handle=handle, kind=kind, start=start, stop=stop)

    def mutate(self, owner, writes, *, fault=None):
        self._call("mutate", owner=owner, writes=list(writes), fault=fault)

    def observe(self, owner, handle):
        return self._call("observe", owner=owner, handle=handle)

    def metadata(self, owner, handle):
        return self._call("metadata", owner=owner, handle=handle)

    def park(self, owner):
        return self._call("park", owner=owner)

    def release(self, owner, handle):
        self._call("release", owner=owner, handle=handle)

    def close(self, owner):
        self._call("close", owner=owner)
        self.authorities.pop(owner, None)

    def inventory(self):
        value = self._call("inventory")
        # Public inventory uses a count; retain the backend's passive rows as
        # optional diagnostics without changing any backing ownership.
        value["backing_records"] = value["backings"]
        value["backings"] = value["unique_backing_count"]
        value["owners_with_handles"] = value["owners"]
        value["owners"] = value["sessions"]
        return value

    def evidence(self, stage="current"):
        worker = self._call("ping")
        driver = dict(pid=os.getpid(), executable=sys.executable,
                      python_version=sys.version.split()[0], torch_version=torch.__version__,
                      cuda_initialized=torch.cuda.is_initialized(),
                      environment={key: os.environ.get(key) for key in
                                   ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED")},
                      module_origins={name: getattr(module, "__file__", None)
                                      for name, module in sys.modules.copy().items()})
        report = dict(stage=stage, t_ns=time.monotonic_ns(), worker=worker, driver=driver,
                      independent_worker=not worker["imported_djinn_modules"])
        (self.work_dir / f"actor_provenance_{stage}.json").write_text(json.dumps(report, indent=2) + "\n")
        if worker["imported_djinn_modules"]:
            raise RuntimeError("independent actor worker imported Djinn implementation")
        return report

    def fault_evidence(self):
        return self._call("fault_evidence")

    def stale_mutation(self, owner, handle, expected_version, delta=1):
        try:
            self._call("mutate", owner=owner, writes=[(handle, delta)],
                       expected_versions={handle: expected_version})
            return dict(outcome="success", raw_backend_outcome="success")
        except BackendFailure as error:
            return dict(outcome=error.category, raw_backend_outcome=error.category,
                        code=error.code, detail=error.detail)

    def _poll(self, predicate, label):
        deadline = time.monotonic() + self.timeout
        while True:
            result = predicate()
            if result:
                return result
            if time.monotonic() >= deadline:
                raise BackendFailure("timeout", "ProbeTimeout", label)
            time.sleep(0.005)

    @staticmethod
    def _outcome(future):
        try:
            return "success", future.result(), dict(category="success", code=None)
        except BackendFailure as error:
            return error.category, None, dict(category=error.category, code=error.code, detail=error.detail)

    def _probe(self, owner, handle, *, delivery, delta=1, abandon=False):
        previous = self._call("events")
        after = previous[-1]["sequence"] if previous else 0
        hook = self._call("hook_install", owner=owner,
                          point="before_send" if delivery else "after_write", abandon=abandon)
        pool = ThreadPoolExecutor(max_workers=2)
        operation = pool.submit(self.observe, owner, handle) if delivery else pool.submit(
            self.mutate, owner, [(handle, delta)])
        close = None
        try:
            self._poll(lambda: self._call("hook_status", hook=hook)["paused"], "pause")
            at_pause = self.inventory()
            close = pool.submit(self.close, owner)
            self._poll(lambda: any(event["name"] == "close_submitted" for event in
                                   self._call("events", after=after)), "close submission")
            if delivery:
                self._poll(lambda: close.done(), "independent close")
            paused_inventory = self.inventory()
            events_before = self._call("events", after=after)
            cleanup = any(event["name"] == "cleanup_terminal" for event in events_before)
            pre_release = dict(close_pending=not close.done(), cleanup_terminal=cleanup,
                               inventory=paused_inventory)
            charge_after_close = (paused_inventory["pending_response_bytes"] if cleanup else None)
            self._call("hook_release", hook=hook)
            self._poll(lambda: operation.done() and close.done(), "terminal operations")
            outcome, value, raw = self._outcome(operation)
            close.result()
            self._poll(lambda: self.inventory()["pending_response_bytes"] == 0, "response drain")
            events = self._call("events", after=after)
            report = dict(events=events, pre_release=pre_release, outcome=outcome,
                          raw_backend_outcome=raw, close_confirmed=True,
                          inventory_at_pause=at_pause, final_inventory=self.inventory(),
                          endpoint_pid=self.description["pid"], driver_pid=os.getpid())
            if delivery:
                report.update(response_charged_at_pause=at_pause["pending_response_bytes"],
                              response_charged_after=report["final_inventory"]["pending_response_bytes"],
                              response_charged_after_close_while_paused=charge_after_close,
                              delivered=value)
            return report
        finally:
            # Release only the scalar test barrier, never backing or cleanup.
            try:
                self._call("hook_release", hook=hook)
            except (BackendFailure, OSError):
                pass
            pool.shutdown(wait=True)

    def close_during_mutation(self, owner, handle, delta=1):
        return self._probe(owner, handle, delivery=False, delta=delta)

    def delivery_during_close(self, owner, handle, *, abandon=False):
        return self._probe(owner, handle, delivery=True, abandon=abandon)

    def shutdown(self):
        if self._closed:
            return
        error = None
        try:
            for owner in list(self.authorities):
                try:
                    self.close(owner)
                except BackendFailure as caught:
                    error = caught
            self.evidence("final")
            self._call("shutdown")
            self.process.wait(timeout=self.timeout)
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait(timeout=self.timeout)
            self._log.close()
            self._closed = True
        if error is not None:
            raise error
