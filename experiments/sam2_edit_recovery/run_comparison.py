"""Exercise the frozen recovery scenarios against fresh loopback workers.

Every offer is logged, including refusals and lost deliveries. The independent
auditor consumes these receipts, the saved delivered mask bytes, and the
in-worker logit/decoder event log. A scenario failure does not suppress later
scenarios or the other arm.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
import zlib

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
ALICE_INITIAL = PROTOCOL["users"]["alice"]["initial"]
ALICE_CORRECTION = PROTOCOL["users"]["alice"]["correction"]
BOB_INITIAL = PROTOCOL["users"]["bob"]["initial"]


def payload_digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


class Trial:
    def __init__(self, arm, number, args):
        self.arm, self.number, self.args = arm, number, args
        self.name = f"{arm}-{number}"
        self.out = args.out / self.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.offers = self.out / "offers.jsonl"
        self.events = self.out / "events.jsonl"
        self.server_log = self.out / "worker.log"
        self.ready = self.out / "ready.json"
        self.masks = args.out / "masks"
        self.masks.mkdir(parents=True, exist_ok=True)
        for path in (self.offers, self.events, self.ready, self.server_log):
            path.unlink(missing_ok=True)
        self.lock = threading.Lock()
        self.proc = None
        self.port = None
        self.incarnation = None

    def start(self):
        command = [sys.executable, "-B", str(HERE / "serve.py"), "--arm", self.arm,
                   "--inputs", str(self.args.inputs), "--events", str(self.events),
                   "--ready", str(self.ready), "--device", self.args.device,
                   "--assets", str(self.args.assets)]
        if self.arm == "djinn" and getattr(self.args, "host_continuations", False):
            command.append("--host-continuations")
        if getattr(self.args, "model_positions", False):
            command.append("--model-positions")
        if self.arm == "djinn" and getattr(self.args, "omit_model_positions", False):
            command.append("--omit-model-positions")
        if getattr(self.args, "inline_model_positions", False):
            command.append("--inline-model-positions")
        if getattr(self.args, "allocator_mib", None) is not None:
            command.extend(["--allocator-mib", str(self.args.allocator_mib)])
        if getattr(self.args, "benchmark", False):
            command.append("--benchmark")
        if self.args.offload_video_to_cpu:
            command.append("--offload-video-to-cpu")
        if self.args.offload_state_to_cpu:
            command.append("--offload-state-to-cpu")
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                    "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
        if self.args.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        with self.server_log.open("wb") as log:
            self.proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=log)
        deadline = time.monotonic() + 120
        while not self.ready.exists():
            if self.proc.poll() is not None:
                raise RuntimeError(f"worker exited {self.proc.returncode}: {self.server_log.read_text()[-5000:]}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"worker did not start: {self.server_log}")
            time.sleep(0.1)
        ready = json.loads(self.ready.read_text())
        self.port, self.incarnation = ready["port"], ready["worker_incarnation"]
        print(f"{self.name}: worker pid={ready['pid']} ready", flush=True)

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)

    def rpc(self, request):
        data = json.dumps(request, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        with socket.create_connection(("127.0.0.1", self.port), timeout=120) as connection:
            connection.settimeout(120)
            connection.sendall(data)
            with connection.makefile("rb") as stream:
                line = stream.readline(16 * 1024 * 1024)
        return json.loads(line) if line else None

    def envelope(self, op, session_id, attempt, base, payload, epoch=1, **extra):
        return {"op": op, "worker_incarnation": self.incarnation,
                "session_id": session_id, "session_epoch": epoch,
                "attempt": attempt, "base_revision": base, "payload": payload,
                "payload_digest": payload_digest(payload), **extra}

    def _save_mask(self, entry):
        if {"mask_file", "mask_bytes", "mask_sha256"}.intersection(entry):
            raise ValueError("wire response contains client-only mask receipt fields")
        if "mask_b64" not in entry:
            raise ValueError("missing mask bytes on wire")
        result = dict(entry)
        data = base64.b64decode(result.pop("mask_b64"), validate=True)
        shape = result.get("shape")
        if not isinstance(shape, list) or len(shape) != 2 or math.prod(shape) != len(data):
            raise ValueError(f"returned mask size does not match shape {shape}")
        if set(data) - {0, 1}:
            raise ValueError("returned mask is not uint8 binary")
        digest = hashlib.sha256(data).hexdigest()
        destination = self.masks / f"{digest}.bin.zlib"
        if not destination.exists():
            compressed = zlib.compress(data, level=9)
            with self.lock:
                if not destination.exists():
                    destination.write_bytes(compressed)
        result.update({"mask_sha256": digest, "mask_bytes": len(data),
                       "mask_file": str(destination.relative_to(self.args.out))})
        return result

    def _receipt(self, response, op):
        if response is None:
            return None
        if response.get("status") == "ok":
            if op == "edit":
                return self._save_mask(response)
            if op in {"track", "observe"}:
                frames = response.get("frames")
                if not isinstance(frames, list) or len(frames) != 2:
                    raise ValueError("expected two tracked frames on wire")
                return dict(response, frames=[self._save_mask(frame) for frame in frames])
        return response

    def record(self, value):
        with self.lock:
            with self.offers.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")

    def offer(self, scenario, label, request, expected=None):
        request = dict(request, offer_id=str(uuid.uuid4()))
        started = time.monotonic_ns()
        try:
            response = self.rpc(request)
            delivery = "received" if response is not None else "lost"
            receipt = self._receipt(response, request["op"])
            error = None
        except Exception as exc:
            response, receipt, delivery = None, None, "transport_error"
            error = f"{type(exc).__name__}: {exc}"
        self.record({"scenario": scenario, "label": label, "request": request,
                     "delivery": delivery, "response": receipt, "expected": expected,
                     "start_monotonic_ns": started, "end_monotonic_ns": time.monotonic_ns(),
                     "transport_error": error})
        print(f"{self.name}: {scenario}/{label}: {delivery} "
              f"{(receipt or {}).get('status', '')} {(receipt or {}).get('code', '')}", flush=True)
        return response

    def control(self, action, session_id, attempt, stage, fault_action=None):
        request = {"op": "__hook__", "action": action, "session_id": session_id,
                   "attempt": attempt, "stage": stage}
        if fault_action:
            request["fault_action"] = fault_action
        result = self.rpc(request)
        if not result or result.get("status") != "ok" or (action == "wait" and not result.get("reached")):
            raise RuntimeError(f"fault control failed: {request}, {result}")
        return result

    def wait_received(self, offer_id, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.events.exists():
                for line in self.events.read_text().splitlines():
                    event = json.loads(line)
                    if event.get("event") == "rpc_received" and event.get("offer_id") == offer_id:
                        return
            time.sleep(0.02)
        raise TimeoutError("second racing delivery did not reach the worker")

    def open(self, scenario, session, video="alice", budget=None):
        payload = {"video": video}
        if budget is not None:
            payload["reply_budget"] = budget
        return self.offer(scenario, "open", self.envelope("open", session, "open", 0, payload),
                          {"status": "ok", "revision": 0})

    def edit(self, scenario, label, session, attempt, base, payload, epoch=1, **extra):
        return self.offer(scenario, label, self.envelope("edit", session, attempt, base, payload, epoch, **extra))

    def track(self, scenario, label, session, attempt, base, epoch=1):
        return self.offer(scenario, label, self.envelope("track", session, attempt, base, {"start_frame": 0}, epoch))

    def observe(self, scenario, label, session, attempt, base, epoch=1):
        return self.offer(scenario, label, self.envelope("observe", session, attempt, base, {"start_frame": 0}, epoch))

    def close(self, scenario, session, base, epoch=1):
        return self.offer(scenario, "close", self.envelope("close", session, "close", base, {}, epoch))


def require_ok(response, label):
    if not response or response.get("status") != "ok":
        raise RuntimeError(f"{label} prerequisite failed: {response}")
    return response


def lost_reply(trial):
    case, a, b = "lost_reply", "lost-alice", "lost-bob"
    require_ok(trial.open(case, a), "open Alice")
    require_ok(trial.open(case, b, "bob"), "open Bob")
    require_ok(trial.edit(case, "alice_initial", a, "initial", 0, ALICE_INITIAL), "Alice initial")
    trial.edit(case, "alice_correction_dropped", a, "correction", 1, ALICE_CORRECTION, drop_reply=True)
    require_ok(trial.edit(case, "bob_edit", b, "initial", 0, BOB_INITIAL), "Bob edit")
    require_ok(trial.track(case, "bob_track", b, "track", 1), "Bob track")
    require_ok(trial.track(case, "bob_track_replay", b, "track", 1), "Bob track replay")
    require_ok(trial.edit(case, "alice_replay", a, "correction", 1, ALICE_CORRECTION), "Alice replay")
    require_ok(trial.offer(case, "alice_open_replay",
                           trial.envelope("open", a, "open", 0, {"video": "alice"})), "Alice open replay")
    require_ok(trial.track(case, "alice_track", a, "track", 2), "Alice track")
    trial.close(case, a, 3)
    trial.offer(case, "alice_close_replay", trial.envelope("close", a, "close", 3, {}))
    trial.close(case, b, 2)


def failure(trial, stage):
    case, session = f"failure_{stage}", f"failure-{stage}"
    require_ok(trial.open(case, session), "open")
    require_ok(trial.edit(case, "initial", session, "initial", 0, ALICE_INITIAL), "initial")
    trial.control("arm", session, "abort", stage, "abort")
    trial.edit(case, "aborted_correction", session, "abort", 1, ALICE_CORRECTION)
    changed = dict(ALICE_CORRECTION, points=[[200, 300], [276, 175]])
    trial.edit(case, "aborted_attempt_conflict", session, "abort", 1, changed)
    require_ok(trial.observe(case, "old_state", session, "observe_old", 1), "old observation")
    require_ok(trial.edit(case, "fresh_correction", session, "fresh", 1, ALICE_CORRECTION), "fresh correction")
    require_ok(trial.track(case, "fresh_track", session, "track", 2), "fresh tracking")
    trial.close(case, session, 3)


def race_and_new_intent(trial):
    case, session = "race_and_new_intent", "race-alice"
    require_ok(trial.open(case, session), "open")
    require_ok(trial.edit(case, "initial", session, "initial", 0, ALICE_INITIAL), "initial")
    trial.control("arm", session, "raced", "candidate", "pause")
    request = trial.envelope("edit", session, "raced", 1, ALICE_CORRECTION)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(trial.offer, case, "race_first", request)
        try:
            trial.control("wait", session, "raced", "candidate")
            # For this one offer supply a known offer ID so the barrier is not
            # released until the competing delivery actually reaches the server.
            second_id = str(uuid.uuid4())
            request2 = dict(request, offer_id=second_id)
            def second_offer():
                started = time.monotonic_ns()
                try:
                    response = trial.rpc(request2)
                    receipt = trial._receipt(response, request2["op"])
                    delivery, error = ("received" if response is not None else "lost"), None
                except Exception as exc:
                    response, receipt, delivery, error = None, None, "transport_error", repr(exc)
                trial.record({"scenario": case, "label": "race_second", "request": request2,
                              "delivery": delivery, "response": receipt, "expected": None,
                              "start_monotonic_ns": started, "end_monotonic_ns": time.monotonic_ns(),
                              "transport_error": error})
                return response
            second = pool.submit(second_offer)
            trial.wait_received(second_id)
        finally:
            trial.control("release", session, "raced", "candidate")
        require_ok(first.result(timeout=120), "first raced delivery")
        require_ok(second.result(timeout=120), "second raced delivery")
    changed = dict(ALICE_CORRECTION, points=[[200, 300], [276, 175]])
    trial.edit(case, "attempt_conflict", session, "raced", 1, changed)
    require_ok(trial.edit(case, "deliberate_second_edit", session, "new-intent", 2, ALICE_CORRECTION), "new intent")
    require_ok(trial.track(case, "double_track", session, "track", 3), "double track")
    trial.close(case, session, 4)


def aborted_identical_retry(trial):
    """Supplement: a transient pre-commit fault leaves identical retry eligible."""
    case, session = "aborted_identical_retry", "retry-alice"
    require_ok(trial.open(case, session), "open")
    require_ok(trial.edit(case, "initial", session, "initial", 0, ALICE_INITIAL), "initial")
    trial.control("arm", session, "retry", "post_prompt", "abort")
    trial.edit(case, "aborted", session, "retry", 1, ALICE_CORRECTION)
    require_ok(trial.edit(case, "same_attempt_retry", session, "retry", 1, ALICE_CORRECTION),
               "identical retry after abort")
    require_ok(trial.track(case, "retry_track", session, "track", 2), "retry track")
    trial.close(case, session, 3)


def stale_owner(trial):
    case, session = "stale_owner", "stale-alice"
    require_ok(trial.open(case, session), "open")
    require_ok(trial.edit(case, "initial", session, "initial", 0, ALICE_INITIAL), "initial")
    trial.control("arm", session, "staged", "candidate", "pause")
    with ThreadPoolExecutor(max_workers=1) as pool:
        staged = pool.submit(trial.edit, case, "staged_old_owner", session, "staged", 1, ALICE_CORRECTION)
        try:
            trial.control("wait", session, "staged", "candidate")
            revoke = trial.envelope("revoke", session, "staged", 1, {}, 1)
            require_ok(trial.offer(case, "revoke", revoke), "revoke")
        finally:
            trial.control("release", session, "staged", "candidate")
        staged.result(timeout=120)
    require_ok(trial.observe(case, "new_owner_old_state", session, "observe_owner", 1, 2), "new owner observation")
    require_ok(trial.edit(case, "new_owner_correction", session, "owner-fresh", 1, ALICE_CORRECTION, 2), "new owner edit")
    require_ok(trial.track(case, "new_owner_track", session, "track", 2, 2), "new owner track")
    trial.close(case, session, 3, 2)


def budget(trial):
    case, session = "reply_budget", "budget-alice"
    require_ok(trial.open(case, session, budget=1_000_000), "open")
    require_ok(trial.edit(case, "initial", session, "initial", 0, ALICE_INITIAL), "initial")
    trial.edit(case, "refused_correction", session, "no-capacity", 1, ALICE_CORRECTION)
    changed = dict(ALICE_CORRECTION, points=[[200, 300], [276, 175]])
    trial.edit(case, "refused_attempt_conflict", session, "no-capacity", 1, changed)
    require_ok(trial.edit(case, "initial_replay", session, "initial", 0, ALICE_INITIAL), "initial replay")
    require_ok(trial.observe(case, "after_refusal", session, "observe_refusal", 1), "state after refusal")
    trial.close(case, session, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-positions", action="store_true")
    parser.add_argument("--host-continuations", action="store_true")
    parser.add_argument("--omit-model-positions", action="store_true",
                        help="enable model-owned grids on both arms and Djinn schema omission")
    parser.add_argument("--assets", type=Path, default=REPO.parent / "Djinn_v4_integrated_data_plane/artifacts/asplos/sam2_assets")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--arms", nargs="+", choices=["native", "djinn"], default=["native", "djinn"])
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--offload-video-to-cpu", action="store_true")
    parser.add_argument("--offload-state-to-cpu", action="store_true")
    args = parser.parse_args()
    args.model_positions = args.model_positions or args.omit_model_positions
    args.inputs, args.out, args.assets = args.inputs.resolve(), args.out.resolve(), args.assets.resolve()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    trial_errors = []
    scenarios = [("lost_reply", lost_reply), ("failure_post_prompt", lambda t: failure(t, "post_prompt")),
                 ("failure_candidate", lambda t: failure(t, "candidate")),
                 ("race_and_new_intent", race_and_new_intent), ("aborted_identical_retry", aborted_identical_retry),
                 ("stale_owner", stale_owner),
                 ("reply_budget", budget)]
    for arm in args.arms:
        for number in range(1, args.repeat + 1):
            trial = Trial(arm, number, args)
            try:
                trial.start()
                for name, scenario in scenarios:
                    try:
                        scenario(trial)
                    except Exception as exc:
                        error = {"trial": trial.name, "scenario": name, "error": repr(exc),
                                 "traceback": traceback.format_exc()}
                        trial_errors.append(error)
                        trial.record({"scenario": name, "label": "scenario_exception", **error})
                        print(f"{trial.name}: {name}: FAILED {exc}", file=sys.stderr, flush=True)
            except Exception as exc:
                error = {"trial": trial.name, "scenario": "startup", "error": repr(exc),
                         "traceback": traceback.format_exc()}
                trial_errors.append(error)
                trial.record({"label": "scenario_exception", **error})
                print(f"{trial.name}: startup FAILED {exc}", file=sys.stderr, flush=True)
            finally:
                trial.stop()
    run_tag = "-".join(args.arms)
    (args.out / f"run_errors-{run_tag}.json").write_text(json.dumps(trial_errors, indent=2) + "\n")
    if trial_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
