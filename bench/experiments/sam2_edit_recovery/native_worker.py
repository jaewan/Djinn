"""Native PyTorch baseline for the frozen, two-frame SAM 2 study.

Each session owns its SAM state and has a serial execution lock.  An edit or
track runs against a private copy of the state *containers*.  Pinned SAM 2
reads its existing tensors and creates new tensors for these operations; it
does not write into the shared input, cached-feature, or old-output tensors.
This is a scoped assumption about the pinned point-edit and tracking paths,
not a general-purpose transactional wrapper for arbitrary SAM operations.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, replace
import hashlib
import json
import sys
import threading

import torch

from predictor_generations import GenerationError, PredictorGenerations


def _digest(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _error(code, message, **extra):
    return {"status": "error", "code": code, "message": message, **extra}


def _copy_containers(root, tensor_map=None):
    """Copy mutable structure, preserve aliases and share pre-existing tensors.

    Count shallow Python container bytes with sys.getsizeof. The default shares
    tensor payloads. Parking supplies a mapper for moving selected backings.  SAM's tracking preflight mutates nested output
    dictionaries, hence copying only the top-level dictionary is insufficient.
    """
    seen = {}
    total = 0

    def clone(value):
        nonlocal total
        if torch.is_tensor(value) and tensor_map is None:
            return value
        ident = id(value)
        if ident in seen:
            return seen[ident]
        if torch.is_tensor(value):
            seen[ident] = tensor_map(value)
            return seen[ident]
        if isinstance(value, dict):
            result = OrderedDict() if isinstance(value, OrderedDict) else {}
            seen[ident] = result
            for key, item in value.items():
                result[key] = clone(item)
            total += sys.getsizeof(result)
            return result
        if isinstance(value, list):
            result = []
            seen[ident] = result
            result.extend(clone(item) for item in value)
            total += sys.getsizeof(result)
            return result
        if isinstance(value, tuple):
            result = tuple(clone(item) for item in value)
            seen[ident] = result
            total += sys.getsizeof(result)
            return result
        return value

    try:
        return clone(root), total
    finally:
        # A recursive closure otherwise owns its memo, and thus prior tensors,
        # until cyclic GC, even after the caller discards its staged snapshot.
        del clone


def _move_backings(state, destination, origins=None, host_copy=None):
    """Copy selected dense storages once, preserving tensor identity and view layout."""
    copies = {}
    backings = {}
    moved = 0

    def move(tensor):
        nonlocal moved
        device = destination(tensor)
        storage = tensor.untyped_storage()
        ident = storage._cdata
        if ident not in backings:
            start = storage.data_ptr()
            backings[ident] = (str(tensor.device), start, start + storage.nbytes(), device)
        elif backings[ident][3] != device:
            raise ValueError("one backing has conflicting parking destinations")
        if device is None:
            return tensor
        if tensor.layout != torch.strided or tensor.is_quantized:
            raise ValueError("parking requires a dense, unquantized tensor")
        copied = copies.get(ident)
        if copied is None:
            raw = torch.empty(0, device=tensor.device, dtype=torch.uint8).set_(
                storage, 0, (storage.nbytes(),), (1,))
            value = host_copy(raw) if host_copy is not None and torch.device(device).type == "cpu" else raw.to(device, copy=True)
            copied = value.untyped_storage()
            copies[ident] = copied
            moved += storage.nbytes()
        view = torch.empty(0, device=device, dtype=tensor.dtype).set_(
            copied, tensor.storage_offset(), tensor.size(), tensor.stride())
        if tensor.is_conj():
            view = view.conj()
        if tensor.is_neg():
            view = torch._neg_view(view)
        return view

    projected, _ = _copy_containers(state, move)
    # DLPack can wrap the interior of an allocation in a distinct StorageImpl.
    # Refuse a split before publishing the new snapshot or its restore map.
    last_device = None
    end_any = end_moved = 0
    for device, start, stop, target in sorted(backings.values(), key=lambda v: v[:3]):
        if start == stop:
            continue
        if device != last_device:
            last_device, end_any, end_moved = device, 0, 0
        if start < end_moved or (target is not None and start < end_any):
            raise ValueError("overlapping storage handles cannot be parked independently")
        end_any = max(end_any, stop)
        if target is not None:
            end_moved = max(end_moved, stop)
    if origins is not None:
        origins.update({storage._cdata: torch.device(backings[key][0]) for key, storage in copies.items()})
    return projected, moved


@dataclass(frozen=True)
class Receipt:
    op: str
    base_revision: int
    payload_digest: str
    # Serialized JSON is immutable, so a client cannot change a cached answer.
    response_json: str
    charge: int


@dataclass(frozen=True)
class Snapshot:
    state: object
    revision: int
    receipts: dict
    used: int
    closed: bool = False


class Session:
    def __init__(self, epoch, state, budget):
        self.epoch = epoch
        self.budget = budget
        self.execution_lock = threading.Lock()
        # Revocation does not acquire execution_lock: a staged request may be
        # paused while a new owner takes authority.
        self.authority_lock = threading.Lock()
        self.staged_attempt = None
        self.snapshot = Snapshot(state, 0, {}, 0)
        # Besides reply bytes, bound metadata for *all* valid offers, including
        # aborted and budget-refused attempts.  This table is protected by the
        # execution lock and separately bounded so failures cannot leak memory.
        self.intents = {}
        self.parked_devices = None


class NativeWorker:
    # Intent metadata and recoverable reply storage are separate bounded
    # resources.  The frozen byte budget continues to charge only replies.
    MAX_INTENTS = 1024

    def __init__(self, predictor, videos, *, incarnation, reply_budget, hooks,
                 device, offload_video_to_cpu, offload_state_to_cpu, positions=None,
                 generation_factory=PredictorGenerations):
        self.generations = generation_factory(predictor, positions, device)
        self.videos = dict(videos)
        self.incarnation = incarnation
        self.reply_budget = reply_budget
        self.hooks = hooks
        self.device = device
        self.offload_video_to_cpu = offload_video_to_cpu
        self.offload_state_to_cpu = offload_state_to_cpu
        self.sessions = {}
        self.sessions_lock = threading.Lock()

    @property
    def predictor(self):
        return self.generations.current.predictor

    def generation_status(self):
        return self.generations.status()

    def reload_predictor(self, factory):
        return self.generations.reload(factory)

    def park_session(self, sid, epoch, revision, *, discard_features=False):
        """Park private GPU backings, optionally discarding reconstructible features."""
        with self.sessions_lock:
            session = self.sessions[sid]
        with session.execution_lock, session.authority_lock, torch.inference_mode():
            snap = session.snapshot
            if session.epoch != epoch or snap.revision != revision or snap.closed:
                raise ValueError("park grant is stale")
            if session.parked_devices is not None:
                return 0
            state = dict(snap.state, cached_features={}) if discard_features else snap.state
            generation = self.generations.get(sid, session.scope, activate=False)
            # SAM's prior execution can have used another CUDA stream.
            if torch.device(self.device).type == "cuda":
                torch.cuda.synchronize(self.device)
            host_devices = {}
            def destination(t):
                if t.device.type != "cuda":
                    return None
                if generation.positions is not None:
                    if id(t) in generation.positions.names:
                        return None
                    if generation.positions.aliases_grid(t):
                        raise ValueError("unexpected private alias of a model grid")
                return torch.device("cpu")
            parked, moved = _move_backings(state, destination, host_devices)
            session.snapshot = replace(snap, state=parked)
            session.parked_devices = host_devices
            return moved

    def _restore(self, session):
        if session.parked_devices is not None:
            devices = session.parked_devices
            state, _ = _move_backings(session.snapshot.state,
                lambda t: devices.get(t.untyped_storage()._cdata))
            session.snapshot = replace(session.snapshot, state=state)
            session.parked_devices = None
        return session.snapshot

    def handle(self, request, *, replay_only=False):
        if not isinstance(request, dict):
            return _error("invalid_request", "request must be an object")
        op = request.get("op")
        if replay_only and op not in {"edit", "track"}:
            return _error("invalid_request", "SAM replay-only dispatch requires an edit or track receipt")
        sid = request.get("session_id")
        attempt = request.get("attempt", "observe")
        with self.hooks.scope(sid, attempt, op, request.get("offer_id")):
            try:
                if op == "revoke":
                    return self._handle(request, replay_only=replay_only)
                with self.generations.execution():
                    return self._handle(request, replay_only=replay_only)
            except GenerationError as exc:
                return _error(exc.code, str(exc))
            except Exception as exc:
                # In particular this catches the test-only injected faults.  No
                # staged state or reply is published on this path.
                self.hooks.event("abort", {"message": str(exc), "exception": type(exc).__name__})
                return _error("execution_aborted", str(exc), exception=type(exc).__name__)

    def _handle(self, request, *, replay_only=False):
        if request.get("worker_incarnation") != self.incarnation:
            return _error("stale_worker", "worker incarnation does not match")
        op = request.get("op")
        sid = request.get("session_id")
        epoch = request.get("session_epoch")
        if (not isinstance(sid, str) or not sid or len(sid) > 256 or
                type(epoch) is not int or epoch < 1):
            return _error("invalid_request", "invalid session identity")
        if op not in {"open", "edit", "track", "observe", "close", "revoke"}:
            return _error("invalid_request", "unsupported operation")
        if op in {"open", "edit", "track", "close"}:
            problem = self._validate_envelope(request)
            if problem:
                return problem
        if op == "open":
            return self._open(request)
        with self.sessions_lock:
            session = self.sessions.get(sid)
        if session is None:
            return _error("unknown_session", "session does not exist")
        if op == "revoke":
            return self._revoke(session, epoch, request.get("attempt"))
        with session.execution_lock:
            with session.authority_lock:
                if epoch != session.epoch:
                    return _error("stale_owner", "session epoch has been revoked", session_epoch=session.epoch)
            snapshot = session.snapshot
            if op in {"edit", "track", "close"}:
                if not replay_only:
                    conflict = self._bind_intent(session, request)
                    if conflict is not None:
                        return conflict
                replay = self._replay(snapshot, request)
                if replay is not None:
                    return replay
                if replay_only:
                    return _error("replay_miss", "no committed receipt for this attempt")
            if snapshot.closed:
                return _error("session_closed", "session is closed", revision=snapshot.revision)
            if op == "observe":
                return self._observe(session, snapshot, request)
            if request["base_revision"] != snapshot.revision:
                return _error("stale_revision", "base revision does not match", revision=snapshot.revision)
            if op == "close":
                return self._close(session, snapshot, request)
            return self._mutate(session, snapshot, request)

    @staticmethod
    def _validate_envelope(request):
        attempt = request.get("attempt")
        base = request.get("base_revision")
        payload = request.get("payload")
        if (not isinstance(attempt, str) or not attempt or len(attempt) > 256 or
                type(base) is not int or base < 0 or not isinstance(payload, dict)):
            return _error("invalid_request", "missing or invalid attempt, base revision, or payload")
        try:
            actual = _digest(payload)
        except (TypeError, ValueError):
            return _error("invalid_request", "payload is not canonical finite JSON")
        if request.get("payload_digest") != actual:
            return _error("invalid_digest", "payload digest does not match payload")
        return None

    def _replay(self, snapshot, request):
        key = (request["session_epoch"], request["attempt"])
        receipt = snapshot.receipts.get(key)
        if receipt is None:
            return None
        if (receipt.op != request["op"] or receipt.base_revision != request["base_revision"] or
                receipt.payload_digest != request["payload_digest"]):
            self.hooks.event("refusal", {"code": "attempt_conflict"})
            return _error("attempt_conflict", "attempt identity is bound to a different request")
        # Parsing a fresh response means neither caller nor transport can mutate
        # the authoritative cached reply.
        result = json.loads(receipt.response_json)
        self.hooks.event("copy", {"kind": "receipt_deserialization",
                                  "json_input_bytes": len(receipt.response_json)})
        self.hooks.event("replay", {"revision": result["revision"]})
        return result

    def _bind_intent(self, session, request):
        """Bind the first valid offer, whether or not execution later commits.

        Identical retries remain eligible after a refusal or abort.  A typed
        capacity refusal bounds even attempts that never have a reply receipt.
        The session execution lock must already be held, except during open
        before the newly created session is made visible.
        """
        key = (request["session_epoch"], request["attempt"])
        fingerprint = (request["op"], request["base_revision"], request["payload_digest"])
        bound = session.intents.get(key)
        if bound is not None:
            if bound != fingerprint:
                self.hooks.event("refusal", {"code": "attempt_conflict"})
                return _error("attempt_conflict", "attempt identity is bound to a different request")
            return None
        if len(session.intents) >= self.MAX_INTENTS:
            # A valid close is allowed to release a full session; it will bind
            # its identity and replace the table atomically at publication.
            # The execution lock excludes competing offers in this interval.
            if (request["op"] == "close" and request["payload"] == {} and
                    request["base_revision"] == session.snapshot.revision and
                    not session.snapshot.closed):
                return None
            self.hooks.event("refusal", {"code": "intent_budget_exhausted",
                                         "execution_started": False, "committed": False,
                                         "max_intents": self.MAX_INTENTS})
            return _error("intent_budget_exhausted", "session attempt table is full",
                          execution_started=False, committed=False)
        session.intents[key] = fingerprint
        self.hooks.event("intent_bound", {"intents": len(session.intents),
                                          "max_intents": self.MAX_INTENTS})
        return None

    @staticmethod
    def _receipt(request, response, charge=0):
        serialized = json.dumps(response, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return Receipt(request["op"], request["base_revision"], request["payload_digest"],
                       serialized, charge)

    def _open(self, request):
        payload = request["payload"]
        sid, epoch = request["session_id"], request["session_epoch"]
        required_scope = request.get("_required_generation")
        if "activation_ticket" in request and not required_scope:
            return _error("generation_unavailable", "activation ticket was not resolved")
        with self.sessions_lock:
            existing = self.sessions.get(sid)
            if existing is None:
                if set(payload) - {"video", "reply_budget"} or payload.get("video") not in self.videos:
                    return _error("invalid_request", "unknown video or open option")
                budget = payload.get("reply_budget", self.reply_budget)
                if type(budget) is not int or budget < 0 or request["base_revision"] != 0:
                    return _error("invalid_request", "invalid initial revision or reply budget")
                self.hooks.event("execution_start", {"operation": "open"})
                generation = (self.generations.pin_open(sid, required_scope=required_scope)
                              if required_scope is not None else self.generations.pin_open(sid))
                try:
                    state = generation.predictor.init_state(
                        self.videos[payload["video"]],
                        offload_video_to_cpu=self.offload_video_to_cpu,
                        offload_state_to_cpu=self.offload_state_to_cpu)
                    session = Session(epoch, state, budget)
                    session.scope = generation.scope
                    problem = self._bind_intent(session, request)
                    if problem is not None:
                        return problem
                    response = {"status": "ok", "revision": 0, "session_epoch": epoch}
                    receipt = self._receipt(request, response)
                    self._fence_publication()
                    session.snapshot = Snapshot(state, 0, {(epoch, request["attempt"]): receipt}, 0)
                    self.sessions[sid] = session
                finally:
                    if sid not in self.sessions:
                        self.generations.release(sid)
                self.hooks.event("commit", {"revision": 0, "operation": "open"})
                return response
        with existing.execution_lock:
            if required_scope is not None and existing.scope != required_scope:
                return _error("generation_unavailable", "session belongs to a different generation")
            with existing.authority_lock:
                if epoch != existing.epoch:
                    return _error("stale_owner", "session epoch has been revoked", session_epoch=existing.epoch)
            conflict = self._bind_intent(existing, request)
            if conflict is not None:
                return conflict
            result = self._replay(existing.snapshot, request)
            if result is not None:
                return result
            return _error("invalid_request", "session id already exists")

    def _revoke(self, session, epoch, attempt):
        with session.authority_lock:
            if epoch != session.epoch:
                return _error("stale_owner", "session epoch has been revoked", session_epoch=session.epoch)
            if not isinstance(attempt, str) or session.staged_attempt != attempt:
                return _error("invalid_request", "the named attempt is not staged")
            session.epoch += 1
            revision = session.snapshot.revision
            self.hooks.event("authority_revoked", {"session_epoch": session.epoch, "revision": revision})
            return {"status": "ok", "session_epoch": session.epoch, "revision": revision}

    def _close(self, session, snapshot, request):
        if request["payload"] != {}:
            return _error("invalid_request", "close payload must be empty")
        response = {"status": "ok", "revision": snapshot.revision}
        receipt = self._receipt(request, response)
        # Closing discards staged tensors and all mask receipts, but retains a
        # small tombstone to make retrying the close itself idempotent.
        new = Snapshot(None, snapshot.revision,
                       {(request["session_epoch"], request["attempt"]): receipt}, 0, True)
        with session.authority_lock:
            if request["session_epoch"] != session.epoch:
                return _error("stale_owner", "session epoch has been revoked", session_epoch=session.epoch)
            session.snapshot = new
            close_key = (request["session_epoch"], request["attempt"])
            # Keep only the close identity in the closed-session tombstone.
            session.intents = {close_key: (request["op"], request["base_revision"],
                                           request["payload_digest"])}
        session.parked_devices = None
        self.generations.release(request["session_id"])
        self.hooks.event("commit", {"revision": snapshot.revision, "operation": "close"})
        return response

    def _stage(self, state):
        staged, containers = _copy_containers(state)
        self.hooks.event("copy", {"kind": "state_staging", "container_bytes": containers,
                                  "tensor_payload_bytes": 0, "host_to_device_bytes": 0,
                                  "device_to_host_bytes": 0})
        return staged

    def _fence_publication(self):
        pass

    def _publish_mutation(self, session, snapshot, receipt):
        session.snapshot = snapshot

    def _mask(self, logits):
        # Unlike the harness's independent logit hash, the serving path sends
        # only the displayed uint8 mask.
        value = logits.detach().squeeze()
        if value.ndim != 2:
            raise ValueError("expected a single two-dimensional mask")
        mask = (value > 0).to(dtype=torch.uint8)
        device_to_host = mask.numel() if mask.device.type != "cpu" else 0
        cpu_mask = mask.to("cpu").contiguous()
        raw = cpu_mask.numpy().tobytes()
        encoded = base64.b64encode(raw)
        result = encoded.decode("ascii")
        self.hooks.event("copy", {"kind": "mask_encoding", "tensor_to_bytes": len(raw),
                                  "base64_bytes": len(encoded), "ascii_bytes": len(result),
                                  "device_to_host_bytes": device_to_host,
                                  "host_to_device_bytes": 0})
        return list(value.shape), result

    def _observe(self, session, snapshot, request):
        if not snapshot.state["obj_ids"]:
            return _error("invalid_request", "no object has been edited", revision=snapshot.revision)
        state = self._stage(self._restore(session).state)
        predictor = self.generations.get(request["session_id"], session.scope).predictor
        frames = self._track_outputs(predictor, state, phase="tracked")
        # The snapshot remains unchanged, even though SAM tracking mutates state.
        with session.authority_lock:
            if request["session_epoch"] != session.epoch:
                return _error("stale_owner", "session epoch has been revoked", session_epoch=session.epoch)
        return {"status": "ok", "revision": snapshot.revision, "frames": frames}

    def _track_outputs(self, predictor, state, phase):
        frames = []
        for frame, ids, values in predictor.propagate_in_video(state, start_frame_idx=0):
            if len(ids) != 1:
                raise ValueError("this bounded study permits exactly one object per session")
            obj = int(ids[0])
            logits = values[0, 0]
            self.hooks.capture(int(frame), obj, logits, phase)
            shape, mask_b64 = self._mask(logits)
            frames.append({"frame": int(frame), "object_id": obj,
                           "shape": shape, "mask_b64": mask_b64})
        return frames

    def _mutate(self, session, snapshot, request):
        op, payload = request["op"], request["payload"]
        state = snapshot.state
        if op == "edit":
            problem = self._validate_edit(state, payload)
            if problem is not None:
                return problem
            frame_count = 1
        else:
            if payload != {"start_frame": 0} or len(state["obj_ids"]) != 1:
                return _error("invalid_request", "tracking requires start frame 0 and one object")
            frame_count = state["num_frames"]
        height, width = state["video_height"], state["video_width"]
        charge = frame_count * (4 * ((height * width + 2) // 3)) + 4096
        if snapshot.used + charge > session.budget:
            self.hooks.event("refusal", {"code": "reply_budget_exhausted", "charge_bytes": charge,
                                         "used_bytes": snapshot.used, "budget_bytes": session.budget,
                                         "execution_started": False, "committed": False})
            return _error("reply_budget_exhausted", "insufficient recoverable reply capacity",
                          revision=snapshot.revision, execution_started=False, committed=False)
        self.hooks.event("reservation", {"charge_bytes": charge, "used_bytes": snapshot.used,
                                         "budget_bytes": session.budget})
        with session.authority_lock:
            if request["session_epoch"] != session.epoch:
                return _error("stale_owner", "session epoch has been revoked", session_epoch=session.epoch)
            session.staged_attempt = request["attempt"]
        try:
            return self._execute_mutation(session, self._restore(session), request, charge)
        finally:
            with session.authority_lock:
                session.staged_attempt = None

    def _execute_mutation(self, session, snapshot, request, charge):
        op, payload = request["op"], request["payload"]
        staged = self._stage(snapshot.state)
        self.hooks.event("execution_start", {"operation": op, "base_revision": snapshot.revision})
        revision = snapshot.revision + 1
        predictor = self.generations.get(request["session_id"], session.scope).predictor
        if op == "edit":
            frame, ids, values = predictor.add_new_points_or_box(
                staged, payload["frame"], payload["object_id"], points=payload["points"],
                labels=payload["labels"], clear_old_points=True)
            if list(ids) != [payload["object_id"]]:
                raise ValueError("unexpected object ids from predictor")
            logits = values[0, 0]
            self.hooks.capture(int(frame), int(ids[0]), logits, "edit_preview")
            shape, mask_b64 = self._mask(logits)
            response = {"status": "ok", "revision": revision, "frame": int(frame),
                        "object_id": int(ids[0]), "shape": shape, "mask_b64": mask_b64}
            self.hooks.point("candidate")
        else:
            response = {"status": "ok", "revision": revision,
                        "frames": self._track_outputs(predictor, staged, phase="tracked")}
        receipt = self._receipt(request, response, charge)
        if len(receipt.response_json) > charge:
            raise ValueError("serialized reply exceeded reserved budget")
        self.hooks.event("copy", {"kind": "receipt_serialization",
                                  "serialized_bytes": len(receipt.response_json)})
        receipts = snapshot.receipts.copy()
        receipts[(request["session_epoch"], request["attempt"])] = receipt
        self.hooks.event("copy", {"kind": "receipt_index_staging", "container_bytes": sys.getsizeof(receipts),
                                  "tensor_payload_bytes": 0})
        new = Snapshot(staged, revision, receipts, snapshot.used + charge)
        self._fence_publication()
        # One pointer swap publishes both state and immutable reply while the
        # authority lock prevents an old owner from winning after revocation.
        with session.authority_lock:
            if request["session_epoch"] != session.epoch:
                self.hooks.event("refusal", {"code": "stale_owner", "execution_started": True,
                                             "committed": False})
                return _error("stale_owner", "session epoch has been revoked", revision=snapshot.revision,
                              session_epoch=session.epoch, execution_started=True, committed=False)
            self._publish_mutation(session, new, receipt)
            session.staged_attempt = None
        self.hooks.event("commit", {"revision": revision, "operation": op, "charge_bytes": charge,
                                    "used_bytes": new.used, "execution_started": True, "committed": True})
        response = json.loads(receipt.response_json)
        self.hooks.event("copy", {"kind": "receipt_deserialization",
                                  "json_input_bytes": len(receipt.response_json)})
        return response

    @staticmethod
    def _validate_edit(state, payload):
        if set(payload) != {"frame", "object_id", "points", "labels", "clear_old_points"}:
            return _error("invalid_request", "edit payload has unexpected fields")
        frame, obj = payload["frame"], payload["object_id"]
        points, labels = payload["points"], payload["labels"]
        if (type(frame) is not int or not 0 <= frame < state["num_frames"] or
                type(obj) is not int or not 0 <= obj <= 2**31 - 1 or
                payload["clear_old_points"] is not True or
                not isinstance(points, list) or not points or not isinstance(labels, list) or
                len(points) != len(labels) or len(points) > 256):
            return _error("invalid_request", "invalid point edit")
        if state["obj_ids"] and state["obj_ids"] != [obj]:
            return _error("invalid_request", "the bounded study permits one object per session")
        for point, label in zip(points, labels):
            if (not isinstance(point, list) or len(point) != 2 or
                    any(type(x) not in (int, float) for x in point) or
                    type(label) is not int or label not in (0, 1)):
                return _error("invalid_request", "invalid click coordinates or label")
        return None
