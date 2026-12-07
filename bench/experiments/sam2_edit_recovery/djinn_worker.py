"""Experiment-only SAM 2 worker on Djinn's guarded registered-transition path.

The authoritative predictor state is a Djinn continuation (manifest plus
payload), not a Python inference-state dictionary.  The test's JSON TCP server
feeds each request through the real Djinn state-program framing and dispatch on
an in-memory connection.  The opt-in handler is installed on this instance only.
This is not a new supported Djinn deployment profile or crash-durable service.
"""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
import hashlib
import json
import math
import threading
import time
from types import GeneratorType
import uuid
import weakref

import torch

from djinn.backend.runtime.host_memory import HostMemoryRejected

from djinn.core.continuation_bundle import (
    TensorRef, build_continuation, continuation_host_staging, materialize_continuation,
)
from djinn.core.secure_serializer import SecureSerializer
from djinn.core.transition_registry import TransitionRegistry, admit_transition, canonical_request_digest, validate_values
from djinn.server.completion_safe_launch import (
    GpuCompletionUnknown, completion_cleanup_allowed, mark_gpu_completion_unknown, quarantine_if_completion_unknown,
    run_completion_safe,
)
from djinn.server.gpu_reservation import GpuReservationRejected
from djinn.server.flow_control import FlowController
from djinn.server.gpu_serialization import gpu_execution_guard, gpu_guard_owned_by_current_task
from djinn.server.owned_thread import run_owned_thread, run_owned_thread_in
from djinn.server.persistent_state_store import (
    PersistentStateStore, StateTransitionCollision, StateVersionConflict,
)
from djinn.server.registered_transition import (
    MANIFEST_STATE_KEY, PAYLOAD_STATE_KEY, _state_tensor_to_bytes,
    execute_registered_transition, join_continuation, seed_continuation,
)
from djinn.server.resident_transition import ResidentContinuations, ResidentVersion
from djinn.server.server import DjinnServer
from djinn.server.session_manager import SessionManager, SessionState
from djinn.wire.transport.protocol import MessageType
from backbone_cache import BackboneCache, FEATURE_CACHE_MODES, FEATURE_REFERENCE
from frame_references import FRAME_REFERENCE, FrameReferences
from harness_support import InjectedFault
from predictor_generations import GenerationError, PredictorGenerations
from model_positions import PositionSchemaError, project_cached_positions
from native_worker import _move_backings
from terminal_replay import TerminalReplay
from sam_reply import REPLY_SCHEMA, SamReply


_CURRENT = ContextVar("sam2_djinn_transition_worker")
_DEVICE_PHASE = ContextVar("sam2_djinn_device_phase", default=None)
_REPLAY_ONLY = ContextVar("sam2_djinn_replay_only", default=False)


class Refusal(Exception):
    def __init__(self, code, message, **details):
        self.code = code
        self.details = details
        super().__init__(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _response_dict(value):
    return value.as_dict() if isinstance(value, SamReply) else json.loads(value)


def _pack(root, positions=None):
    """Project the observed, closed SAM state tree to metadata and tensor refs.

    Ordered mappings, integer keys, tuples, devices, tensor views and shared
    storage survive the round trip. Unknown Python objects fail closed. No video
    state is retained in the adapter after this projection.
    """
    tensors = {}
    omit = positions is not None and positions.omit_cached_positions
    if omit:
        root = project_cached_positions(root, positions, restore=False)

    def visit(value):
        if torch.is_tensor(value):
            if positions is not None:
                key = positions.names.get(id(value))
                if key is not None:
                    if omit:
                        raise PositionSchemaError("unexpected model position outside the SAM cache field")
                    return {"kind": "model_position", "scope": positions.scope, "name": key}
                if positions.aliases_grid(value):
                    raise PositionSchemaError("private tensor aliases model position storage")
            name = f"tensor_{len(tensors):06d}"
            tensors[name] = value
            return TensorRef(name)
        if isinstance(value, torch.device):
            return {"kind": "device", "value": str(value)}
        if isinstance(value, (dict, OrderedDict)):
            keys = list(value)
            if not all(type(k) in (str, int) for k in keys):
                raise TypeError("SAM state has an unsupported mapping key")
            return {"kind": "ordered" if isinstance(value, OrderedDict) else "dict",
                    "keys": keys, "values": [visit(value[k]) for k in keys]}
        if isinstance(value, tuple):
            return {"kind": "tuple", "values": [visit(v) for v in value]}
        if isinstance(value, list):
            return {"kind": "list", "values": [visit(v) for v in value]}
        if value is None or type(value) in (bool, int, float, str, bytes):
            return value
        raise TypeError(f"SAM state has unsupported value {type(value).__name__}")

    try:
        metadata = {"sam_state": visit(root)}
        if omit:
            metadata["sam_cached_positions_v1"] = positions.scope
        return tensors, metadata
    finally:
        # Break the recursive closure's reference to the full tensor table.
        del visit


def _unpack(metadata, positions=None):
    def visit(value):
        if torch.is_tensor(value) or value is None or type(value) in (bool, int, float, str, bytes):
            return value
        if not isinstance(value, dict):
            raise TypeError("invalid saved SAM state node")
        kind = value.get("kind")
        if kind == "model_position":
            if positions is None:
                raise ValueError("model position table unavailable")
            return positions.resolve(value["scope"], value["name"])
        if kind == "device":
            return torch.device(value["value"])
        if kind in ("dict", "ordered"):
            result = OrderedDict() if kind == "ordered" else {}
            for key, child in zip(value["keys"], value["values"], strict=True):
                result[key] = visit(child)
            return result
        if kind in ("tuple", "list"):
            values = [visit(v) for v in value["values"]]
            return tuple(values) if kind == "tuple" else values
        raise TypeError(f"unsupported SAM state node {kind!r}")
    if "sam_cached_positions_v1" in metadata:
        if positions is None or metadata["sam_cached_positions_v1"] != positions.scope:
            raise PositionSchemaError("SAM position generation unavailable")
        return project_cached_positions(visit(metadata["sam_state"]), positions, restore=True)
    return visit(metadata["sam_state"])


def _bind_resident_metadata(value, tensors):
    if isinstance(value, TensorRef):
        return tensors[value.name]
    if isinstance(value, dict):
        return {key: _bind_resident_metadata(child, tensors) for key, child in value.items()}
    if isinstance(value, list):
        return [_bind_resident_metadata(child, tensors) for child in value]
    return value


def _resident_bytes(tensors):
    unique = {}
    for value in tensors.values():
        if value.layout != torch.strided or value.is_quantized or value.device.type not in ("cpu", "cuda"):
            raise ValueError("resident continuation needs dense CPU or CUDA storage")
        storage = value.untyped_storage()
        pointer, size = storage.data_ptr(), storage.nbytes()
        if size:
            unique[storage._cdata] = (str(value.device), pointer, pointer + size)
    sizes = {"cpu": 0, "cuda": 0}
    prior_device, stop = None, 0
    for device, begin, end in sorted(unique.values()):
        if device == prior_device and begin < stop:
            raise ValueError("resident continuation has distinct overlapping storage handles")
        prior_device, stop = device, end
        sizes[torch.device(device).type] += end - begin
    return sizes


def _mask(hooks, frame, object_id, logits, phase):
    value = logits.detach()
    if value.ndim > 2:
        value = value.squeeze()
    if value.ndim != 2:
        raise ValueError("expected a single full-resolution 2-D logit mask")
    hooks.capture(frame, object_id, value, phase)
    mask = (value > 0).to(device="cpu", dtype=torch.uint8).contiguous()
    if value.device.type != "cpu":
        hooks.event("copy", {"stage": "mask_to_host", "bytes": mask.numel(),
                             "source": value.device.type, "destination": "cpu"})
    raw = mask.numpy().tobytes()
    hooks.event("copy", {"stage": "mask_bytes", "bytes": len(raw),
                         "source": "cpu", "destination": "cpu"})
    encoded = base64.b64encode(raw).decode("ascii")
    hooks.event("copy", {"stage": "mask_base64", "bytes": len(encoded),
                         "source": "cpu", "destination": "cpu"})
    return {"frame": int(frame), "object_id": int(object_id),
            "shape": list(mask.shape), "mask_b64": encoded}


def sam_transition(*, tensors, metadata, inputs):
    """Registered implementation: runs against a private restored snapshot."""
    worker, generation, hold, reply_limit, yield_track = _CURRENT.get()
    steps = _sam_transition(worker, generation, hold, reply_limit, metadata, inputs, yield_track)
    if yield_track is not None:
        return steps
    try:
        next(steps)
    except StopIteration as finished:
        return finished.value
    raise RuntimeError("ordinary SAM transitions cannot yield")


def _sam_transition(worker, generation, hold, reply_limit, metadata, inputs, yield_track):
    state = worker._restore_state(metadata, generation.positions, hold)
    payload = json.loads(inputs["payload_json"])
    revision = int(inputs["base_revision"]) + 1
    operation = inputs["operation"]
    if operation == "edit":
        if state["obj_ids"] and state["obj_ids"] != [payload["object_id"]]:
            raise Refusal("invalid_request", "the bounded study permits one object per session")
        frame, ids, logits = generation.predictor.add_new_points_or_box(
            state, payload["frame"], payload["object_id"],
            points=payload["points"], labels=payload["labels"],
            clear_old_points=payload["clear_old_points"])
        if len(ids) != 1 or int(ids[0]) != payload["object_id"]:
            raise ValueError("SAM returned an unexpected object set")
        displayed = _mask(worker.hooks, frame, ids[0], logits[0, 0], "edit_preview")
        # This gate is after actual candidate logits exist and before any CAS.
        worker.hooks.point("candidate")
        reply = {"status": "ok", "revision": revision, **displayed}
    elif operation == "track":
        if len(state["obj_ids"]) != 1:
            raise Refusal("invalid_request", "tracking requires one edited object")
        frames = []
        for frame, ids, logits in generation.predictor.propagate_in_video(
                state, start_frame_idx=payload["start_frame"]):
            if len(ids) != 1:
                raise ValueError("SAM returned an unexpected object set")
            frames.append(_mask(worker.hooks, frame, ids[0], logits[0, 0], "tracked"))
            if yield_track is not None and yield_track():
                yield
                # The pinned predictor normally builds the next frame's
                # backbone features immediately before its tracking decoder.
                # Fill its private cache with that same method, then give the
                # device back once more before the decoder uses the cache.
                next_frame = frame + 1
                if (worker.yield_frame_features and yield_track() and next_frame < state["num_frames"]
                        and next_frame not in state["output_dict_per_obj"][0]["cond_frame_outputs"]
                        and next_frame not in state["cached_features"]):
                    generation.predictor._get_image_feature(state, next_frame, 1)
                    yield
        reply = {"status": "ok", "revision": revision, "frames": frames}
    else:
        raise ValueError("unknown registered transition")
    if _DEVICE_PHASE.get() is None and worker.store.device.type == "cpu" and worker.device.type == "cuda":
        # The registered-transition fence follows the store device. SAM still
        # executes on CUDA when its committed checkpoint lives in host RAM.
        torch.cuda.current_stream(worker.device).synchronize()
    next_tensors, next_metadata = worker._project_state(state, generation.positions, hold)
    if worker.structured_replies:
        tracking = operation == "track"
        return {"tensors": next_tensors, "metadata": next_metadata,
                "outputs": {"revision": revision, "tracking": tracking,
                            "frames": frames if tracking else [displayed]}}
    response = canonical(reply)
    if len(response) > reply_limit:
        raise RuntimeError("serialized reply exceeded reserved budget")
    worker.hooks.event("copy", {"stage": "receipt_json", "bytes": len(response),
                                "source": "cpu", "destination": "cpu"})
    return {"tensors": next_tensors, "metadata": next_metadata,
            "outputs": {"reply_json": response}}


class _MemoryReader:
    def __init__(self, body):
        self.data = len(body).to_bytes(8, "big") + body
        self.offset = 0

    async def readexactly(self, size):
        end = self.offset + size
        if end > len(self.data):
            raise asyncio.IncompleteReadError(self.data[self.offset:], size)
        value = self.data[self.offset:end]
        self.offset = end
        return value


class _MemoryWriter:
    def __init__(self):
        self.data = bytearray()
        self.transport = self
        self.closed = False

    def write(self, data):
        self.data.extend(data)

    async def drain(self):
        pass

    def get_write_buffer_limits(self):
        return (256 * 1024, 1024 * 1024)

    def set_write_buffer_limits(self, **kwargs):
        pass

    def get_write_buffer_size(self):
        return 0

    def is_closing(self):
        return self.closed

    def close(self):
        self.closed = True

    def abort(self):
        self.closed = True


class _MeasuredStore(PersistentStateStore):
    """Observe the actual store copies, including copies made by failed CASes."""

    def __init__(self, *args, hooks, generations, session_lock, charge_cpu=False, **kwargs):
        self.session_lock = session_lock
        self.generations = generations
        self.hooks = hooks
        self.resident = None
        super().__init__(*args, **kwargs)
        self._resident_cpu_quota = (self._host_budget.quota_account(
            "sam-continuations", "sam_cpu_continuations") if charge_cpu else None)

    @contextmanager
    def _portable_source(self, session_id):
        if self.resident is not None:
            raise Refusal("portable_export_unsupported", "resident state supports guarded local placement")
        # Refuse immediately even while a position-bound edit is paused.
        self.generations.require_portable(session_id)
        with self.session_lock(session_id):
            # Open may have installed a lease while we waited for the lock.
            self.generations.require_portable(session_id)
            yield

    def export_session(self, session_id, epoch):
        with self._portable_source(session_id):
            return super().export_session(session_id, epoch)

    def commit_export(self, session_id, epoch, digest):
        with self._portable_source(session_id):
            receipt = super().commit_export(session_id, epoch, digest)
            if not receipt["replayed"]:
                self.generations.release(session_id)
            return receipt

    def release_session(self, session_id):
        released = super().release_session(session_id)
        self.generations.release(session_id)
        return released

    def committed_reply(self, session_id, transition_id):
        # Called after the successful CAS while its authority guard is still
        # held. Read the immutable bytes without logging a replay.
        with self._lock:
            return self._transition_receipts[session_id, transition_id]["outputs"]["reply_json"]

    def _copy_to_device(self, tensor):
        if self._resident_cpu_quota is None:
            result = super()._copy_to_device(tensor)
        else:
            size = tensor.numel() * tensor.element_size()
            self._resident_cpu_quota.reserve(size)
            try:
                result = super()._copy_to_device(tensor)
                # The storage wrapper lives as long as any tensor alias. A
                # CAS can replace the entry while a borrower still has it.
                weakref.finalize(result.untyped_storage(), self._resident_cpu_quota.release, size)
            except BaseException as error:
                if completion_cleanup_allowed(error):
                    self._resident_cpu_quota.release(size)
                raise
        self.hooks.event("copy", {"stage": "store_device_copy",
                         "bytes": int(result.numel()) * int(result.element_size()),
                         "source": tensor.device.type, "destination": result.device.type})
        return result


class DjinnWorker:
    def __init__(self, predictor, videos, *, incarnation, reply_budget, hooks,
                 device, offload_video_to_cpu, offload_state_to_cpu, positions=None, host_continuations=False,
                 terminal_reply_bytes=256 * 1024 * 1024, terminal_reply_entries=4096,
                 terminal_reply_window=60.0, host_budget=None, session_limit=None,
                 clock=time.monotonic, caller_owned_dispatch=False,
                 generation_factory=PredictorGenerations, compact_host_staging=False, yield_track=False,
                 yield_frame_features=False, frame_references=False, feature_cache_mode="inline",
                 resident_mode=None, direct_dispatch=False, structured_replies=False, resident_session_limit=1):
        if session_limit is not None and (type(session_limit) is not int or session_limit <= 0):
            raise ValueError("session limit must be a positive integer")
        self.generations = generation_factory(predictor, positions, device)
        self.videos = dict(videos)
        self.incarnation, self.reply_budget = incarnation, int(reply_budget)
        self.hooks, self.device = hooks, torch.device(device)
        self.offload_video = offload_video_to_cpu
        self.offload_state = offload_state_to_cpu
        self.terminal_replay = TerminalReplay(terminal_reply_bytes, terminal_reply_entries,
                                              terminal_reply_window, host_budget=host_budget, clock=clock)
        self.host_budget = host_budget
        self.compact_host_staging = compact_host_staging
        self.yield_track = yield_track
        self.yield_frame_features = yield_frame_features
        self.session_limit = session_limit
        self._clock = clock
        self._close_window = terminal_reply_window
        self._next_session = 0
        self._issued = {}
        self.manager = SessionManager(vmu=None, heartbeat_timeout_secs=None,
                                      monitor_interval_secs=3600)
        if resident_mode not in (None, "resident", "checkpoint"):
            raise ValueError("unknown SAM continuation residency mode")
        if resident_mode and (not caller_owned_dispatch or session_limit is None or host_budget is None
                              or not host_continuations or not compact_host_staging):
            raise ValueError("resident SAM requires bounded caller-owned phased execution")
        if type(resident_session_limit) is not int or not 1 <= resident_session_limit <= (session_limit or 1):
            raise ValueError("resident session limit must fit the worker's lifecycle limit")
        self.resident_mode = resident_mode
        self.resident = ResidentContinuations(self.manager) if resident_mode else None
        self._resident_open_lock = threading.Lock()
        self.resident_session_limit = resident_session_limit
        self.direct_dispatch = direct_dispatch
        if structured_replies and not (direct_dispatch and resident_mode):
            raise ValueError("structured SAM replies require resident trusted direct dispatch")
        self.structured_replies = structured_replies
        self.store = _MeasuredStore(device="cpu" if host_continuations else self.device, hooks=hooks, generations=self.generations,
                                    session_lock=self._lock_for, session_manager=self.manager,
                                    host_budget=host_budget, charge_cpu=host_continuations and host_budget is not None,
                                    max_receipt_bytes=256 * 1024 * 1024)
        self.store.resident = self.resident
        if frame_references and (not host_continuations or not caller_owned_dispatch or session_limit is None
                                 or self.device.type != "cuda" or not self.generations.single_slot):
            raise ValueError("frame references require bounded, caller-owned CUDA SAM with host continuations")
        if feature_cache_mode not in FEATURE_CACHE_MODES or (feature_cache_mode != "inline" and not frame_references):
            raise ValueError("backbone cache omission requires the qualified frame-reference path")
        self.frames = FrameReferences(self.device, self.manager, host_budget, hooks) if frame_references else None
        self.features = (None if feature_cache_mode == "inline" else
                         BackboneCache(self.manager, hooks, retain=feature_cache_mode == "resident"))
        self.registry = TransitionRegistry()
        self.spec = self.registry.register(
            name="sam2.two_frame.edit_or_track", implementation=sam_transition,
            input_schema={"operation": "str", "payload_json": "str",
                          "payload_digest": "str", "worker_incarnation": "str",
                          "session_epoch": "int", "base_revision": "int"},
            output_schema=REPLY_SCHEMA if structured_replies else {"reply_json": "bytes"},
            binds={"model": "SAM2.1-hiera-tiny-pinned-2b90b9f5"})
        self.sessions = {}  # only lifecycle, limits and Djinn state IDs, never SAM state
        self.locks = {}
        self.lock = threading.RLock()
        self.active = {}
        self.caller_owned_dispatch = caller_owned_dispatch
        self.loop = self.loop_thread = None
        if not caller_owned_dispatch:
            self.loop = asyncio.new_event_loop()
            self.loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True,
                                                name="sam2-djinn-dispatch")
            self.loop_thread.start()
        self.server = object.__new__(DjinnServer)
        self.server.node_id = incarnation
        self.server.flow_controller = FlowController()
        self.server._experimental_registered_dispatch = self._dispatch_registered

    @property
    def predictor(self):
        return self.generations.current.predictor

    @property
    def positions(self):
        return self.generations.current.positions

    def reload_predictor(self, load_generation):
        """Install the predictor and optional position bank returned by a trusted factory."""
        return self.generations.reload(load_generation)

    def generation_status(self):
        return self.generations.status()

    def _project_state(self, state, positions, hold, *, seed=False):
        if self.frames is None:
            return _pack(state, positions)
        state, reference = self.frames.pack(state, positions, hold, seed=seed)
        if self.features is not None:
            state, features = self.features.pack(state, positions, hold.lease.session_id)
        tensors, metadata = _pack(state, positions)
        metadata[FRAME_REFERENCE] = reference
        if self.features is not None:
            metadata[FEATURE_REFERENCE] = features
            if not tensors:
                # The initial state can have only descriptors once both the
                # frames and features are omitted. Bundles require a tensor.
                tensors["sam_empty_state"] = torch.empty(0, dtype=torch.uint8)
                metadata["sam_empty_state"] = TensorRef("sam_empty_state")
        return tensors, metadata

    def _restore_state(self, metadata, positions, hold):
        state = _unpack(metadata, positions)
        if self.frames is not None:
            state = self.frames.restore(state, metadata.get(FRAME_REFERENCE), positions, hold)
            if self.features is not None:
                if FEATURE_REFERENCE not in metadata:
                    raise PositionSchemaError("SAM backbone cache reference missing")
                return self.features.restore(state, metadata[FEATURE_REFERENCE], positions, hold.lease.session_id)
        elif FRAME_REFERENCE in metadata:
            raise PositionSchemaError("SAM frame reference store unavailable")
        if FEATURE_REFERENCE in metadata:
            raise PositionSchemaError("SAM backbone cache unavailable")
        return state

    def _expire_sessions_locked(self, now):
        if self.session_limit is None:
            return
        for sid, expiry in tuple(self._issued.items()):
            if expiry <= now and sid not in self.locks:
                del self._issued[sid]
        for sid, session in tuple(self.sessions.items()):
            if session.get("close_expiry", float("inf")) <= now and sid not in self.locks:
                del self.sessions[sid]

    def issue_session_id(self):
        """Reserve the lifecycle row, including space for an eventual close receipt."""
        if self.session_limit is None:
            raise ValueError("worker-issued IDs require a session limit")
        self.terminal_replay.expire()
        with self.lock:
            now = self._clock()
            self._expire_sessions_locked(now)
            if len(self._issued) + len(self.sessions) >= self.session_limit:
                raise Refusal("session_capacity", "session and close replay slots are full")
            self._next_session += 1
            sid = str(self._next_session)
            self._issued[sid] = now + self._close_window
            return sid

    @contextmanager
    def _lock_for(self, sid):
        with self.lock:
            self._expire_sessions_locked(self._clock())
            if self.session_limit is not None and sid not in self.sessions and sid not in self._issued:
                raise Refusal("unknown_session", "session ID was never issued or expired")
            slot = self.locks.setdefault(sid, [threading.Lock(), 0])
            slot[1] += 1
        try:
            with slot[0]:
                yield
        finally:
            with self.lock:
                slot[1] -= 1
                if not slot[1]:
                    del self.locks[sid]

    def handle(self, request):
        # Revocation must reach the manager while another thread is in a barrier.
        if request.get("op") == "revoke":
            return self._revoke(request)
        if self.caller_owned_dispatch:
            raise RuntimeError("use dispatch on the caller-owned device loop")
        future = asyncio.run_coroutine_threadsafe(self._framed_dispatch(request), self.loop)
        try:
            return future.result(timeout=300)
        except Exception as exc:
            self.hooks.event("dispatch_error", {"offer_id": request.get("offer_id"),
                                                "op": request.get("op"),
                                                "session_id": request.get("session_id"),
                                                "attempt": request.get("attempt"),
                                                "message": str(exc), "type": type(exc).__name__})
            # The coroutine may already have committed or may still be running.
            # The caller can resolve the outcome by retrying the original identity.
            return {"status": "error", "code": "outcome_unknown",
                    "message": str(exc) or "dispatch timed out"}

    async def _framed_dispatch(self, request):
        framed = dict(request, _experimental_registered_transition=True)
        body = SecureSerializer.serialize_request(framed)
        identity = {key: request.get(key) for key in ("session_id", "attempt", "op", "offer_id")}
        self.hooks.event("copy", {**identity,
                                  "stage": "dispatch_request_frame", "bytes": len(body) + 8,
                                  "source": "cpu", "destination": "cpu"})
        reader, writer = _MemoryReader(body), _MemoryWriter()
        await self.server._handle_message_type_protocol(
            reader, writer, int(MessageType.EXECUTE_STATE_PROGRAM), ("127.0.0.1", 41000))
        wire = bytes(writer.data)
        self.hooks.event("copy", {**identity,
                                  "stage": "dispatch_response_frame", "bytes": len(wire),
                                  "source": "cpu", "destination": "cpu"})
        if len(wire) < 9 or int.from_bytes(wire[1:9], "big") != len(wire) - 9:
            raise RuntimeError("incomplete Djinn worker dispatch frame")
        reply = SecureSerializer.deserialize_response(wire[9:])
        reply.pop("_request_id", None)
        return reply

    async def dispatch(self, request, *, run_device_phase=None, require_phase_completion=None,
                       yield_needed=None, replay_only=False):
        """Run the registered transition inside the caller's GPU reservation."""
        if not self.caller_owned_dispatch:
            raise RuntimeError("SAM dispatch requires a caller-owned device loop")
        if replay_only and (run_device_phase is not None or request.get("op") not in {"edit", "track"}):
            raise ValueError("SAM replay-only dispatch requires an edit or track receipt")
        deliver = self._dispatch_registered if self.direct_dispatch else self._framed_dispatch
        if run_device_phase is not None:
            if (request.get("op") not in {"edit", "track"} or not self.compact_host_staging
                    or self.store.device.type != "cpu" or gpu_guard_owned_by_current_task()
                    or not callable(require_phase_completion)):
                raise RuntimeError("SAM phase dispatch requires an unguarded CPU-backed mutation")
            token = _DEVICE_PHASE.set((run_device_phase, yield_needed, require_phase_completion))
            try:
                return await deliver(request)
            finally:
                _DEVICE_PHASE.reset(token)
        if not gpu_guard_owned_by_current_task():
            raise RuntimeError("caller-owned SAM dispatch requires its device guard")
        token = _REPLAY_ONLY.set(replay_only)
        try:
            return await deliver(request)
        finally:
            _REPLAY_ONLY.reset(token)

    def _fence_device(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _fence_publication(self):
        if self.caller_owned_dispatch:
            try:
                self._fence_device()
            except BaseException as error:
                mark_gpu_completion_unknown(error, owners=(self,))

    async def _dispatch_registered(self, request):
        if self.caller_owned_dispatch:
            if _DEVICE_PHASE.get() is not None:
                # This thread can wait for a GPU phase, whose launch needs a
                # separate worker even on loops with a one-thread executor.
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam-host") as executor:
                    reply, cancellation = await run_owned_thread_in(executor, self._handle_sync, request)
                if cancellation is not None:
                    raise cancellation
                return reply
            if not gpu_guard_owned_by_current_task():
                raise RuntimeError("caller-owned SAM dispatch requires its device guard")
            if _REPLAY_ONLY.get():
                reply, cancellation = await run_owned_thread(self._handle_sync, request)
                if cancellation is not None:
                    raise cancellation
                return reply
            return await run_completion_safe(
                lambda: self._handle_sync(request), self._fence_device,
                cuda_device=self.device if self.device.type == "cuda" else None)
        async with gpu_execution_guard(phase="sam2_registered_transition", timeout_seconds=300):
            task = asyncio.create_task(asyncio.to_thread(self._handle_sync, request))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError as cancellation:
                joined = asyncio.gather(task, return_exceptions=True)
                while not joined.done():
                    try:
                        await asyncio.shield(joined)
                    except asyncio.CancelledError:
                        pass
                joined.result()
                raise cancellation

    def _validate(self, request, *, mutable=True):
        if request.get("worker_incarnation") != self.incarnation:
            raise Refusal("stale_worker", "worker incarnation changed")
        sid, epoch = request.get("session_id"), request.get("session_epoch")
        if (not isinstance(sid, str) or not sid or len(sid) > 256
                or type(epoch) is not int or epoch < 1):
            raise Refusal("invalid_request", "session identity and epoch required")
        if mutable:
            attempt, base, payload = request.get("attempt"), request.get("base_revision"), request.get("payload")
            if (not isinstance(attempt, str) or not attempt or len(attempt) > 256
                    or type(base) is not int or base < 0
                    or type(payload) is not dict):
                raise Refusal("invalid_request", "attempt, base revision and payload are required")
            try:
                digest = hashlib.sha256(canonical(payload)).hexdigest()
            except (TypeError, ValueError) as exc:
                raise Refusal("invalid_request", str(exc)) from exc
            if request.get("payload_digest") != digest:
                raise Refusal("invalid_digest", "payload digest does not match the submitted bytes")
        return sid, epoch

    def _handle_sync(self, request):
        staging = []
        def reserve(size):
            staging.append(self.host_budget.reserve("sam-staging", "sam_continuation_staging", size))

        with continuation_host_staging(reserve) if self.host_budget is not None else nullcontext():
            return self._handle_scoped(request)

    def _handle_scoped(self, request):
        op, sid, attempt = request.get("op"), request.get("session_id"), request.get("attempt")
        with (self.hooks.scope(sid, attempt, op, request.get("offer_id")),
              self.generations.execution() if _DEVICE_PHASE.get() is None else nullcontext(),
              torch.inference_mode()):
            try:
                sid, epoch = self._validate(request, mutable=op in {"open", "edit", "track", "close"})
                if op not in {"open", "edit", "track", "observe", "close"}:
                    raise Refusal("invalid_request", "unknown operation")
                with self._lock_for(sid):
                    if op == "open":
                        with self._resident_open_lock if self.resident is not None else nullcontext():
                            return self._open(request, sid, epoch)
                    with self.lock:
                        session = self.sessions.get(sid)
                    if session is None:
                        raise Refusal("unknown_session", "session not found")
                    if session.get("close_expiry", float("inf")) <= self._clock():
                        raise Refusal("unknown_session", "session close record expired")
                    if epoch != session["epoch"]:
                        raise Refusal("stale_owner", "session epoch is stale")
                    if op == "close":
                        return self._close(request, sid, epoch, session)
                    if session["closed"]:
                        return self._replay_after_close(request, sid, epoch)
                    if op == "observe":
                        return self._observe(sid, epoch, session)
                    return self._mutate(request, sid, epoch, session)
            except Refusal as exc:
                self.hooks.event("refusal", {"code": exc.code, "message": str(exc), **exc.details})
                return {"status": "error", "code": exc.code, "message": str(exc), **exc.details}
            except (PositionSchemaError, GenerationError) as exc:
                code = "model_position_schema" if isinstance(exc, PositionSchemaError) else exc.code
                self.hooks.event("refusal", {"code": code, "message": str(exc)})
                return {"status": "error", "code": code, "message": str(exc)}
            except StateTransitionCollision as exc:
                self.hooks.event("refusal", {"code": "attempt_conflict", "message": str(exc)})
                return {"status": "error", "code": "attempt_conflict", "message": str(exc)}
            except StateVersionConflict as exc:
                self.hooks.event("refusal", {"code": "stale_revision", "message": str(exc)})
                return {"status": "error", "code": "stale_revision", "message": str(exc)}
            except HostMemoryRejected as exc:
                self.hooks.event("refusal", {"code": exc.code, "message": str(exc)})
                return {"status": "error", "code": exc.code, "message": str(exc)}
            except GpuReservationRejected as exc:
                return exc.response()
            except InjectedFault as exc:
                self.hooks.event("abort", {"message": str(exc)})
                return {"status": "error", "code": "execution_aborted", "message": str(exc)}
            except GpuCompletionUnknown:
                raise
            except Exception as exc:
                # Preserve the real failure in receipts; an unexpected exception
                # is never converted to a successful or recoverable answer.
                import traceback
                self.hooks.event("worker_exception", {"message": str(exc),
                                                       "type": type(exc).__name__,
                                                       "traceback": traceback.format_exc()})
                with self.lock:
                    session = self.sessions.get(sid)
                    stale = session is not None and request.get("session_epoch") != session["epoch"]
                return {"status": "error", "code": "stale_owner" if stale else "execution_aborted",
                        "message": str(exc)}

    def _hold(self, sid, epoch, attempt):
        hold = self.manager.admit_request(sid, epoch, attempt, time.monotonic() + 300,
                                          uses_vmu_arena=False)
        try:
            self.manager.grant_request_started(hold)
            with self.lock:
                self.active[(sid, attempt)] = hold
            self.hooks.event("request_hold", {"epoch": epoch})
            return hold
        except BaseException:
            self._release(sid, attempt, hold)
            raise

    def _release(self, sid, attempt, hold):
        with self.lock:
            if self.active.get((sid, attempt)) is hold:
                self.active.pop((sid, attempt), None)
        self.manager.release_request_hold(hold)

    def _open(self, request, sid, epoch):
        payload = request["payload"]
        required_scope = request.get("_required_generation")
        if "activation_ticket" in request and not required_scope:
            raise Refusal("activation_unavailable", "activation ticket must be resolved by the workflow service")
        with self.lock:
            prior = self.sessions.get(sid)
        identity = (epoch, request["attempt"], request["base_revision"], request["payload_digest"])
        if prior is not None:
            if prior.get("close_expiry", float("inf")) <= self._clock():
                raise Refusal("unknown_session", "session close record expired")
            if epoch != prior["epoch"]:
                raise Refusal("stale_owner", "session epoch is stale", session_epoch=prior["epoch"])
            if prior["closed"] and self.session_limit is not None:
                raise Refusal("session_closed", "session is closed")
            if required_scope is not None and prior["generation"] != required_scope:
                raise Refusal("activation_unavailable", "session is pinned to a different generation")
            self._bind_attempt(request, epoch, prior)
            if prior["open_identity"] == identity and not prior["closed"]:
                hold = self._hold(sid, epoch, request["attempt"])
                try:
                    with self.manager.request_publication_guard(hold):
                        self.hooks.event("replay", {"revision": 0})
                        return dict(prior["open_reply"])
                finally:
                    self._release(sid, request["attempt"], hold)
            raise Refusal("invalid_request", "session id already exists")
        if request["base_revision"] != 0 or set(payload) - {"video", "reply_budget"}:
            raise Refusal("invalid_request", "invalid open payload")
        with self.lock:
            if (self.resident is not None and
                    sum(not session["closed"] for session in self.sessions.values()) >= self.resident_session_limit):
                raise Refusal("session_capacity", "resident SAM session limit reached")
        video = payload.get("video")
        if video not in self.videos:
            raise Refusal("invalid_request", "unknown video")
        budget = payload.get("reply_budget", self.reply_budget)
        if type(budget) is not int or budget < 0:
            raise Refusal("invalid_request", "reply budget must be non-negative")
        # Under the per-session lock, any existing manager lease here belongs
        # to a first open whose cleanup failed before becoming visible.
        self._discard_unpublished_open(sid)
        hold = None
        published = False
        resident = None
        resident_seeded = False
        try:
            generation = (self.generations.pin_open(sid, required_scope=required_scope)
                          if required_scope is not None else self.generations.pin_open(sid))
        except GenerationError as exc:
            if required_scope is not None and exc.code == "generation_unavailable":
                raise Refusal("activation_unavailable", str(exc)) from exc
            raise
        try:
            hold = self._hold(sid, epoch, request["attempt"])
            with self.store.request_scope(hold):
                state = generation.predictor.init_state(self.videos[video],
                    offload_video_to_cpu=self.offload_video,
                    offload_state_to_cpu=self.offload_state)
                if state["num_frames"] != 2:
                    raise ValueError("the frozen protocol requires exactly two frames")
                height, width = int(state["video_height"]), int(state["video_width"])
                tensors, metadata = self._project_state(state, generation.positions, hold, seed=True)
                if self.resident is not None:
                    resident = self._resident_candidate(0, tensors, metadata)
                    state_ids = {"resident": f"sam2:{sid}:resident"}
                    self._fence_publication()
                else:
                    bundle = build_continuation(session_id=sid, continuation_id="sam2-state",
                                                tensors=tensors, metadata=metadata)
                    self.hooks.event("copy", {"stage": "open_build_payload", "bytes": len(bundle.payload),
                                              "source": "state_devices", "destination": "cpu"})
                    self._fence_publication()
                    state_ids, _ = seed_continuation(self.store, session_id=sid,
                                                      bundle=bundle, prefix=f"sam2:{sid}")
                with self.manager.request_publication_guard(hold):
                    if resident is not None:
                        self.resident.seed(sid, resident)
                        resident_seeded = True
                    reply = {"status": "ok", "revision": 0, "session_epoch": epoch}
                    session = {"epoch": epoch, "generation": generation.scope, "state_ids": state_ids, "budget": budget,
                               "spent": 0, "height": height, "width": width,
                               "open_identity": identity, "open_reply": reply,
                               "attempts": {(epoch, request["attempt"]):
                                            ("open", request["base_revision"], request["payload_digest"])},
                               "closed": False}
                    with self.lock:
                        self.sessions[sid] = session
                        if self.session_limit is not None:
                            del self._issued[sid]
                        published = True
            self.hooks.event("opened", {"revision": 0, "height": height, "width": width})
            self.hooks.event("commit", {"revision": 0})
            return dict(reply)
        finally:
            if completion_cleanup_allowed():
                if hold is not None:
                    self._release(sid, request["attempt"], hold)
                if not published:
                    if resident is not None and not resident_seeded:
                        resident.release_replaced()
                    self._discard_unpublished_open(sid)
            else:
                quarantine_if_completion_unknown(resident)

    def _discard_unpublished_open(self, sid):
        # The application lock excludes a second open. No request for this
        # session has been acknowledged, so a retry may reuse the same epoch.
        with self.manager.lock:
            lease = self.manager.sessions.get(sid)
        if lease is None:
            self.generations.release(sid)
            return
        self.manager.kill_session(sid, expected_epoch=lease.epoch)
        self._forget_cleaned_lease(sid, lease)
        self.generations.release(sid)

    def _forget_cleaned_lease(self, sid, lease):
        with self.manager.lock:
            if self.manager.sessions.get(sid) is not lease or lease.state != SessionState.CLEANED:
                raise RuntimeError("session cleanup did not finish")
            self.manager._close_coordinators.pop(id(lease), None)
            del self.manager.sessions[sid]

    def _transition_request(self, request, sid, epoch, session):
        base = request["base_revision"]
        states = session["state_ids"]
        versions = {value: base for value in states.values()}
        inputs = {"operation": request["op"], "payload_json": canonical(request["payload"]).decode(),
                  "payload_digest": request["payload_digest"], "worker_incarnation": self.incarnation,
                  "session_epoch": epoch, "base_revision": base}
        identity = f"{epoch}:{request['attempt']}"
        return {"session_id": sid, "continuation_id": "sam2-state",
                "transition_id": identity, "transition_digest": self.spec.digest,
                "schema_version": self.spec.schema_version,
                "continuation_states": states, "expected_versions": versions, "inputs": inputs}

    def _receipt_digest(self, req):
        return canonical_request_digest(session_id=req["session_id"],
            continuation_id=req["continuation_id"], transition_id=req["transition_id"],
            transition_digest=self.spec.digest, schema_version=self.spec.schema_version,
            continuation_states=req["continuation_states"], expected_versions=req["expected_versions"],
            inputs=req["inputs"], generators_consumed=self.spec.generators_consumed)

    def _current_revision(self, sid, session):
        if self.resident is not None:
            return self.resident.current(sid).version
        entries = [self.store._require(state_id, sid) for state_id in session["state_ids"].values()]
        versions = {int(entry.version) for entry in entries}
        if len(versions) != 1:
            raise RuntimeError("continuation state revisions diverged")
        return versions.pop()

    def _bind_attempt(self, request, epoch, session):
        """Bounded application tombstones retain even refused/aborted identities.

        Djinn's transition store retains committed receipts only. This table is
        application metadata, carries no predictor state, and makes a reused
        identity collide even when its original invocation did not commit.
        """
        key = (epoch, request["attempt"])
        binding = (request["op"], request["base_revision"], request["payload_digest"])
        with self.lock:
            if session["epoch"] != epoch:
                raise Refusal("stale_owner", "session epoch is stale")
            prior = session["attempts"].get(key)
            if prior is not None and prior != binding:
                raise Refusal("attempt_conflict", "attempt identity was reused with different input")
            if prior is None:
                if len(session["attempts"]) >= 1024:
                    # A valid terminal close must still release a full session.
                    # Its sole tombstone replaces this table after close commits.
                    if (request["op"] == "close" and request["payload"] == {}
                            and not session["closed"] and request["base_revision"] ==
                            self._current_revision(request["session_id"], session)):
                        return
                    raise Refusal("intent_budget_exhausted", "session attempt table is full",
                                  execution_started=False, committed=False)
                session["attempts"][key] = binding

    def _replay_after_close(self, request, sid, epoch):
        if request["op"] in {"edit", "track"}:
            receipt = self.terminal_replay.lookup((sid, epoch, request["attempt"]))
            if receipt is not None:
                if receipt.binding != (request["op"], request["base_revision"], request["payload_digest"]):
                    raise Refusal("attempt_conflict", "attempt identity was reused with different input")
                reply = _response_dict(receipt.reply)
                self.hooks.event("replay", {"revision": reply["revision"], "terminal": True})
                return reply
        raise Refusal("session_closed", "session is closed")

    @contextmanager
    def _mutation_publication(self, hold, terminal, sid, transition_id):
        phases = _DEVICE_PHASE.get()
        if phases is None:
            self._fence_publication()
        else:
            phases[2]()
        with self.manager.request_publication_guard(hold):
            yield
            # A successful CAS has installed its immutable store receipt.
            # Keep the terminal handle before close or revoke can run.
            reply = self.store.committed_reply(sid, transition_id)
            self.terminal_replay.commit(terminal, reply)

    def _replay_mutation(self, sid, transition_id, digest):
        if self.resident is not None:
            return self.resident.replay(sid, transition_id, digest)
        return self.store.replay_transition_receipt(session_id=sid, transition_id=transition_id,
                                                    transition_digest=digest)

    def _resident_checkpoint(self, backing):
        if backing.checkpoint is not None:
            return backing
        lease = self.host_budget.reserve("sam-resident", "resident_host_checkpoint", backing.cuda_bytes)
        try:
            origins = {}
            host, copied = _move_backings(backing.tensors, lambda t: "cpu" if t.is_cuda else None, origins)
            if copied != backing.cuda_bytes:
                raise RuntimeError("resident checkpoint byte accounting changed")
            self.hooks.event("copy", {"stage": "resident_checkpoint", "bytes": copied,
                                      "source": "cuda", "destination": "cpu"})
            return replace(backing, checkpoint=(host, origins), checkpoint_lease=lease)
        except BaseException:
            if not quarantine_if_completion_unknown(lease):
                lease.release()
            raise

    def _resident_candidate(self, revision, tensors, metadata):
        sizes = _resident_bytes(tensors)
        charge = self.host_budget.reserve("sam-resident", "resident_host_tensors", sizes["cpu"])
        candidate = ResidentVersion(revision, tensors, metadata, sizes["cuda"], sizes["cpu"], host_lease=charge)
        try:
            return self._resident_checkpoint(candidate) if self.resident_mode == "checkpoint" else candidate
        except BaseException:
            if not quarantine_if_completion_unknown(candidate):
                candidate.release_replaced()
            raise

    def _resident_private(self, snapshot, staging):
        if snapshot.tensors is None:
            raise Refusal("continuation_parked", "restore the committed resident backing before execution")
        if snapshot.cpu_bytes:
            staging.append(self.host_budget.reserve("sam-resident", "resident_private_cpu_clone", snapshot.cpu_bytes))
        tensors, copied = _move_backings(snapshot.tensors, lambda tensor: tensor.device)
        self.hooks.event("copy", {"stage": "resident_private_clone", "bytes": copied,
                                  "source": "state_devices", "destination": "state_devices"})
        return _bind_resident_metadata(snapshot.metadata, tensors)

    def _execute_resident(self, sid, hold, terminal, request, digest, run_phase, require_completion):
        admitted = admit_transition(self.registry, request)
        snapshot = self.resident.current(sid)
        revision = admitted.inputs["base_revision"]
        if snapshot.version != revision:
            raise StateVersionConflict("resident revision changed before execution")
        prepared = []
        staging = []
        reply_lease = None
        published = False

        def compute():
            self.manager.check_request_authority(hold)
            if self.resident.current(sid) is not snapshot:
                raise StateVersionConflict("resident snapshot changed before execution")
            result = admitted.spec.implementation(tensors=None, metadata=self._resident_private(snapshot, staging),
                                                  inputs=admitted.inputs)
            if isinstance(result, GeneratorType):
                result = yield from result
            candidate = self._resident_candidate(revision + 1, result["tensors"], result["metadata"])
            prepared.append(candidate)
            return result["outputs"]

        steps = compute()

        def advance():
            try:
                next(steps)
                return False, None
            except StopIteration as finished:
                return True, finished.value

        try:
            done, outputs = run_phase(advance)
            while not done:
                done, outputs = run_phase(advance)
            require_completion()
            validate_values(outputs, admitted.spec.output_schema, label="outputs")
            reply = SamReply.freeze(outputs) if self.structured_replies else outputs["reply_json"]
            size = reply.wire_bytes if self.structured_replies else len(reply)
            if size > terminal.charge:
                raise RuntimeError("resident reply exceeds its reservation")
            reply_lease = self.host_budget.reserve("sam-resident", "resident_live_replies", terminal.charge)
            candidate = prepared[0]
            result = {"continuation_version": candidate.version, "replayed": False,
                      "outputs": {"reply_json": reply}, "server_resource_receipt": {
                          "device_type": self.device.type, "resident_cuda_bytes": candidate.cuda_bytes,
                          "host_checkpoint": candidate.checkpoint is not None,
                          "tensor_count": len(candidate.tensors),
                      }}
            with self.manager.request_publication_guard(hold):
                self.resident.publish(sid, snapshot, candidate, request["transition_id"], digest, result,
                                      reply_lease, lambda install: self.terminal_replay.commit_and_publish(
                                          terminal, reply, install))
                published = True
            snapshot.release_replaced(candidate)
            self.hooks.event("resident_publication", {"session": sid, "attempt": hold.request_id,
                "epoch": hold.epoch, "version": candidate.version, "host_checkpoint": candidate.checkpoint is not None,
                "cuda_bytes": candidate.cuda_bytes, "cpu_bytes": candidate.cpu_bytes})
            return result
        finally:
            if completion_cleanup_allowed():
                steps.close()
                for charge in staging:
                    charge.release()
                if not published:
                    if reply_lease is not None:
                        reply_lease.release()
                    for candidate in prepared:
                        candidate.release_replaced()
            else:
                quarantine_if_completion_unknown((steps, prepared, snapshot, staging))

    def relocate_resident(self, sid, revision, *, restore):
        """One local placement action, invoked inside the admitting device owner."""
        if self.resident is None:
            return
        with self._lock_for(sid):
            with self.lock:
                epoch = self.sessions[sid]["epoch"]
            hold = self._hold(sid, epoch, f"placement-{uuid.uuid4().hex}")
            source = None
            staged = None
            committed = False
            try:
                source = self.resident.current(sid)
                if source.version != revision:
                    raise StateVersionConflict("resident placement revision changed")
                if restore:
                    if source.tensors is not None:
                        return
                    host, origins = source.checkpoint
                    tensors, copied = _move_backings(host, lambda tensor: origins.get(tensor.untyped_storage()._cdata))
                    if copied != source.cuda_bytes:
                        raise RuntimeError("resident restore byte accounting changed")
                    self.hooks.event("copy", {"stage": "resident_restore", "bytes": copied,
                                              "source": "cpu", "destination": "cuda"})
                    staged = replace(source, tensors=tensors)
                    if self.resident_mode == "resident":
                        staged = replace(staged, checkpoint=None, checkpoint_lease=None)
                else:
                    if source.tensors is None:
                        return
                    staged = replace(self._resident_checkpoint(source), tensors=None)
                self._fence_publication()
                with self.manager.request_publication_guard(hold):
                    self.resident.relocate(sid, source, staged)
                    committed = True
                source.release_replaced(staged)
            finally:
                if completion_cleanup_allowed():
                    if staged is not None and not committed:
                        staged.release_replaced(source)
                    self._release(sid, hold.request_id, hold)
                else:
                    quarantine_if_completion_unknown((staged, source, hold))

    def _mutate(self, request, sid, epoch, session):
        payload, op, attempt = request["payload"], request["op"], request["attempt"]
        replay_only = _REPLAY_ONLY.get()
        if not replay_only:
            self._bind_attempt(request, epoch, session)
        if op == "edit":
            if set(payload) != {"frame", "object_id", "points", "labels", "clear_old_points"}:
                raise Refusal("invalid_request", "edit payload has unexpected fields")
            frame, obj = payload["frame"], payload["object_id"]
            points, labels = payload["points"], payload["labels"]
            if (type(frame) is not int or not 0 <= frame < 2
                    or type(obj) is not int or not 0 <= obj <= 2**31 - 1
                    or payload["clear_old_points"] is not True
                    or not isinstance(points, list) or not points
                    or not isinstance(labels, list) or len(points) != len(labels)
                    or len(points) > 256):
                raise Refusal("invalid_request", "invalid point edit")
            for point, label in zip(points, labels):
                if (not isinstance(point, list) or len(point) != 2
                        or any(type(x) not in (int, float) for x in point)
                        or type(label) is not int or label not in (0, 1)):
                    raise Refusal("invalid_request", "invalid click coordinates or label")
        elif payload != {"start_frame": 0}:
            raise Refusal("invalid_request", "invalid propagation payload")
        trans = self._transition_request(request, sid, epoch, session)
        digest = self._receipt_digest(trans)
        committed = False
        reserved = False
        terminal = None
        hold = self._hold(sid, epoch, attempt)
        try:
            with self.store.request_scope(hold):
                # Receipt lookup and its right to answer are linearized against
                # epoch advancement, not merely checked before taking a hold.
                with self.manager.request_publication_guard(hold):
                    prior = self._replay_mutation(sid, trans["transition_id"], digest)
                    if prior is not None:
                        self.hooks.event("replay", {"revision": prior["continuation_version"]})
                        return _response_dict(prior["outputs"]["reply_json"])
                    if replay_only:
                        raise Refusal("replay_miss", "no committed receipt for this attempt")
                    if request["base_revision"] != self._current_revision(sid, session):
                        raise Refusal("stale_revision", "base revision is not current")
                pixels = session["height"] * session["width"]
                charge = (1 if op == "edit" else 2) * 4 * math.ceil(pixels / 3) + 4096
                if session["spent"] + charge > session["budget"]:
                    self.hooks.event("budget_refusal", {"needed": charge, "spent": session["spent"],
                        "budget": session["budget"], "execution_started": False, "state_committed": False})
                    raise Refusal("reply_budget_exhausted", "the immutable reply does not fit",
                        revision=request["base_revision"], execution_started=False, committed=False)
                terminal = self.terminal_replay.reserve(
                    (sid, epoch, attempt), (op, request["base_revision"], request["payload_digest"]), charge)
                if terminal is None:
                    raise Refusal("terminal_reply_budget_exhausted", "the replay window has no reply capacity",
                                  revision=request["base_revision"], execution_started=False, committed=False)
                session["spent"] += charge
                reserved = True
                self.hooks.event("budget_reserved", {"bytes": charge, "spent": session["spent"]})
                self.hooks.event("reservation", {"bytes": charge, "spent": session["spent"]})
                phases = _DEVICE_PHASE.get()
                run_device_phase = phases[0] if phases else None
                yield_needed = None
                if phases and self.yield_track and op == "track":
                    yield_needed = phases[1] if phases[1] is not None else lambda: True
                generation = self.generations.get(sid, session["generation"]) if run_device_phase is None else None
                token = _CURRENT.set((self, generation, hold, charge, None))
                try:
                    def compute_on_device(compute):
                        def bound_compute():
                            with (self.generations.execution(), torch.inference_mode(),
                                  self.hooks.scope(sid, attempt, op, request.get("offer_id"))):
                                self.manager.check_request_authority(hold)
                                generation = self.generations.get(sid, session["generation"])
                                device_token = _CURRENT.set((self, generation, hold, charge, yield_needed))
                                try:
                                    return compute()
                                finally:
                                    _CURRENT.reset(device_token)
                        return run_device_phase(bound_compute)

                    def record_copy(stage, size, source, destination):
                        self.hooks.event("copy", {"stage": stage, "bytes": int(size),
                            "source": source, "destination": destination})
                    self.hooks.event("execution_start", {"base_revision": request["base_revision"]})
                    if self.resident is not None:
                        if run_device_phase is None:
                            raise RuntimeError("resident mutations require the phased device owner")
                        result = self._execute_resident(sid, hold, terminal, trans, digest, compute_on_device, phases[2])
                    else:
                        result = execute_registered_transition(
                            store=self.store, registry=self.registry, request=trans,
                            publication_guard=lambda: self._mutation_publication(
                                hold, terminal, sid, trans["transition_id"]),
                            restore_recorded_devices=True,
                            compact_host_staging=self.compact_host_staging,
                            run_device_phase=compute_on_device if run_device_phase is not None else None,
                            cpu_only_phase_cleanup=run_device_phase is not None,
                            staging_observer=getattr(self.hooks, "staging_time", None),
                            copy_observer=record_copy if getattr(self.hooks, "enabled", True) else None)
                finally:
                    _CURRENT.reset(token)
            committed = True
            self.hooks.event("commit", {"revision": result["continuation_version"],
                                           "replayed": result["replayed"], "receipt_budget_bytes": charge,
                                           "resource_receipt": result["server_resource_receipt"]})
            return _response_dict(result["outputs"]["reply_json"])
        finally:
            if completion_cleanup_allowed():
                if terminal is not None:
                    self.terminal_replay.abort(terminal)
                self._release(sid, attempt, hold)
                if reserved and not committed:
                    # A callback failure after CAS must not refund a committed reply.
                    try:
                        committed = self._replay_mutation(sid, trans["transition_id"], digest) is not None
                    except Exception:
                        committed = False
                    if not committed:
                        session["spent"] -= charge

    def _observe(self, sid, epoch, session):
        attempt = f"observe-{uuid.uuid4().hex}"
        hold = self._hold(sid, epoch, attempt)
        staging = []
        state = metadata = None
        try:
            with self.store.request_scope(hold):
                revision = self._current_revision(sid, session)
                if self.resident is not None:
                    metadata = self._resident_private(self.resident.current(sid), staging)
                else:
                    state_ids = session["state_ids"]
                    versions = {value: revision for value in state_ids.values()}
                    with self.store.borrow_many_for_execution(session_id=sid, expected_versions=versions) as borrowed:
                        manifest = _state_tensor_to_bytes(borrowed[state_ids[MANIFEST_STATE_KEY]])
                        payload = _state_tensor_to_bytes(borrowed[state_ids[PAYLOAD_STATE_KEY]])
                        bundle = join_continuation(manifest, payload)
                        _, metadata = materialize_continuation(bundle, device=None)
                    self.hooks.event("copy", {"stage": "observe_snapshot", "bytes": len(payload),
                                              "source": self.store.device.type, "destination": "cpu"})
                generation = self.generations.get(sid, session["generation"])
                state = self._restore_state(metadata, generation.positions, hold)
                if not state["obj_ids"]:
                    raise Refusal("invalid_request", "no object has been edited", revision=revision)
                frames = []
                for frame, ids, logits in generation.predictor.propagate_in_video(state, start_frame_idx=0):
                    if len(ids) != 1:
                        raise ValueError("SAM returned an unexpected object set")
                    frames.append(_mask(self.hooks, frame, ids[0], logits[0, 0], "tracked"))
                self.manager.check_request_authority(hold)
                return {"status": "ok", "revision": revision, "frames": frames}
        finally:
            try:
                if staging and completion_cleanup_allowed():
                    self._fence_publication()
            finally:
                if completion_cleanup_allowed():
                    state = metadata = None
                    for charge in staging:
                        charge.release()
                    self._release(sid, attempt, hold)
                else:
                    quarantine_if_completion_unknown((state, metadata, staging, hold))

    def _close(self, request, sid, epoch, session):
        identity = (epoch, request["attempt"], request["base_revision"], request["payload_digest"])
        if session["closed"]:
            if identity == session["close_identity"]:
                self.hooks.event("replay", {"revision": session["close_reply"]["revision"]})
                return dict(session["close_reply"])
            if request["attempt"] == session["close_identity"][1]:
                raise Refusal("attempt_conflict", "attempt identity was reused with different input")
            raise Refusal("session_closed", "session is closed")
        self._bind_attempt(request, epoch, session)
        if request["payload"] != {}:
            raise Refusal("invalid_request", "close payload must be empty")
        revision = self._current_revision(sid, session)
        if request["base_revision"] != revision:
            raise Refusal("stale_revision", "base revision is not current")
        with self.manager.lock:
            lease = self.manager.sessions.get(sid)
        self.manager.kill_session(sid, expected_epoch=epoch)
        if self.session_limit is not None and lease is not None:
            self._forget_cleaned_lease(sid, lease)
        reply = {"status": "ok", "revision": revision}
        with self.lock:
            if self.session_limit is not None:
                session.clear()
                session.update(epoch=epoch, close_expiry=self._clock() + self._close_window)
            session.update(closed=True, close_identity=identity, close_reply=reply,
                attempts={(epoch, request["attempt"]):
                          ("close", request["base_revision"], request["payload_digest"])})
        self.hooks.event("closed", {"revision": revision})
        self.hooks.event("commit", {"revision": revision})
        return dict(reply)

    def _revoke(self, request):
        try:
            sid, epoch = self._validate(request, mutable=False)
            attempt = request.get("attempt")
            if not isinstance(attempt, str) or not attempt or len(attempt) > 256:
                raise Refusal("invalid_request", "attempt is required")
            with self.lock:
                session = self.sessions.get(sid)
                if session is None:
                    raise Refusal("unknown_session", "session not found")
                if session["epoch"] != epoch:
                    raise Refusal("stale_owner", "session epoch is stale")
                hold = self.active.get((sid, attempt))
                if hold is None:
                    raise Refusal("invalid_request", "the staged request has no live hold")
                self.manager.revoke_request_hold(hold, reason="injected_owner_revocation")
                new_epoch = epoch + 1
                self.manager.accept_epoch(sid, new_epoch)
                session["epoch"] = new_epoch
                revision = self._current_revision(sid, session)
            self.hooks.event("authority_revoked", {"session_id": sid, "attempt": attempt, "op": "revoke",
                                                 "offer_id": request.get("offer_id"),
                                                 "old_epoch": epoch, "new_epoch": new_epoch,
                                                 "session_epoch": new_epoch, "revision": revision})
            return {"status": "ok", "session_epoch": new_epoch, "revision": revision}
        except Refusal as exc:
            identity = {key: request.get(key) for key in ("session_id", "attempt", "op", "offer_id")}
            self.hooks.event("refusal", {**identity, "code": exc.code, "message": str(exc)})
            return {"status": "error", "code": exc.code, "message": str(exc)}
