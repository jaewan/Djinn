"""Trusted offline checkpoints for the bounded resident SAM experiment."""

from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from djinn.core.continuation_bundle import (
    TensorRef, _decode_metadata, build_continuation, continuation_host_staging, decode_continuation, encode_continuation,
    materialize_continuation,
)
from djinn.server.completion_safe_launch import completion_cleanup_allowed, quarantine_if_completion_unknown
from djinn.server.registered_transition import check_manifest_bounds
from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority
from experiments.sam_llama_placement.qualify import SAM_WORKSPACE
from frame_references import FRAME_BYTES, FRAME_REFERENCE
from backbone_cache import FEATURE_REFERENCE
from sam_reply import SamReply


SCHEMA = "djinn.sam.resident-restart.v1"
MAX_FILE = 128 * 1024**2
MAX_HEADER = 4 * 1024**2
FRAMES = "__checkpoint_frames"


def _plain_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _write(path, bundle):
    wire = encode_continuation(bundle)
    body = wire.pop("payload")
    header = _plain_json(wire)
    prefix = len(header).to_bytes(8, "big")
    size = len(prefix) + len(header) + len(body)
    if len(header) > MAX_HEADER or size > MAX_FILE:
        raise ValueError("resident restart checkpoint exceeds the offline bound")
    checksum = sha256()
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            for part in (prefix, header, body):
                stream.write(part)
                checksum.update(part)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink()
    return {"bytes": size, "sha256": checksum.hexdigest(), "revision": bundle.version}


def read(stream, expected_sha256, size):
    if not 8 < size <= MAX_FILE:
        raise ValueError("invalid resident restart checkpoint size")
    prefix = stream.read(8)
    header_size = int.from_bytes(prefix, "big")
    if not 0 < header_size <= MAX_HEADER or 8 + header_size > size:
        raise ValueError("invalid resident restart header")
    header = stream.read(header_size)
    payload = stream.read(size - 8 - header_size)
    if len(payload) != size - 8 - header_size or stream.read(1):
        raise ValueError("resident restart checkpoint length changed")
    checksum = sha256(prefix)
    checksum.update(header)
    checksum.update(payload)
    if checksum.hexdigest() != expected_sha256:
        raise ValueError("resident restart checkpoint digest mismatch")
    check_manifest_bounds(header)
    wire = json.loads(header)
    return decode_continuation(dict(wire, payload=payload))


def _model(adapter, generation):
    return {"weights": generation.weights.digest, "grids": adapter.slot._grid_image.digest,
            "transition": adapter.worker.spec.digest}


def _check_binding(adapter, info):
    if (info["schema"] != SCHEMA or info["source"] == adapter.worker.incarnation
            or type(info["epoch"]) is not int or info["epoch"] < 1):
        raise ValueError("resident restart source identity mismatch")
    expected = _model(adapter, adapter.slot.current)
    model = info["model"]
    if not isinstance(model, dict):
        raise ValueError("invalid resident restart model binding")
    if model != expected:
        mismatched = sorted(key for key in expected if expected[key] != model.get(key))
        raise ValueError("resident restart model binding mismatch: " + ", ".join(mismatched))
    if (type(info["spent"]) is not int or type(info["budget"]) is not int
            or not 0 <= info["spent"] <= info["budget"] or info["budget"] > adapter.worker.reply_budget):
        raise ValueError("resident restart reply budget mismatch")


def _archive(worker, sid, session, tensors, resources):
    archive = []
    for transition, entry in worker.resident.history(sid).items():
        epoch, attempt = transition.split(":", 1)
        op, base, digest = session["attempts"][int(epoch), attempt]
        reply = entry["outputs"]["reply_json"]
        size = reply.wire_bytes if isinstance(reply, SamReply) else len(reply)
        resources.enter_context(worker.host_budget.reserve("sam-restart", "archive_staging", 3 * size))
        body = _plain_json(reply.as_dict()) if isinstance(reply, SamReply) else reply
        name = f"__checkpoint_reply_{len(archive)}"
        tensors[name] = torch.frombuffer(bytearray(body), dtype=torch.uint8)
        archive.append({"epoch": int(epoch), "attempt": attempt, "operation": op, "revision": base,
                        "payload_digest": digest, "reply": TensorRef(name)})
    return archive


async def export_checkpoint(adapter, sid, revision, path):
    worker = adapter.worker
    identity = Authority(worker.incarnation, sid, adapter.epoch, revision, "export-restart")

    async def validate():
        await adapter._validate_session(sid, revision, adapter.scope(sid))

    def write():
        with worker._lock_for(sid), worker.generations.execution(), torch.inference_mode(), ExitStack() as resources:
            hold = worker._hold(sid, adapter.epoch, "export-restart")
            try:
                worker.manager.check_request_authority(hold)
                snapshot = worker.resident.current(sid)
                if snapshot.version != revision or snapshot.tensors is None:
                    raise ValueError("restart export requires the requested live revision")
                session = worker.sessions[sid]
                generation = adapter.slot.get(sid, session["generation"])
                reference = worker.frames._identity(hold, generation.positions)
                if snapshot.metadata[FRAME_REFERENCE] != reference:
                    raise ValueError("resident restart frame binding changed")
                with worker.frames.store.request_scope(hold), worker.frames.store.borrow_for_execution(
                        session_id=sid, state_id=reference["backing"]) as frames:
                    tensors = dict(snapshot.tensors, **{FRAMES: frames})
                    archived = _archive(worker, sid, session, tensors, resources)
                    metadata = dict(snapshot.metadata, restart={"schema": SCHEMA, "source": worker.incarnation,
                                    "epoch": hold.epoch, "model": _model(adapter, generation),
                                    "height": session["height"], "width": session["width"],
                                    "budget": session["budget"], "spent": session["spent"],
                                    "frames": TensorRef(FRAMES), "archive": archived})
                    with continuation_host_staging(lambda n: resources.enter_context(
                            worker.host_budget.reserve("sam-restart", "bundle_staging", n))):
                        bundle = build_continuation(session_id=sid, continuation_id="sam2-restart",
                                                    version=revision, tensors=tensors, metadata=metadata)
                    worker.manager.check_request_authority(hold)
                    return _write(path, bundle)
            finally:
                worker._release(sid, "export-restart", hold)

    async def execute():
        return ActionResult(await adapter.owner.fence(write, worker.device))

    async with adapter._sam_lock:
        return (await adapter.owner.run(Action("sam_restart_export", identity, validate, execute,
                                                 adapter.placement))).reply


async def import_checkpoint(adapter, sid, path, expected_sha256):
    worker = adapter.worker
    size = path.stat().st_size
    if not 8 < size <= MAX_FILE:
        raise ValueError("invalid resident restart checkpoint size")
    with worker.host_budget.reserve("sam-restart", "sealed_bundle", size), path.open("rb") as stream:
        bundle = read(stream, expected_sha256, size)
        if (bundle.session_id != sid or bundle.continuation_id != "sam2-restart"
                or type(bundle.version) is not int or not 0 <= bundle.version <= 1024):
            raise ValueError("resident restart continuation identity mismatch")
        metadata = _decode_metadata(bundle.metadata, {t["name"]: None for t in bundle.tensors}, "$")
        _check_binding(adapter, metadata["restart"])
        # Allocation uses both the materialized frame tensor and the canonical
        # frame store. The latter may be cloned during schema validation.
        cuda_growth = sum(t["nbytes"] for t in bundle.storages if t["device_class"] == "cuda") + 2 * FRAME_BYTES
        identity = Authority(worker.incarnation, sid, 0, bundle.version, "import-restart")

        async def validate():
            if not worker._issued or not adapter._is_issued(sid) or worker.sessions:
                raise ValueError("resident restart import requires a fresh worker")

        def restore():
            with worker._lock_for(sid), worker._resident_open_lock, worker.generations.execution(), torch.inference_mode():
                return _restore(adapter, sid, bundle)

        async def execute():
            return ActionResult(await adapter.owner.fence(restore, worker.device))

        async with adapter._sam_lock:
            result = (await adapter.owner.run(Action("sam_restart_import", identity, validate, execute, adapter.placement,
                                                      workspace=SAM_WORKSPACE, growth=cuda_growth))).reply
            adapter.epoch = result["epoch"]
            return result


def _restore(adapter, sid, bundle):
    worker = adapter.worker
    generation = adapter.slot.pin_open(sid)
    hold = None
    candidate = None
    seeded = published = False
    resources = ExitStack()
    try:
        with continuation_host_staging(lambda n: resources.enter_context(
                worker.host_budget.reserve("sam-restart", "rebuild_staging", n))):
            _, metadata = materialize_continuation(bundle, device=None)
        info = metadata.pop("restart")
        _check_binding(adapter, info)
        epoch = info["epoch"] + 1
        hold = worker._hold(sid, epoch, "import-restart")
        reference = worker.frames._identity(hold, generation.positions)
        if metadata[FRAME_REFERENCE]["session"] != sid:
            raise ValueError("resident restart frame session mismatch")
        metadata[FRAME_REFERENCE] = reference
        metadata[FEATURE_REFERENCE] = None
        metadata["sam_cached_positions_v1"] = generation.positions.scope
        with worker.frames.store.request_scope(hold):
            worker.frames.store.persist(session_id=sid, state_id=reference["backing"],
                                        tensor=info["frames"], expected_version=-1)
        state = worker._restore_state(metadata, generation.positions, hold)
        if (state["num_frames"], state["video_height"], state["video_width"]) != (2, info["height"], info["width"]):
            raise ValueError("resident restart video geometry mismatch")
        tensors, metadata = worker._project_state(state, generation.positions, hold)
        candidate = worker._resident_candidate(bundle.version, tensors, metadata)
        archive = _verify_archive(info["archive"], bundle.version, info["epoch"], worker.host_budget)
        worker._fence_publication()
        with worker.manager.request_publication_guard(hold), worker.lock:
            worker.resident.seed(sid, candidate)
            seeded = True
            worker.sessions[sid] = {"epoch": epoch, "generation": generation.scope, "closed": False,
                                    "state_ids": {"resident": f"sam2:{sid}:resident"}, "attempts": {},
                                    "height": info["height"], "width": info["width"],
                                    "budget": info["budget"], "spent": info["spent"],
                                    "open_identity": None}
            del worker._issued[sid]
            published = True
        return {"epoch": epoch, "revision": bundle.version, "source": info["source"], "archive": archive}
    finally:
        if completion_cleanup_allowed():
            resources.close()
            if hold is not None:
                worker._release(sid, "import-restart", hold)
            if not published:
                if candidate is not None and not seeded:
                    candidate.release_replaced()
                worker._discard_unpublished_open(sid)
        else:
            quarantine_if_completion_unknown((resources, candidate, generation, hold))


def _verify_archive(rows, revision, epoch, host_budget):
    expected = set(range(1, revision + 1))
    evidence = []
    attempts = set()
    for row in rows:
        key = (row["epoch"], row["attempt"])
        if (key in attempts or row["operation"] not in ("edit", "track") or not 1 <= row["epoch"] <= epoch
                or row["revision"] + 1 not in expected):
            raise ValueError("invalid resident restart reply archive")
        attempts.add(key)
        expected.remove(row["revision"] + 1)
        view = memoryview(row["reply"].numpy())
        with host_budget.reserve("sam-restart", "archive_validation", 2 * view.nbytes):
            reply = json.loads(view.tobytes())
            if reply["status"] != "ok" or reply["revision"] != row["revision"] + 1:
                raise ValueError("resident restart reply archive revision mismatch")
            del reply
        evidence.append(dict({key: val for key, val in row.items() if key != "reply"}, sha256=sha256(view).hexdigest()))
    if expected:
        raise ValueError("resident restart reply archive omits an acknowledged revision")
    return evidence
