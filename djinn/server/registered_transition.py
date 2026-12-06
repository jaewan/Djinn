"""Execute a registered typed transition over a stored continuation.

DDR-1 steps 3-4. This is the only part that touches the concurrency core, and it
touches it by *calling* it rather than changing it: admission resolves through
the registry, the snapshot comes from ``borrow_many_for_execution``, and
publication goes through ``compare_and_swap_many`` with the existing
transition-receipt deduplication. Guarantees 1, 2, 3, 6 and 8 are therefore
preserved because their implementation is unchanged.

Representation
--------------
A continuation occupies exactly **two** store states, whatever its internal
shape:

* ``__manifest__`` — the canonical header: the unique-storage table, the view
  table (dtype, shape, stride, storage offset per tensor), and the metadata;
* ``__payload__`` — every storage's bytes, concatenated in manifest order.

Both are 1-D contiguous ``uint8`` tensors. That matters twice over. The store
canonicalises every value it holds with ``clone().contiguous()``, which is
exactly why layout and alias identity are lost today — but a 1-D contiguous
``uint8`` buffer is *already* canonical, so the canonicalisation is a no-op and
the view topology is rebuilt above the store from the manifest. And because the
storage graph is described *inside* the manifest rather than by the set of
states, a transition may add, drop, or resize storages freely while the state
set stays fixed at two, so one ``compare_and_swap_many`` publishes the whole
continuation atomically.

An earlier revision gave each storage its own state. Measurement refuted it:
Emformer's RNN-T beam holds hypotheses whose predictor outputs are *views into
batched tensors*, so its unique-storage count varies from boundary to boundary
(124/125/126 over ten measured chunks) even though its tensor count, beam
length, and cache shapes are all stable. A per-storage representation would
therefore have required allocating a state inside the atomic commit, which
``compare_and_swap_many`` cannot do. Describing the graph in the manifest
removes the requirement instead of adding machinery to satisfy it.
"""

from __future__ import annotations

import hashlib
import json
import re
from time import thread_time_ns
from types import GeneratorType
from typing import Any, Callable, ContextManager, Mapping, Optional

import torch

from djinn.core.continuation_bundle import (
    charge_continuation_staging,
    ContinuationBundle,
    InvalidContinuationBundle,
    _canonical_header,
    _digest,
    _pinned_staging,
    _build_with_header,
    _rebuild,
    _stage_continuation,
    _validate_continuation,
    build_continuation,
    restore_continuation,
    validate_continuation,
)
from djinn.core.transition_registry import (
    TransitionRegistry,
    TransitionRegistryError,
    admit_transition,
    canonical_request_digest,
    validate_values,
)
from .completion_safe_launch import completion_cleanup_allowed
from .persistent_state_store import PersistentStateStore

# A decoder that parses before it bounds has no bound. json.loads on a deeply
# nested manifest dies in the parser rather than being refused, so the size and
# nesting depth are checked in one pass over the bytes first.
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_DEPTH = 64

# A complete JSON string, escapes included. Used to delete string *contents*
# wholesale so the depth scan never has to reason about quoting or escaping.
#
# Written as the "unrolled loop" idiom rather than the obvious
# `"(?:[^"\\]|\\.)*"`. They match the same language, but the alternation makes
# the engine take one step per character, which measured 1.360 ms on a 40 KB
# manifest -- slower than the byte loop it replaces. This form lets the engine
# scan character classes in bulk: 0.529 ms for the same input.
_MANIFEST_STRING = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*"', re.S)
# Everything that is not a bracket, for a C-speed strip before the depth loop.
_MANIFEST_NON_BRACKET = bytes(v for v in range(256) if v not in (0x7B, 0x5B, 0x7D, 0x5D))

MANIFEST_STATE_KEY = "__manifest__"
PAYLOAD_STATE_KEY = "__payload__"
CONTINUATION_STATE_KEYS = (MANIFEST_STATE_KEY, PAYLOAD_STATE_KEY)


class RegisteredTransitionError(ValueError):
    """A registered-transition request failed validation or execution."""


# --------------------------------------------------------------- split/join


def split_continuation(bundle: ContinuationBundle) -> tuple[bytes, bytes]:
    """Split a bundle into its manifest bytes and its concatenated payload."""
    manifest = _canonical_header(
        session_id=bundle.session_id,
        continuation_id=bundle.continuation_id,
        version=bundle.version,
        storages=bundle.storages,
        tensors=bundle.tensors,
        metadata=bundle.metadata,
        generators_consumed=bundle.generators_consumed,
        unknown=bundle.unknown,
        produced_by=bundle.produced_by,
    )
    return manifest, bundle.payload


def check_manifest_bounds(manifest: bytes) -> None:
    """Refuse an oversized or over-nested manifest *before* parsing it."""
    if not isinstance(manifest, (bytes, bytearray)):
        raise InvalidContinuationBundle("continuation manifest must be bytes")
    if len(manifest) > MAX_MANIFEST_BYTES:
        raise InvalidContinuationBundle(
            f"continuation manifest is {len(manifest)} bytes, over the "
            f"{MAX_MANIFEST_BYTES} limit"
        )
    # The byte-at-a-time version cost 1.235 ms on 40 KB -- five times what
    # json.loads costs on the same bytes, on a path whose whole purpose is to be
    # cheaper than parsing. Scanning structural bytes with a compiled pattern was
    # tried first and measured *slower* (1.357 ms): a JSON manifest is dense with
    # quotes, so it allocated a match object for thousands of them.
    #
    # What works is to stop reasoning about quoting per byte at all. Delete whole
    # JSON strings in C, so nothing that survives can be inside a string; then
    # strip to brackets alone, also in C; then run the depth loop over the few
    # hundred brackets that remain. Semantics are unchanged and
    # `tests/test_manifest_bounds_equivalence.py` holds this to the original
    # byte-at-a-time reference, including a planted-defect check proving that
    # corpus can still tell a broken scanner from a correct one.
    outside = _MANIFEST_STRING.sub(b"", manifest)
    # Any quote left over opens a string that never closes, so everything after
    # it is string content and contributes no depth -- exactly what the
    # byte-at-a-time scanner does when it ends with in_string set.
    unterminated = outside.find(0x22)
    if unterminated != -1:
        outside = outside[:unterminated]

    depth = 0
    for byte in outside.translate(None, _MANIFEST_NON_BRACKET):
        if byte in (0x7B, 0x5B):  # { [
            depth += 1
            if depth > MAX_MANIFEST_DEPTH:
                raise InvalidContinuationBundle(
                    f"continuation manifest nests deeper than {MAX_MANIFEST_DEPTH}"
                )
        else:  # } ]
            depth -= 1


def join_continuation(manifest: bytes, payload: bytes) -> ContinuationBundle:
    """Rebuild and validate a bundle from its manifest and payload bytes."""
    return _join_continuation(manifest, payload)


def _join_continuation(manifest, payload, *, borrowed_payload=False):
    check_manifest_bounds(manifest)
    try:
        fields = json.loads(manifest.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidContinuationBundle(
            f"continuation manifest is not valid JSON: {exc}"
        ) from exc
    if not isinstance(fields, dict):
        raise InvalidContinuationBundle("continuation manifest is not an object")
    try:
        bundle = ContinuationBundle(
            schema=fields["schema"],
            session_id=fields["session_id"],
            continuation_id=fields["continuation_id"],
            version=fields["version"],
            storages=tuple(dict(entry) for entry in fields["storages"]),
            tensors=tuple(dict(entry) for entry in fields["tensors"]),
            metadata=fields["metadata"],
            generators_consumed=tuple(fields.get("generators_consumed", ())),
            unknown=tuple(fields.get("unknown", ())),
            produced_by=fields.get("produced_by"),
            payload=payload,
            # `manifest` is byte-identical to the canonical header, and v2's
            # bundle digest covers the header alone.
            digest=_digest(manifest),
        )
    except KeyError as exc:
        raise InvalidContinuationBundle(f"continuation manifest is missing {exc}") from exc
    # Per-storage checksums recorded in the manifest are what detect a corrupted
    # or truncated payload here. Under v2 that is not merely the practical
    # mechanism but the only one: the recomputed whole-bundle digest covers the
    # manifest alone, so this `validate_continuation` call is what binds these
    # payload bytes to this manifest and must never become conditional.
    _validate_continuation(bundle, borrowed_payload=borrowed_payload)
    return bundle


def _bytes_to_state_tensor(blob: bytes, device: torch.device) -> torch.Tensor:
    """Bytes to a 1-D uint8 state value on the store's device.

    Staged through a pinned, reused host buffer rather than a fresh `bytearray`
    plus a pageable transfer: 1.146 -> 0.323 ms for 5.2 MB. The `bytearray` was
    not gratuitous -- `torch.frombuffer` requires a writable buffer -- but a
    reused pinned buffer satisfies that and gives a DMA-eligible source for the
    transfer at the same time. Falls back to the original path on CPU stores or
    when pinned memory is unavailable.
    """
    if not blob:
        return torch.empty(0, dtype=torch.uint8, device=device)
    if device.type == "cpu":
        charge_continuation_staging(len(blob))
        return torch.frombuffer(bytearray(blob), dtype=torch.uint8)
    staging = _pinned_staging(len(blob))
    if not staging.is_pinned():
        charge_continuation_staging(len(blob))
        return torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(device)
    # A direct memcpy into the pinned buffer. Deliberately not
    # `torch.frombuffer(blob, ...)`: that wraps immutable bytes in a tensor
    # PyTorch warns is writable-through, which is both noisy and a hazard if
    # anyone later writes to it. This is one copy, replacing the bytearray copy
    # rather than adding to it.
    memoryview(staging.numpy())[:] = blob
    return staging.to(device)


def _state_tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    if tensor.numel() == 0:
        return b""
    charge_continuation_staging(tensor.numel() * (1 + int(tensor.device.type != "cpu")))
    return memoryview(tensor.detach().to("cpu").contiguous().numpy()).tobytes()


def continuation_state_values(
    bundle: ContinuationBundle,
    *,
    device: torch.device | str = "cpu",
    manifest: Optional[bytes] = None,
) -> dict[str, torch.Tensor]:
    """The two store values a continuation occupies, whatever its inner shape.

    `manifest` lets a caller that already holds the canonical header pass it in
    rather than have `split_continuation` serialise identical bytes again. It is
    only ever the bytes `_build_with_header` just produced for this bundle.
    """
    device = torch.device(device)
    if manifest is None:
        manifest, payload = split_continuation(bundle)
    else:
        payload = bundle.payload
    return {
        MANIFEST_STATE_KEY: _bytes_to_state_tensor(manifest, device),
        PAYLOAD_STATE_KEY: _bytes_to_state_tensor(payload, device),
    }


def read_continuation(
    store: PersistentStateStore, *, session_id: str, state_ids: Mapping[str, str]
) -> ContinuationBundle:
    """Read a stored continuation without changing residency."""
    manifest = _state_tensor_to_bytes(
        store.read(state_id=state_ids[MANIFEST_STATE_KEY], session_id=session_id)
    )
    payload = _state_tensor_to_bytes(
        store.read(state_id=state_ids[PAYLOAD_STATE_KEY], session_id=session_id)
    )
    return join_continuation(manifest, payload)


def seed_continuation(
    store: PersistentStateStore,
    *,
    session_id: str,
    bundle: ContinuationBundle,
    prefix: str = "cont",
) -> tuple[dict[str, str], dict[str, int]]:
    """Persist a continuation's two states and return their ids and versions.

    Validates first. Without this the write path accepted state the read path
    would always refuse -- a bundle declaring `generators_consumed`, for
    instance, could be persisted and was only rejected on the first
    `join_continuation`. Safety was never at risk, since every read path
    validates and nothing could execute from it, but the store held state it
    could never use and the caller saw no error until execution. Refusing here
    costs one hash pass per *session*, not per boundary.
    """
    validate_continuation(bundle)
    values = continuation_state_values(bundle, device=store.device)
    state_ids: dict[str, str] = {}
    versions: dict[str, int] = {}
    for key, value in values.items():
        state_id = f"{prefix}::{key}"
        entry = store.persist(state_id=state_id, session_id=session_id, tensor=value)
        state_ids[key] = state_id
        versions[state_id] = entry.version
    return state_ids, versions


# --------------------------------------------------------------- execution


def execute_registered_transition(
    *,
    store: PersistentStateStore,
    registry: TransitionRegistry,
    request: Mapping[str, Any],
    publication_guard: Optional[Callable[[], ContextManager[Any]]] = None,
    restore_recorded_devices: bool = False,
    copy_observer: Optional[Callable[[str, int, str, str], None]] = None,
    staging_observer: Optional[Callable[[int], None]] = None,
    compact_host_staging: bool = False,
    run_device_phase: Optional[Callable] = None,
    cpu_only_phase_cleanup: bool = False,
) -> dict[str, Any]:
    """Admit, execute from one snapshot, and publish atomically.

    A trusted device-phase runner may advance a registered generator one step
    at a time. Only its final return value can become a continuation.
    """
    compact_host_staging = compact_host_staging and store.device.type == "cpu"
    if run_device_phase is not None and not compact_host_staging:
        raise ValueError("partitioned transitions require a dedicated CPU staging buffer")
    session_id = request.get("session_id")
    transition_id = request.get("transition_id")
    continuation_id = request.get("continuation_id")
    if not isinstance(session_id, str) or not session_id:
        raise RegisteredTransitionError("session_id is required")
    if not isinstance(transition_id, str) or not transition_id:
        raise RegisteredTransitionError("transition_id is required")
    if not isinstance(continuation_id, str) or not continuation_id:
        raise RegisteredTransitionError(
            "continuation_id is required: a request must name the continuation it "
            "targets so the stored bundle's identity can be checked against it"
        )

    # 1. Admission resolves and validates before any state is touched (INV-7).
    admitted = admit_transition(registry, request)
    spec = admitted.spec

    state_map = request.get("continuation_states")
    if not isinstance(state_map, Mapping) or set(state_map) != set(CONTINUATION_STATE_KEYS):
        raise RegisteredTransitionError(
            "continuation_states must name exactly the manifest and payload states"
        )
    expected_versions = request.get("expected_versions")
    if not isinstance(expected_versions, Mapping) or not expected_versions:
        raise RegisteredTransitionError("expected_versions is required")
    state_ids = {str(key): str(value) for key, value in state_map.items()}
    if set(expected_versions) != set(state_ids.values()):
        raise RegisteredTransitionError(
            "expected_versions must name exactly the continuation's states"
        )

    # 2. Replay only an identical *complete* submission. Keying on the
    # transition identity alone let a second request that differed only in its
    # inputs be answered with the first one's outcome (Section 9 blocker 1); the
    # digest below covers every field that can change the result, so a differing
    # request now collides instead of replaying.
    request_digest = canonical_request_digest(
        session_id=session_id,
        continuation_id=continuation_id,
        transition_id=transition_id,
        transition_digest=spec.digest,
        schema_version=spec.schema_version,
        continuation_states=state_ids,
        expected_versions={str(k): int(v) for k, v in expected_versions.items()},
        inputs=admitted.inputs,
        generators_consumed=spec.generators_consumed,
    )
    replay = store.replay_transition_receipt(
        session_id=session_id,
        transition_id=transition_id,
        transition_digest=request_digest,
    )
    if replay is not None:
        return replay

    # 3. One version-consistent snapshot across both continuation states.
    with store.borrow_many_for_execution(
        session_id=session_id, expected_versions=dict(expected_versions)
    ) as borrowed:
        staging_started = thread_time_ns() if staging_observer is not None else 0
        manifest = _state_tensor_to_bytes(borrowed[state_ids[MANIFEST_STATE_KEY]])
        borrowed_payload = borrowed[state_ids[PAYLOAD_STATE_KEY]]
        if compact_host_staging and (borrowed_payload.dtype != torch.uint8
                                     or borrowed_payload.ndim != 1 or not borrowed_payload.is_contiguous()
                                     or borrowed_payload.device.type != "cpu"):
            raise InvalidContinuationBundle("CPU continuation payload must be a contiguous byte vector")
        payload = (memoryview(borrowed_payload.detach().numpy()).toreadonly()
                   if compact_host_staging else _state_tensor_to_bytes(borrowed_payload))
        if copy_observer is not None:
            for key, value in ((MANIFEST_STATE_KEY, manifest), (PAYLOAD_STATE_KEY, payload)):
                source = borrowed[state_ids[key]].device.type
                if key != PAYLOAD_STATE_KEY or not compact_host_staging:
                    copy_observer("state_bytes", len(value), "cpu", "cpu")
                if source != "cpu":
                    copy_observer("state_to_host", len(value), source, "cpu")
        bundle = _join_continuation(manifest, payload, borrowed_payload=compact_host_staging)
        # The bundle carries its own declared identity; nothing previously
        # compared it to the request, so a continuation belonging to another
        # session executed happily under this one (Section 9 blocker 2).
        if bundle.session_id != session_id or bundle.continuation_id != continuation_id:
            raise RegisteredTransitionError(
                f"stored continuation declares session {bundle.session_id!r} / "
                f"continuation {bundle.continuation_id!r}, but the request claims "
                f"{session_id!r} / {continuation_id!r}"
            )
        # Restore into fresh buffers so the transition cannot write through a
        # borrowed value; the borrow contract is read-only (guarantee 3).
        # `join_continuation` validated this exact bundle on the line above, so
        # the private materialise path is used rather than hashing the payload a
        # second time; every other caller goes through restore_continuation.
        # DDR-2 D2-3: provenance is checked only when the caller asks. Absent,
        # behaviour is exactly as before and multi-transition sessions stay
        # legal -- a session may train and evaluate over one continuation. Asked
        # for against a continuation with NO recorded producer, it is refused,
        # because a caller that requested the guarantee must not silently get
        # nothing.
        expected_producer = request.get("expected_producer")
        if expected_producer is not None:
            if bundle.produced_by is None:
                raise RegisteredTransitionError(
                    "request set expected_producer but the stored continuation "
                    "records no producing transition (it was seeded, or predates "
                    "provenance); refusing rather than silently not checking")
            if bundle.produced_by != expected_producer:
                raise RegisteredTransitionError(
                    f"stored continuation was produced by transition "
                    f"{bundle.produced_by[:16]}... but the request requires "
                    f"{str(expected_producer)[:16]}...")

        borrowed_bytes = sum(
            int(t.numel()) * int(t.element_size()) for t in borrowed.values()
        )
        if staging_observer is not None:
            staging_observer(thread_time_ns() - staging_started)

        def compute():
            staging_started = thread_time_ns() if staging_observer is not None else 0
            device = None if restore_recorded_devices else store.device
            tensors, metadata = _rebuild(bundle, device, False, False,
                                         borrowed_host_payload=borrowed_payload if compact_host_staging else None)
            if copy_observer is not None:
                payload_bytes = len(bundle.payload)
                # _rebuild constructs a host bytearray and fills independent tensor
                # storages. On CUDA it also stages the entire payload to the device.
                if not compact_host_staging:
                    copy_observer("restore_host_bytearray", payload_bytes, "cpu", "cpu")
                storage_destinations = [
                    (entry["device_class"] if restore_recorded_devices else store.device.type,
                     int(entry["nbytes"])) for entry in bundle.storages
                ]
                if any(device != "cpu" and size for device, size in storage_destinations):
                    copy_observer("restore_device_staging", payload_bytes, "cpu", "cuda")
                for device in {device for device, _ in storage_destinations}:
                    copy_observer("restore_storage_fill", sum(size for dest, size in storage_destinations if dest == device), device, device)
            if staging_observer is not None:
                staging_observer(thread_time_ns() - staging_started)
            result = spec.implementation(tensors=tensors, metadata=metadata, inputs=admitted.inputs)
            if isinstance(result, GeneratorType) and run_device_phase is not None:
                if not cpu_only_phase_cleanup:
                    raise RegisteredTransitionError("yielding transitions require CPU-only generator cleanup")
                result = yield from result
            if store.device.type == "cuda":
                torch.cuda.current_stream(store.device).synchronize()
            if not isinstance(result, Mapping) or "tensors" not in result:
                raise RegisteredTransitionError(f"transition {spec.name!r} must return a mapping with a 'tensors' key")
            if run_device_phase is None:
                return result, None
            staging_started = thread_time_ns() if staging_observer is not None else 0
            staged = _stage_continuation(result["tensors"], dedicated=True)
            if staging_observer is not None:
                staging_observer(thread_time_ns() - staging_started)
            return {"outputs": result.get("outputs", {}), "metadata": result.get("metadata")}, staged

        steps = compute()

        def advance():
            try:
                next(steps)
            except StopIteration as finished:
                return True, finished.value
            return False, None

        try:
            complete, value = advance() if run_device_phase is None else run_device_phase(advance)
            while not complete:
                complete, value = run_device_phase(advance)
        except BaseException as error:
            if completion_cleanup_allowed(error):
                steps.close()
            raise
        result, staged = value

    outputs = result.get("outputs", {})
    validate_values(outputs, spec.output_schema, label="outputs")

    # The storage graph may change shape freely: it is described by the manifest,
    # not by the set of states, so the state set stays fixed at two.
    staging_started = thread_time_ns() if staging_observer is not None else 0
    next_bundle, next_manifest = _build_with_header(
        session_id=bundle.session_id,
        continuation_id=bundle.continuation_id,
        tensors=result.get("tensors"),
        metadata=result.get("metadata"),
        version=bundle.version + 1,
        produced_by=spec.digest,
        temporary_payload=compact_host_staging,
        staged=staged,
    )
    if copy_observer is not None:
        # Staging copies every unique storage to the host
        # staging buffer, then bytes(buffer) makes the immutable payload.
        for device in {entry["device_class"] for entry in next_bundle.storages}:
            copy_observer("build_staging", sum(int(entry["nbytes"]) for entry in next_bundle.storages if entry["device_class"] == device), device, "cpu")
        device_entries = [entry for entry in next_bundle.storages
                          if entry["device_class"] == "cuda" and entry["nbytes"]]
        if (len(device_entries) > 1 and all(
                device_entries[i]["offset"] + device_entries[i]["nbytes"] == device_entries[i + 1]["offset"]
                for i in range(len(device_entries) - 1))):
            copy_observer("build_device_concat", sum(int(entry["nbytes"]) for entry in device_entries), "cuda", "cuda")
        if not compact_host_staging:
            copy_observer("build_immutable_payload", len(next_bundle.payload), "cpu", "cpu")
    if compact_host_staging:
        next_values = {
            MANIFEST_STATE_KEY: _bytes_to_state_tensor(next_manifest, store.device),
            PAYLOAD_STATE_KEY: (torch.frombuffer(next_bundle.payload, dtype=torch.uint8)
                                if next_bundle.payload else torch.empty(0, dtype=torch.uint8, device=store.device)),
        }
    else:
        next_values = continuation_state_values(next_bundle, device=store.device, manifest=next_manifest)
    if copy_observer is not None:
        value_bytes = len(next_manifest) + (0 if compact_host_staging else len(next_bundle.payload))
        copy_observer("state_bytearray", value_bytes, "cpu", "cpu")
        if store.device.type != "cpu":
            copy_observer("state_to_store_device", value_bytes, "cpu", store.device.type)
    updates = {
        state_ids[key]: (int(expected_versions[state_ids[key]]), value)
        for key, value in next_values.items()
    }
    if staging_observer is not None:
        staging_observer(thread_time_ns() - staging_started)

    # 4. One atomic publication for the manifest and payload together.
    receipt = store.compare_and_swap_many(
        session_id=session_id,
        updates=updates,
        transition_id=transition_id,
        transition_digest=request_digest,
        publication_guard=publication_guard,
        preconditions={str(k): int(v) for k, v in expected_versions.items()},
        receipt_metadata={
            "transition_name": spec.name,
            # `transition_digest` is a core receipt field the store owns and now
            # carries the complete-request digest; the code identity is recorded
            # under its own key rather than colliding with it.
            "registered_transition_digest": spec.digest,
            "request_digest": request_digest,
            "transition_schema_version": spec.schema_version,
            "continuation_version": next_bundle.version,
            "continuation_digest": next_bundle.digest,
            "outputs": dict(outputs),
            "server_resource_receipt": {
                "device_type": store.device.type,
                "borrowed_state_bytes": borrowed_bytes,
                "charged_continuation_bytes": next_bundle.charged_bytes,
                "unique_storage_count": len(next_bundle.storages),
                "tensor_count": len(next_bundle.tensors),
                "complete_tensor_accounting": True,
            },
        },
    )
    return receipt
