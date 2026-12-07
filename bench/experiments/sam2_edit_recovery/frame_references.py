"""Placement of immutable normalized frames for the pinned two-frame SAM schema."""

import torch

from djinn.server.persistent_state_store import PersistentStateStore
from model_positions import PositionSchemaError, storage_span


FRAME_SHAPE = (2, 3, 1024, 1024)
FRAME_BYTES = 24 * 1024**2
FRAME_REFERENCE = "sam_normalized_frames_ref_v1"


def _reject_aliases(value, span, message="unexpected SAM tensor aliases normalized frames"):
    if torch.is_tensor(value):
        device, start, end = storage_span(value)
        other, low, high = span
        # Address ranges also catch aliases made through a distinct StorageImpl.
        if device == other and start < end and low < end and start < high:
            raise PositionSchemaError(message)
    elif isinstance(value, dict):
        for child in value.values():
            _reject_aliases(child, span, message)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _reject_aliases(child, span, message)


def _is_frame_view(image, view):
    return (torch.is_tensor(image) and image.dtype == view.dtype and image.device == view.device
            and image.untyped_storage()._cdata == view.untyped_storage()._cdata
            and image.storage_offset() == view.storage_offset()
            and image.shape == view.shape and image.stride() == view.stride()
            and not image.is_neg() and not image.is_conj())


def project_frames(state, frames, *, restore):
    """Remove or restore the frame tensor and the single allowed cached view."""
    if not isinstance(state, dict) or not isinstance(state.get("cached_features"), dict):
        raise PositionSchemaError("unsupported SAM cached image state")
    cache = state["cached_features"]
    if len(cache) > 1 or (restore and ("images" not in state or state["images"] is not None)):
        raise PositionSchemaError("invalid SAM frame reference state")

    projected = state.copy()
    projected["images"] = frames if restore else None
    projected["cached_features"] = next_cache = {}
    for frame, entry in cache.items():
        if type(frame) is not int or not 0 <= frame < len(frames) or type(entry) is not tuple or len(entry) != 2:
            raise PositionSchemaError("invalid cached image path")
        image, backbone = entry
        view = frames[frame].unsqueeze(0)
        if restore:
            if image is not None:
                raise PositionSchemaError("SAM frame reference contains an inline cached image")
        elif not _is_frame_view(image, view):
            raise PositionSchemaError("cached image is not the exact normalized frame view")
        next_cache[frame] = (view if restore else None, backbone)
    if not restore:
        _reject_aliases(projected, storage_span(frames))
    return projected


class FrameReferences:
    """The session's store owns the canonical frames. SAM only sees private copies."""

    def __init__(self, device, manager, host_budget, hooks):
        # Cold parks use the shared pageable budget. The mixed runner meters
        # predictor images and KV exchanges separately against its pinned cap.
        self.store = PersistentStateStore(device=device, session_manager=manager,
                                          host_budget=host_budget, pin_host_copies=False)
        self.hooks = hooks

    @staticmethod
    def _identity(hold, positions):
        if positions is None or not positions.omit_cached_positions:
            raise PositionSchemaError("frame references require a scoped SAM position bank")
        sid = hold.lease.session_id
        return {"session": sid, "scope": positions.scope, "backing": f"sam-frames:{sid}"}

    def _projection(self, state):
        frames = state.get("images")
        if (not torch.is_tensor(frames) or frames.dtype != torch.float32
                or frames.device != self.store.device or tuple(frames.shape) != FRAME_SHAPE
                or frames.is_neg() or frames.is_conj() or not frames.is_contiguous()
                or frames.storage_offset() or frames.untyped_storage().nbytes() != FRAME_BYTES):
            raise PositionSchemaError("unsupported normalized frame tensor")
        return frames, project_frames(state, frames, restore=False)

    def pack(self, state, positions, hold, *, seed=False):
        identity = self._identity(hold, positions)
        frames, projected = self._projection(state)
        sid, backing = identity["session"], identity["backing"]
        with self.store.request_scope(hold):
            if seed:
                self.store.persist(session_id=sid, state_id=backing, tensor=frames, expected_version=-1)
                self._copy("frame_reference_seed", "cuda", "cuda", FRAME_BYTES)
            else:
                with self.store.borrow_for_execution(session_id=sid, state_id=backing) as canonical:
                    if not torch.equal(frames.view(torch.int32), canonical.view(torch.int32)):
                        raise PositionSchemaError("SAM modified immutable normalized frames")
        return projected, identity

    def restore(self, state, reference, positions, hold):
        identity = self._identity(hold, positions)
        if reference != identity:
            raise PositionSchemaError("frame reference does not belong to this SAM session and generation")
        sid = identity["session"]
        parked_bytes = self.parked_bytes(sid)
        with self.store.request_scope(hold), self.store.borrow_for_execution(
                session_id=sid, state_id=identity["backing"]) as canonical:
            frames = canonical.clone()
        if parked_bytes:
            self._copy("frame_reference_restore", "cpu", "cuda", parked_bytes)
        self._copy("frame_reference_private_clone", "cuda", "cuda", FRAME_BYTES)
        return project_frames(state, frames, restore=True)

    def parked_bytes(self, sid):
        return self.store.get_parked_size_bytes(sid)

    def resident_bytes(self, sid):
        return self.store.session_stats(sid)["resident_bytes"]

    def park(self, sid):
        result = self.store.park_session(sid)
        if result["moved_bytes"]:
            self._copy("frame_reference_park", "cuda", "cpu", result["moved_bytes"])
        return result

    def park_all(self):
        # The caller holds the SAM operation lock and the device guard. Park
        # every session attached to the physical slot before retiring it.
        for entry in self.store.inventory():
            result = self.park(entry["session_id"])
            if result["failed_states"]:
                raise RuntimeError(f"could not park SAM frames: {result['failures']}")

    def _copy(self, stage, source, destination, size):
        self.hooks.event("copy", {"stage": stage, "bytes": size, "source": source, "destination": destination})
