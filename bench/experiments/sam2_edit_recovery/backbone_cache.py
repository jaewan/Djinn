"""Disposable image features for the pinned, two-frame SAM predictor."""

from threading import Lock
from uuid import uuid4

import torch

from djinn.server.gpu_reservation import GpuReservationRejected, device_allocation_preflight
from frame_references import FRAME_SHAPE, _is_frame_view, _reject_aliases
from model_positions import PositionSchemaError, storage_span


FEATURE_REFERENCE = "sam_backbone_cache_v1"
FEATURE_SHAPES = ((1, 32, 256, 256), (1, 64, 128, 128), (1, 256, 64, 64))
FEATURE_BYTES = 16 * 1024**2
FEATURE_CACHE_MODES = ("inline", "resident", "discard")


class BackboneCache:
    """One optional private cache per session. A missing token means recompute."""

    def __init__(self, manager, hooks, *, retain):
        self.entries = {}
        self.lock = Lock()
        self.hooks = hooks
        self.retain = retain
        manager.register_cleanup_callback(self.drop)

    def pack(self, state, positions, sid):
        cached = state["cached_features"]
        if not cached:
            return state, None
        frame, (_, output) = next(iter(cached.items()))
        if not isinstance(output, dict) or set(output) != {"vision_features", "backbone_fpn", "vision_pos_enc"}:
            raise PositionSchemaError("unexpected SAM backbone cache fields")
        maps = output["backbone_fpn"]
        grids = positions.cached_grids(maps)
        if (not isinstance(output["vision_pos_enc"], list)
                or len(output["vision_pos_enc"]) != len(grids)
                or any(grid is not expected for grid, expected in zip(output["vision_pos_enc"], grids))
                or not _is_frame_view(output["vision_features"], maps[-1])):
            raise PositionSchemaError("unexpected SAM backbone aliases")
        projected = dict(state, cached_features={})
        spans = []
        for tensor, shape in zip(maps, FEATURE_SHAPES, strict=True):
            dense = tensor.is_contiguous() or tensor.is_contiguous(memory_format=torch.channels_last)
            if (tuple(tensor.shape) != shape or tensor.dtype != torch.float32 or tensor.device.type != "cuda"
                    or tensor.requires_grad or tensor.is_neg() or tensor.is_conj()
                    or not dense or tensor.storage_offset()
                    or tensor.untyped_storage().nbytes() != tensor.nbytes):
                raise PositionSchemaError(
                    f"unsupported SAM backbone feature layout {tuple(tensor.shape)} / {tuple(tensor.stride())}")
            span = storage_span(tensor)
            _reject_aliases(projected, span, "SAM state outside the cache aliases backbone features")
            if any(device == span[0] and low < span[2] and span[1] < high for device, low, high in spans):
                raise PositionSchemaError("SAM backbone levels share storage")
            spans.append(span)

        reference = {"session": sid, "scope": positions.scope, "frame": frame, "token": None}
        if self.retain:
            # The old entry is disposable. Dropping it before allocating the
            # successor bounds the live cache even when publication aborts.
            self.drop(sid)
            try:
                with device_allocation_preflight(maps[0].device, 0, phase="sam_backbone_cache",
                                                 persistent_bytes=FEATURE_BYTES):
                    saved = tuple(tensor.clone() for tensor in maps)
            except (GpuReservationRejected, torch.OutOfMemoryError):
                self.hooks.event("feature_cache_refused")
            else:
                reference["token"] = uuid4().hex
                with self.lock:
                    self.entries[sid] = (reference.copy(), saved)
                self.hooks.event("feature_cache_store")
        return projected, reference

    def restore(self, state, reference, positions, sid):
        if state["cached_features"]:
            raise PositionSchemaError("SAM backbone reference contains inline features")
        if reference is None:
            return state
        if (not isinstance(reference, dict) or set(reference) != {"session", "scope", "frame", "token"}
                or reference["session"] != sid or reference["scope"] != positions.scope
                or type(reference["frame"]) is not int or not 0 <= reference["frame"] < FRAME_SHAPE[0]
                or (reference["token"] is not None and type(reference["token"]) is not str)):
            raise PositionSchemaError("backbone reference does not belong to this SAM session and generation")
        with self.lock:
            entry = self.entries.get(sid)
        if entry is None or entry[0] != reference:
            # The pinned predictor regenerates from the qualified frame on
            # demand. This includes aborted publications and explicit drops.
            self.hooks.event("feature_cache_miss")
            return state
        maps = [tensor.clone() for tensor in entry[1]]
        frame = reference["frame"]
        self.hooks.event("feature_cache_hit")
        return dict(state, cached_features={frame: (
            state["images"][frame].unsqueeze(0),
            {"vision_features": maps[-1], "backbone_fpn": maps, "vision_pos_enc": positions.cached_grids(maps)},
        )})

    def resident_bytes(self, sid):
        with self.lock:
            return FEATURE_BYTES if sid in self.entries else 0

    def drop(self, sid):
        with self.lock:
            if self.entries.pop(sid, None) is None:
                return 0
        return FEATURE_BYTES

    def drop_all(self):
        with self.lock:
            self.entries.clear()
