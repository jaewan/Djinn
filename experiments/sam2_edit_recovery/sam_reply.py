"""Immutable, schema-checked SAM replies for trusted direct dispatch."""

from dataclasses import dataclass
import json
from string import ascii_letters, digits


_BASE64 = (ascii_letters + digits + "+/=").encode("ascii")
FRAME_SCHEMA = {
    "kind": "record",
    "fields": {"frame": "int", "object_id": "int", "shape": {"kind": "list", "of": "int"}, "mask_b64": "str"},
}
REPLY_SCHEMA = {
    "revision": "int", "tracking": "bool", "frames": {"kind": "list", "of": FRAME_SCHEMA},
}


@dataclass(frozen=True, slots=True)
class FrameReply:
    frame: int
    object_id: int
    shape: tuple[int, int]
    mask_b64: str

    def as_dict(self):
        return {"frame": self.frame, "object_id": self.object_id, "shape": list(self.shape), "mask_b64": self.mask_b64}


@dataclass(frozen=True, slots=True)
class SamReply:
    revision: int
    tracking: bool
    frames: tuple[FrameReply, ...]
    wire_bytes: int

    @classmethod
    def freeze(cls, output):
        tracking, revision = output["tracking"], output["revision"]
        frames = tuple(FrameReply(frame["frame"], frame["object_id"], tuple(frame["shape"]), frame["mask_b64"])
                       for frame in output["frames"])
        if len(frames) != (2 if tracking else 1):
            raise ValueError("wrong number of SAM reply frames")
        headers = []
        for frame in frames:
            if len(frame.shape) != 2 or min(frame.shape) <= 0:
                raise ValueError("invalid SAM reply dimensions")
            size = frame.shape[0] * frame.shape[1]
            # The permitted alphabet is JSON-safe. Check it without running a
            # JSON formatter over the mask or retaining the temporary bytes.
            mask = frame.mask_b64.encode("ascii")
            if len(mask) != 4 * ((size + 2) // 3) or mask.translate(None, _BASE64):
                raise ValueError("invalid SAM reply mask")
            headers.append(dict(frame.as_dict(), mask_b64=""))
        skeleton = cls._response(revision, tracking, headers)
        overhead = len(json.dumps(skeleton, sort_keys=True, separators=(",", ":"), allow_nan=False))
        return cls(revision, tracking, frames, overhead + sum(len(frame.mask_b64) for frame in frames))

    @staticmethod
    def _response(revision, tracking, frames):
        reply = {"status": "ok", "revision": revision}
        if tracking:
            reply["frames"] = frames
        else:
            reply.update(frames[0])
        return reply

    def as_dict(self):
        return self._response(self.revision, self.tracking, [frame.as_dict() for frame in self.frames])
