"""Owned pieces of the existing version-2 model response format."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib


@dataclass(frozen=True)
class ResultSegments:
    # Views retain their NumPy/Torch backing too; owners make the lifetime
    # contract explicit. Producers must not mutate these values during send.
    parts: tuple[bytes | memoryview, ...]
    owners: tuple

    def __post_init__(self):
        if type(self.parts) is not tuple or type(self.owners) is not tuple or not self.parts or any(
            not isinstance(part, (bytes, memoryview))
            or (isinstance(part, memoryview) and (not part.readonly or not part.c_contiguous or part.itemsize != 1 or part.ndim != 1))
            for part in self.parts
        ):
            raise TypeError('response segments must be contiguous read-only byte views')

    def __len__(self):
        return sum(len(part) for part in self.parts)

    def frame_sha256(self):
        # Exactly frame_payload_sha256(joined_body), not the different digest
        # that treats each piece as a separate length-prefixed frame.
        digest = hashlib.sha256()
        digest.update(len(self).to_bytes(8, 'big'))
        for part in self.parts:
            digest.update(part)
        return digest.hexdigest()
