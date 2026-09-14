"""Common physical-placement contract for immutable Tensor Process Text."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable


class TextPlacementCapability(str, Enum):
    """Mechanisms a concrete Text placement can safely promise."""

    FULL_RESIDENT = "full_resident"
    STABLE_STORAGE = "stable_storage"
    WINDOWED = "windowed"


@dataclass(frozen=True)
class TextPlacementIdentity:
    """Identity used to reject stale placement and execution capabilities."""

    manifest_digest: str
    plan_digest: str
    generation: int
    integrity_epoch: int
    device: str
    capabilities: frozenset[TextPlacementCapability]


@runtime_checkable
class TextPlacement(Protocol):
    """Minimal interface shared by resident and future windowed placements."""

    @property
    def identity(self) -> TextPlacementIdentity: ...

    def acquire(self): ...

    def close(self) -> None: ...

    def inventory(self) -> dict[str, object]: ...


__all__ = [
    "TextPlacement", "TextPlacementCapability", "TextPlacementIdentity",
]
