"""Explicit V4 lifecycle tiers with fail-closed tier transitions."""
from __future__ import annotations
from dataclasses import dataclass
import threading
from typing import Any, Callable
from ..resources import DeviceResourceLedger, ResourceLease
from .contract import LifecycleTier, TerminalCompletion

class LifecycleError(RuntimeError): pass

@dataclass
class TierImage:
    process_id: str
    version: int
    tier: LifecycleTier
    payload: Any
    lease: ResourceLease | None = None
    terminal: TerminalCompletion | None = None

class LifecycleTierManager:
    """Moves opaque backend images; it never alters a logical version.

    Backends supply copying/restore functions so this manager cannot invent a
    pageable fallback, mutate a process root, or claim WARM_LOCAL durability.
    """
    def __init__(self, *, ledger: DeviceResourceLedger, owner: str) -> None:
        self._ledger, self._owner = ledger, owner
        self._images: dict[str, TierImage] = {}
        self._lock = threading.RLock()

    def register_resident(self, *, process_id: str, version: int, payload: Any) -> None:
        with self._lock:
            if process_id in self._images: raise LifecycleError("process lifecycle is already registered")
            self._images[process_id] = TierImage(process_id, version, LifecycleTier.RESIDENT, payload)

    def tier(self, process_id: str) -> LifecycleTier:
        with self._lock:
            try: return self._images[process_id].tier
            except KeyError as exc: raise LifecycleError("unknown process lifecycle") from exc

    def move(self, *, process_id: str, target: LifecycleTier, nbytes: int,
             copy: Callable[[Any], Any], terminal: TerminalCompletion | None = None) -> TierImage:
        if target not in (LifecycleTier.WARM_LOCAL, LifecycleTier.DURABLE, LifecycleTier.RESIDENT):
            raise LifecycleError("unsupported lifecycle tier")
        if type(nbytes) is not int or nbytes < 0: raise LifecycleError("tier byte count is invalid")
        with self._lock:
            current = self._images.get(process_id)
            if current is None: raise LifecycleError("unknown process lifecycle")
            if current.terminal is not None and not current.terminal.done:
                raise LifecycleError("cannot move an image still referenced by a terminal event")
            if current.tier == target: return current
            category = {LifecycleTier.WARM_LOCAL: "WARM_PINNED_HOST", LifecycleTier.DURABLE: "DURABLE_HOST", LifecycleTier.RESIDENT: "ACTIVE_DATA"}[target]
            lease = self._ledger.reserve(category=category, owner=self._owner, nbytes=nbytes)
        try:
            candidate_payload = copy(current.payload)
        except BaseException:
            self._ledger.release(lease)
            raise
        candidate = TierImage(process_id, current.version, target, candidate_payload, lease, terminal)
        with self._lock:
            # Preserve the old tier if another actor replaced the image.
            if self._images.get(process_id) is not current:
                self._ledger.release(lease)
                raise LifecycleError("stale lifecycle transition")
            self._images[process_id] = candidate
            if current.lease is not None: self._ledger.release(current.lease)
            return candidate

    def worker_lost(self) -> tuple[str, ...]:
        """Drop WARM_LOCAL images; durable and resident claims are untouched."""
        lost = []
        with self._lock:
            for process_id, image in tuple(self._images.items()):
                if image.tier == LifecycleTier.WARM_LOCAL:
                    if image.lease is not None: self._ledger.release(image.lease)
                    del self._images[process_id]
                    lost.append(process_id)
        return tuple(lost)
