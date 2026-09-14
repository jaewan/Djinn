"""Stable reusable A/B data-generation slots for V4."""
from __future__ import annotations
from collections import deque
import threading
from typing import Mapping
import torch
from .contract import ExecutionSlot, ProgramPlan, TerminalCompletion
from .topology import DataTopology, describe_tensor_topology

class SlotLeaseError(RuntimeError): pass

class ExecutionSlotPool:
    def __init__(self, *, slots: int = 1) -> None:
        if type(slots) is not int or slots < 1: raise ValueError("slots must be positive")
        self._slots: dict[str, ExecutionSlot] = {}
        self._available: deque[str] = deque()
        self._lock = threading.RLock()
        self._created_backings = 0
        for ordinal in range(slots):
            name = f"slot-{ordinal}"
            self._slots[name] = ExecutionSlot(name, {}, {})
            self._available.append(name)

    @property
    def data_backing_allocations(self) -> int: return self._created_backings

    @staticmethod
    def _allocate_generation(topology: DataTopology) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Allocate one byte backing per certified storage and rebuild its views."""
        backings: dict[str, torch.Tensor] = {}
        for storage in topology.storages:
            device = torch.device(storage.device_type, storage.device_index)
            backings[storage.storage_id] = torch.empty(
                storage.nbytes, dtype=torch.uint8, device=device,
            )
        views: dict[str, torch.Tensor] = {}
        for view in topology.views:
            try:
                dtype = getattr(torch, view.dtype.removeprefix("torch."))
            except AttributeError as exc:
                raise SlotLeaseError("certified topology dtype is unavailable") from exc
            tensor = torch.empty(0, dtype=dtype, device=backings[view.storage_id].device)
            tensor = tensor.set_(
                backings[view.storage_id].untyped_storage(), view.storage_offset,
                view.shape, view.stride,
            )
            tensor.requires_grad_(view.requires_grad)
            views[view.name] = tensor
        return backings, views

    @staticmethod
    def _copy_storage(destination: torch.Tensor, source: torch.Tensor) -> None:
        destination.copy_(source)

    def committed(self) -> dict[str, torch.Tensor]:
        """Return the sole slot's active generation after it has been released."""
        with self._lock:
            if len(self._slots) != 1:
                raise SlotLeaseError("committed root requires a process-pinned slot pool")
            slot = next(iter(self._slots.values()))
            if slot.leased:
                raise SlotLeaseError("cannot read an in-flight slot generation")
            return dict(slot.active_data)

    def lease(self, *, plan: ProgramPlan, committed: Mapping[str, torch.Tensor]) -> ExecutionSlot:
        with self._lock:
            if not self._available: raise SlotLeaseError("no compatible execution slot available")
            slot = self._slots[self._available.popleft()]
            if slot.leased: raise SlotLeaseError("slot pool corruption")
            for group, tensor in committed.items():
                if not isinstance(tensor, torch.Tensor):
                    raise SlotLeaseError("committed Data must be tensors")
            topology = describe_tensor_topology(committed)
            if topology.digest != plan.data_topology_digest:
                raise SlotLeaseError("committed Data differs from the admitted topology")
            admitted_groups = set(plan.read_before_write_groups) | set(plan.full_overwrite_groups)
            if set(committed) != admitted_groups:
                raise SlotLeaseError("committed Data groups differ from the admitted effect groups")
            if slot.data_topology_digest is None:
                slot.active_backings, slot.active_data = self._allocate_generation(topology)
                slot.inactive_backings, slot.inactive_data = self._allocate_generation(topology)
                slot.data_topology_digest = topology.digest
                self._created_backings += 2 * len(topology.storages)
            elif slot.data_topology_digest != topology.digest:
                raise SlotLeaseError("slot topology is incompatible with committed data")

            devices = {tensor.device for tensor in committed.values() if tensor.device.type == "cuda"}
            if len(devices) > 1:
                raise SlotLeaseError("one slot cannot span CUDA devices")
            if devices and slot.stream is None:
                slot.stream = torch.cuda.Stream(device=next(iter(devices)))

            source_by_storage = {
                view.storage_id: committed[view.name].untyped_storage()
                for view in topology.views
            }
            rbw_storage_ids = {
                view.storage_id for view in topology.views
                if view.name in plan.read_before_write_groups
            }
            copy_context = (
                torch.cuda.stream(slot.stream) if slot.stream is not None
                else __import__("contextlib").nullcontext()
            )
            with copy_context:
                for storage in topology.storages:
                    source_storage = source_by_storage[storage.storage_id]
                    source_bytes = torch.empty(
                        0, dtype=torch.uint8,
                        device=slot.active_backings[storage.storage_id].device,
                    ).set_(source_storage, 0, (storage.nbytes,), (1,))
                    active_backing = slot.active_backings[storage.storage_id]
                    if active_backing.untyped_storage()._cdata != source_storage._cdata:
                        self._copy_storage(active_backing, source_bytes)
                    if storage.storage_id in rbw_storage_ids:
                        inactive_backing = slot.inactive_backings[storage.storage_id]
                        if inactive_backing.untyped_storage()._cdata != source_storage._cdata:
                            self._copy_storage(inactive_backing, source_bytes)
            slot.generation += 1
            slot.leased = True
            slot.terminal = None
            return slot

    def release(self, slot: ExecutionSlot, *, terminal: TerminalCompletion | None = None) -> None:
        with self._lock:
            current = self._slots.get(slot.slot_id)
            if current is not slot or not slot.leased: raise SlotLeaseError("stale or unleased slot")
            # A caller may release only after its terminal token is safe.
            if terminal is not None and not terminal.done: raise SlotLeaseError("cannot reuse slot before terminal completion")
            slot.leased = False
            slot.terminal = terminal
            self._available.append(slot.slot_id)

    def publish(self, slot: ExecutionSlot, *, terminal: TerminalCompletion):
        """Make the inactive generation active after authority publication.

        This is intentionally separate from ``release``: an exception in the
        authority publisher leaves the old active generation intact.
        """
        with self._lock:
            if self._slots.get(slot.slot_id) is not slot or not slot.leased:
                raise SlotLeaseError("stale or unleased slot")
            if slot.terminal is not terminal or not terminal.done:
                raise SlotLeaseError("candidate terminal is not complete")
            prior = (slot.active_data, slot.inactive_data)
            slot.active_data, slot.inactive_data = slot.inactive_data, slot.active_data
            slot.active_backings, slot.inactive_backings = (
                slot.inactive_backings, slot.active_backings,
            )
            return prior

    def rollback_publish(self, slot: ExecutionSlot, *, terminal: TerminalCompletion,
                         prior: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]) -> None:
        """Undo a physical swap when logical publication is refused."""
        with self._lock:
            if self._slots.get(slot.slot_id) is not slot or not slot.leased:
                raise SlotLeaseError("stale or unleased slot")
            if slot.terminal is not terminal or not terminal.done:
                raise SlotLeaseError("candidate terminal is not complete")
            if not isinstance(prior, tuple) or len(prior) != 2:
                raise SlotLeaseError("invalid physical publication token")
            slot.active_data, slot.inactive_data = prior
            slot.active_backings, slot.inactive_backings = (
                slot.inactive_backings, slot.active_backings,
            )
