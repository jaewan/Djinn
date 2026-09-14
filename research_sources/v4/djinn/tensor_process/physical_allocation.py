"""Fail-closed physical allocator admission for one receiver execution domain."""

from __future__ import annotations

from dataclasses import dataclass
import threading

import torch


class PhysicalAllocationError(RuntimeError):
    pass


class PhysicalAllocationRejected(PhysicalAllocationError):
    pass


class PhysicalAllocationBoundExceeded(PhysicalAllocationError):
    pass


@dataclass(frozen=True)
class PhysicalAllocationObservation:
    device: str
    required_growth_bytes: int
    safety_margin_bytes: int
    free_before_bytes: int | None
    free_after_bytes: int | None
    allocated_before_bytes: int | None
    allocated_peak_bytes: int | None
    allocated_growth_bytes: int | None
    reserved_before_bytes: int | None
    reserved_peak_bytes: int | None
    reserved_growth_bytes: int | None


class PhysicalAllocationTicket:
    """Linear interval token; only the minting authority may finish it."""

    def __init__(
        self, *, authority: "PhysicalAllocationAuthority",
        required_growth_bytes: int, free_before_bytes: int | None,
        allocated_before_bytes: int | None, reserved_before_bytes: int | None,
    ) -> None:
        self._authority = authority
        self.required_growth_bytes = required_growth_bytes
        self.free_before_bytes = free_before_bytes
        self.allocated_before_bytes = allocated_before_bytes
        self.reserved_before_bytes = reserved_before_bytes
        self._state = "ACTIVE"

    @property
    def state(self) -> str:
        return self._state

    def finish(self) -> PhysicalAllocationObservation:
        return self._authority._finish(self)


class PhysicalAllocationAuthority:
    """Serialize and measure allocator growth around one admitted transition.

    This authority measures PyTorch's CUDA caching allocator. It does not claim
    visibility into external allocators. Production routing must ensure every
    allocation-bearing path on the worker joins the same authority.
    """

    def __init__(
        self, *, device: torch.device | str, safety_margin_bytes: int,
    ) -> None:
        normalized = torch.device(device)
        if normalized.type == "cuda":
            if not torch.cuda.is_available():
                raise PhysicalAllocationError(
                    "CUDA physical authority requires CUDA"
                )
            index = (
                torch.cuda.current_device()
                if normalized.index is None else normalized.index
            )
            normalized = torch.device("cuda", index)
        elif normalized.type != "cpu":
            raise PhysicalAllocationError(
                "physical authority supports CPU or CUDA only"
            )
        if type(safety_margin_bytes) is not int or safety_margin_bytes < 0:
            raise PhysicalAllocationError(
                "physical safety margin must be a non-negative exact int"
            )
        self.device = normalized
        self.safety_margin_bytes = safety_margin_bytes
        self._lock = threading.RLock()
        self._active: PhysicalAllocationTicket | None = None
        self._quarantined = False
        self._quarantine_reason: str | None = None
        self._observations: list[PhysicalAllocationObservation] = []

    @property
    def quarantined(self) -> bool:
        with self._lock:
            return self._quarantined

    def quarantine(self, reason: str) -> None:
        if type(reason) is not str or not reason:
            raise PhysicalAllocationError("quarantine reason is required")
        with self._lock:
            self._quarantined = True
            if self._quarantine_reason is None:
                self._quarantine_reason = reason

    def begin(self, *, required_growth_bytes: int) -> PhysicalAllocationTicket:
        if type(required_growth_bytes) is not int or required_growth_bytes < 0:
            raise PhysicalAllocationError(
                "physical growth bound must be a non-negative exact int"
            )
        with self._lock:
            if self._quarantined:
                raise PhysicalAllocationError(
                    f"physical allocation authority is quarantined: "
                    f"{self._quarantine_reason}"
                )
            if self._active is not None:
                raise PhysicalAllocationError(
                    "physical allocation interval is already active"
                )
            if self.device.type == "cpu":
                ticket = PhysicalAllocationTicket(
                    authority=self,
                    required_growth_bytes=required_growth_bytes,
                    free_before_bytes=None, allocated_before_bytes=None,
                    reserved_before_bytes=None,
                )
                self._active = ticket
                return ticket
            try:
                free, _ = torch.cuda.mem_get_info(self.device)
                allocated = int(torch.cuda.memory_allocated(self.device))
                reserved = int(torch.cuda.memory_reserved(self.device))
                torch.cuda.reset_peak_memory_stats(self.device)
            except BaseException as exc:
                self._quarantined = True
                self._quarantine_reason = "allocator admission telemetry failed"
                raise PhysicalAllocationError(
                    "CUDA allocator admission telemetry failed"
                ) from exc
            if required_growth_bytes + self.safety_margin_bytes > int(free):
                raise PhysicalAllocationRejected(
                    "physical HBM admission refused before execution: "
                    f"required={required_growth_bytes}, "
                    f"margin={self.safety_margin_bytes}, free={int(free)}"
                )
            ticket = PhysicalAllocationTicket(
                authority=self,
                required_growth_bytes=required_growth_bytes,
                free_before_bytes=int(free),
                allocated_before_bytes=allocated,
                reserved_before_bytes=reserved,
            )
            self._active = ticket
            return ticket

    def _finish(
        self, ticket: PhysicalAllocationTicket,
    ) -> PhysicalAllocationObservation:
        if not isinstance(ticket, PhysicalAllocationTicket):
            raise PhysicalAllocationError("physical allocation ticket is invalid")
        with self._lock:
            if self._active is not ticket or ticket._state != "ACTIVE":
                raise PhysicalAllocationError(
                    "physical allocation ticket is not active"
                )
            if self.device.type == "cpu":
                observation = PhysicalAllocationObservation(
                    device=str(self.device),
                    required_growth_bytes=ticket.required_growth_bytes,
                    safety_margin_bytes=0,
                    free_before_bytes=None, free_after_bytes=None,
                    allocated_before_bytes=None, allocated_peak_bytes=None,
                    allocated_growth_bytes=None, reserved_before_bytes=None,
                    reserved_peak_bytes=None, reserved_growth_bytes=None,
                )
                self._observations.append(observation)
                self._active = None
                ticket._state = "FINISHED"
                return observation
            try:
                peak_allocated = int(
                    torch.cuda.max_memory_allocated(self.device)
                )
                peak_reserved = int(torch.cuda.max_memory_reserved(self.device))
                free_after, _ = torch.cuda.mem_get_info(self.device)
            except BaseException as exc:
                self._quarantined = True
                self._quarantine_reason = "allocator completion telemetry failed"
                self._active = None
                ticket._state = "FAILED"
                raise PhysicalAllocationError(
                    "CUDA allocator completion telemetry failed"
                ) from exc
            assert ticket.allocated_before_bytes is not None
            growth = max(0, peak_allocated - ticket.allocated_before_bytes)
            assert ticket.reserved_before_bytes is not None
            reserved_growth = max(
                0, peak_reserved - ticket.reserved_before_bytes,
            )
            observation = PhysicalAllocationObservation(
                device=str(self.device),
                required_growth_bytes=ticket.required_growth_bytes,
                safety_margin_bytes=self.safety_margin_bytes,
                free_before_bytes=ticket.free_before_bytes,
                free_after_bytes=int(free_after),
                allocated_before_bytes=ticket.allocated_before_bytes,
                allocated_peak_bytes=peak_allocated,
                allocated_growth_bytes=growth,
                reserved_before_bytes=ticket.reserved_before_bytes,
                reserved_peak_bytes=peak_reserved,
                reserved_growth_bytes=reserved_growth,
            )
            self._observations.append(observation)
            self._active = None
            if (
                growth > ticket.required_growth_bytes
                or reserved_growth > ticket.required_growth_bytes
            ):
                self._quarantined = True
                self._quarantine_reason = "declared allocator growth bound exceeded"
                ticket._state = "BOUND_EXCEEDED"
                raise PhysicalAllocationBoundExceeded(
                    "CUDA allocator growth exceeded its admitted bound: "
                    f"allocated={growth}, reserved={reserved_growth}, "
                    f"bound={ticket.required_growth_bytes}"
                )
            ticket._state = "FINISHED"
            return observation

    def inventory(self) -> dict[str, object]:
        with self._lock:
            last = self._observations[-1] if self._observations else None
            return {
                "device": str(self.device),
                "safety_margin_bytes": self.safety_margin_bytes,
                "active": self._active is not None,
                "quarantined": self._quarantined,
                "quarantine_reason": self._quarantine_reason,
                "observations": len(self._observations),
                "last_observation": last,
            }


__all__ = [
    "PhysicalAllocationAuthority", "PhysicalAllocationBoundExceeded",
    "PhysicalAllocationError", "PhysicalAllocationObservation",
    "PhysicalAllocationRejected", "PhysicalAllocationTicket",
]
