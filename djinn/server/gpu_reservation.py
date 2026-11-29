"""Physical-HBM preflight for serialized GPU operations.

Callers must hold ``gpu_execution_guard`` when sharing the worker. This check
does not allocate a reservation or predict arbitrary future model workspace.
Exact copy sizes and historical forward high-waters are distinct evidence.
Under pressure only, return unused allocator blocks to the driver and recheck
actual free bytes; reserved-minus-allocated is not guaranteed reusable capacity.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, Optional

import torch


MIB = 1024**2


class GpuReservationRejected(RuntimeError):
    """The operation was refused before allocation because HBM was insufficient."""

    code = "RESOURCE_EXHAUSTED"

    def __init__(
        self,
        *,
        phase: str,
        required_bytes: int,
        free_bytes: int,
        safety_margin_bytes: int,
        reason: str = "physical_hbm_reservation",
    ) -> None:
        self.phase = phase
        self.required_bytes = int(required_bytes)
        self.free_bytes = int(free_bytes)
        self.safety_margin_bytes = int(safety_margin_bytes)
        self.reason = reason
        super().__init__(
            f"RESOURCE_EXHAUSTED: {phase} requires {self.required_bytes} bytes "
            f"plus {self.safety_margin_bytes} safety bytes, but only "
            f"{self.free_bytes} GPU bytes are free"
        )

    def response(self) -> Dict[str, object]:
        return {
            "status": "error",
            "code": self.code,
            "reason": self.reason,
            "message": str(self),
            "metrics": {
                "required_bytes": self.required_bytes,
                "free_bytes": self.free_bytes,
                "safety_margin_bytes": self.safety_margin_bytes,
                "phase": self.phase,
            },
        }


class GpuQueueRejected(GpuReservationRejected):
    """The serialized GPU execution queue could not meet its deadline."""

    def __init__(self, *, phase: str, deadline_seconds: float, waited_seconds: float):
        self.phase = phase
        self.deadline_seconds = float(deadline_seconds)
        self.waited_seconds = float(waited_seconds)
        self.required_bytes = 0
        self.free_bytes = 0
        self.safety_margin_bytes = 0
        self.reason = "gpu_queue_deadline"
        RuntimeError.__init__(
            self,
            f"RESOURCE_EXHAUSTED: {phase} waited {self.waited_seconds:.6f}s "
            f"for the GPU execution queue (deadline {self.deadline_seconds:.6f}s)",
        )

    def response(self) -> Dict[str, object]:
        return {
            "status": "error",
            "code": self.code,
            "reason": self.reason,
            "message": str(self),
            "metrics": {
                "phase": self.phase,
                "queue_wait_seconds": self.waited_seconds,
                "queue_deadline_seconds": self.deadline_seconds,
            },
        }


@dataclass(frozen=True)
class ReservationSample:
    phase: str
    required_bytes: int
    free_bytes: int
    safety_margin_bytes: int


class GpuReservationController:
    """Preflight ledger, not a proof that every admitted forward fits.

    ``reservation`` must be entered while the caller holds the process-wide GPU
    guard. This excludes cooperating worker operations, not external processes
    or direct callers that bypass the guard. Unknown shapes and workspace can
    still fail during execution; an observed high-water is not an upper bound.
    """

    def __init__(self, safety_margin_bytes: Optional[int] = None) -> None:
        if safety_margin_bytes is None:
            safety_margin_bytes = int(
                os.environ.get(
                    "DJINN_HBM_SAFETY_MARGIN_BYTES",
                    int(2.5 * 1024**3),
                )
            )
        self.safety_margin_bytes = max(0, int(safety_margin_bytes))
        default_workspace = int(
            os.environ.get("DJINN_DEFAULT_FORWARD_WORKSPACE_BYTES", 768 * MIB)
        )
        self._workspace_highwater: Dict[str, int] = {
            "prefill": default_workspace,
            "decode": default_workspace,
            "unknown": default_workspace,
        }
        self._lock = threading.Lock()
        self._telemetry_local = threading.local()
        self._admitted = 0
        self._rejected = 0
        self._active = 0
        self._max_active = 0
        self._last_sample: Optional[ReservationSample] = None
        self._peak_allocated_bytes = 0
        self._peak_reserved_bytes = 0
        self._minimum_free_bytes: Optional[int] = None
        self._telemetry_errors = 0
        self._interval_peak_allocated_bytes = 0
        self._interval_peak_reserved_bytes = 0
        self._interval_minimum_free_bytes: Optional[int] = None
        self._interval_telemetry_errors = 0
        self._interval_admitted = 0
        self._interval_rejected = 0
        self._cache_reclaim_attempts = 0
        self._cache_reclaim_errors = 0

    @staticmethod
    def normalize_phase(phase: Optional[str]) -> str:
        value = (phase or "unknown").lower()
        if value in {"prefill", "llm_prefill"}:
            return "prefill"
        if value in {"decode", "llm_decode", "restore", "compute"}:
            return "decode" if value != "restore" else "restore"
        return "unknown"

    def workspace_bytes(self, phase: Optional[str]) -> int:
        key = self.normalize_phase(phase)
        with self._lock:
            return self._workspace_highwater.get(
                key, self._workspace_highwater["unknown"]
            )

    def observe_workspace(self, phase: Optional[str], measured_bytes: int) -> None:
        key = self.normalize_phase(phase)
        measured = max(0, int(measured_bytes))
        if key == "restore":
            return
        with self._lock:
            current = self._workspace_highwater.get(
                key, self._workspace_highwater["unknown"]
            )
            if measured > current:
                self._workspace_highwater[key] = measured

    @contextmanager
    def reservation(
        self,
        *,
        phase: str,
        required_bytes: Optional[int] = None,
        device: int = 0,
    ) -> Iterator[ReservationSample]:
        if required_bytes is None:
            required_bytes = self.workspace_bytes(phase)
        required = max(0, int(required_bytes))

        if not torch.cuda.is_available():
            sample = ReservationSample(phase, required, 0, 0)
            yield sample
            return

        free_bytes, _ = torch.cuda.mem_get_info(device)
        if required + self.safety_margin_bytes > int(free_bytes):
            # The live state may have been parked into PyTorch's unused cache.
            # Do not flush on ordinary requests and do not count fragmented,
            # graph-private or pending-stream blocks as available optimistically.
            with self._lock:
                self._cache_reclaim_attempts += 1
            try:
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
                free_bytes, _ = torch.cuda.mem_get_info(device)
            except Exception:
                with self._lock:
                    self._cache_reclaim_errors += 1
                # Keep the original insufficient observation and refuse below.
        sample = ReservationSample(
            phase=phase,
            required_bytes=required,
            free_bytes=int(free_bytes),
            safety_margin_bytes=self.safety_margin_bytes,
        )
        with self._lock:
            self._last_sample = sample
            if required + self.safety_margin_bytes > int(free_bytes):
                self._rejected += 1
                self._interval_rejected += 1
                raise GpuReservationRejected(
                    phase=phase,
                    required_bytes=required,
                    free_bytes=int(free_bytes),
                    safety_margin_bytes=self.safety_margin_bytes,
                )
            self._admitted += 1
            self._interval_admitted += 1
            self._active += 1
            self._max_active = max(self._max_active, self._active)
        try:
            yield sample
        finally:
            from .completion_safe_launch import quarantine_if_completion_unknown
            completion_unknown = quarantine_if_completion_unknown((self, sample))
            pending = getattr(self._telemetry_local, "pending", None)
            if pending is None:
                self._observe_boundary(device, free_bytes, completion_unknown)
            else:
                pending[device] = min(pending.get(device, int(free_bytes)), int(free_bytes))
            with self._lock:
                if not completion_unknown:
                    self._active = max(0, self._active - 1)

    @contextmanager
    def region_telemetry(self):
        """Amortize observations, never admission or reservation custody.

        Synchronous and thread-local: use inside one joined, serialized region.
        Free-memory minima cover node entries and region exit, not every node
        exit. Allocator peaks remain cumulative; resetting them inside a region
        is unsupported. Nested scopes share the outer finally-flush.
        """
        if getattr(self._telemetry_local, "pending", None) is not None:
            yield
            return
        pending = {}
        self._telemetry_local.pending = pending
        try:
            yield
        finally:
            del self._telemetry_local.pending
            from .completion_safe_launch import quarantine_if_completion_unknown
            unknown = quarantine_if_completion_unknown((self, pending)) if pending else False
            for device, free_before in pending.items():
                self._observe_boundary(device, free_before, unknown)

    def _observe_boundary(self, device, free_before, completion_unknown):
        allocated = reserved = free_after = None
        try:
            if not completion_unknown:
                from .cuda_memory_snapshot import allocator_counters
                counters = allocator_counters(device)
                allocated, reserved = counters.peak_allocated, counters.peak_reserved
                free_after, _ = torch.cuda.mem_get_info(device)
        except Exception:
            pass  # Observational failure must not mask execution failure.
        with self._lock:
            if allocated is None or reserved is None or free_after is None:
                self._telemetry_errors += 1
                self._interval_telemetry_errors += 1
            else:
                self._peak_allocated_bytes = max(self._peak_allocated_bytes, allocated)
                self._peak_reserved_bytes = max(self._peak_reserved_bytes, reserved)
                observed_free = min(int(free_before), int(free_after))
                self._minimum_free_bytes = (
                    observed_free if self._minimum_free_bytes is None
                    else min(self._minimum_free_bytes, observed_free)
                )
                self._interval_peak_allocated_bytes = max(self._interval_peak_allocated_bytes, allocated)
                self._interval_peak_reserved_bytes = max(self._interval_peak_reserved_bytes, reserved)
                self._interval_minimum_free_bytes = (
                    observed_free if self._interval_minimum_free_bytes is None
                    else min(self._interval_minimum_free_bytes, observed_free)
                )

    def drain_interval_stats(self) -> Dict[str, object]:
        """Return/reset intrinsic boundary telemetry since the previous drain."""
        with self._lock:
            result = {
                "admitted": self._interval_admitted,
                "rejected": self._interval_rejected,
                "peak_allocated_bytes": self._interval_peak_allocated_bytes,
                "peak_reserved_bytes": self._interval_peak_reserved_bytes,
                "minimum_free_bytes_at_boundaries": (
                    self._interval_minimum_free_bytes
                ),
                "telemetry_errors": self._interval_telemetry_errors,
                "retry_count": 0,
            }
            self._interval_admitted = 0
            self._interval_rejected = 0
            self._interval_peak_allocated_bytes = 0
            self._interval_peak_reserved_bytes = 0
            self._interval_minimum_free_bytes = None
            self._interval_telemetry_errors = 0
            return result

    def stats(self) -> Dict[str, object]:
        with self._lock:
            last = self._last_sample
            return {
                "admitted": self._admitted,
                "rejected": self._rejected,
                "active": self._active,
                "max_active": self._max_active,
                "safety_margin_bytes": self.safety_margin_bytes,
                "workspace_highwater_bytes": dict(self._workspace_highwater),
                "peak_allocated_bytes": self._peak_allocated_bytes,
                "peak_reserved_bytes": self._peak_reserved_bytes,
                "minimum_free_bytes_at_boundaries": self._minimum_free_bytes,
                "retry_count": 0,
                "telemetry_errors": self._telemetry_errors,
                "cache_reclaim_attempts": self._cache_reclaim_attempts,
                "cache_reclaim_errors": self._cache_reclaim_errors,
                "last_sample": (
                    {
                        "phase": last.phase,
                        "required_bytes": last.required_bytes,
                        "free_bytes": last.free_bytes,
                        "safety_margin_bytes": last.safety_margin_bytes,
                    }
                    if last
                    else None
                ),
            }


_controller: Optional[GpuReservationController] = None
_controller_lock = threading.Lock()


def get_gpu_reservation_controller() -> GpuReservationController:
    global _controller
    with _controller_lock:
        if _controller is None:
            _controller = GpuReservationController()
        return _controller


def reset_gpu_reservation_controller_for_tests() -> None:
    global _controller
    with _controller_lock:
        _controller = None


@contextmanager
def device_allocation_preflight(device, nbytes: int, *, phase: str):
    """Check one known additional allocation at its allocation site.

    CPU composition stays CUDA-free. On the served CUDA path the enclosing
    execution/phase guard supplies serialization; this helper is not a new lock
    or a total-workspace admission model. Nested checks inspect current free
    bytes, so earlier allocations in the same forward are already reflected.
    """
    device = torch.device(device)
    if device.type != "cuda":
        yield
        return
    if not torch.cuda.is_available():
        raise RuntimeError(f"cannot allocate on unavailable {device}")
    index = device.index if device.index is not None else torch.cuda.current_device()
    with get_gpu_reservation_controller().reservation(
        phase=phase, required_bytes=nbytes, device=index
    ):
        yield
