"""Workload-neutral resident-state contract for a Tensor Process.

Resident engines own physical execution representations, not process
authority.  In particular, an engine never owns capabilities, generations,
receipts, session epochs, or host-capacity leases.  Its portable boundary is a
canonical :class:`ContinuationBundle`; device pointers and allocator identity
are consequently worker-local implementation details.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import threading
from typing import Any, Mapping, Optional, Protocol

import torch

from djinn.core.continuation_bundle import ContinuationBundle
from djinn.core.request_merkle import IngressTensorLease
from djinn.core.transition_registry import TransitionSpec


class ResidentStateEngineError(RuntimeError):
    """A resident representation cannot honor the Tensor Process contract."""


class CompletionFence(ABC):
    """Typed proof that a prepared attempt's device work has completed.

    An engine may enqueue many kernels and transfers, but it exposes one
    terminal fence to ProcessAuthority. Physical event identities remain
    worker-local and are never part of a continuation or receipt.
    """

    def __init__(self) -> None:
        self._wait_lock = threading.Lock()
        self._complete = False

    @property
    def complete(self) -> bool:
        return self._complete

    def wait(self) -> None:
        with self._wait_lock:
            if self._complete:
                return
            self._wait_impl()
            self._complete = True

    @abstractmethod
    def _wait_impl(self) -> None: ...


class ImmediateCompletionFence(CompletionFence):
    """Completion proof for synchronous and CPU attempts."""

    def _wait_impl(self) -> None:
        return


class CudaCompletionFence(CompletionFence):
    """One CUDA event covering all prior work on an execution stream."""

    def __init__(self, event: torch.cuda.Event, device: torch.device) -> None:
        super().__init__()
        self._event = event
        self._device = torch.device(device)

    @classmethod
    def record(
        cls, *, device: torch.device | str,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> "CudaCompletionFence":
        normalized = torch.device(device)
        if normalized.type != "cuda":
            raise ValueError("CudaCompletionFence requires a CUDA device")
        event = torch.cuda.Event(blocking=False, enable_timing=False)
        event.record(stream or torch.cuda.current_stream(normalized))
        return cls(event, normalized)

    def _wait_impl(self) -> None:
        # This is narrower than a device-wide synchronize and reports failures
        # from the attempt's dependency chain before authority publication.
        self._event.synchronize()


def completion_fence_for(device: torch.device | str) -> CompletionFence:
    normalized = torch.device(device)
    if normalized.type == "cuda":
        return CudaCompletionFence.record(device=normalized)
    return ImmediateCompletionFence()


class ResidentAttempt(Protocol):
    """Opaque, unpublished result returned by ``prepare``.

    Implementations may additionally expose ``ingress_transfers``.  Those
    leases describe exact authority-owned input extents installed in the
    private candidate; ProcessAuthority validates and arms them before commit.
    """

    outputs: Mapping[str, Any]
    content_root: str
    next_version: int
    completion_fence: CompletionFence


def validate_resident_attempt(
    attempt: Any, *, expected_next_version: int,
) -> ResidentAttempt:
    """Validate receipt-critical fields before authority publication."""

    outputs = getattr(attempt, "outputs", None)
    root = getattr(attempt, "content_root", None)
    version = getattr(attempt, "next_version", None)
    fence = getattr(attempt, "completion_fence", None)
    if not isinstance(outputs, Mapping):
        raise ResidentStateEngineError("resident attempt outputs must be a mapping")
    if type(root) is not str or not root:
        raise ResidentStateEngineError("resident attempt lacks a content commitment")
    if type(version) is not int or version != expected_next_version:
        raise ResidentStateEngineError(
            "resident attempt proposed an invalid logical version"
        )
    if not isinstance(fence, CompletionFence):
        raise ResidentStateEngineError(
            "resident attempt lacks a typed completion fence"
        )
    return attempt


def await_resident_attempt(attempt: ResidentAttempt) -> None:
    """Wait for the one terminal fence before fallible validation."""

    fence = getattr(attempt, "completion_fence", None)
    if not isinstance(fence, CompletionFence):
        raise ResidentStateEngineError(
            "resident attempt lacks a typed completion fence"
        )
    fence.wait()


def resident_attempt_ingress_transfers(
    attempt: Any,
) -> tuple[IngressTensorLease, ...]:
    """Return the optional, exact ingress transfers declared by an attempt."""
    value = getattr(attempt, "ingress_transfers", ())
    if not isinstance(value, (tuple, list)) or any(
        not isinstance(item, IngressTensorLease) for item in value
    ):
        raise ResidentStateEngineError(
            "resident attempt ingress_transfers must contain ingress leases"
        )
    return tuple(value)


class ResidentStateEngine(Protocol):
    """Physical state engine subordinate to ``ProcessAuthority``.

    ``prepare`` may fail and ``abort`` may discard private work.  ``commit`` is
    called only while the authority holds its publication guard and therefore
    must reduce to exception-free local publication after successful prepare.
    Park and restore do not change ``version``.  The engine owns the parked
    bytes, while the authority owns the opaque capacity lease that permits
    those bytes to exist.  A verified ingress transfer is only a per-attempt
    private candidate: the CPU value snapshot remains authority-owned through
    receipt publication and acknowledgement-loss replay.
    """

    name: str
    discipline: str

    @property
    def creation_identity(self) -> str: ...

    @property
    def version(self) -> int: ...

    @property
    def residency(self) -> str: ...

    def seed(self, bundle: ContinuationBundle, *, device: torch.device) -> None: ...

    def prepare(
        self, *, spec: TransitionSpec, inputs: Mapping[str, Any],
        ingress_certifier: object | None = None,
    ) -> ResidentAttempt: ...

    def validate(self, attempt: ResidentAttempt) -> None: ...

    def commit(self, attempt: ResidentAttempt) -> None: ...

    def abort(self, attempt: Optional[ResidentAttempt] = None) -> None: ...

    def snapshot(self) -> ContinuationBundle: ...

    def park_payload_nbytes(self) -> int: ...

    def park(self) -> None: ...

    def restore(self) -> None: ...

    def destroy(self) -> None: ...

    def stats(self) -> Mapping[str, Any]: ...


def require_resident_state_engine(engine: Any) -> ResidentStateEngine:
    """Validate the small structural contract before creating process state.

    Protocol checks alone do not validate data attributes.  Fail closed here,
    before a session or storage lease is installed.
    """

    required_methods = (
        "seed", "prepare", "validate", "commit", "abort", "snapshot",
        "park_payload_nbytes", "park", "restore", "destroy", "stats",
    )
    if any(not callable(getattr(engine, method, None)) for method in required_methods):
        raise TypeError("resident_engine does not implement ResidentStateEngine")
    for field in ("name", "discipline", "creation_identity"):
        value = getattr(engine, field, None)
        if type(value) is not str or not value:
            raise TypeError(f"resident_engine must expose a non-empty {field}")
    return engine


class FunctionalReplaceStateEngine(ABC):
    """Reusable transaction skeleton for private-result pointer replacement.

    A subclass performs workload-specific execution and validation in
    ``prepare``.  This base class protects the generic invariant: committed
    input storages are unchanged and the candidate is physically private
    before the authority swaps the committed root.
    """

    discipline = "functional_replace/v1"

    def _functional_replace_init(self) -> None:
        """Initialize publication bookkeeping from a concrete constructor."""
        self._validated_attempt: Optional[ResidentAttempt] = None

    @abstractmethod
    def _committed_tensors(self) -> Mapping[str, torch.Tensor]:
        """Return authoritative tensors and never a mutable container alias."""

    @abstractmethod
    def _committed_versions(self) -> Mapping[str, int]:
        """Return tensor mutation counters recorded at the last publication."""

    @abstractmethod
    def _install_private_attempt(self, attempt: ResidentAttempt) -> None:
        """Perform the prepared, exception-free pointer/metadata swap."""

    def _validate_prepared_attempt(self, attempt: ResidentAttempt) -> None:
        """Optional workload-specific validation before the guarded commit."""

    def _discard_private_attempt(
        self, attempt: Optional[ResidentAttempt],
    ) -> None:
        """Optional subclass cleanup/counters after authority abort."""

    def _validate_private_attempt(self, attempt: ResidentAttempt) -> None:
        candidate = getattr(attempt, "tensors", None)
        if not isinstance(candidate, Mapping) or not candidate:
            raise ResidentStateEngineError(
                "functional replacement attempt lacks private tensors"
            )
        committed = self._committed_tensors()
        expected = dict(self._committed_versions())
        current = {name: int(tensor._version) for name, tensor in committed.items()}
        if current != expected:
            raise ResidentStateEngineError(
                "committed storage changed before functional publication"
            )
        committed_storages = {
            int(tensor.untyped_storage()._cdata)
            for tensor in committed.values() if tensor.numel()
        }
        for name, tensor in candidate.items():
            if type(name) is not str or not torch.is_tensor(tensor):
                raise ResidentStateEngineError(
                    "functional replacement tensors require string names"
                )
            if tensor.numel() and int(tensor.untyped_storage()._cdata) in committed_storages:
                raise ResidentStateEngineError(
                    "functional replacement aliases committed storage"
                )
        root = getattr(attempt, "content_root", None)
        if type(root) is not str or not root:
            raise ResidentStateEngineError(
                "functional replacement lacks a content commitment"
            )

    def validate(self, attempt: ResidentAttempt) -> None:
        """Perform every fallible check before entering publication guard."""
        # A failed later validation must not leave an earlier attempt armed.
        self._validated_attempt = None
        self._validate_private_attempt(attempt)
        self._validate_prepared_attempt(attempt)
        self._validated_attempt = attempt

    def commit(self, attempt: ResidentAttempt) -> None:
        """Publish one already validated private root.

        The identity assertion detects misuse by callers outside
        ``ProcessAuthority``.  On the authority path it is an invariant check;
        workload validation, allocation, hashing and synchronization have all
        completed before the publication guard is acquired.
        """

        if getattr(self, "_validated_attempt", None) is not attempt:
            raise ResidentStateEngineError(
                "functional replacement attempt was not validated"
            )
        self._validated_attempt = None
        self._install_private_attempt(attempt)

    def abort(self, attempt: Optional[ResidentAttempt] = None) -> None:
        """Invalidate publication permission and discard private work."""

        if getattr(self, "_validated_attempt", None) is attempt:
            self._validated_attempt = None
        self._discard_private_attempt(attempt)


__all__ = [
    "FunctionalReplaceStateEngine",
    "ResidentAttempt",
    "ResidentStateEngine",
    "ResidentStateEngineError",
    "require_resident_state_engine",
    "resident_attempt_ingress_transfers",
    "validate_resident_attempt",
]
