"""Receiver-owned single-stream execution and terminal-fence provenance.

This is an isolated v1 safety slice.  An authority mints one linear borrow,
runs admitted ATen work on its own stream, and records the terminal event
itself.  Callers never provide a readiness fence.  Raw CUDA extensions,
collectives, CUDA graphs, and libraries which launch work outside ATen are not
observable by this mechanism and are therefore outside the admitted v1 set.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import secrets
import threading
import weakref
from typing import Any, Callable, Generic, TypeVar

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from djinn.core.request_merkle import IngressBatchReadinessFence
from djinn.tensor_process.state_engine import CompletionFence


class ExecutionDomainError(RuntimeError):
    pass


_MINT = object()
_TLS = threading.local()
T = TypeVar("T")


def _tensor_leaves(value: Any):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensor_leaves(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensor_leaves(item)


def _normalize_device(device: torch.device | str) -> torch.device:
    normalized = torch.device(device)
    if normalized.type == "cuda":
        if not torch.cuda.is_available():
            raise ExecutionDomainError("CUDA execution domain requires CUDA")
        index = torch.cuda.current_device() if normalized.index is None else normalized.index
        normalized = torch.device("cuda", index)
    elif normalized.type != "cpu":
        raise ExecutionDomainError("v1 execution domain supports CPU or CUDA only")
    return normalized


@dataclass(frozen=True)
class ExecutionDomainDescriptor:
    identity_digest: str
    device: str
    policy: str = "RECEIVER_OWNED_SINGLE_STREAM_ATEN_V1"


class DomainTerminalFence(CompletionFence):
    """Authority-minted terminal proof registered by object identity."""

    def __init__(
        self, *, mint: object, domain_digest: str, device: torch.device,
        sequence: int, event: torch.cuda.Event | None,
    ) -> None:
        if mint is not _MINT:
            raise ExecutionDomainError("terminal fences are authority-minted")
        super().__init__()
        self._domain_digest = domain_digest
        self._device = torch.device(device)
        self._sequence = sequence
        self._event = event

    @property
    def domain_digest(self) -> str:
        return self._domain_digest

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def sequence(self) -> int:
        return self._sequence

    def _wait_impl(self) -> None:
        if self._event is not None:
            self._event.synchronize()


@dataclass(frozen=True)
class ExecutionResult(Generic[T]):
    value: T
    completion_fence: DomainTerminalFence


class _OwnedStreamDispatchMode(TorchDispatchMode):
    """Reject ATen work which escapes the domain device or CUDA stream."""

    def __init__(self, domain: "SingleStreamExecutionDomain") -> None:
        super().__init__()
        self._domain = domain

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        kwargs = {} if kwargs is None else kwargs
        self._domain._validate_dispatch_context(args, kwargs)
        result = func(*args, **kwargs)
        self._domain._validate_tensor_devices(result)
        return result


class ExecutionBorrow:
    """Linear authority-minted permission for exactly one submission."""

    def __init__(
        self, *, mint: object, domain: "SingleStreamExecutionDomain",
        sequence: int, readiness: IngressBatchReadinessFence | None,
    ) -> None:
        if mint is not _MINT:
            raise ExecutionDomainError("execution borrows are authority-minted")
        self._domain: SingleStreamExecutionDomain | None = domain
        self._sequence = sequence
        self._readiness = readiness
        self._state = "MINTED"

    @property
    def sequence(self) -> int:
        return self._sequence

    @property
    def state(self) -> str:
        return self._state

    def execute(self, admitted_work: Callable[[], T]) -> ExecutionResult[T]:
        if not callable(admitted_work):
            raise ExecutionDomainError("admitted work must be callable")
        domain = self._domain
        if domain is None or self._state != "MINTED":
            raise ExecutionDomainError("execution borrow is not executable")
        self._state = "EXECUTING"
        try:
            value, fence = domain._execute(self, admitted_work)
        except BaseException:
            self._domain = None
            self._state = "FAILED"
            raise
        self._domain = None
        self._state = "CLOSED"
        return ExecutionResult(value=value, completion_fence=fence)

    def abort(self) -> None:
        domain = self._domain
        if domain is None or self._state != "MINTED":
            raise ExecutionDomainError("execution borrow is not abortable")
        domain._abort(self)
        self._domain = None
        self._state = "ABORTED"


class SingleStreamExecutionDomain:
    """One receiver-owned stream and serial authority submission point."""

    def __init__(self, *, device: torch.device | str) -> None:
        self.device = _normalize_device(device)
        nonce = secrets.token_bytes(32)
        identity = hashlib.sha256(
            b"djinn/execution-domain/v1\0" + str(self.device).encode() + nonce
        ).hexdigest()
        self.descriptor = ExecutionDomainDescriptor(
            identity_digest=identity, device=str(self.device),
        )
        self._stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda" else None
        )
        self._lock = threading.RLock()
        self._submission_lock = threading.Lock()
        self._next_sequence = 0
        self._active: ExecutionBorrow | None = None
        self._quarantined = False
        self._quarantine_reason: str | None = None
        self._issued: weakref.WeakValueDictionary[int, DomainTerminalFence] = (
            weakref.WeakValueDictionary()
        )
        self._drained_failures: dict[int, DomainTerminalFence] = {}

    @property
    def stream_identity(self) -> int | None:
        return None if self._stream is None else int(self._stream.cuda_stream)

    @property
    def quarantined(self) -> bool:
        with self._lock:
            return self._quarantined

    @property
    def quarantine_reason(self) -> str | None:
        with self._lock:
            return self._quarantine_reason

    def quarantine(self, reason: str) -> None:
        """Permanently refuse future work after a worker-fatal invariant."""

        if type(reason) is not str or not reason:
            raise ExecutionDomainError("quarantine reason is required")
        with self._lock:
            self._quarantined = True
            if self._quarantine_reason is None:
                self._quarantine_reason = reason

    def acquire(
        self, *, readiness: IngressBatchReadinessFence | None = None,
    ) -> ExecutionBorrow:
        if getattr(_TLS, "active_domain", None) is not None:
            raise ExecutionDomainError("nested execution domains are forbidden in v1")
        with self._lock:
            if self._quarantined:
                raise ExecutionDomainError("execution domain is quarantined")
            if self._active is not None:
                raise ExecutionDomainError("execution domain already has an active borrow")
            self._next_sequence += 1
            borrow = ExecutionBorrow(
                mint=_MINT, domain=self, sequence=self._next_sequence,
                readiness=readiness,
            )
            self._active = borrow
            return borrow

    def _validate_tensor_devices(self, value: Any) -> None:
        for tensor in _tensor_leaves(value):
            if tensor.device != self.device:
                raise ExecutionDomainError(
                    f"ATen tensor escaped execution device: {tensor.device} != {self.device}"
                )

    def _validate_dispatch_context(self, args: Any, kwargs: Any) -> None:
        if getattr(_TLS, "active_domain", None) is not self:
            raise ExecutionDomainError("ATen dispatch is outside its execution borrow")
        self._validate_tensor_devices((args, kwargs))
        if self.device.type == "cuda":
            assert self._stream is not None
            current = torch.cuda.current_stream(self.device)
            if int(current.cuda_stream) != int(self._stream.cuda_stream):
                raise ExecutionDomainError(
                    "side-stream ATen work is forbidden in execution-domain v1"
                )

    def _record_terminal(self, sequence: int) -> DomainTerminalFence:
        event = None
        if self.device.type == "cuda":
            assert self._stream is not None
            current = torch.cuda.current_stream(self.device)
            if int(current.cuda_stream) != int(self._stream.cuda_stream):
                raise ExecutionDomainError("execution stream changed before terminal record")
            event = torch.cuda.Event(blocking=False, enable_timing=False)
            event.record(self._stream)
        fence = DomainTerminalFence(
            mint=_MINT, domain_digest=self.descriptor.identity_digest,
            device=self.device, sequence=sequence, event=event,
        )
        if self.device.type == "cpu":
            fence.wait()
        with self._lock:
            self._issued[sequence] = fence
        return fence

    def _execute(
        self, borrow: ExecutionBorrow, admitted_work: Callable[[], T],
    ) -> tuple[T, DomainTerminalFence]:
        if getattr(_TLS, "active_domain", None) is not None:
            self._fail_active(borrow)
            raise ExecutionDomainError("nested execution domains are forbidden in v1")
        with self._submission_lock:
            with self._lock:
                if self._active is not borrow:
                    raise ExecutionDomainError("execution borrow authority changed")
            _TLS.active_domain = self
            fence: DomainTerminalFence | None = None
            try:
                if self.device.type == "cuda":
                    assert self._stream is not None
                    with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
                        if borrow._readiness is not None:
                            borrow._readiness._join_owned_stream(
                                device=self.device, stream=self._stream,
                                domain_digest=self.descriptor.identity_digest,
                                sequence=borrow.sequence,
                            )
                        with _OwnedStreamDispatchMode(self):
                            value = admitted_work()
                            self._validate_tensor_devices(value)
                        fence = self._record_terminal(borrow.sequence)
                else:
                    if borrow._readiness is not None:
                        borrow._readiness._join_owned_stream(
                            device=self.device, stream=None,
                            domain_digest=self.descriptor.identity_digest,
                            sequence=borrow.sequence,
                        )
                    with _OwnedStreamDispatchMode(self):
                        value = admitted_work()
                        self._validate_tensor_devices(value)
                    fence = self._record_terminal(borrow.sequence)
            except BaseException:
                # Drain all work which was admitted on the owned stream before
                # returning its borrow slot or allowing candidate cleanup.
                try:
                    try:
                        if fence is None:
                            if self.device.type == "cuda":
                                assert self._stream is not None
                                with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
                                    fence = self._record_terminal(borrow.sequence)
                            else:
                                fence = self._record_terminal(borrow.sequence)
                        fence.wait()
                        with self._lock:
                            self._drained_failures[borrow.sequence] = fence
                    except BaseException:
                        # Failure to mint or drain a terminal proof leaves the
                        # stream frontier unknown. Never admit another
                        # transaction afterward.
                        with self._lock:
                            self._quarantined = True
                            if self._quarantine_reason is None:
                                self._quarantine_reason = (
                                    "terminal frontier could not be minted or drained"
                                )
                        raise
                finally:
                    _TLS.active_domain = None
                    self._finish_active(borrow)
                raise
            _TLS.active_domain = None
            self._finish_active(borrow)
            assert fence is not None
            return value, fence

    def _finish_active(self, borrow: ExecutionBorrow) -> None:
        with self._lock:
            if self._active is not borrow:
                raise ExecutionDomainError("execution borrow authority changed")
            self._active = None

    def _fail_active(self, borrow: ExecutionBorrow) -> None:
        with self._lock:
            if self._active is borrow:
                self._active = None

    def _abort(self, borrow: ExecutionBorrow) -> None:
        with self._lock:
            if self._active is not borrow:
                raise ExecutionDomainError("execution borrow authority changed")
            self._active = None

    def validate_terminal(
        self, fence: CompletionFence, *, expected_sequence: int,
        require_complete: bool = False,
    ) -> DomainTerminalFence:
        if not isinstance(fence, DomainTerminalFence):
            raise ExecutionDomainError("terminal fence has the wrong authority type")
        if fence.domain_digest != self.descriptor.identity_digest:
            raise ExecutionDomainError("terminal fence belongs to another domain")
        if fence.device != self.device:
            raise ExecutionDomainError("terminal fence belongs to another device")
        if fence.sequence != expected_sequence:
            raise ExecutionDomainError("terminal fence sequence differs")
        with self._lock:
            if self._issued.get(expected_sequence) is not fence:
                raise ExecutionDomainError(
                    "terminal fence is not registered by this authority"
                )
        if require_complete and not fence.complete:
            raise ExecutionDomainError("terminal fence is incomplete")
        return fence

    def wait_terminal(
        self, fence: CompletionFence, *, expected_sequence: int,
    ) -> DomainTerminalFence:
        """Validate and drain one authority-issued terminal frontier.

        A CUDA asynchronous failure commonly appears only while synchronizing
        an otherwise valid recorded event.  Once that happens the frontier is
        unknown: quarantine the domain before propagating the failure so no
        caller can reopen or release storage based on an older proof.
        """

        try:
            terminal = self.validate_terminal(
                fence, expected_sequence=expected_sequence,
            )
            terminal.wait()
            return self.validate_terminal(
                terminal, expected_sequence=expected_sequence,
                require_complete=True,
            )
        except BaseException:
            with self._lock:
                self._quarantined = True
                if self._quarantine_reason is None:
                    self._quarantine_reason = "terminal wait failed"
            raise

    def release_ingress(
        self, readiness: IngressBatchReadinessFence,
        fence: CompletionFence, *, expected_sequence: int,
    ) -> None:
        """Retire one joined ingress batch under this exact terminal proof."""

        if not isinstance(readiness, IngressBatchReadinessFence):
            raise ExecutionDomainError("ingress readiness has the wrong authority")
        terminal = self.validate_terminal(
            fence, expected_sequence=expected_sequence, require_complete=True,
        )
        readiness._batch._release_after_domain(
            domain_digest=terminal.domain_digest,
            sequence=terminal.sequence, device=terminal.device,
        )

    def claim_drained_failure(self, *, sequence: int) -> DomainTerminalFence:
        """Consume the exact completed frontier from one failed submission.

        This lets a higher-level transition release its source snapshot pin
        without fabricating an immediate fence after callback failure. Unknown
        frontiers are never entered here because they quarantine the domain
        before a completed proof is registered.
        """

        try:
            with self._lock:
                if self._quarantined:
                    raise ExecutionDomainError(
                        "quarantined domain has no releasable failed frontier"
                    )
                try:
                    fence = self._drained_failures.pop(sequence)
                except KeyError as exc:
                    raise ExecutionDomainError(
                        "failed execution frontier is unavailable"
                    ) from exc
            return self.validate_terminal(
                fence, expected_sequence=sequence, require_complete=True,
            )
        except BaseException:
            with self._lock:
                self._quarantined = True
                if self._quarantine_reason is None:
                    self._quarantine_reason = (
                        "failed execution frontier could not be claimed"
                    )
            raise


__all__ = [
    "DomainTerminalFence", "ExecutionBorrow", "ExecutionDomainDescriptor",
    "ExecutionDomainError", "ExecutionResult", "SingleStreamExecutionDomain",
]
