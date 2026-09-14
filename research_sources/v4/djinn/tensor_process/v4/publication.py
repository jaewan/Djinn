"""Prepared, exception-atomic publication values for canonical V4 authority."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Callable, Mapping

from ..resources import PreparedResourceTransfer, ResourceLease
from .contract import (
    LifecycleTier, TerminalCompletion, V4ContractError, _deep_freeze,
)
from .transaction import AttemptPermit, ProcessSnapshot
from .backend import PreparedPhysicalCommit


class PublicationError(RuntimeError):
    """A V4 candidate was refused without changing authoritative state."""


@dataclass(frozen=True)
class OutputHandle:
    """Logical name for one authority-owned output artifact."""

    artifact_id: str
    process_id: str
    request_id: str
    nbytes: int
    residency: LifecycleTier

    def __post_init__(self) -> None:
        if any(type(value) is not str or not value for value in (
            self.artifact_id, self.process_id, self.request_id,
        )):
            raise V4ContractError("output handle fields are required")
        if type(self.nbytes) is not int or self.nbytes < 0:
            raise V4ContractError("output byte count must be a non-negative exact integer")
        if not isinstance(self.residency, LifecycleTier):
            raise V4ContractError("output residency is invalid")


@dataclass(frozen=True)
class V4Receipt:
    process_id: str
    request_id: str
    request_digest: str
    root: str
    logical_version: int
    output_handle: OutputHandle
    output_retained: bool = True

    def __post_init__(self) -> None:
        if type(self.output_retained) is not bool:
            raise V4ContractError("receipt output-retention state is invalid")


@dataclass(frozen=True, repr=False)
class OutputArtifact:
    """One immutable output allocation held privately by ProcessAuthority."""

    handle: OutputHandle
    lease: ResourceLease
    _payload: Any = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.lease.category != "OUTPUT":
            raise V4ContractError("output artifact requires an OUTPUT lease")
        if self.lease.nbytes != self.handle.nbytes:
            raise V4ContractError("output lease byte count changed")
        import torch
        if isinstance(self._payload, torch.Tensor):
            if (
                self._payload._base is not None
                or self._payload.storage_offset() != 0
                or not self._payload.is_contiguous()
            ):
                raise V4ContractError("output tensor must own one contiguous allocation")
            if self._payload.untyped_storage().nbytes() != self.handle.nbytes:
                raise V4ContractError("output tensor allocation byte count changed")
        elif type(self._payload) is bytes:
            if len(self._payload) != self.handle.nbytes:
                raise V4ContractError("output byte artifact accounting changed")
        else:
            raise V4ContractError("unsupported output artifact payload")


@dataclass(frozen=True, repr=False)
class OutputView:
    """Opaque lease on one authority-owned replay artifact.

    Returning this object is the zero-copy response path.  Materializing a
    mutable PyTorch tensor is deliberately a separate, caller-owned operation
    and is never described as returning the retained output allocation.
    """

    handle: OutputHandle
    _immutable_payload: Any = field(default=None, repr=False, compare=False)
    _copy_factory: Callable[[], Any] | None = field(
        default=None, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        if self._copy_factory is not None:
            if self._immutable_payload is not None:
                raise PublicationError("output view cannot be immutable and copied")
            if not callable(self._copy_factory):
                raise PublicationError("output copy resolver is invalid")
        elif not _deeply_immutable(self._immutable_payload):
            raise PublicationError("mutable output cannot be retained by a public view")

    @property
    def payload(self) -> Any:
        if self._copy_factory is None:
            return self._immutable_payload
        raise PublicationError(
            "mutable output is opaque; request an explicit owned copy"
        )

    def materialize_tensor(self):
        """Explicitly allocate a caller-owned copy of the replay artifact."""
        import torch
        if self._copy_factory is None:
            raise PublicationError("output artifact is not a tensor")
        value = self._copy_factory()
        if not isinstance(value, torch.Tensor):
            raise PublicationError("output copy resolver returned a non-tensor")
        return value


def _deeply_immutable(value: Any) -> bool:
    if value is None or type(value) in (bytes, str, int, float, bool):
        return True
    if type(value) is tuple:
        return all(_deeply_immutable(member) for member in value)
    if type(value) is frozenset:
        return all(_deeply_immutable(member) for member in value)
    return False


@dataclass(frozen=True, repr=False)
class PreparedPublication:
    """Fully constructed commit package consumed under process→ledger locks."""

    permit: AttemptPermit
    successor: ProcessSnapshot
    receipt: V4Receipt
    output: OutputArtifact
    transfer: PreparedResourceTransfer
    deterministic_effect_metadata: Mapping[str, Any]
    terminal: TerminalCompletion = field(repr=False, compare=False)
    physical_commit: PreparedPhysicalCommit | None = field(
        default=None, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        snapshot = self.successor
        object.__setattr__(
            self, "deterministic_effect_metadata",
            _deep_freeze(self.deterministic_effect_metadata),
        )
        if self.receipt.process_id != self.permit.process_id:
            raise V4ContractError("receipt belongs to another process")
        if self.receipt.request_id != self.permit.request_id:
            raise V4ContractError("receipt belongs to another request")
        if self.receipt.request_digest != self.permit.request_digest:
            raise V4ContractError("receipt request digest changed")
        if snapshot.causal_root != self.receipt.root:
            raise V4ContractError("receipt root differs from successor")
        if snapshot.logical_version != self.permit.base_version + 1:
            raise V4ContractError("successor logical version is not consecutive")
        if snapshot.plan_digest != self.permit.plan_digest:
            raise V4ContractError("successor plan changed")
        if self.receipt.logical_version != snapshot.logical_version:
            raise V4ContractError("receipt logical version differs from successor")
        if self.output.handle != self.receipt.output_handle:
            raise V4ContractError("receipt does not name the prepared output")
        targets = {lease.token: lease for lease in self.transfer.targets}
        required = (*snapshot.resource_leases, self.output.lease)
        if len({lease.token for lease in required}) != len(required):
            raise V4ContractError("publication repeats a resource lease")
        required_by_token = {lease.token: lease for lease in required}
        if targets.get(self.output.lease.token) != self.output.lease:
            raise V4ContractError("output lease is not a prepared target")
        if any(required_by_token.get(token) != target for token, target in targets.items()):
            raise V4ContractError("publication contains untracked resource targets")
        # Successor Data absent from `targets` may be an unchanged predecessor
        # lease. ProcessAuthority validates that exact retained identity.
        ledgers = {id(lease.ledger) for lease in required}
        if len(ledgers) != 1 or id(self.transfer.ledger) not in ledgers:
            raise V4ContractError("publication resources use multiple ledgers")


def output_artifact_id(*, process_id: str, request_id: str,
                       request_digest: str, successor_root: str) -> str:
    material = "\0".join((
        "djinn-v4-output-v1", process_id, request_id, request_digest,
        successor_root,
    )).encode("utf-8")
    return hashlib.sha256(material).hexdigest()
