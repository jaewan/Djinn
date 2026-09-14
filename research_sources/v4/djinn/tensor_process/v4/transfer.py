"""Receiver-owned pinned ingress pool and asynchronous copy/reclaim engine."""
from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
from types import MappingProxyType
from typing import Any, Mapping

import torch

from ..resources import DeviceResourceLedger, ResourceLease
from .contract import TerminalCompletion
from .ingress import canonical_cpu_request_digest
from .profiling import CausalHostRecorder
from .transaction import AttemptPermit


class TransferEngineError(RuntimeError):
    pass


@dataclass(frozen=True)
class TransferSchema:
    fields: tuple[tuple[str, str, tuple[int, ...]], ...]

    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> "TransferSchema":
        fields = []
        for name in sorted(inputs):
            value = inputs[name]
            if type(name) is not str or not name:
                raise TransferEngineError("input names must be non-empty strings")
            if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
                raise TransferEngineError("transfer inputs must be CPU tensors")
            fields.append((name, str(value.dtype), tuple(value.shape)))
        if not fields:
            raise TransferEngineError("transfer schema requires a tensor")
        return cls(tuple(fields))

    @property
    def nbytes(self) -> int:
        total = 0
        for _, dtype_name, shape in self.fields:
            dtype = getattr(torch, dtype_name.removeprefix("torch."))
            count = 1
            for extent in shape:
                count *= extent
            total += count * torch.empty((), dtype=dtype).element_size()
        return total


@dataclass
class _TransferBuffer:
    buffer_id: str
    schema: TransferSchema
    pinned: dict[str, torch.Tensor]
    device: dict[str, torch.Tensor]
    pinned_lease: ResourceLease | None
    device_lease: ResourceLease | None
    generation: int = 0
    leased: bool = False
    claim_token: object | None = None


@dataclass(frozen=True)
class IngressBatch:
    request_digest: str
    buffers: Mapping[str, torch.Tensor]
    readiness: TerminalCompletion
    buffer_id: str
    generation: int
    nbytes: int
    _buffer: _TransferBuffer
    _engine: "TransferEngine"

    def release(self, terminal: TerminalCompletion | None = None) -> None:
        self._engine.release(self, terminal=terminal)


@dataclass(frozen=True)
class _ResolvedReceiverIngress:
    """Internal immutable resolution consumed exactly once by the runtime."""

    inputs: Mapping[str, torch.Tensor]
    readiness: TerminalCompletion
    release: Any
    storage_identities: tuple[int, ...]


class ReceiverIngressHandle:
    """Opaque request-bound receiver custody; it exposes no mutable tensors."""

    __slots__ = (
        "process_id", "request_digest", "permit_nonce", "buffer_id",
        "generation", "nbytes", "_batch", "_engine", "_mint_token", "_sealed",
    )

    def __init__(
        self, process_id: str, request_digest: str, permit_nonce: str,
        buffer_id: str, generation: int, nbytes: int,
        batch: IngressBatch, engine: "TransferEngine", *, authority: object,
    ) -> None:
        if authority is not engine._handle_mint_token:
            raise TransferEngineError(
                "receiver ingress handles can only be minted by the receiver"
            )
        object.__setattr__(self, "process_id", process_id)
        object.__setattr__(self, "request_digest", request_digest)
        object.__setattr__(self, "permit_nonce", permit_nonce)
        object.__setattr__(self, "buffer_id", buffer_id)
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "nbytes", nbytes)
        object.__setattr__(self, "_batch", batch)
        object.__setattr__(self, "_engine", engine)
        object.__setattr__(self, "_mint_token", authority)
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_sealed", False):
            raise AttributeError("receiver ingress handles are immutable")
        object.__setattr__(self, name, value)

    def resolve(self, permit: AttemptPermit) -> _ResolvedReceiverIngress:
        return self._engine.resolve(self, permit=permit)

    def release(self, terminal: TerminalCompletion | None = None) -> None:
        self._engine.release_handle(self, terminal=terminal)


class StagedReceiverIngressHandle:
    """Opaque receiver snapshot awaiting one authority permit binding."""

    __slots__ = ("request_digest", "nbytes", "_batch", "_engine", "_token")

    def __init__(
        self, batch: IngressBatch, engine: "TransferEngine", *, token: object,
    ) -> None:
        if token is not engine._handle_mint_token:
            raise TransferEngineError("staged ingress can only be minted by receiver")
        self.request_digest = batch.request_digest
        self.nbytes = batch.nbytes
        self._batch = batch
        self._engine = engine
        self._token = token

    def bind(self, permit: AttemptPermit) -> ReceiverIngressHandle:
        return self._engine.bind_staged(self, permit=permit)

    def release(self) -> None:
        self._engine.release_staged(self)


@dataclass(frozen=True)
class _Reclaim:
    batch: IngressBatch
    terminal: TerminalCompletion | None


@dataclass(frozen=True)
class _IngressClaim:
    batch: IngressBatch
    token: object
    engine: "TransferEngine"

    def release(self, terminal: TerminalCompletion | None = None) -> None:
        self.engine._release_claim(self, terminal=terminal)


class TransferPoolAdmission:
    """Rollback-capable schema warmup owned by an application factory."""

    def __init__(
        self, engine: "TransferEngine", schema: TransferSchema, prior_count: int,
    ) -> None:
        self.engine = engine
        self.schema = schema
        self.prior_count = prior_count
        self._active = True

    @property
    def identity(self):
        return self.engine.schema_pool_identity(self.schema)

    def commit(self) -> None:
        self._active = False

    def rollback(self) -> None:
        if self._active:
            self.engine._trim_schema(self.schema, self.prior_count)
            self._active = False


_STOP = object()


class TransferEngine:
    """Fixed-schema receiver buffers with one copy stream and readiness event."""

    def __init__(
        self, *, device: torch.device | str, owner: str,
        ledger: DeviceResourceLedger | None = None,
    ) -> None:
        if type(owner) is not str or not owner:
            raise ValueError("transfer owner is required")
        normalized = torch.device(device)
        if normalized.type == "cuda":
            if not torch.cuda.is_available():
                raise TransferEngineError("CUDA transfer engine requires CUDA")
            normalized = torch.device(
                "cuda", torch.cuda.current_device()
                if normalized.index is None else normalized.index,
            )
        elif normalized.type != "cpu":
            raise TransferEngineError("transfer engine supports CPU and CUDA")
        self.device = normalized
        self.owner = owner
        self.ledger = ledger
        self.stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda" else None
        )
        self._lock = threading.RLock()
        self._available: dict[TransferSchema, queue.Queue[_TransferBuffer]] = {}
        self._buffers: dict[str, _TransferBuffer] = {}
        self._next_buffer = 0
        self._allocations = 0
        self._h2d_bytes = 0
        self._closed = False
        self._failure: BaseException | None = None
        self._handle_mint_token = object()
        self._reclaims: queue.Queue[_Reclaim | object] = queue.Queue()
        self._reclaimer = threading.Thread(
            target=self._reclaim_loop, name=f"{owner}-transfer-reclaimer",
            daemon=True,
        )
        self._reclaimer.start()

    @property
    def allocations(self) -> int:
        with self._lock:
            return self._allocations

    @property
    def h2d_bytes(self) -> int:
        with self._lock:
            return self._h2d_bytes

    @property
    def buffer_pool_identity(
        self,
    ) -> tuple[tuple[tuple[tuple[str, str, tuple[int, ...]], ...], int, int], ...]:
        """Immutable schema/count evidence without exposing owned buffers."""
        with self._lock:
            counts: dict[TransferSchema, int] = {}
            for buffer in self._buffers.values():
                counts[buffer.schema] = counts.get(buffer.schema, 0) + 1
            return tuple(sorted(
                (
                    schema.fields, count, schema.nbytes,
                ) for schema, count in counts.items()
            ))

    def schema_pool_identity(
        self, schema: TransferSchema,
    ) -> tuple[tuple[tuple[str, str, tuple[int, ...]], ...], int, int]:
        if not isinstance(schema, TransferSchema):
            raise TypeError("pool identity requires a transfer schema")
        with self._lock:
            count = sum(buffer.schema == schema for buffer in self._buffers.values())
            return schema.fields, count, schema.nbytes

    def admit_schema(
        self, example_inputs: Mapping[str, Any], *, buffers: int = 2,
    ) -> TransferPoolAdmission:
        schema = TransferSchema.from_inputs(example_inputs)
        with self._lock:
            prior = sum(buffer.schema == schema for buffer in self._buffers.values())
            self.warm(example_inputs, buffers=buffers)
            return TransferPoolAdmission(self, schema, prior)

    def _trim_schema(self, schema: TransferSchema, count: int) -> None:
        """Rollback only newly warmed, never leased, receiver buffers."""
        with self._lock:
            members = [
                buffer for buffer in self._buffers.values()
                if buffer.schema == schema
            ]
            if count < 0 or count > len(members):
                raise TransferEngineError("receiver rollback count is invalid")
            remove = members[count:]
            if any(buffer.leased or buffer.claim_token is not None for buffer in remove):
                raise TransferEngineError("cannot rollback a leased receiver buffer")
            pool = self._available[schema]
            available = []
            while not pool.empty():
                available.append(pool.get_nowait())
            remove_ids = {buffer.buffer_id for buffer in remove}
            for buffer in available:
                if buffer.buffer_id not in remove_ids:
                    pool.put(buffer)
            for buffer in remove:
                self._buffers.pop(buffer.buffer_id)
            if count == 0:
                self._available.pop(schema, None)
            self._allocations -= sum(
                len(buffer.pinned) + len(buffer.device) for buffer in remove
            )
        for buffer in remove:
            for lease in (buffer.pinned_lease, buffer.device_lease):
                if lease is not None:
                    lease.ledger.release(lease)

    def warm(self, example_inputs: Mapping[str, Any], *, buffers: int = 2) -> TransferSchema:
        if type(buffers) is not int or buffers < 1:
            raise ValueError("transfer buffer count must be positive")
        schema = TransferSchema.from_inputs(example_inputs)
        with self._lock:
            if self._closed:
                raise TransferEngineError("transfer engine is closed")
            if self._failure is not None:
                raise TransferEngineError("transfer engine is quarantined")
            pool = self._available.setdefault(schema, queue.Queue())
            existing = sum(buffer.schema == schema for buffer in self._buffers.values())
            created: list[_TransferBuffer] = []
            try:
                for ordinal in range(existing, buffers):
                    pinned_lease = device_lease = None
                    if self.ledger is not None:
                        pinned_lease = self.ledger.reserve(
                            category="WARM_PINNED_HOST", owner=self.owner,
                            nbytes=schema.nbytes,
                        )
                        try:
                            device_lease = self.ledger.reserve(
                                category="INGRESS", owner=self.owner,
                                nbytes=schema.nbytes,
                            )
                        except BaseException:
                            self.ledger.release(pinned_lease)
                            raise
                    try:
                        pinned = {}
                        device = {}
                        for name, dtype_name, shape in schema.fields:
                            dtype = getattr(torch, dtype_name.removeprefix("torch."))
                            pinned[name] = torch.empty(
                                shape, dtype=dtype, device="cpu",
                                pin_memory=self.device.type == "cuda",
                            )
                            device[name] = torch.empty(
                                shape, dtype=dtype, device=self.device,
                            )
                    except BaseException:
                        for lease in (pinned_lease, device_lease):
                            if lease is not None:
                                lease.ledger.release(lease)
                        raise
                    created.append(_TransferBuffer(
                        f"transfer-{self._next_buffer + ordinal - existing}",
                        schema, pinned, device, pinned_lease, device_lease,
                    ))
            except BaseException:
                for buffer in created:
                    for lease in (buffer.pinned_lease, buffer.device_lease):
                        if lease is not None:
                            lease.ledger.release(lease)
                raise
            self._next_buffer += len(created)
            for buffer in created:
                self._buffers[buffer.buffer_id] = buffer
                pool.put(buffer)
                self._allocations += len(buffer.pinned) + len(buffer.device)
        return schema

    def receive(
        self, inputs: Mapping[str, Any], *, timeout: float | None = None,
        host_trace: CausalHostRecorder | None = None,
    ) -> IngressBatch:
        if host_trace is not None and type(host_trace) is not CausalHostRecorder:
            raise TransferEngineError("host trace is not runtime-owned")
        schema = TransferSchema.from_inputs(inputs)
        with self._lock:
            if self._closed:
                raise TransferEngineError("transfer engine is closed")
            if self._failure is not None:
                raise TransferEngineError("transfer engine is quarantined")
            pool = self._available.get(schema)
            if pool is None:
                raise TransferEngineError("transfer schema was not warmed")
        if host_trace is not None:
            host_trace.begin("ingress_reserve")
        try:
            try:
                buffer = pool.get(timeout=timeout)
            except queue.Empty as exc:
                raise TransferEngineError("receiver buffer pool is exhausted") from exc
            with self._lock:
                # Dequeue and lease are one logical transition with respect to
                # close/quarantine.  A close that won the race may have already
                # released this buffer's physical resource tickets.
                if self._closed:
                    raise TransferEngineError("transfer engine is closed")
                if self._failure is not None:
                    pool.put(buffer)
                    raise TransferEngineError("transfer engine is quarantined")
                if self._buffers.get(buffer.buffer_id) is not buffer or buffer.leased:
                    raise TransferEngineError("transfer buffer pool corruption")
                buffer.leased = True
                buffer.claim_token = None
                buffer.generation += 1
        finally:
            if host_trace is not None:
                host_trace.end("ingress_reserve")
        try:
            if host_trace is not None:
                host_trace.begin("request_auth_hash")
            try:
                for name in sorted(buffer.pinned):
                    buffer.pinned[name].copy_(inputs[name])
                # Bind identity to the exact receiver-owned CPU snapshot that is
                # transferred. Hashing caller storage before this copy permits a
                # concurrent mutation to make authenticated bytes and device
                # custody diverge.
                digest = canonical_cpu_request_digest(buffer.pinned)
            finally:
                if host_trace is not None:
                    host_trace.end("request_auth_hash")
            if host_trace is not None:
                host_trace.begin("ingress_h2d")
            try:
                if self.stream is not None:
                    with torch.cuda.stream(self.stream):
                        for name in sorted(buffer.device):
                            buffer.device[name].copy_(
                                buffer.pinned[name], non_blocking=True,
                            )
                    readiness = TerminalCompletion.record_cuda(stream=self.stream)
                    with self._lock:
                        self._h2d_bytes += schema.nbytes
                else:
                    for name in sorted(buffer.device):
                        buffer.device[name].copy_(buffer.pinned[name])
                    readiness = TerminalCompletion.completed()
            finally:
                if host_trace is not None:
                    host_trace.end("ingress_h2d")
            return IngressBatch(
                digest, MappingProxyType(dict(buffer.device)), readiness,
                buffer.buffer_id, buffer.generation, schema.nbytes, buffer, self,
            )
        except BaseException:
            with self._lock:
                buffer.leased = False
                buffer.claim_token = None
                pool.put(buffer)
            raise

    def receive_bound(
        self, inputs: Mapping[str, Any], *, permit: AttemptPermit,
        timeout: float | None = None,
    ) -> ReceiverIngressHandle:
        if not isinstance(permit, AttemptPermit):
            raise TypeError("bound ingress requires an authority attempt permit")
        staged = self.stage(inputs, timeout=timeout)
        try:
            return staged.bind(permit)
        except BaseException:
            staged.release()
            raise

    def stage(
        self, inputs: Mapping[str, Any], *, timeout: float | None = None,
        host_trace: CausalHostRecorder | None = None,
    ) -> StagedReceiverIngressHandle:
        batch = self.receive(
            inputs, timeout=timeout, host_trace=host_trace,
        )
        return StagedReceiverIngressHandle(
            batch, self, token=self._handle_mint_token,
        )

    def bind_staged(
        self, staged: StagedReceiverIngressHandle, *, permit: AttemptPermit,
    ) -> ReceiverIngressHandle:
        if not isinstance(permit, AttemptPermit):
            raise TypeError("staged ingress binding requires an authority permit")
        if (
            not isinstance(staged, StagedReceiverIngressHandle)
            or staged._engine is not self
            or staged._token is not self._handle_mint_token
        ):
            raise TransferEngineError("foreign staged receiver ingress")
        batch = staged._batch
        if batch is None:
            raise TransferEngineError("stale or consumed staged receiver ingress")
        if batch.request_digest != permit.request_digest:
            raise TransferEngineError("receiver request digest differs from permit")
        handle = ReceiverIngressHandle(
            permit.process_id, batch.request_digest, permit.permit_nonce,
            batch.buffer_id, batch.generation, batch.nbytes, batch, self,
            authority=self._handle_mint_token,
        )
        staged._batch = None
        return handle

    def release_staged(self, staged: StagedReceiverIngressHandle) -> None:
        if (
            not isinstance(staged, StagedReceiverIngressHandle)
            or staged._engine is not self
            or staged._token is not self._handle_mint_token
        ):
            raise TransferEngineError("foreign staged receiver ingress")
        batch = staged._batch
        if batch is None:
            return
        staged._batch = None
        self.release(batch)

    def resolve(
        self, handle: ReceiverIngressHandle, *, permit: AttemptPermit,
    ) -> _ResolvedReceiverIngress:
        if (
            not isinstance(handle, ReceiverIngressHandle)
            or handle._engine is not self
            or handle._mint_token is not self._handle_mint_token
        ):
            raise TransferEngineError("foreign receiver ingress handle")
        if not isinstance(permit, AttemptPermit):
            raise TypeError("receiver ingress resolution requires a permit")
        if (
            handle.process_id != permit.process_id
            or handle.request_digest != permit.request_digest
            or handle.permit_nonce != permit.permit_nonce
        ):
            raise TransferEngineError("receiver ingress belongs to another attempt")
        batch = handle._batch
        buffer = batch._buffer
        with self._lock:
            if (
                batch._engine is not self
                or batch.request_digest != handle.request_digest
                or batch.buffer_id != handle.buffer_id
                or batch.generation != handle.generation
                or batch.nbytes != handle.nbytes
                or batch._buffer is not buffer
                or handle._batch is not batch
                or handle._mint_token is not self._handle_mint_token
                or self._buffers.get(handle.buffer_id) is not buffer
                or not buffer.leased
                or buffer.generation != handle.generation
                or buffer.claim_token is not None
            ):
                raise TransferEngineError("stale or consumed receiver ingress handle")
            if tuple(batch.buffers) != tuple(name for name, *_ in buffer.schema.fields):
                raise TransferEngineError("receiver ingress port topology changed")
            identities = tuple(
                int(batch.buffers[name].untyped_storage()._cdata)
                for name in batch.buffers
            )
            claim = _IngressClaim(batch, object(), self)
            buffer.claim_token = claim.token
        return _ResolvedReceiverIngress(
            batch.buffers, batch.readiness, claim.release, identities,
        )

    def release_handle(
        self, handle: ReceiverIngressHandle,
        *, terminal: TerminalCompletion | None = None,
    ) -> None:
        if (
            not isinstance(handle, ReceiverIngressHandle)
            or handle._engine is not self
            or handle._mint_token is not self._handle_mint_token
        ):
            raise TransferEngineError("foreign receiver ingress handle")
        buffer = handle._batch._buffer
        with self._lock:
            if buffer.claim_token is not None:
                raise TransferEngineError(
                    "runtime-claimed receiver ingress cannot be caller-released"
                )
        self.release(handle._batch, terminal=terminal)

    def _release_claim(
        self, claim: _IngressClaim,
        *, terminal: TerminalCompletion | None = None,
    ) -> None:
        if not isinstance(claim, _IngressClaim) or claim.engine is not self:
            raise TransferEngineError("foreign receiver ingress claim")
        batch = claim.batch
        buffer = batch._buffer
        with self._lock:
            if (
                self._buffers.get(batch.buffer_id) is not buffer
                or not buffer.leased
                or buffer.generation != batch.generation
                or buffer.claim_token is not claim.token
            ):
                raise TransferEngineError("stale receiver ingress claim")
            buffer.claim_token = None
            buffer.leased = False
        self._reclaims.put(_Reclaim(batch, terminal))

    def release(
        self, batch: IngressBatch, *, terminal: TerminalCompletion | None = None,
    ) -> None:
        if not isinstance(batch, IngressBatch) or batch._engine is not self:
            raise TransferEngineError("foreign ingress batch")
        buffer = batch._buffer
        with self._lock:
            if (
                self._buffers.get(batch.buffer_id) is not buffer
                or not buffer.leased or buffer.generation != batch.generation
                or buffer.claim_token is not None
            ):
                raise TransferEngineError("stale or released ingress batch")
            # Reclaimer owns the linear transition from leased back to pooled.
            buffer.leased = False
            buffer.claim_token = None
        self._reclaims.put(_Reclaim(batch, terminal))

    def _reclaim_loop(self) -> None:
        while True:
            item = self._reclaims.get()
            if item is _STOP:
                self._reclaims.task_done()
                return
            assert isinstance(item, _Reclaim)
            try:
                frontier = item.terminal or item.batch.readiness
                frontier.wait_safety()
                buffer = item.batch._buffer
                with self._lock:
                    pool = self._available.get(buffer.schema)
                    if pool is None:
                        raise TransferEngineError("transfer schema disappeared")
                    pool.put(buffer)
            except BaseException as exc:
                with self._lock:
                    if self._failure is None:
                        self._failure = exc
            finally:
                self._reclaims.task_done()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if any(buffer.leased for buffer in self._buffers.values()):
                raise TransferEngineError("transfer engine has leased buffers")
            self._closed = True
        self._reclaims.join()
        self._reclaims.put(_STOP)
        self._reclaimer.join()
        with self._lock:
            if self._failure is not None:
                raise TransferEngineError(
                    "transfer frontier failed; physical resources remain charged"
                ) from self._failure
            for buffer in self._buffers.values():
                for lease in (buffer.pinned_lease, buffer.device_lease):
                    if lease is not None:
                        lease.ledger.release(lease)
            self._buffers = {}
            self._available = {}


__all__ = [
    "IngressBatch", "ReceiverIngressHandle", "TransferEngine",
    "TransferEngineError", "TransferSchema",
]
