"""Bit-exact Merkle identity for Tensor Process request inputs.

The module separates two facts that were previously conflated:

* a request root used for replay/collision safety; and
* immutable tensor-leaf commitments that a resident engine may consume only
  under an explicit transition contract.

It owns no process capability or lifecycle state.  Authentication of a complete
advance envelope belongs to :class:`ProcessAuthority`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
import json
import struct
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch

from djinn.core.dtype_registry import tensor_to_bytes


REQUEST_MERKLE_SCHEMA = "djinn.tensor-process.request-merkle/v2"
_VERIFIED_INPUT_MINT = object()
_MAX_PINNED_TENSOR_LEAVES = 256


class RequestMerkleError(ValueError):
    """An input cannot be represented by the admitted identity schema."""


@dataclass(frozen=True)
class RequestTensorCommitment:
    path: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    payload_sha256: str
    tensor_object_id: int
    tensor_version: int


@dataclass(frozen=True)
class RequestMerkleAccounting:
    tensor_d2h_bytes: int = 0
    tensor_hash_bytes: int = 0
    cpu_snapshot_bytes: int = 0
    pinned_snapshot_bytes: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "tensor_d2h_bytes": int(self.tensor_d2h_bytes),
            "tensor_hash_bytes": int(self.tensor_hash_bytes),
            "cpu_snapshot_bytes": int(self.cpu_snapshot_bytes),
            "pinned_snapshot_bytes": int(self.pinned_snapshot_bytes),
        }


@dataclass
class _Accounting:
    tensor_d2h_bytes: int = 0
    tensor_hash_bytes: int = 0
    cpu_snapshot_bytes: int = 0
    pinned_snapshot_bytes: int = 0

    def freeze(self) -> RequestMerkleAccounting:
        return RequestMerkleAccounting(
            tensor_d2h_bytes=self.tensor_d2h_bytes,
            tensor_hash_bytes=self.tensor_hash_bytes,
            cpu_snapshot_bytes=self.cpu_snapshot_bytes,
            pinned_snapshot_bytes=self.pinned_snapshot_bytes,
        )


class VerifiedInputMapping(Mapping[str, Any]):
    """Owned CPU input snapshot plus immutable tensor-leaf commitments.

    Instances are created only by this module.  The mapping itself is read-only;
    tensor mutation is detected from the recorded PyTorch mutation counter
    before authority execution and again before certified provenance reuse.
    """

    __slots__ = (
        "_values", "_commitments", "_input_root", "_tensors", "_certifier",
        "_leases", "_closed",
    )

    def __init__(
        self,
        values: Mapping[str, Any],
        commitments: Mapping[str, RequestTensorCommitment],
        input_root: str,
        *,
        _mint_token: object,
        _certifier: object | None,
    ) -> None:
        if _mint_token is not _VERIFIED_INPUT_MINT:
            raise TypeError("VerifiedInputMapping is minted by request ingress only")
        self._values = MappingProxyType(dict(values))
        self._commitments = MappingProxyType(dict(commitments))
        self._input_root = input_root
        self._certifier = _certifier
        self._leases: list[IngressTensorLease] = []
        self._closed = False
        tensors: dict[str, torch.Tensor] = {}
        _collect_tensor_paths(self._values, path="inputs", result=tensors)
        self._tensors = MappingProxyType(tensors)

    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    @property
    def input_root(self) -> str:
        return self._input_root

    def commitment_for_field(self, name: str) -> RequestTensorCommitment:
        commitment = self._commitments.get(_path_child("inputs", name))
        if commitment is None:
            raise RequestMerkleError(f"input field {name!r} is not a tensor leaf")
        return commitment

    def certified_by(self, certifier: object | None) -> bool:
        return certifier is not None and certifier is self._certifier

    def stage_tensor_transfer(
        self, name: str, *, certifier: object, device: torch.device | str,
        start: int = 0, length: int | None = None,
    ) -> tuple["IngressTensorLease", torch.Tensor]:
        """Materialize one whole leaf directly as a final engine candidate.

        The candidate is private to the trusted resident engine.  Same-device
        CPU staging clones for isolation; CPU-to-CUDA performs one H2D and
        deliberately performs no second clone.  The attempt must declare the
        returned lease before ProcessAuthority permits publication.
        """
        if self._closed or not self.certified_by(certifier):
            raise RequestMerkleError("tensor transfer requires live authority certification")
        if type(name) is not str:
            raise TypeError("transferred input field must be an exact str")
        source = self._values.get(name)
        path = _path_child("inputs", name)
        commitment = self._commitments.get(path)
        if commitment is None or not torch.is_tensor(source):
            raise RequestMerkleError(f"input field {name!r} is not a tensor leaf")
        if type(start) is not int or start < 0:
            raise RequestMerkleError("transfer start must be a non-negative exact int")
        if source.ndim == 0:
            if start != 0 or length not in (None, 1):
                raise RequestMerkleError("scalar tensor transfer must cover the whole leaf")
            normalized_length = 1
            extent = source
            whole_leaf = True
        else:
            normalized_length = int(source.shape[0]) - start if length is None else length
            if (
                type(normalized_length) is not int or normalized_length <= 0
                or start + normalized_length > int(source.shape[0])
            ):
                raise RequestMerkleError("tensor transfer extent is outside its leaf")
            extent = source.narrow(0, start, normalized_length)
            whole_leaf = start == 0 and normalized_length == int(source.shape[0])
        end = start + normalized_length
        if any(
            item.path == path and item.state in {"staged", "armed", "committed"}
            and not (end <= item.start or start >= item.end)
            for item in self._leases
        ):
            raise RequestMerkleError("tensor transfer extents may not overlap")
        target = torch.device(device)
        if target.type not in {"cpu", "cuda"}:
            raise RequestMerkleError("tensor transfers support CPU or CUDA targets")
        if target.type == "cuda" and not torch.cuda.is_available():
            raise RequestMerkleError("CUDA tensor transfer requested without CUDA")
        if target == source.device:
            # Transition Python also receives the immutable source mapping.  A
            # distinct CPU candidate prevents a delayed source mutation from
            # changing an engine's prepared/committed state.
            candidate = extent.detach().clone().contiguous()
            transfer_kind = "same_device_private_copy"
        else:
            moved = extent.detach().to(
                device=target, non_blocking=bool(source.is_pinned()),
            ).contiguous()
            candidate = moved
            transfer_kind = (
                "host_to_device_adoption"
                if source.device.type == "cpu" and target.type == "cuda"
                else "device_transfer_adoption"
            )
        if candidate.device.type == "cuda":
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(candidate.device))
            ready.synchronize()
        lease = IngressTensorLease(
            path=path, start=start, end=end, whole_leaf=whole_leaf,
            source=source, candidate=candidate,
            commitment=commitment, transfer_kind=transfer_kind,
            mapping=self, _mint_token=_VERIFIED_INPUT_MINT,
        )
        self._leases.append(lease)
        return lease, candidate

    def stage_tensor_batch(
        self, names: Sequence[str], *, certifier: object,
        device: torch.device | str,
    ) -> "IngressTensorBatch":
        """Stage whole tensor leaves with one receiver-owned readiness fence.

        CUDA allocations and copies are receiver-owned.  Every H2D is enqueued
        on one private copy stream and one event seals the complete batch.  No
        candidate may be consumed until an execution domain joins that event.
        """

        if self._closed or not self.certified_by(certifier):
            raise RequestMerkleError(
                "tensor batch requires live authority certification"
            )
        normalized = tuple(names)
        if (
            not normalized or any(type(name) is not str for name in normalized)
            or len(normalized) != len(set(normalized))
        ):
            raise RequestMerkleError("tensor batch fields must be unique strings")
        target = torch.device(device)
        if target.type == "cuda":
            if not torch.cuda.is_available():
                raise RequestMerkleError("CUDA tensor batch requested without CUDA")
            target = torch.device(
                "cuda", torch.cuda.current_device()
                if target.index is None else target.index,
            )
        elif target.type != "cpu":
            raise RequestMerkleError("tensor batches support CPU or CUDA only")

        sources: list[tuple[str, str, torch.Tensor, RequestTensorCommitment]] = []
        for name in normalized:
            source = self._values.get(name)
            path = _path_child("inputs", name)
            commitment = self._commitments.get(path)
            if commitment is None or not torch.is_tensor(source):
                raise RequestMerkleError(
                    f"input field {name!r} is not a tensor leaf"
                )
            if any(
                item.path == path and item.state in {"staged", "armed", "committed"}
                for item in self._leases
            ):
                raise RequestMerkleError("tensor batch field was already transferred")
            sources.append((name, path, source, commitment))

        copy_stream = None
        event = None
        created: list[IngressTensorLease] = []
        candidates: dict[str, torch.Tensor] = {}
        try:
            if target.type == "cuda":
                copy_stream = torch.cuda.Stream(device=target)
                with torch.cuda.device(target), torch.cuda.stream(copy_stream):
                    for name, path, source, commitment in sources:
                        candidate = torch.empty_like(
                            source, device=target,
                            memory_format=torch.contiguous_format,
                        )
                        candidate.copy_(
                            source, non_blocking=bool(source.is_pinned()),
                        )
                        lease = IngressTensorLease(
                            path=path, start=0,
                            end=(1 if source.ndim == 0 else int(source.shape[0])),
                            whole_leaf=True, source=source, candidate=candidate,
                            commitment=commitment,
                            transfer_kind="host_to_device_batched_adoption",
                            mapping=self, _mint_token=_VERIFIED_INPUT_MINT,
                        )
                        created.append(lease)
                        candidates[name] = candidate
                    event = torch.cuda.Event(blocking=False, enable_timing=False)
                    event.record(copy_stream)
            else:
                for name, path, source, commitment in sources:
                    candidate = source.detach().clone().contiguous()
                    lease = IngressTensorLease(
                        path=path, start=0,
                        end=(1 if source.ndim == 0 else int(source.shape[0])),
                        whole_leaf=True, source=source, candidate=candidate,
                        commitment=commitment,
                        transfer_kind="same_device_batched_private_copy",
                        mapping=self, _mint_token=_VERIFIED_INPUT_MINT,
                    )
                    created.append(lease)
                    candidates[name] = candidate
        except BaseException:
            if event is None and copy_stream is not None:
                event = torch.cuda.Event(blocking=False, enable_timing=False)
                event.record(copy_stream)
            if event is not None:
                event.synchronize()
            for lease in created:
                lease._abort_for(self)
            raise
        self._leases.extend(created)
        return IngressTensorBatch(
            mapping=self, transfers=tuple(created), candidates=candidates,
            target=target, readiness_event=event,
            _mint_token=_VERIFIED_INPUT_MINT,
        )

    def validate_transfers(
        self, transfers: Sequence["IngressTensorLease"], *, certifier: object,
    ) -> None:
        if self._closed or not self.certified_by(certifier):
            raise RequestMerkleError("ingress transfers are not authority-certified")
        offered = tuple(transfers)
        staged = tuple(item for item in self._leases if item.state == "staged")
        if (
            len({id(item) for item in offered}) != len(offered)
            or {id(item) for item in offered} != {id(item) for item in staged}
        ):
            raise RequestMerkleError("attempt must declare every staged ingress transfer once")
        for item in offered:
            item._validate_for(self)

    def arm_transfers(
        self, transfers: Sequence["IngressTensorLease"], *, certifier: object,
    ) -> None:
        """Perform the last fallible checks before guarded engine publication."""
        self.validate_transfers(transfers, certifier=certifier)
        for item in transfers:
            item._arm_for(self)

    def commit_transfers(self, transfers: Sequence["IngressTensorLease"]) -> None:
        """Finish an already armed transfer using assignments only."""
        for item in transfers:
            item._commit_for(self)

    def abort_transfers(self) -> None:
        for item in self._leases:
            item._abort_for(self)
        # Failed attempts may retry the same envelope.  Retain committed
        # tombstones only; aborted leases have already dropped tensor/mapping
        # references and must not accumulate per retry.
        self._leases = [item for item in self._leases if item.state == "committed"]

    def _abort_transfer_set(
        self, transfers: Sequence["IngressTensorLease"],
    ) -> None:
        offered = tuple(transfers)
        if (
            len({id(item) for item in offered}) != len(offered)
            or any(item not in self._leases for item in offered)
        ):
            raise RequestMerkleError("ingress batch transfer set is foreign")
        for item in offered:
            item._abort_for(self)
        self._leases = [item for item in self._leases if item.state != "aborted"]

    def close(self) -> None:
        self.abort_transfers()
        self._closed = True

    def validate_unchanged(self) -> None:
        for path, commitment in self._commitments.items():
            value = self._tensors.get(path)
            if not torch.is_tensor(value):
                raise RequestMerkleError(f"verified tensor leaf {path!r} was substituted")
            if (
                id(value) != commitment.tensor_object_id
                or int(value._version) != commitment.tensor_version
                or str(value.dtype) != commitment.dtype
                or tuple(value.shape) != commitment.shape
                or int(value.numel() * value.element_size()) != commitment.nbytes
                or value.device.type != "cpu"
                or not value.is_contiguous()
            ):
                raise RequestMerkleError(
                    f"verified tensor leaf {path!r} changed after ingress"
                )


class IngressTensorLease:
    """One-consumer logical ownership transfer for an ingress tensor leaf."""

    __slots__ = (
        "_path", "_start", "_end", "_whole_leaf",
        "_source", "_candidate", "_source_version",
        "_candidate_version", "_dtype", "_shape", "_nbytes",
        "_transfer_kind", "_mapping", "_state",
    )

    def __init__(
        self, *, path: str, start: int, end: int, whole_leaf: bool,
        source: torch.Tensor, candidate: torch.Tensor,
        commitment: RequestTensorCommitment, transfer_kind: str,
        mapping: VerifiedInputMapping, _mint_token: object,
    ) -> None:
        if _mint_token is not _VERIFIED_INPUT_MINT:
            raise TypeError("IngressTensorLease is minted by verified ingress only")
        if str(source.dtype) != commitment.dtype or tuple(source.shape) != commitment.shape:
            raise RequestMerkleError("leased source disagrees with its commitment")
        self._path = path
        self._start = start
        self._end = end
        self._whole_leaf = whole_leaf
        self._source = source
        self._candidate = candidate
        self._source_version = int(source._version)
        self._candidate_version = int(candidate._version)
        self._dtype = str(candidate.dtype)
        self._shape = tuple(int(item) for item in candidate.shape)
        self._nbytes = int(candidate.numel() * candidate.element_size())
        self._transfer_kind = transfer_kind
        self._mapping = mapping
        self._state = "staged"

    @property
    def path(self) -> str:
        return self._path

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._end

    @property
    def whole_leaf(self) -> bool:
        return self._whole_leaf

    @property
    def transfer_kind(self) -> str:
        return self._transfer_kind

    @property
    def state(self) -> str:
        return self._state

    def _validate_for(self, mapping: VerifiedInputMapping) -> None:
        if self._mapping is not mapping or self._state != "staged":
            raise RequestMerkleError("ingress tensor transfer is stale or belongs elsewhere")
        if (
            int(self._source._version) != self._source_version
            or int(self._candidate._version) != self._candidate_version
            or str(self._candidate.dtype) != self._dtype
            or tuple(self._candidate.shape) != self._shape
            or int(self._candidate.numel() * self._candidate.element_size()) != self._nbytes
            or not self._candidate.is_contiguous()
        ):
            raise RequestMerkleError("ingress transfer candidate changed before publication")

    def _arm_for(self, mapping: VerifiedInputMapping) -> None:
        self._validate_for(mapping)
        self._state = "armed"

    def _commit_for(self, mapping: VerifiedInputMapping) -> None:
        # ProcessAuthority calls this only after arm_transfers and the engine's
        # reject-free commit.  Keep this boundary to one primitive assignment.
        self._state = "committed"
        self._source = None
        self._candidate = None
        self._mapping = None

    def _abort_for(self, mapping: VerifiedInputMapping) -> None:
        if self._state not in {"staged", "armed"}:
            return
        if self._mapping is not mapping:
            raise RequestMerkleError("ingress tensor transfer belongs elsewhere")
        self._state = "aborted"
        self._candidate = None
        self._source = None
        self._mapping = None


class IngressBatchReadinessFence:
    """Linear receiver event that may be joined by one execution domain."""

    __slots__ = (
        "_batch", "_device", "_event", "_state", "_domain_digest",
        "_sequence",
    )

    def __init__(
        self, *, batch: "IngressTensorBatch", device: torch.device,
        event: torch.cuda.Event | None, _mint_token: object,
    ) -> None:
        if _mint_token is not _VERIFIED_INPUT_MINT:
            raise TypeError("ingress readiness is receiver-minted only")
        self._batch = batch
        self._device = torch.device(device)
        self._event = event
        self._state = "MINTED"
        self._domain_digest: str | None = None
        self._sequence: int | None = None

    @property
    def state(self) -> str:
        return self._state

    def _join_owned_stream(
        self, *, device: torch.device, stream, domain_digest: str,
        sequence: int,
    ) -> None:
        if self._state != "MINTED" or self._batch.state != "STAGED":
            raise RequestMerkleError("ingress readiness fence is stale")
        if torch.device(device) != self._device:
            raise RequestMerkleError("ingress readiness belongs to another device")
        if self._device.type == "cuda":
            if stream is None or self._event is None:
                raise RequestMerkleError("CUDA ingress readiness lacks its event")
            stream.wait_event(self._event)
        elif stream is not None or self._event is not None:
            raise RequestMerkleError("CPU ingress readiness has CUDA state")
        if type(domain_digest) is not str or len(domain_digest) != 64:
            raise RequestMerkleError("execution-domain identity is invalid")
        if type(sequence) is not int or sequence <= 0:
            raise RequestMerkleError("execution-domain sequence is invalid")
        self._domain_digest = domain_digest
        self._sequence = sequence
        self._state = "JOINED"
        self._batch._mark_joined(self)


class IngressTensorBatch:
    """Receiver-owned candidates sealed by one readiness event."""

    __slots__ = (
        "mapping", "transfers", "_candidates", "device", "_event",
        "readiness", "state",
    )

    def __init__(
        self, *, mapping: VerifiedInputMapping,
        transfers: Sequence[IngressTensorLease],
        candidates: Mapping[str, torch.Tensor], target: torch.device,
        readiness_event: torch.cuda.Event | None, _mint_token: object,
    ) -> None:
        if _mint_token is not _VERIFIED_INPUT_MINT:
            raise TypeError("ingress tensor batches are receiver-minted only")
        self.mapping = mapping
        self.transfers = tuple(transfers)
        self._candidates = MappingProxyType(dict(candidates))
        self.device = torch.device(target)
        self._event = readiness_event
        self.state = "STAGED"
        self.readiness = IngressBatchReadinessFence(
            batch=self, device=self.device, event=readiness_event,
            _mint_token=_VERIFIED_INPUT_MINT,
        )

    def candidates(self, names: Sequence[str]) -> tuple[torch.Tensor, ...]:
        if self.state != "STAGED":
            raise RequestMerkleError("ingress batch candidates are unavailable")
        try:
            return tuple(self._candidates[name] for name in names)
        except KeyError as exc:
            raise RequestMerkleError(
                f"ingress batch lacks field {exc.args[0]!r}"
            ) from exc

    def _mark_joined(self, fence: IngressBatchReadinessFence) -> None:
        if fence is not self.readiness or self.state != "STAGED":
            raise RequestMerkleError("ingress batch readiness authority changed")

    def _release_after_domain(
        self, *, domain_digest: str, sequence: int, device: torch.device,
    ) -> None:
        if self.state == "RELEASED":
            return
        if self.state != "STAGED" or self.readiness.state != "JOINED":
            raise RequestMerkleError(
                "ingress batch release requires joined execution readiness"
            )
        if (
            torch.device(device) != self.device
            or domain_digest != self.readiness._domain_digest
            or sequence != self.readiness._sequence
        ):
            raise RequestMerkleError(
                "ingress batch release lacks its exact completed terminal fence"
            )
        self.mapping._abort_transfer_set(self.transfers)
        self.transfers = ()
        self._candidates = MappingProxyType({})
        self._event = None
        self.state = "RELEASED"

    def release_after_terminal(self, completion_fence: object) -> None:
        del completion_fence
        raise RequestMerkleError(
            "ingress batch retirement belongs to its execution domain"
        )

    def abort_and_drain(self) -> None:
        if self.state == "RELEASED":
            return
        if self.state != "STAGED":
            raise RequestMerkleError("ingress batch is not abortable")
        if self.readiness.state != "MINTED":
            raise RequestMerkleError(
                "joined ingress batch requires its consumer terminal fence"
            )
        if self._event is not None:
            self._event.synchronize()
        self.mapping._abort_transfer_set(self.transfers)
        self.transfers = ()
        self._candidates = MappingProxyType({})
        self._event = None
        self.state = "RELEASED"


def _collect_tensor_paths(
    value: Any, *, path: str, result: dict[str, torch.Tensor],
) -> None:
    if torch.is_tensor(value):
        result[path] = value
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _collect_tensor_paths(
                item, path=_path_child(path, key), result=result,
            )
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _collect_tensor_paths(item, path=f"{path}/i:{index}", result=result)


def _pack(tag: bytes, *parts: bytes) -> bytes:
    result = bytearray(tag)
    for part in parts:
        result.extend(len(part).to_bytes(8, "big"))
        result.extend(part)
    return bytes(result)


def _scalar_bytes(value: Any) -> bytes:
    if value is None:
        return b"N"
    if type(value) is bool:
        return b"B1" if value else b"B0"
    if type(value) is int:
        return _pack(b"I", str(value).encode("ascii"))
    if type(value) is float:
        return _pack(b"F", struct.pack(">d", value))
    if type(value) is str:
        return _pack(b"S", value.encode("utf-8"))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _pack(b"Y", bytes(value))
    raise RequestMerkleError(
        f"request identity does not admit scalar type {type(value).__name__}"
    )


def _path_child(path: str, key: Any) -> str:
    encoded = _scalar_bytes(key).hex()
    return f"{path}/k:{encoded}"


def _snapshot_value(
    value: Any,
    *,
    path: str,
    accounting: _Accounting,
    commitments: dict[str, RequestTensorCommitment],
    own_tensors: bool,
    pin_memory: bool,
) -> tuple[Any, bytes]:
    if torch.is_tensor(value):
        if pin_memory and len(commitments) >= _MAX_PINNED_TENSOR_LEAVES:
            raise RequestMerkleError(
                "pinned ingress exceeds the tensor-leaf allocation limit"
            )
        source_nbytes = int(value.numel() * value.element_size())
        if value.device.type == "cuda":
            accounting.tensor_d2h_bytes += source_nbytes
        concrete = value.detach().to("cpu").contiguous()
        if own_tensors and pin_memory:
            owned = torch.empty_like(concrete, device="cpu", pin_memory=True)
            owned.copy_(concrete)
        else:
            owned = concrete.clone() if own_tensors else value
        # ``concrete`` can still alias a contiguous CPU caller. Hash the exact
        # owned snapshot that execution will consume.
        payload = tensor_to_bytes(owned if own_tensors else concrete)
        accounting.tensor_hash_bytes += len(payload)
        if own_tensors:
            accounting.cpu_snapshot_bytes += len(payload)
            if owned.is_pinned():
                accounting.pinned_snapshot_bytes += len(payload)
        payload_sha = hashlib.sha256(payload).hexdigest()
        header = json.dumps(
            {
                "path": path,
                "dtype": str(owned.dtype),
                "shape": list(owned.shape),
                "nbytes": len(payload),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        leaf = hashlib.sha256(
            _pack(b"djinn/request-merkle/tensor/v2\0", header, bytes.fromhex(payload_sha))
        ).digest()
        commitments[path] = RequestTensorCommitment(
            path=path,
            dtype=str(concrete.dtype),
            shape=tuple(int(item) for item in concrete.shape),
            nbytes=len(payload),
            payload_sha256=payload_sha,
            tensor_object_id=id(owned),
            tensor_version=int(owned._version),
        )
        return owned, leaf
    if isinstance(value, Mapping):
        entries: list[tuple[bytes, Any, Any, bytes]] = []
        seen: set[bytes] = set()
        for key, item in value.items():
            key_bytes = _scalar_bytes(key)
            if key_bytes in seen:
                raise RequestMerkleError("mapping contains canonically duplicate keys")
            seen.add(key_bytes)
            owned, child = _snapshot_value(
                item,
                path=_path_child(path, key),
                accounting=accounting,
                commitments=commitments,
                own_tensors=own_tensors,
                pin_memory=pin_memory,
            )
            entries.append((key_bytes, key, owned, child))
        entries.sort(key=lambda entry: entry[0])
        owned_map = {key: owned for _, key, owned, _ in entries}
        encoded = b"".join(
            _pack(b"E", key_bytes, child)
            for key_bytes, _, _, child in entries
        )
        return owned_map, hashlib.sha256(_pack(b"djinn/request-merkle/map/v2\0", encoded)).digest()
    if isinstance(value, (list, tuple)):
        owned_items = []
        children = []
        for index, item in enumerate(value):
            owned, child = _snapshot_value(
                item,
                path=f"{path}/i:{index}",
                accounting=accounting,
                commitments=commitments,
                own_tensors=own_tensors,
                pin_memory=pin_memory,
            )
            owned_items.append(owned)
            children.append(_pack(b"E", index.to_bytes(8, "big"), child))
        tag = b"djinn/request-merkle/tuple/v2\0" if isinstance(value, tuple) \
            else b"djinn/request-merkle/list/v2\0"
        concrete = tuple(owned_items) if isinstance(value, tuple) else owned_items
        return concrete, hashlib.sha256(_pack(tag, b"".join(children))).digest()
    scalar = _scalar_bytes(value)
    owned_scalar = (
        bytes(value) if isinstance(value, (bytearray, memoryview)) else value
    )
    return owned_scalar, hashlib.sha256(
        _pack(b"djinn/request-merkle/scalar/v2\0", scalar)
    ).digest()


def snapshot_verified_inputs(
    inputs: Mapping[str, Any],
    *,
    _certifier: object | None = None,
    _pin_memory: bool = False,
) -> tuple[VerifiedInputMapping, RequestMerkleAccounting]:
    if not isinstance(inputs, Mapping):
        raise TypeError("inputs must be a mapping")
    if type(_pin_memory) is not bool:
        raise TypeError("_pin_memory must be an exact bool")
    if _pin_memory and not torch.cuda.is_available():
        raise RequestMerkleError("pinned ingress snapshot requested without CUDA")
    accounting = _Accounting()
    commitments: dict[str, RequestTensorCommitment] = {}
    owned, root = _snapshot_value(
        dict(inputs), path="inputs", accounting=accounting, commitments=commitments,
        own_tensors=True,
        pin_memory=_pin_memory,
    )
    assert isinstance(owned, Mapping)
    verified = VerifiedInputMapping(
        owned, commitments, root.hex(), _mint_token=_VERIFIED_INPUT_MINT,
        _certifier=_certifier,
    )
    verified.validate_unchanged()
    return verified, accounting.freeze()


def request_snapshot_nbytes(inputs: Mapping[str, Any]) -> int:
    """Bound retained request content and return a conservative byte charge."""

    if not isinstance(inputs, Mapping):
        raise TypeError("inputs must be a mapping")

    nodes = 0

    def measure(value: Any, depth: int = 0) -> int:
        nonlocal nodes
        nodes += 1
        if nodes > 100_000:
            raise RequestMerkleError("request input exceeds the node limit")
        if depth > 64:
            raise RequestMerkleError("request input exceeds the nesting limit")
        if torch.is_tensor(value):
            return int(value.numel() * value.element_size()) + 128
        if isinstance(value, Mapping):
            total = 64
            for key, item in value.items():
                encoded_key = _scalar_bytes(key)
                if len(encoded_key) > 16 * 1024 * 1024:
                    raise RequestMerkleError("request key exceeds the scalar limit")
                total += len(encoded_key) + measure(item, depth + 1) + 64
            return total
        if isinstance(value, (list, tuple)):
            return 64 + sum(measure(item, depth + 1) + 16 for item in value)
        encoded = _scalar_bytes(value)
        if len(encoded) > 16 * 1024 * 1024:
            raise RequestMerkleError("request scalar exceeds the scalar limit")
        return len(encoded) + 64

    return measure(inputs)


def measure_request_inputs(
    inputs: Mapping[str, Any],
) -> tuple[str, RequestMerkleAccounting]:
    """Compute the same input root without changing tensors used for execution."""

    if not isinstance(inputs, Mapping):
        raise TypeError("inputs must be a mapping")
    accounting = _Accounting()
    commitments: dict[str, RequestTensorCommitment] = {}
    _, root = _snapshot_value(
        dict(inputs),
        path="inputs",
        accounting=accounting,
        commitments=commitments,
        own_tensors=False,
        pin_memory=False,
    )
    return root.hex(), accounting.freeze()


def request_merkle_digest(
    *,
    session_id: str,
    continuation_id: str,
    transition_id: str,
    transition_digest: str,
    schema_version: int,
    continuation_states: Mapping[str, str],
    expected_versions: Mapping[str, int],
    input_root: str,
    generators_consumed: Sequence[str] = (),
) -> str:
    if type(input_root) is not str or len(input_root) != 64:
        raise RequestMerkleError("input_root must be SHA-256 hex")
    try:
        root_bytes = bytes.fromhex(input_root)
    except ValueError as exc:
        raise RequestMerkleError("input_root must be SHA-256 hex") from exc
    header = json.dumps(
        {
            "schema": REQUEST_MERKLE_SCHEMA,
            "session_id": session_id,
            "continuation_id": continuation_id,
            "transition_id": transition_id,
            "transition_digest": transition_digest,
            "schema_version": schema_version,
            "continuation_states": {
                str(key): str(value) for key, value in continuation_states.items()
            },
            "expected_versions": {
                str(key): int(value) for key, value in expected_versions.items()
            },
            "generators_consumed": sorted(str(item) for item in generators_consumed),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(
        _pack(b"djinn/tensor-process/request-merkle-root/v2\0", header, root_bytes)
    ).hexdigest()


__all__ = [
    "REQUEST_MERKLE_SCHEMA",
    "RequestMerkleAccounting",
    "RequestMerkleError",
    "RequestTensorCommitment",
    "IngressBatchReadinessFence",
    "IngressTensorBatch",
    "IngressTensorLease",
    "VerifiedInputMapping",
    "request_merkle_digest",
    "request_snapshot_nbytes",
    "measure_request_inputs",
    "snapshot_verified_inputs",
]
