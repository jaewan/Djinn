"""Workload-neutral page-backed append state for a Tensor Process.

``AppendExtentEngine`` is a resident *representation*, not another process
authority.  It owns immutable tensor pages while ``ProcessAuthority`` owns
capabilities, versions, receipts, fencing, placement, and lifecycle.

An admitted transition cannot see committed pages.  It receives immutable
scalar metadata and returns one dense extent per declared field.  The engine
copies those extents into private pages, binds only the new bytes into the
content root, and publishes by appending page references plus a logical length.
Consequently an abort has nothing to undo and committed prefixes are immutable
by construction rather than checked after mutation.

The resident page table is deliberately absent from the portable continuation.
Snapshots contain only canonical logical tensors and a field schema; CUDA
pointers, allocation addresses, and page boundaries are worker-local details.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from typing import Any, Mapping, Optional

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from djinn.core.continuation_bundle import (
    ContinuationBundle,
    build_continuation,
    restore_continuation,
    validate_continuation,
)
from djinn.core.dtype_registry import resolve_torch_dtype, tensor_to_bytes
from djinn.core.request_merkle import (
    IngressTensorLease,
    RequestMerkleError,
    VerifiedInputMapping,
)
from djinn.core.transition_registry import TransitionSpec, validate_values
from djinn.tensor_process.state_engine import CompletionFence, completion_fence_for


APPEND_EXTENT_SCHEMA = "djinn.append_extent/v1"
APPEND_EXTENT_DISCIPLINE = "append_extent/v1"
_RESIDENT_CONTENT_ROOT = "resident_content_root"


class AppendExtentError(ValueError):
    """State or a transition violates the append-extent discipline."""


def _tensor_leaves(value: Any):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _tensor_leaves(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensor_leaves(item)


class _CertifiedIdentityGuard(TorchDispatchMode):
    """Reject writes and alias escapes from certified ingress tensors.

    The registered transition may read values and compute scalar outputs, but
    it may neither mutate a protected storage nor manufacture another tensor
    alias to it. This catches ordinary in-place operations, ``.data`` and
    ``.numpy()`` before their dispatcher-external write can escape. Raw Python
    storage/ctypes attacks remain outside the admitted-transition trust model.
    """

    def __init__(self, tensors: Mapping[str, torch.Tensor]) -> None:
        super().__init__()
        self._protected = {
            int(tensor.untyped_storage()._cdata) for tensor in tensors.values()
        }

    def _touches_protected(self, value: Any) -> bool:
        return any(
            int(tensor.untyped_storage()._cdata) in self._protected
            for tensor in _tensor_leaves(value)
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        schema = func._schema
        for index, argument in enumerate(schema.arguments):
            alias = argument.alias_info
            if alias is None or not alias.is_write:
                continue
            if index < len(args):
                value = args[index]
            else:
                value = kwargs.get(argument.name)
            if self._touches_protected(value):
                raise AppendExtentError(
                    "certified append input cannot be mutated"
                )
        if self._touches_protected((args, kwargs)) and any(
            returned.alias_info is not None for returned in schema.returns
        ):
            raise AppendExtentError(
                "certified append input cannot escape through an alias"
            )
        return func(*args, **kwargs)


@dataclass(frozen=True)
class AppendFieldSpec:
    """The dtype and shape of one record in an append-only tensor field."""

    dtype: torch.dtype
    shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError("append field dtype must be a torch.dtype")
        normalized: list[int] = []
        for extent in self.shape:
            if type(extent) is not int or extent < 0:
                raise ValueError("append field dimensions must be non-negative exact ints")
            normalized.append(extent)
        object.__setattr__(self, "shape", tuple(normalized))


class AppendExtentAttempt:
    """Private prepared pages. ``commit`` consumes their only engine handle."""

    __slots__ = (
        "_pages", "_base_version", "_append_records", "outputs",
        "content_root", "next_version", "appended_bytes", "_owner_token",
        "_page_versions", "_prepared_page_objects", "_bound_content_root",
        "_bound_appended_bytes", "_next_logical_length",
        "_bound_appended_hash_bytes", "_bound_delta_provenance",
        "_bound_appended_d2h_bytes", "_bound_appended_h2d_bytes",
        "_bound_appended_d2d_bytes",
        "appended_d2h_bytes", "appended_h2d_bytes", "appended_d2d_bytes",
        "appended_hash_bytes", "delta_provenance",
        "ingress_transfers", "_bound_ingress_transfers",
        "completion_fence",
    )

    def __init__(
        self,
        *,
        pages: Mapping[str, tuple[torch.Tensor, ...]],
        base_version: int,
        append_records: int,
        next_logical_length: int,
        outputs: Mapping[str, Any],
        content_root: str,
        appended_bytes: int,
        owner_token: object,
        appended_d2h_bytes: int,
        appended_h2d_bytes: int,
        appended_d2d_bytes: int,
        appended_hash_bytes: int,
        delta_provenance: str,
        completion_fence: CompletionFence,
        ingress_transfers: tuple[IngressTensorLease, ...] = (),
    ) -> None:
        self._pages = {name: tuple(values) for name, values in pages.items()}
        self._base_version = int(base_version)
        self._append_records = int(append_records)
        self.outputs = MappingProxyType(dict(outputs))
        self.content_root = str(content_root)
        self._bound_content_root = str(content_root)
        self.next_version = int(base_version) + 1
        self.appended_bytes = int(appended_bytes)
        self._bound_appended_bytes = int(appended_bytes)
        self._next_logical_length = int(next_logical_length)
        self._owner_token = owner_token
        self.appended_d2h_bytes = int(appended_d2h_bytes)
        self.appended_h2d_bytes = int(appended_h2d_bytes)
        self.appended_d2d_bytes = int(appended_d2d_bytes)
        self._bound_appended_d2h_bytes = int(appended_d2h_bytes)
        self._bound_appended_h2d_bytes = int(appended_h2d_bytes)
        self._bound_appended_d2d_bytes = int(appended_d2d_bytes)
        self.appended_hash_bytes = int(appended_hash_bytes)
        self.delta_provenance = str(delta_provenance)
        self._bound_appended_hash_bytes = int(appended_hash_bytes)
        self._bound_delta_provenance = str(delta_provenance)
        self.ingress_transfers = tuple(ingress_transfers)
        self._bound_ingress_transfers = tuple(ingress_transfers)
        self.completion_fence = completion_fence
        self._page_versions = {
            name: tuple(int(page._version) for page in values)
            for name, values in self._pages.items()
        }
        self._prepared_page_objects = {
            name: tuple(values)
            for name, values in self._pages.items()
        }

    def _take_pages(self) -> dict[str, tuple[torch.Tensor, ...]]:
        pages = self._pages
        self._pages = {}
        self._prepared_page_objects = {}
        return pages

    def _restore_pages(self, pages: dict[str, tuple[torch.Tensor, ...]]) -> None:
        self._pages = {
            name: tuple(values) for name, values in pages.items()
        }
        self._prepared_page_objects = {
            name: tuple(values) for name, values in self._pages.items()
        }

    def _discard(self) -> bool:
        had_pages = bool(self._pages)
        self._pages = {}
        self._prepared_page_objects = {}
        return had_pages


def _plain_fields(fields: Mapping[str, AppendFieldSpec]) -> dict[str, AppendFieldSpec]:
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError("append extent requires at least one field")
    normalized: dict[str, AppendFieldSpec] = {}
    for name in sorted(fields):
        if not isinstance(name, str) or not name or len(name.encode("utf-8")) > 256:
            raise ValueError("append field names must be non-empty bounded strings")
        spec = fields[name]
        if not isinstance(spec, AppendFieldSpec):
            raise TypeError(f"append field {name!r} must be AppendFieldSpec")
        # The continuation codec is the portability oracle; fail at engine
        # construction rather than after a successful warm transition.
        if resolve_torch_dtype(str(spec.dtype)) is None:
            raise ValueError(f"append field {name!r} has unsupported dtype {spec.dtype}")
        normalized[name] = spec
    return normalized


def append_schema_digest(fields: Mapping[str, AppendFieldSpec]) -> str:
    """Content identity of the logical field schema, independent of pages."""
    plain = _plain_fields(fields)
    encoded = {
        name: {"dtype": str(spec.dtype), "shape": list(spec.shape)}
        for name, spec in plain.items()
    }
    return hashlib.sha256(
        json.dumps(encoded, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _identity_provenance_bind(
    spec: TransitionSpec, fields: Mapping[str, AppendFieldSpec],
) -> Optional[dict[str, str]]:
    encoded = spec.binds.get("append_identity_provenance")
    if encoded is None:
        return None
    try:
        value = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise AppendExtentError(
            "append_identity_provenance must be canonical JSON"
        ) from exc
    if not isinstance(value, dict) or set(value) != set(fields):
        raise AppendExtentError(
            "append_identity_provenance must map every append field exactly"
        )
    normalized: dict[str, str] = {}
    for output_name in sorted(value):
        input_name = value[output_name]
        if type(output_name) is not str or type(input_name) is not str or not input_name:
            raise AppendExtentError("append identity provenance names must be strings")
        normalized[output_name] = input_name
    if len(set(normalized.values())) != len(normalized):
        raise AppendExtentError("append identity provenance input fields must be unique")
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    if canonical != encoded:
        raise AppendExtentError("append_identity_provenance must use canonical JSON")
    return normalized


def build_append_extent_seed(
    *,
    session_id: str,
    continuation_id: str,
    fields: Mapping[str, AppendFieldSpec],
    tensors: Optional[Mapping[str, torch.Tensor]] = None,
    version: int = 0,
    resident_content_root: Optional[str] = None,
) -> ContinuationBundle:
    """Build the canonical, page-free seed/snapshot representation."""
    normalized = _plain_fields(fields)
    concrete = dict(
        {
            name: torch.empty((0, *spec.shape), dtype=spec.dtype)
            for name, spec in normalized.items()
        }
        if tensors is None else tensors
    )
    length = _validate_logical_tensors(concrete, normalized)
    if type(version) is not int or version < 0:
        raise ValueError("append seed version must be a non-negative exact int")
    if resident_content_root is None:
        if version != 0:
            raise ValueError(
                "a nonzero-version append seed requires resident_content_root"
            )
    else:
        _validate_content_root(resident_content_root)
    return build_continuation(
        session_id=session_id,
        continuation_id=continuation_id,
        tensors=concrete,
        metadata=_portable_metadata(
            normalized, length, resident_content_root=resident_content_root,
        ),
        version=version,
        produced_by=APPEND_EXTENT_DISCIPLINE,
    )


def _portable_metadata(
    fields: Mapping[str, AppendFieldSpec], logical_length: int,
    *, resident_content_root: Optional[str] = None,
) -> dict[str, Any]:
    metadata = {
        "schema": APPEND_EXTENT_SCHEMA,
        "discipline": APPEND_EXTENT_DISCIPLINE,
        "logical_length": int(logical_length),
        "fields": {
            name: {"dtype": str(spec.dtype), "shape": list(spec.shape)}
            for name, spec in fields.items()
        },
    }
    if resident_content_root is not None:
        metadata[_RESIDENT_CONTENT_ROOT] = resident_content_root
    return metadata


def _validate_content_root(value: Any) -> str:
    if type(value) is not str or len(value) != 64:
        raise AppendExtentError("resident_content_root must be an exact SHA-256 hex string")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as exc:
        raise AppendExtentError(
            "resident_content_root must be an exact SHA-256 hex string"
        ) from exc
    if len(decoded) != 32:
        raise AppendExtentError("resident_content_root must be an exact SHA-256 hex string")
    return value


def _validate_logical_tensors(
    tensors: Mapping[str, torch.Tensor], fields: Mapping[str, AppendFieldSpec],
) -> int:
    if set(tensors) != set(fields):
        raise AppendExtentError("portable append state has the wrong field namespace")
    length: Optional[int] = None
    occupied: list[tuple[str, int, int, int]] = []
    for name, spec in fields.items():
        tensor = tensors[name]
        if not torch.is_tensor(tensor):
            raise AppendExtentError(f"append field {name!r} is not a tensor")
        if tensor.requires_grad or not tensor.is_contiguous():
            raise AppendExtentError("append fields must be detached contiguous tensors")
        if tensor.dtype != spec.dtype or tuple(tensor.shape[1:]) != spec.shape:
            raise AppendExtentError(f"append field {name!r} violates its declared schema")
        if tensor.ndim != len(spec.shape) + 1:
            raise AppendExtentError(f"append field {name!r} lacks one record dimension")
        if length is None:
            length = int(tensor.shape[0])
        elif int(tensor.shape[0]) != length:
            raise AppendExtentError("append fields disagree on logical length")
        if tensor.numel():
            storage = tensor.untyped_storage()
            base = int(storage.data_ptr())
            start = int(tensor.storage_offset() * tensor.element_size())
            end = start + int(tensor.numel() * tensor.element_size())
            for other, other_base, _other_start, _other_end in occupied:
                if base == other_base:
                    raise AppendExtentError(
                        f"append fields {other!r} and {name!r} alias; fields are independent"
                    )
            occupied.append((name, base, start, end))
    return int(length or 0)


def _concrete_device(device: torch.device | str) -> torch.device:
    """Resolve generic CUDA to the worker's concrete current device."""

    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    return target


class AppendExtentEngine:
    """Immutable-page resident state for workload-neutral append transitions."""

    name = "resident_append_extent/v1"
    discipline = APPEND_EXTENT_DISCIPLINE

    def __init__(
        self,
        *,
        fields: Mapping[str, AppendFieldSpec],
        capacity_records: int,
        page_records: int = 256,
    ) -> None:
        if type(capacity_records) is not int or capacity_records <= 0:
            raise ValueError("capacity_records must be a positive exact int")
        if type(page_records) is not int or page_records <= 0:
            raise ValueError("page_records must be a positive exact int")
        self.fields = MappingProxyType(_plain_fields(fields))
        self.capacity_records = capacity_records
        self.page_records = page_records
        self.schema_digest = append_schema_digest(self.fields)
        self._seeded = False
        self._destroyed = False
        self._session_id = ""
        self._continuation_id = ""
        self._device = torch.device("cpu")
        self._pages: dict[str, tuple[torch.Tensor, ...]] = {
            name: () for name in self.fields
        }
        self._committed_page_versions: dict[str, tuple[int, ...]] = {
            name: () for name in self.fields
        }
        self._logical_length = 0
        self._version = 0
        self._content_root = ""
        self._owner_token = object()
        self._pending_attempt: Optional[AppendExtentAttempt] = None
        self._validated_attempt: Optional[AppendExtentAttempt] = None
        self._parked_bundle: Optional[ContinuationBundle] = None
        self._commits = 0
        self._aborts = 0
        self._counters = {
            "appended_d2h_bytes": 0,
            "appended_h2d_bytes": 0,
            "appended_d2d_bytes": 0,
            "appended_hash_bytes": 0,
            "snapshot_d2h_bytes": 0,
            "snapshot_hash_bytes": 0,
            "restore_h2d_bytes": 0,
            "steady_full_d2h_bytes": 0,
            "steady_full_h2d_bytes": 0,
            "steady_full_d2d_bytes": 0,
            "steady_full_hash_bytes": 0,
            "full_prefix_d2h_bytes": 0,
            "full_prefix_h2d_bytes": 0,
            "full_prefix_d2d_bytes": 0,
            "full_prefix_hash_bytes": 0,
        }

    @property
    def creation_identity(self) -> str:
        return (
            f"{self.name}:discipline={self.discipline}:schema={self.schema_digest}:capacity_records="
            f"{self.capacity_records}:page_records={self.page_records}"
        )

    @property
    def version(self) -> int:
        self._require_live()
        return self._version

    @property
    def logical_length(self) -> int:
        self._require_live()
        return self._logical_length

    @property
    def content_root(self) -> str:
        """Certified logical root of the committed append lineage."""
        self._require_live()
        return self._content_root

    @property
    def residency(self) -> str:
        self._require_live()
        return "parked" if self._parked_bundle is not None else "resident"

    def seed(self, bundle: ContinuationBundle, *, device: torch.device) -> None:
        if self._seeded or self._destroyed:
            raise AppendExtentError("append extent engines are single-use")
        validate_continuation(bundle)
        target_device = _concrete_device(device)
        tensors, metadata = restore_continuation(bundle, device=target_device)
        lineage_root = self._validate_metadata(metadata, bundle_version=bundle.version)
        length = _validate_logical_tensors(tensors, self.fields)
        if length != int(metadata["logical_length"]):
            raise AppendExtentError("append tensor length disagrees with portable metadata")
        if length > self.capacity_records:
            raise AppendExtentError("seed exceeds append extent capacity")
        self._session_id = bundle.session_id
        self._continuation_id = bundle.continuation_id
        self._device = target_device
        self._pages = self._split_owned_pages(tensors)
        self._remember_page_versions()
        self._logical_length = length
        self._version = int(bundle.version)
        # A root inside metadata is transitively bound to every tensor byte by
        # the validated bundle digest. A rootless image is admitted only as an
        # exact version-zero seed, whose bundle digest starts the lineage.
        self._content_root = lineage_root or bundle.digest
        self._seeded = True

    def prepare(
        self, *, spec: TransitionSpec, inputs: Mapping[str, Any],
        ingress_certifier: object | None = None,
    ) -> AppendExtentAttempt:
        self._require_resident()
        if self._pending_attempt is not None:
            raise AppendExtentError("one append attempt is already pending")
        if spec.binds.get("state_discipline") != self.discipline:
            raise AppendExtentError("transition is not admitted for append-extent state")
        if spec.binds.get("append_schema_digest") != self.schema_digest:
            raise AppendExtentError("transition append field schema differs from resident state")
        if spec.generators_consumed:
            raise AppendExtentError("append extent v1 does not carry RNG state")
        validate_values(inputs, spec.input_schema, label="inputs")
        provenance = _identity_provenance_bind(spec, self.fields)
        if provenance is not None and (
            not isinstance(inputs, VerifiedInputMapping)
            or not inputs.certified_by(ingress_certifier)
        ):
            raise AppendExtentError(
                "declared append identity provenance requires verified ingress inputs"
            )

        # No committed tensor or page reference crosses this call boundary.
        # The implementation can produce an extent but cannot mutate history.
        execution_metadata = MappingProxyType({
            "schema": APPEND_EXTENT_SCHEMA,
            "logical_length": self._logical_length,
            "capacity_records": self.capacity_records,
            "fields": MappingProxyType({
                name: MappingProxyType({
                    "dtype": str(field.dtype), "shape": tuple(field.shape),
                })
                for name, field in self.fields.items()
            }),
        })
        execution_inputs = dict(inputs)
        sealed_pages: Optional[dict[str, tuple[torch.Tensor, ...]]] = None
        ingress_transfers: list[IngressTensorLease] = []
        sealed_move_d2h_bytes = 0
        sealed_h2d_bytes = 0
        sealed_d2d_bytes = 0
        if provenance is not None:
            assert isinstance(inputs, VerifiedInputMapping)
            sealed_pages = {}
            for output_name, input_name in provenance.items():
                if input_name not in inputs or not torch.is_tensor(inputs[input_name]):
                    raise AppendExtentError(
                        f"certified provenance input {input_name!r} is missing"
                    )
                source = inputs[input_name]
                commitment = inputs.commitment_for_field(input_name)
                field = self.fields[output_name]
                if (
                    int(source._version) != commitment.tensor_version
                    or str(source.dtype) != commitment.dtype
                    or tuple(source.shape) != commitment.shape
                    or int(source.numel() * source.element_size()) != commitment.nbytes
                    or source.ndim != len(field.shape) + 1
                    or source.dtype != field.dtype
                    or tuple(source.shape[1:]) != field.shape
                ):
                    raise AppendExtentError(
                        "certified append input changed before private capture"
                    )
                pages: list[torch.Tensor] = []
                for start in range(0, int(source.shape[0]), self.page_records):
                    length = min(self.page_records, int(source.shape[0]) - start)
                    try:
                        lease, page = inputs.stage_tensor_transfer(
                            input_name,
                            certifier=ingress_certifier,
                            device=self._device,
                            start=start,
                            length=length,
                        )
                    except RequestMerkleError as exc:
                        raise AppendExtentError(
                            "certified append page transfer was refused"
                        ) from exc
                    pages.append(page)
                    ingress_transfers.append(lease)
                    if lease.transfer_kind == "host_to_device_adoption":
                        sealed_h2d_bytes += lease.nbytes
                    elif lease.transfer_kind == "same_device_private_copy" \
                            and self._device.type == "cuda":
                        sealed_d2d_bytes += lease.nbytes
                    elif source.device.type == "cuda" and self._device.type == "cpu":
                        sealed_move_d2h_bytes += lease.nbytes
                if not pages or sum(int(page.shape[0]) for page in pages) \
                        != int(source.shape[0]):
                    raise AppendExtentError(
                        "certified append transfers do not cover the complete leaf"
                    )
                sealed_pages[output_name] = tuple(pages)
        if provenance is None:
            result = spec.implementation(
                tensors=MappingProxyType({}),
                metadata=execution_metadata,
                inputs=execution_inputs,
            )
        else:
            protected = {
                input_name: inputs[input_name]
                for input_name in provenance.values()
                if input_name in inputs and torch.is_tensor(inputs[input_name])
            }
            with _CertifiedIdentityGuard(protected):
                result = spec.implementation(
                    tensors=MappingProxyType({}),
                    metadata=execution_metadata,
                    inputs=execution_inputs,
                )
        if not isinstance(result, tuple) or len(result) != 3:
            raise AppendExtentError("append transition must return (extent, metadata, outputs)")
        raw_extent, returned_metadata, outputs = result
        if not isinstance(returned_metadata, Mapping) or set(returned_metadata) != {"append_records"}:
            raise AppendExtentError("append transition metadata must declare append_records only")
        if not isinstance(raw_extent, Mapping) or not isinstance(outputs, Mapping):
            raise AppendExtentError("append transition returned malformed mappings")
        append_records = _validate_logical_tensors(raw_extent, self.fields)
        if append_records <= 0:
            raise AppendExtentError("an append transition must produce at least one record")
        if type(returned_metadata["append_records"]) is not int or int(
            returned_metadata["append_records"]
        ) != append_records:
            raise AppendExtentError("declared append_records disagrees with tensor extents")
        if self._logical_length + append_records > self.capacity_records:
            raise AppendExtentError("append extent capacity would be exceeded")
        validate_values(outputs, spec.output_schema, label="outputs")

        payload_digests: Optional[dict[str, str]] = None
        payload_lengths: Optional[dict[str, int]] = None
        delta_provenance = "independent_output_hash"
        if provenance is not None:
            assert isinstance(inputs, VerifiedInputMapping)
            try:
                inputs.validate_unchanged()
            except RequestMerkleError as exc:
                raise AppendExtentError(
                    "certified append input changed during transition execution"
                ) from exc
            payload_digests = {}
            payload_lengths = {}
            for output_name, input_name in provenance.items():
                if input_name not in inputs:
                    raise AppendExtentError(
                        f"certified provenance input {input_name!r} is missing"
                    )
                source = inputs[input_name]
                produced = raw_extent[output_name]
                commitment = inputs.commitment_for_field(input_name)
                if produced is not source:
                    raise AppendExtentError(
                        "certified append output is not the exact verified input tensor"
                    )
                if (
                    int(produced._version) != commitment.tensor_version
                    or str(produced.dtype) != commitment.dtype
                    or tuple(produced.shape) != commitment.shape
                    or int(produced.numel() * produced.element_size()) != commitment.nbytes
                ):
                    raise AppendExtentError(
                        "certified append input changed during transition execution"
                    )
                payload_digests[output_name] = commitment.payload_sha256
                payload_lengths[output_name] = commitment.nbytes
            delta_provenance = "verified_input_identity/v1"

        if sealed_pages is not None:
            owned = raw_extent
            appended_move_d2h_bytes = sealed_move_d2h_bytes
            appended_h2d_bytes = sealed_h2d_bytes
            appended_d2d_bytes = sealed_d2d_bytes
            new_pages = sealed_pages
        else:
            owned = {}
            appended_move_d2h_bytes = 0
            appended_h2d_bytes = 0
            appended_d2d_bytes = 0
            for name, tensor in raw_extent.items():
                nbytes = int(tensor.numel() * tensor.element_size())
                if tensor.device != self._device:
                    if tensor.device.type == "cpu" and self._device.type == "cuda":
                        appended_h2d_bytes += nbytes
                    elif tensor.device.type == "cuda" and self._device.type == "cpu":
                        appended_move_d2h_bytes += nbytes
                    elif tensor.device.type == "cuda" and self._device.type == "cuda":
                        appended_d2d_bytes += nbytes
                resident = tensor.detach().to(device=self._device).contiguous()
                owned[name] = resident.clone()
                if self._device.type == "cuda":
                    appended_d2d_bytes += nbytes
            new_pages = self._split_owned_pages(owned, already_owned=True)
            if self._device.type == "cuda" and append_records > self.page_records:
                appended_d2d_bytes += sum(
                    int(tensor.numel() * tensor.element_size())
                    for tensor in owned.values()
                )
        # Allocate the complete candidate page table before the publication
        # guard. Commit later swaps one prepared descriptor; it performs no
        # tuple concatenation, tensor operation, validation, or hashing.
        candidate_pages = {
            name: self._pages[name] + new_pages[name] for name in self.fields
        }
        root, appended_bytes, appended_hash_bytes = self._bind_append(
            spec,
            owned,
            append_records,
            payload_digests=payload_digests,
            payload_lengths=payload_lengths,
        )
        attempt = AppendExtentAttempt(
            pages=candidate_pages,
            base_version=self._version,
            append_records=append_records,
            next_logical_length=self._logical_length + append_records,
            outputs=outputs,
            content_root=root,
            appended_bytes=appended_bytes,
            owner_token=self._owner_token,
            appended_d2h_bytes=(
                appended_move_d2h_bytes
                + (appended_hash_bytes if self._device.type == "cuda" else 0)
            ),
            appended_h2d_bytes=appended_h2d_bytes,
            appended_d2d_bytes=appended_d2d_bytes,
            appended_hash_bytes=appended_hash_bytes,
            delta_provenance=delta_provenance,
            ingress_transfers=tuple(ingress_transfers),
            completion_fence=completion_fence_for(self._device),
        )
        self._pending_attempt = attempt
        return attempt

    def prepare_certified_extent(
        self, *, extent: Mapping[str, torch.Tensor], outputs: Mapping[str, Any],
        producer_digest: str, request_digest: str,
        completion_fence: CompletionFence | None = None,
    ) -> AppendExtentAttempt:
        """Adopt output from a sealed, state-free producer without executing Python.

        The V4 adapter authenticates the producer receipt before calling this
        method.  This engine boundary only validates the dense extent ABI and
        creates private immutable pages.  In particular it never invokes a
        ``TransitionSpec`` and never installs a ``TorchDispatchMode``.
        """
        self._require_resident()
        if self._pending_attempt is not None:
            raise AppendExtentError("one append attempt is already pending")
        if not isinstance(extent, Mapping) or set(extent) != set(self.fields):
            raise AppendExtentError("certified append extent has the wrong fields")
        if not isinstance(outputs, Mapping):
            raise AppendExtentError("certified append outputs must be a mapping")
        if type(producer_digest) is not str or len(producer_digest) != 64:
            raise AppendExtentError("certified append producer digest is malformed")
        try:
            bytes.fromhex(producer_digest)
        except ValueError as exc:
            raise AppendExtentError(
                "certified append producer digest is malformed"
            ) from exc
        if type(request_digest) is not str or not request_digest:
            raise AppendExtentError("certified append request digest is required")

        append_records = _validate_logical_tensors(extent, self.fields)
        if append_records <= 0:
            raise AppendExtentError("an append transition must produce at least one record")
        if self._logical_length + append_records > self.capacity_records:
            raise AppendExtentError("append extent capacity would be exceeded")

        # An output lease may not expose storage that becomes authoritative
        # Data.  The public output path owns a distinct immutable allocation.
        extent_storages = {
            int(tensor.untyped_storage()._cdata) for tensor in extent.values()
        }
        if any(
            int(tensor.untyped_storage()._cdata) in extent_storages
            for tensor in _tensor_leaves(outputs)
        ):
            raise AppendExtentError("certified output aliases private append Data")

        new_pages: dict[str, tuple[torch.Tensor, ...]] = {}
        appended_h2d_bytes = 0
        appended_d2d_bytes = 0
        for name in self.fields:
            source = extent[name]
            pages: list[torch.Tensor] = []
            for start in range(0, append_records, self.page_records):
                chunk = source[start : start + self.page_records].detach()
                nbytes = int(chunk.numel() * chunk.element_size())
                if chunk.device == self._device:
                    page = chunk.contiguous().clone()
                    if self._device.type == "cuda":
                        appended_d2d_bytes += nbytes
                else:
                    page = chunk.to(device=self._device, copy=True).contiguous()
                    if chunk.device.type == "cpu" and self._device.type == "cuda":
                        appended_h2d_bytes += nbytes
                    elif chunk.device.type == "cuda" and self._device.type == "cuda":
                        appended_d2d_bytes += nbytes
                pages.append(page)
            new_pages[name] = tuple(pages)

        candidate_pages = {
            name: self._pages[name] + new_pages[name] for name in self.fields
        }
        root, appended_bytes = self._bind_certified_append(
            producer_digest, request_digest, extent, append_records,
        )
        attempt = AppendExtentAttempt(
            pages=candidate_pages,
            base_version=self._version,
            append_records=append_records,
            next_logical_length=self._logical_length + append_records,
            outputs=outputs,
            content_root=root,
            appended_bytes=appended_bytes,
            owner_token=self._owner_token,
            appended_d2h_bytes=0,
            appended_h2d_bytes=appended_h2d_bytes,
            appended_d2d_bytes=appended_d2d_bytes,
            appended_hash_bytes=0,
            delta_provenance="sealed_aoti_extent/v1",
            completion_fence=(
                completion_fence
                if completion_fence is not None
                else completion_fence_for(self._device)
            ),
        )
        self._pending_attempt = attempt
        return attempt

    def validate(self, attempt: AppendExtentAttempt) -> None:
        """Validate a prepared descriptor entirely before publication."""
        # A failed later validation must not leave an earlier descriptor armed.
        self._validated_attempt = None
        self._require_resident()
        if not isinstance(attempt, AppendExtentAttempt):
            raise TypeError("attempt must be AppendExtentAttempt")
        if attempt is not self._pending_attempt or attempt._owner_token is not self._owner_token:
            raise AppendExtentError("append attempt does not belong to this engine")
        if attempt._base_version != self._version or attempt.next_version != self._version + 1:
            raise AppendExtentError("append attempt was prepared from a stale version")
        if (
            type(attempt._append_records) is not int
            or attempt._append_records <= 0
            or attempt._next_logical_length != self._logical_length + attempt._append_records
            or attempt._next_logical_length > self.capacity_records
        ):
            raise AppendExtentError("append attempt has an invalid logical extent")
        if not attempt._pages or set(attempt._pages) != set(self.fields):
            raise AppendExtentError("append attempt was consumed or has the wrong page table")
        if not isinstance(attempt.outputs, Mapping):
            raise AppendExtentError("append attempt outputs must be a mapping")
        if (
            attempt.content_root != attempt._bound_content_root
            or attempt.appended_bytes != attempt._bound_appended_bytes
            or attempt.appended_hash_bytes != attempt._bound_appended_hash_bytes
            or attempt.appended_d2h_bytes != attempt._bound_appended_d2h_bytes
            or attempt.appended_h2d_bytes != attempt._bound_appended_h2d_bytes
            or attempt.appended_d2d_bytes != attempt._bound_appended_d2d_bytes
            or attempt.delta_provenance != attempt._bound_delta_provenance
            or len(attempt.ingress_transfers) != len(attempt._bound_ingress_transfers)
            or any(
                current is not bound for current, bound in zip(
                    attempt.ingress_transfers, attempt._bound_ingress_transfers,
                )
            )
            or len(attempt.content_root) != 64
        ):
            raise AppendExtentError("append attempt has an invalid content root")
        try:
            bytes.fromhex(attempt.content_root)
        except ValueError as exc:
            raise AppendExtentError("append attempt has an invalid content root") from exc
        current_versions = {
            name: tuple(int(page._version) for page in pages)
            for name, pages in attempt._pages.items()
        }
        if current_versions != attempt._page_versions:
            raise AppendExtentError("private append pages changed after preparation")
        for name in self.fields:
            committed = self._pages[name]
            candidate = attempt._pages[name]
            if len(candidate) < len(committed) or not all(
                candidate[index] is page for index, page in enumerate(committed)
            ):
                raise AppendExtentError("append attempt replaced committed pages")
            if len(candidate) <= len(committed):
                raise AppendExtentError("append attempt contains no private extent")
        # Isolation is load-bearing and checked before shape/count diagnostics:
        # a committed page smuggled into the tail is an alias violation, even
        # when its record count would also be wrong.
        self._validate_private_page_isolation(attempt)
        for name in self.fields:
            committed = self._pages[name]
            candidate = attempt._pages[name]
            field = self.fields[name]
            appended = 0
            for page in candidate[len(committed):]:
                if (
                    page.dtype != field.dtype
                    or page.ndim != len(field.shape) + 1
                    or tuple(page.shape[1:]) != field.shape
                    or int(page.shape[0]) <= 0
                    or int(page.shape[0]) > self.page_records
                ):
                    raise AppendExtentError("private append page violates its field schema")
                appended += int(page.shape[0])
            if appended != attempt._append_records:
                raise AppendExtentError("private pages disagree on appended logical extent")
        for name, pages in attempt._pages.items():
            prepared = attempt._prepared_page_objects.get(name, ())
            if len(prepared) != len(pages) or not all(
                page is prepared[index] for index, page in enumerate(pages)
            ):
                raise AppendExtentError("append attempt replaced a prepared page")
        self._validated_attempt = attempt

    def commit(self, attempt: AppendExtentAttempt) -> None:
        """Publish private pages and length; no tensor copy occurs here."""
        # ProcessAuthority called validate(attempt) immediately before entering
        # its publication guard. Under the per-process lock these assignments
        # are the only remaining work and are deliberately exception-free.
        if attempt is not self._validated_attempt:
            raise AppendExtentError("append attempt was not validated for publication")
        self._pages = attempt._take_pages()
        self._logical_length = attempt._next_logical_length
        self._version = attempt.next_version
        self._content_root = attempt.content_root
        self._commits += 1
        self._counters["appended_hash_bytes"] += attempt.appended_hash_bytes
        self._counters["appended_d2h_bytes"] += attempt.appended_d2h_bytes
        self._counters["appended_h2d_bytes"] += attempt.appended_h2d_bytes
        self._counters["appended_d2d_bytes"] += attempt.appended_d2d_bytes
        self._committed_page_versions = attempt._page_versions
        self._pending_attempt = None
        self._validated_attempt = None

    def abort(self, attempt: Optional[AppendExtentAttempt] = None) -> None:
        if attempt is not None:
            if not isinstance(attempt, AppendExtentAttempt):
                raise TypeError("attempt must be AppendExtentAttempt")
            if attempt._owner_token is not self._owner_token:
                raise AppendExtentError("append attempt does not belong to this engine")
            attempt._discard()
            if attempt is self._pending_attempt:
                self._pending_attempt = None
            if attempt is self._validated_attempt:
                self._validated_attempt = None
        self._aborts += 1

    def snapshot(self) -> ContinuationBundle:
        self._require_live()
        if self._parked_bundle is not None:
            return copy.deepcopy(self._parked_bundle)
        self._require_committed_unchanged()
        if self._pending_attempt is not None:
            raise AppendExtentError("cannot snapshot while an append attempt is pending")
        logical = self._logical_tensors()
        nbytes = sum(int(t.numel() * t.element_size()) for t in logical.values())
        bundle = build_continuation(
            session_id=self._session_id,
            continuation_id=self._continuation_id,
            tensors=logical,
            metadata=_portable_metadata(
                self.fields, self._logical_length,
                resident_content_root=self._content_root,
            ),
            version=self._version,
            produced_by=self.name,
        )
        self._counters["snapshot_d2h_bytes"] += nbytes
        self._counters["snapshot_hash_bytes"] += nbytes
        return bundle

    def park_payload_nbytes(self) -> int:
        self._require_live()
        if self._parked_bundle is not None:
            return len(self._parked_bundle.payload)
        self._require_committed_unchanged()
        return sum(
            self._logical_length * spec.dtype.itemsize
            * _shape_numel(spec.shape)
            for spec in self.fields.values()
        )

    def park(self) -> None:
        self._require_live()
        if self._parked_bundle is not None:
            return
        self._parked_bundle = self.snapshot()
        self._pages = {name: () for name in self.fields}
        self._committed_page_versions = {name: () for name in self.fields}

    def restore(self) -> None:
        self._require_live()
        if self._parked_bundle is None:
            return
        tensors, metadata = restore_continuation(
            self._parked_bundle, device=self._device,
        )
        lineage_root = self._validate_metadata(
            metadata, bundle_version=self._parked_bundle.version,
        )
        if lineage_root != self._content_root:
            raise AppendExtentError("parked append image changed its content-root lineage")
        length = _validate_logical_tensors(tensors, self.fields)
        if length != self._logical_length:
            raise AppendExtentError("parked append image changed logical length")
        self._counters["restore_h2d_bytes"] += sum(
            int(t.numel() * t.element_size()) for t in tensors.values()
        )
        self._pages = self._split_owned_pages(tensors)
        self._remember_page_versions()
        self._parked_bundle = None

    def destroy(self) -> None:
        self._pages = {}
        self._committed_page_versions = {}
        self._pending_attempt = None
        self._validated_attempt = None
        self._parked_bundle = None
        self._destroyed = True

    def stats(self) -> dict[str, Any]:
        self._require_live()
        resident_bytes = sum(
            int(page.numel() * page.element_size())
            for pages in self._pages.values() for page in pages
        )
        logical_bytes = self.park_payload_nbytes()
        result = dict(self._counters)
        result.update({
            "name": self.name,
            "discipline": self.discipline,
            "schema_digest": self.schema_digest,
            "capacity_records": self.capacity_records,
            "page_records": self.page_records,
            "logical_length": self._logical_length,
            "version": self._version,
            "content_root": self._content_root,
            "commits": self._commits,
            "aborts": self._aborts,
            "resident_bytes": resident_bytes,
            "parked_bytes": (
                len(self._parked_bundle.payload) if self._parked_bundle is not None else 0
            ),
            "reserved_bytes": resident_bytes,
            "fragmentation_bytes": max(0, resident_bytes - logical_bytes),
            "committed_pages": sum(len(pages) for pages in self._pages.values()),
            # Pages are variable-fill immutable extents capped at page_records;
            # v1 does not claim a packed fixed-slot allocator.
            "committed_extents": sum(len(pages) for pages in self._pages.values()),
            "residency": self.residency,
            # The engine accounts its explicit state movement. Copies internal
            # to the admitted framework/model implementation are outside this
            # harness and must not be inferred from these zeros.
            "framework_internal_copy_bytes": "UNOBSERVED_FRAMEWORK_INTERNAL",
        })
        return result

    def _split_owned_pages(
        self, tensors: Mapping[str, torch.Tensor], *, already_owned: bool = False,
    ) -> dict[str, tuple[torch.Tensor, ...]]:
        result: dict[str, tuple[torch.Tensor, ...]] = {}
        for name in self.fields:
            source = tensors[name]
            chunks = []
            for start in range(0, int(source.shape[0]), self.page_records):
                chunk = source[start : start + self.page_records]
                chunks.append(chunk if already_owned and chunk.shape[0] == source.shape[0]
                              else chunk.clone())
            result[name] = tuple(chunks)
        return result

    def _logical_tensors(self) -> dict[str, torch.Tensor]:
        result = {}
        for name, field in self.fields.items():
            pages = self._pages[name]
            result[name] = (
                torch.cat(pages, dim=0)
                if pages else torch.empty((0, *field.shape), dtype=field.dtype,
                                          device=self._device)
            )
        return result

    def _bind_append(
        self, spec: TransitionSpec, tensors: Mapping[str, torch.Tensor], records: int,
        *,
        payload_digests: Optional[Mapping[str, str]] = None,
        payload_lengths: Optional[Mapping[str, int]] = None,
    ) -> tuple[str, int, int]:
        digest = hashlib.sha256()
        digest.update(b"djinn/append-extent/content-root/v1\0")
        digest.update(self._content_root.encode("ascii"))
        digest.update(spec.digest.encode("ascii"))
        digest.update(int(self._logical_length).to_bytes(8, "big"))
        digest.update(int(records).to_bytes(8, "big"))
        total = 0
        hashed = 0
        for name in sorted(tensors):
            if payload_digests is None:
                raw = tensor_to_bytes(tensors[name])
                payload_sha = hashlib.sha256(raw).digest()
                nbytes = len(raw)
                hashed += nbytes
                dtype = tensors[name].dtype
                shape = tuple(tensors[name].shape)
            else:
                if payload_lengths is None or set(payload_digests) != set(tensors) \
                        or set(payload_lengths) != set(tensors):
                    raise AppendExtentError("certified payload commitment namespace differs")
                nbytes = int(payload_lengths[name])
                try:
                    payload_sha = bytes.fromhex(payload_digests[name])
                except (TypeError, ValueError) as exc:
                    raise AppendExtentError("certified payload digest is malformed") from exc
                if len(payload_sha) != 32:
                    raise AppendExtentError("certified payload digest is malformed")
                field = self.fields[name]
                shape = (records, *field.shape)
                dtype = field.dtype
                actual_nbytes = int(records * _shape_numel(field.shape) * field.dtype.itemsize)
                if nbytes != actual_nbytes:
                    raise AppendExtentError("certified payload byte length differs")
            total += nbytes
            digest.update(name.encode("utf-8"))
            digest.update(str(dtype).encode("ascii"))
            digest.update(json.dumps(list(shape)).encode("ascii"))
            digest.update(payload_sha)
        return digest.hexdigest(), total, hashed

    def _bind_certified_append(
        self, producer_digest: str, request_digest: str,
        tensors: Mapping[str, torch.Tensor], records: int,
    ) -> tuple[str, int]:
        """Bind a deterministic sealed producer without reading device bytes."""
        digest = hashlib.sha256()
        digest.update(b"djinn/append-extent/sealed-content-root/v1\0")
        digest.update(self._content_root.encode("ascii"))
        digest.update(producer_digest.encode("ascii"))
        digest.update(request_digest.encode("utf-8"))
        digest.update(int(self._logical_length).to_bytes(8, "big"))
        digest.update(int(records).to_bytes(8, "big"))
        total = 0
        for name in sorted(tensors):
            tensor = tensors[name]
            nbytes = int(tensor.numel() * tensor.element_size())
            total += nbytes
            digest.update(name.encode("utf-8"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
            digest.update(nbytes.to_bytes(8, "big"))
        return digest.hexdigest(), total

    def _validate_metadata(self, metadata: Any, *, bundle_version: int) -> Optional[str]:
        if not isinstance(metadata, Mapping):
            raise AppendExtentError("append extent metadata must be a record")
        if type(metadata.get("logical_length")) is not int or metadata["logical_length"] < 0:
            raise AppendExtentError("append extent logical_length must be a non-negative exact int")
        lineage_root = metadata.get(_RESIDENT_CONTENT_ROOT)
        if lineage_root is None:
            if type(bundle_version) is not int or bundle_version != 0:
                raise AppendExtentError(
                    "nonzero-version append images require resident_content_root"
                )
        else:
            lineage_root = _validate_content_root(lineage_root)
        expected = _portable_metadata(
            self.fields, int(metadata.get("logical_length", -1)),
            resident_content_root=lineage_root,
        )
        if dict(metadata) != expected:
            raise AppendExtentError("portable append metadata differs from the engine schema")
        return lineage_root

    def _require_live(self) -> None:
        if not self._seeded or self._destroyed:
            raise AppendExtentError("append extent engine is not live")

    def _require_resident(self) -> None:
        self._require_live()
        if self._parked_bundle is not None:
            raise AppendExtentError("append extent process must be restored before execution")
        self._require_committed_unchanged()

    def _remember_page_versions(self) -> None:
        self._committed_page_versions = {
            name: tuple(int(page._version) for page in pages)
            for name, pages in self._pages.items()
        }

    def _require_committed_unchanged(self) -> None:
        current = {
            name: tuple(int(page._version) for page in pages)
            for name, pages in self._pages.items()
        }
        if current != self._committed_page_versions:
            raise AppendExtentError("committed append pages changed outside publication")

    def _validate_private_page_isolation(self, attempt: AppendExtentAttempt) -> None:
        intervals: list[tuple[str, int, int, int]] = []
        for name, pages in self._pages.items():
            for page in pages:
                if page.numel():
                    storage = page.untyped_storage()
                    start = int(page.storage_offset() * page.element_size())
                    intervals.append((f"committed:{name}", int(storage.data_ptr()), start,
                                      start + int(page.numel() * page.element_size())))
        for name, candidate in attempt._pages.items():
            for page in candidate[len(self._pages[name]):]:
                if not page.is_contiguous() or page.requires_grad or page.device != self._device:
                    raise AppendExtentError("private append page violates resident layout")
                if not page.numel():
                    continue
                storage = page.untyped_storage()
                base = int(storage.data_ptr())
                start = int(page.storage_offset() * page.element_size())
                end = start + int(page.numel() * page.element_size())
                for other, other_base, other_start, other_end in intervals:
                    if base == other_base and max(start, other_start) < min(end, other_end):
                        raise AppendExtentError(
                            f"private append page aliases {other}; publication refused"
                        )
                intervals.append((f"private:{name}", base, start, end))


def _shape_numel(shape: tuple[int, ...]) -> int:
    value = 1
    for extent in shape:
        value *= extent
    return value


__all__ = [
    "APPEND_EXTENT_DISCIPLINE",
    "APPEND_EXTENT_SCHEMA",
    "AppendExtentAttempt",
    "AppendExtentEngine",
    "AppendExtentError",
    "AppendFieldSpec",
    "append_schema_digest",
    "build_append_extent_seed",
]
