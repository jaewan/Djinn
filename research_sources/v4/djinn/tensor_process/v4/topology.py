"""Pointer-free unique-storage and tensor-view topology certificates."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Mapping

import torch

from .contract import V4ContractError, _canonical


@dataclass(frozen=True)
class StorageDescriptor:
    storage_id: str
    nbytes: int
    device_type: str
    device_index: int | None = None

    def __post_init__(self) -> None:
        if type(self.storage_id) is not str or not self.storage_id:
            raise V4ContractError("storage id is required")
        if type(self.nbytes) is not int or self.nbytes < 0:
            raise V4ContractError("storage bytes must be non-negative")
        if self.device_type not in {"cpu", "cuda"}:
            raise V4ContractError("unsupported topology device type")
        if self.device_type == "cpu" and self.device_index is not None:
            raise V4ContractError("CPU topology cannot carry a device index")
        if self.device_type == "cuda" and (
            type(self.device_index) is not int or self.device_index < 0
        ):
            raise V4ContractError("CUDA topology requires a device index")


@dataclass(frozen=True)
class TensorViewDescriptor:
    name: str
    storage_id: str
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    requires_grad: bool

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            raise V4ContractError("view name is required")
        if type(self.storage_id) is not str or not self.storage_id:
            raise V4ContractError("view storage id is required")
        if type(self.dtype) is not str or not self.dtype:
            raise V4ContractError("view dtype is required")
        if len(self.shape) != len(self.stride):
            raise V4ContractError("view shape/stride rank mismatch")
        if any(type(value) is not int or value < 0 for value in self.shape):
            raise V4ContractError("view shape is invalid")
        if any(type(value) is not int or value < 0 for value in self.stride):
            raise V4ContractError("negative or invalid strides are unsupported")
        if type(self.storage_offset) is not int or self.storage_offset < 0:
            raise V4ContractError("view storage offset is invalid")
        if type(self.requires_grad) is not bool:
            raise V4ContractError("requires_grad must be boolean")


@dataclass(frozen=True)
class DataTopology:
    storages: tuple[StorageDescriptor, ...]
    views: tuple[TensorViewDescriptor, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        # Normalize direct construction as well as derived construction.  This
        # makes the certificate both immutable and independent of map order.
        storages = tuple(sorted(tuple(self.storages), key=lambda value: value.storage_id))
        views = tuple(sorted(tuple(self.views), key=lambda value: value.name))
        object.__setattr__(self, "storages", storages)
        object.__setattr__(self, "views", views)
        storage_ids = tuple(storage.storage_id for storage in self.storages)
        view_names = tuple(view.name for view in self.views)
        if len(storage_ids) != len(set(storage_ids)) or len(view_names) != len(set(view_names)):
            raise V4ContractError("topology identities must be unique")
        known = {storage.storage_id: storage for storage in self.storages}
        for view in self.views:
            storage = known.get(view.storage_id)
            if storage is None:
                raise V4ContractError("view references unknown storage")
            try:
                dtype = getattr(torch, view.dtype.removeprefix("torch."))
                element_size = torch.empty((), dtype=dtype).element_size()
            except (AttributeError, TypeError) as exc:
                raise V4ContractError("view dtype is unsupported") from exc
            if 0 in view.shape:
                required = view.storage_offset * element_size
            else:
                final_element = view.storage_offset + sum(
                    (size - 1) * stride for size, stride in zip(view.shape, view.stride)
                )
                required = (final_element + 1) * element_size
            if required > storage.nbytes:
                raise V4ContractError("view exceeds certified storage")
        computed = hashlib.sha256(_canonical({
            "schema": "djinn-v4-data-topology-v1",
            "storages": [asdict(storage) for storage in self.storages],
            "views": [asdict(view) for view in self.views],
        })).hexdigest()
        if self.digest and self.digest != computed:
            raise V4ContractError("forged topology digest")
        object.__setattr__(self, "digest", computed)

    def aliases(self, left: str, right: str) -> bool:
        by_name = {view.name: view for view in self.views}
        try:
            return by_name[left].storage_id == by_name[right].storage_id
        except KeyError as exc:
            raise V4ContractError("unknown topology view") from exc


def describe_tensor_topology(tensors: Mapping[str, torch.Tensor]) -> DataTopology:
    """Derive stable descriptors; runtime storage identities never enter digest."""
    if not isinstance(tensors, Mapping) or any(
        type(name) is not str or not name or not isinstance(tensor, torch.Tensor)
        for name, tensor in tensors.items()
    ):
        raise V4ContractError("topology requires named tensors")
    physical_to_id: dict[int, str] = {}
    storages: list[StorageDescriptor] = []
    views: list[TensorViewDescriptor] = []
    for name in sorted(tensors):
        tensor = tensors[name]
        storage = tensor.untyped_storage()
        physical = int(storage._cdata)  # derivation only; never serialized
        storage_id = physical_to_id.get(physical)
        if storage_id is None:
            storage_id = f"storage-{len(storages):04d}"
            physical_to_id[physical] = storage_id
            storages.append(StorageDescriptor(
                storage_id=storage_id, nbytes=int(storage.nbytes()),
                device_type=tensor.device.type,
                device_index=tensor.device.index if tensor.device.type == "cuda" else None,
            ))
        views.append(TensorViewDescriptor(
            name=name, storage_id=storage_id, dtype=str(tensor.dtype),
            shape=tuple(tensor.shape), stride=tuple(tensor.stride()),
            storage_offset=int(tensor.storage_offset()),
            requires_grad=bool(tensor.requires_grad),
        ))
    return DataTopology(tuple(storages), tuple(views))
