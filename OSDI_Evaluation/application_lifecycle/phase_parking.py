"""Alias-preserving native tensor parking for lifecycle experiments.

This is an experimental baseline helper, not a Djinn runtime component.  It
copies CUDA tensor backings to CPU at an idle boundary and can later rebuild
only those tensors on their original CUDA devices.  Non-tensor metadata and
already-CPU tensors are retained verbatim.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import torch


class UnsupportedState(TypeError):
    """The state graph contains a value whose topology cannot be preserved."""


@dataclass
class ParkedState:
    state: Any
    moved_tensor_count: int
    moved_storage_count: int
    moved_storage_bytes: int
    _original_devices: dict[int, torch.device]
    _restored: bool = False


def _validate_tensor(tensor: torch.Tensor) -> None:
    if tensor.layout != torch.strided:
        raise UnsupportedState(f"only strided tensors are supported, got {tensor.layout}")
    if tensor.requires_grad or tensor.grad_fn is not None:
        raise UnsupportedState("phase parking accepts inference tensors without gradients only")
    if tensor.is_quantized:
        raise UnsupportedState("quantized tensors are unsupported")
    if tensor.is_conj():
        raise UnsupportedState("unresolved conjugate views are unsupported")
    if tensor.is_neg():
        raise UnsupportedState("unresolved negative views are unsupported")


def _copy_storage(
    storage: torch.UntypedStorage,
    source: torch.device,
    target: torch.device,
) -> torch.UntypedStorage:
    """Copy a raw backing once, without an extra same-device staging copy."""
    nbytes = int(storage.nbytes())
    source_bytes = torch.empty(0, dtype=torch.uint8, device=source)
    source_bytes.set_(storage, 0, (nbytes,), (1,))
    if source == target:
        return source_bytes.clone().untyped_storage()
    return source_bytes.to(target).untyped_storage()


def _rebuild_tensor(tensor: torch.Tensor, storage: torch.UntypedStorage, device: torch.device) -> torch.Tensor:
    rebuilt = torch.empty(0, dtype=tensor.dtype, device=device)
    rebuilt.set_(storage, tensor.storage_offset(), tensor.size(), tensor.stride())
    return rebuilt


def _map_graph(root: Any, tensor_fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Map tensors while retaining repeated tensor and container identities."""
    memo: dict[int, Any] = {}
    active_tuples: set[int] = set()

    def visit(value: Any) -> Any:
        identity = id(value)
        if identity in memo:
            return memo[identity]
        if isinstance(value, torch.Tensor):
            mapped = tensor_fn(value)
            memo[identity] = mapped
            return mapped
        if type(value) is dict:
            mapped_dict: dict[Any, Any] = {}
            memo[identity] = mapped_dict
            for key, child in value.items():
                if not (key is None or isinstance(key, (bool, int, float, str, bytes))):
                    raise UnsupportedState(f"unsupported mapping key {type(key).__name__}")
                mapped_dict[key] = visit(child)
            return mapped_dict
        if type(value) is OrderedDict:
            mapped_ordered: OrderedDict[Any, Any] = OrderedDict()
            memo[identity] = mapped_ordered
            for key, child in value.items():
                if not (key is None or isinstance(key, (bool, int, float, str, bytes))):
                    raise UnsupportedState(f"unsupported mapping key {type(key).__name__}")
                mapped_ordered[key] = visit(child)
            return mapped_ordered
        if type(value) is list:
            mapped_list: list[Any] = []
            memo[identity] = mapped_list
            mapped_list.extend(visit(child) for child in value)
            return mapped_list
        if type(value) is tuple:
            if identity in active_tuples:
                raise UnsupportedState("cycles through tuples are unsupported")
            active_tuples.add(identity)
            mapped_tuple = tuple(visit(child) for child in value)
            active_tuples.remove(identity)
            memo[identity] = mapped_tuple
            return mapped_tuple
        if isinstance(value, (dict, list, tuple, set, frozenset)):
            raise UnsupportedState(f"container subclass {type(value).__name__} is unsupported")
        # Scalars, strings, device descriptors, and application metadata are immutable
        # leaves for this helper. Custom mutable objects could hide tensors, so refuse them.
        if value is None or isinstance(value, (bool, int, float, str, bytes, torch.device)):
            return value
        raise UnsupportedState(f"unsupported state leaf {type(value).__name__}")

    return visit(root)


def _move_graph(
    state: Any,
    *,
    select: Callable[[torch.Tensor], bool],
    target_for: Callable[[torch.Tensor], torch.device],
) -> tuple[Any, dict[int, torch.device], int, int]:
    storage_cache: dict[tuple[str, int, int], torch.UntypedStorage] = {}
    original_devices: dict[int, torch.device] = {}
    moved_bytes = 0
    moved_tensors = 0

    def move(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal moved_bytes, moved_tensors
        _validate_tensor(tensor)
        if not select(tensor):
            return tensor
        source = tensor.device
        target = torch.device(target_for(tensor))
        storage = tensor.untyped_storage()
        key = (source.type, source.index if source.index is not None else -1, int(storage._cdata))
        if key not in storage_cache:
            storage_cache[key] = _copy_storage(storage, source, target)
            moved_bytes += int(storage.nbytes())
        rebuilt = _rebuild_tensor(tensor, storage_cache[key], target)
        original_devices[id(rebuilt)] = source
        moved_tensors += 1
        return rebuilt

    mapped = _map_graph(state, move)
    return mapped, original_devices, len(storage_cache), moved_bytes


def park_cuda_state(state: Any) -> ParkedState:
    """Copy CUDA tensors to CPU, preserving aliases and graph sharing.

    The returned graph is separate from ``state``. Device-valued metadata is
    retained unchanged so SAM2's compute/storage policy is not silently edited.
    """
    parked, devices, storage_count, storage_bytes = _move_graph(
        state,
        select=lambda tensor: tensor.device.type == "cuda",
        target_for=lambda _tensor: torch.device("cpu"),
    )
    return ParkedState(
        state=parked,
        moved_tensor_count=len(devices),
        moved_storage_count=storage_count,
        moved_storage_bytes=storage_bytes,
        _original_devices=devices,
    )


def restore_cuda_state(parked: ParkedState) -> Any:
    """Restore tensors moved by :func:`park_cuda_state` to their original device."""
    if not isinstance(parked, ParkedState):
        raise TypeError("restore_cuda_state requires a ParkedState")
    if parked._restored:
        raise RuntimeError("a ParkedState may be restored only once")
    restored, devices, storage_count, storage_bytes = _move_graph(
        parked.state,
        select=lambda tensor: id(tensor) in parked._original_devices,
        target_for=lambda tensor: parked._original_devices[id(tensor)],
    )
    if len(devices) != parked.moved_tensor_count:
        raise RuntimeError("parked tensor topology changed before restore")
    if storage_count != parked.moved_storage_count or storage_bytes != parked.moved_storage_bytes:
        raise RuntimeError("parked storage topology changed before restore")
    parked._restored = True
    return restored


def _roundtrip_cpu_for_test(state: Any) -> Any:
    """Exercise reconstruction on CPU; not an application parking policy."""
    copied, devices, storage_count, storage_bytes = _move_graph(
        state,
        select=lambda tensor: tensor.device.type == "cpu",
        target_for=lambda _tensor: torch.device("cpu"),
    )
    handle = ParkedState(copied, len(devices), storage_count, storage_bytes, devices)
    return restore_cuda_state(handle)
