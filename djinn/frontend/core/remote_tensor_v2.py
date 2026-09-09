"""Small PyTorch-conformant remote-tensor research frontend.

This module deliberately does not extend :mod:`lazy_tensor`.  It is a bounded
loopback transport model used to validate the PyTorch subclass boundary before
the same handle protocol is connected to StorageGraph RPC.  Concrete tensors
live in :class:`LoopbackRemoteRuntime`; the wrapper carries only exact tensor
metadata plus logical storage/view identity.

There are no operator-specific dunders or semantic adapters.  Every operation
arrives as an exact ``OpOverload`` through ``__torch_dispatch__``, executes once
against the runtime-owned tensors, and is repaired with PyTorch's
``return_and_correct_aliasing`` helper.
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
import weakref
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import return_and_correct_aliasing

from djinn.frontend.core.operator_identity import (
    OperatorIdentity,
    UnsupportedOperatorError,
    identity_from_callable,
)


class RemoteTensorV2Error(RuntimeError):
    """The bounded remote-tensor contract cannot represent an operation."""


@dataclass(frozen=True)
class RemoteView:
    storage_id: str
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    version: int


@dataclass(frozen=True)
class DispatchReceipt:
    operator: str
    schema_digest: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    outputs: tuple[RemoteView, ...]


_RUNTIMES: "weakref.WeakValueDictionary[str, LoopbackRemoteRuntime]" = (
    weakref.WeakValueDictionary()
)


def _storage_token(tensor: torch.Tensor) -> int:
    return int(tensor.untyped_storage()._cdata)


def _tensor_leaves(value: Any) -> list[torch.Tensor]:
    leaves, _ = pytree.tree_flatten(value)
    return [leaf for leaf in leaves if torch.is_tensor(leaf)]


def _schema_argument_values(schema: Any, args: Any, kwargs: Mapping[str, Any]):
    positional = iter(args)
    for argument in schema.arguments:
        if argument.name in kwargs:
            value = kwargs[argument.name]
        elif not argument.kwarg_only:
            try:
                value = next(positional)
            except StopIteration:
                continue
        else:
            continue
        yield argument, value


class LoopbackRemoteRuntime:
    """Worker-owned tensor table for the frontend feasibility slice.

    Pointer tokens never leave this object and are never protocol identities.
    Logical storage and handle IDs are random names suitable for later wire use.
    """

    def __init__(self) -> None:
        self.runtime_id = f"rt-{uuid.uuid4().hex}"
        self._handles: dict[str, torch.Tensor] = {}
        self._logical_by_token: dict[int, str] = {}
        self._versions: dict[str, int] = {}
        self._lock = threading.RLock()
        self.receipts: list[DispatchReceipt] = []
        _RUNTIMES[self.runtime_id] = self

    def _logical(self, tensor: torch.Tensor) -> str:
        token = _storage_token(tensor)
        logical = self._logical_by_token.get(token)
        if logical is None:
            logical = f"storage-{uuid.uuid4().hex}"
            self._logical_by_token[token] = logical
            self._versions[logical] = 0
        return logical

    def _store_view(self, tensor: torch.Tensor) -> tuple[str, str]:
        if tensor.layout is not torch.strided or tensor.is_conj() or tensor.is_neg():
            raise RemoteTensorV2Error(
                "RemoteTensorV2 admits ordinary strided non-conjugate views only"
            )
        logical = self._logical(tensor)
        handle = f"view-{uuid.uuid4().hex}"
        self._handles[handle] = tensor
        return handle, logical

    def wrap(self, tensor: torch.Tensor) -> "RemoteTensorV2":
        if type(tensor) is not torch.Tensor:
            raise TypeError("the loopback runtime accepts plain torch.Tensor values")
        with self._lock:
            handle, logical = self._store_view(tensor)
            return RemoteTensorV2._from_handle(self, handle, logical)

    def tensor(self, handle_id: str) -> torch.Tensor:
        try:
            return self._handles[handle_id]
        except KeyError as exc:
            raise RemoteTensorV2Error(f"unknown remote view {handle_id!r}") from exc

    def view(self, handle_id: str, storage_id: str) -> RemoteView:
        tensor = self.tensor(handle_id)
        if self._logical(tensor) != storage_id:
            raise RemoteTensorV2Error("handle and logical storage identity disagree")
        return RemoteView(
            storage_id=storage_id,
            dtype=str(tensor.dtype),
            shape=tuple(int(v) for v in tensor.shape),
            stride=tuple(int(v) for v in tensor.stride()),
            storage_offset=int(tensor.storage_offset()),
            version=self._versions[storage_id],
        )

    def materialize(self, value: "RemoteTensorV2", *, clone: bool = True) -> torch.Tensor:
        if value.runtime_id != self.runtime_id:
            raise RemoteTensorV2Error("remote tensor belongs to another runtime")
        tensor = self.tensor(value.handle_id)
        return tensor.clone() if clone else tensor

    def execute(self, func: Any, args: Any, kwargs: Mapping[str, Any]) -> Any:
        identity = identity_from_callable(func)
        if identity is None or identity.overload is None or not identity.schema_digest:
            raise UnsupportedOperatorError(repr(func), [], "exact OpOverload required")
        if not hasattr(func, "_schema"):
            raise UnsupportedOperatorError(identity.qualified_name, [], "schema unavailable")

        wrappers = [
            leaf for leaf in _tensor_leaves((args, kwargs))
            if isinstance(leaf, RemoteTensorV2)
        ]
        if not wrappers or any(item.runtime_id != self.runtime_id for item in wrappers):
            raise RemoteTensorV2Error("one operation cannot mix remote runtimes")

        def unwrap(value: RemoteTensorV2) -> torch.Tensor:
            return self.tensor(value.handle_id)

        concrete_args = pytree.tree_map_only(RemoteTensorV2, unwrap, args)
        concrete_kwargs = pytree.tree_map_only(RemoteTensorV2, unwrap, dict(kwargs))
        reads = {item.storage_id for item in wrappers}
        writes: set[str] = set()
        for argument, value in _schema_argument_values(func._schema, args, kwargs):
            alias = argument.alias_info
            if alias is not None and bool(alias.is_write):
                writes.update(
                    item.storage_id
                    for item in _tensor_leaves(value)
                    if isinstance(item, RemoteTensorV2)
                )

        result = func(*concrete_args, **concrete_kwargs)

        def wrap_output(tensor: torch.Tensor) -> RemoteTensorV2:
            handle, logical = self._store_view(tensor)
            return RemoteTensorV2._from_handle(self, handle, logical)

        wrapped = pytree.tree_map_only(torch.Tensor, wrap_output, result)
        corrected = return_and_correct_aliasing(func, args, dict(kwargs), wrapped)
        for logical in writes:
            self._versions[logical] += 1
        outputs = tuple(
            self.view(item.handle_id, item.storage_id)
            for item in _tensor_leaves(corrected)
            if isinstance(item, RemoteTensorV2)
        )
        self.receipts.append(DispatchReceipt(
            operator=identity.qualified_name,
            schema_digest=identity.schema_digest,
            reads=tuple(sorted(reads)),
            writes=tuple(sorted(writes)),
            outputs=outputs,
        ))
        return corrected


class RemoteTensorV2(torch.Tensor):
    """Exact-metadata handle whose bytes are owned by a remote runtime."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(
        cls,
        runtime: LoopbackRemoteRuntime,
        handle_id: str,
        storage_id: str,
    ):
        view = runtime.view(handle_id, storage_id)
        return torch.Tensor._make_wrapper_subclass(
            cls,
            view.shape,
            strides=view.stride,
            storage_offset=view.storage_offset,
            dtype=runtime.tensor(handle_id).dtype,
            layout=torch.strided,
            device=runtime.tensor(handle_id).device,
            requires_grad=runtime.tensor(handle_id).requires_grad,
            storage_size=runtime.tensor(handle_id).untyped_storage().nbytes(),
        )

    def __init__(
        self,
        runtime: LoopbackRemoteRuntime,
        handle_id: str,
        storage_id: str,
    ) -> None:
        # This inner meta tensor exists only for PyTorch subclass flattening; it
        # never represents authoritative bytes.
        self._meta = torch.empty_strided(
            tuple(self.shape), tuple(self.stride()), dtype=self.dtype, device="meta",
            requires_grad=self.requires_grad,
        )
        # A handle owns its transport/runtime connection.  The weak global
        # registry exists only so compiler reconstruction can find that live
        # connection; it must not be the connection's sole owner.
        self._runtime = runtime
        self.runtime_id = runtime.runtime_id
        self.handle_id = handle_id
        self.storage_id = storage_id

    @classmethod
    def _from_handle(
        cls, runtime: LoopbackRemoteRuntime, handle_id: str, storage_id: str,
    ) -> "RemoteTensorV2":
        return cls(runtime, handle_id, storage_id)

    @property
    def remote_view(self) -> RemoteView:
        runtime = _RUNTIMES.get(self.runtime_id)
        if runtime is None:
            raise RemoteTensorV2Error("owning runtime no longer exists")
        return runtime.view(self.handle_id, self.storage_id)

    def materialize(self, *, clone: bool = True) -> torch.Tensor:
        runtime = _RUNTIMES.get(self.runtime_id)
        if runtime is None:
            raise RemoteTensorV2Error("owning runtime no longer exists")
        return runtime.materialize(self, clone=clone)

    def __tensor_flatten__(self):
        view = self.remote_view
        metadata = (
            self.runtime_id,
            self.handle_id,
            self.storage_id,
            view.version,
            view.dtype,
            view.shape,
            view.stride,
            view.storage_offset,
        )
        return ["_meta"], metadata

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        del inner_tensors
        (runtime_id, handle_id, storage_id, version, dtype, shape, stride,
         storage_offset) = metadata
        runtime = _RUNTIMES.get(runtime_id)
        if runtime is None:
            raise RemoteTensorV2Error("cannot reconstruct a handle after runtime loss")
        current = runtime.view(handle_id, storage_id)
        expected = (version, dtype, tuple(shape), tuple(stride), storage_offset)
        actual = (
            current.version, current.dtype, current.shape, current.stride,
            current.storage_offset,
        )
        if actual != expected:
            raise RemoteTensorV2Error("flattened remote metadata is stale")
        if outer_size is not None and tuple(outer_size) != current.shape:
            raise RemoteTensorV2Error("outer shape contradicts remote view")
        if outer_stride is not None and tuple(outer_stride) != current.stride:
            raise RemoteTensorV2Error("outer stride contradicts remote view")
        return RemoteTensorV2._from_handle(runtime, handle_id, storage_id)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        del types
        kwargs = kwargs or {}
        wrappers = [
            leaf for leaf in _tensor_leaves((args, kwargs))
            if isinstance(leaf, cls)
        ]
        if not wrappers:
            raise RemoteTensorV2Error("RemoteTensorV2 dispatch has no remote operand")
        runtime = _RUNTIMES.get(wrappers[0].runtime_id)
        if runtime is None:
            raise RemoteTensorV2Error("owning runtime no longer exists")
        with runtime._lock:
            return runtime.execute(func, args, kwargs)


__all__ = [
    "DispatchReceipt",
    "LoopbackRemoteRuntime",
    "RemoteTensorV2",
    "RemoteTensorV2Error",
    "RemoteView",
]
