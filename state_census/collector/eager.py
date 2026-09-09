"""Explicit-boundary state collection for eager PyTorch applications.

The collector accounts only for strided PyTorch tensor storages reachable from
the named roots supplied to :meth:`EagerStateCollector.capture`. It does not
scan an allocator, a process address space, native extensions, or custom device
runtimes. Those coverage limits are included in every returned snapshot.
"""

import dataclasses
import hashlib
import json
import math
import time
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch

from .observations import (
    BoundarySnapshot,
    StorageObservation,
    TensorViewObservation,
    TraversalIssue,
)


_LIMITATIONS = (
    "collector_scope:pytorch_strided_tensor_storages_reachable_from_explicit_roots",
    "coverage:native_or_custom_allocations_are_not_detected",
    "coverage:python_scalar_and_non_tensor_state_are_not_measured",
    "consistency:caller_must_quiesce_cpu_mutation_at_each_boundary",
    "identity:continuity_depends_on_pytorch_cached_untyped_storage_wrappers",
    "identity:storage_impl_reuse_entirely_between_boundaries_is_unobservable",
    "timing:mutations_between_boundaries_are_unobservable",
)

_SCALAR_LEAF_TYPES = (type(None), bool, int, float, complex, str, bytes, bytearray)


@dataclass(frozen=True)
class _RootedTensor:
    path: str
    provenance: str
    tensor: torch.Tensor


@dataclass
class _StorageGroup:
    token: int
    storage: object
    device: str
    nbytes: int
    data_ptr: int
    rooted_tensors: List[_RootedTensor]
    view_ids: List[str]


@dataclass(frozen=True)
class _ActiveStorage:
    storage_id: str
    storage_epoch: int
    wrapper_ref: weakref.ReferenceType


@dataclass(frozen=True)
class _StorageIdentity:
    storage_id: str
    storage_epoch: int


def _qualified_type(value: object) -> str:
    cls = type(value)
    return "%s.%s" % (cls.__module__, cls.__qualname__)


def _quoted(value: str) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def _mapping_key_sort_and_path(key: object) -> Optional[Tuple[str, str]]:
    """Return a stable sort token and path component for safe scalar keys."""

    if key is None:
        return ("0:none", "[null]")
    if type(key) is bool:
        text = "true" if key else "false"
        return ("1:bool:" + text, "[" + text + "]")
    if type(key) is int:
        text = str(key)
        return ("2:int:" + text, "[" + text + "]")
    if type(key) is float and math.isfinite(key):
        # float.hex is locale independent and distinguishes all finite values.
        text = key.hex()
        return ("3:float:" + text, "[float:" + text + "]")
    if type(key) is str:
        quoted = _quoted(key)
        return ("4:str:" + quoted, "[" + quoted + "]")
    return None


class _RootWalker:
    def __init__(self) -> None:
        self.tensors: List[_RootedTensor] = []
        self.issues: List[TraversalIssue] = []

    def walk(self, roots: Mapping[str, object]) -> None:
        for name in sorted(roots):
            self._visit(roots[name], "roots[%s]" % _quoted(name), "explicit", set())

    def _visit(self, value: object, path: str, provenance: str, active: Set[int]) -> None:
        if isinstance(value, torch.Tensor):
            self.tensors.append(_RootedTensor(path=path, provenance=provenance, tensor=value))
            return

        if isinstance(value, _SCALAR_LEAF_TYPES):
            return

        if isinstance(value, torch.nn.Module):
            self._visit_module(value, path, active)
            return

        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            self._visit_dataclass(value, path, active)
            return

        if isinstance(value, Mapping):
            self._visit_mapping(value, path, active)
            return

        if isinstance(value, (list, tuple)):
            self._visit_sequence(value, path, active)
            return

        self.issues.append(
            TraversalIssue(path=path, reason="unsupported_root_type", object_type=_qualified_type(value))
        )

    def _enter(self, value: object, path: str, active: Set[int]) -> bool:
        token = id(value)
        if token in active:
            self.issues.append(
                TraversalIssue(path=path, reason="cycle_reference", object_type=_qualified_type(value))
            )
            return False
        active.add(token)
        return True

    def _visit_module(self, module: torch.nn.Module, path: str, active: Set[int]) -> None:
        if not self._enter(module, path, active):
            return
        try:
            parameters = sorted(module.named_parameters(recurse=True, remove_duplicate=False))
            buffers = sorted(module.named_buffers(recurse=True, remove_duplicate=False))
            for name, tensor in parameters:
                child_path = "%s.parameter[%s]" % (path, _quoted(name))
                self._visit(tensor, child_path, "module_parameter", active)
            for name, tensor in buffers:
                child_path = "%s.buffer[%s]" % (path, _quoted(name))
                self._visit(tensor, child_path, "module_buffer", active)
        finally:
            active.remove(id(module))

    def _visit_dataclass(self, value: object, path: str, active: Set[int]) -> None:
        if not self._enter(value, path, active):
            return
        try:
            for field in dataclasses.fields(value):
                self._visit(
                    getattr(value, field.name),
                    "%s.%s" % (path, field.name),
                    "supported_traversal",
                    active,
                )
        finally:
            active.remove(id(value))

    def _visit_mapping(self, value: Mapping[object, object], path: str, active: Set[int]) -> None:
        if not self._enter(value, path, active):
            return
        try:
            children: List[Tuple[str, str, object]] = []
            for key, child in value.items():
                encoded = _mapping_key_sort_and_path(key)
                if encoded is None:
                    self.issues.append(
                        TraversalIssue(
                            path=path,
                            reason="unsupported_mapping_key_type",
                            object_type=_qualified_type(key),
                        )
                    )
                    continue
                sort_token, path_component = encoded
                children.append((sort_token, path_component, child))
            for _, path_component, child in sorted(children, key=lambda item: item[0]):
                self._visit(child, path + path_component, "supported_traversal", active)
        finally:
            active.remove(id(value))

    def _visit_sequence(self, value: Sequence[object], path: str, active: Set[int]) -> None:
        if not self._enter(value, path, active):
            return
        try:
            for index, child in enumerate(value):
                self._visit(child, "%s[%d]" % (path, index), "supported_traversal", active)
        finally:
            active.remove(id(value))


class EagerStateCollector:
    """Collect storage and view state at application-declared boundaries.

    Storage identifiers denote a run-local *observation epoch*. A StorageImpl
    token retains its identifier only while it appears at consecutive captured
    boundaries and PyTorch returns the identical cached UntypedStorage wrapper.
    An observation gap or wrapper mismatch starts a new epoch. Reuse that starts
    and ends entirely between captured boundaries remains unobservable.
    """

    def __init__(
        self,
        run_id: str,
        *,
        hash_contents: bool = False,
        hash_chunk_bytes: int = 64 * 1024,
    ) -> None:
        if not run_id:
            raise ValueError("run_id must be non-empty")
        if hash_chunk_bytes <= 0:
            raise ValueError("hash_chunk_bytes must be positive")
        self.run_id = run_id
        self.hash_contents = hash_contents
        self.hash_chunk_bytes = hash_chunk_bytes
        self._active_storages: Dict[int, _ActiveStorage] = {}
        self._last_storage_epochs: Dict[int, int] = {}
        self._next_storage_number = 1
        self._captured_boundary_ids: Set[str] = set()
        self._sequence_index = 0

    def capture(self, boundary_id: str, roots: Mapping[str, object]) -> BoundarySnapshot:
        """Capture one boundary from a mapping of stable, human-assigned root names."""

        if not boundary_id:
            raise ValueError("boundary_id must be non-empty")
        if boundary_id in self._captured_boundary_ids:
            raise ValueError("boundary_id has already been captured in this run: %s" % boundary_id)
        if not isinstance(roots, Mapping):
            raise TypeError("roots must be a mapping from string names to objects")
        if any(not isinstance(name, str) for name in roots):
            raise TypeError("every root name must be a string")

        walker = _RootWalker()
        walker.walk(roots)
        self._synchronize_cuda_devices(walker.tensors)

        groups: Dict[int, _StorageGroup] = {}
        view_specs: List[Tuple[str, _RootedTensor, Optional[int], Optional[Tuple[int, ...]], Optional[int], str]] = []
        for index, rooted in enumerate(walker.tensors):
            view_id = "view-%08d" % index
            tensor = rooted.tensor
            if tensor.layout != torch.strided:
                walker.issues.append(
                    TraversalIssue(
                        path=rooted.path,
                        reason="unsupported_tensor_layout",
                        object_type=str(tensor.layout),
                    )
                )
                view_specs.append((view_id, rooted, None, None, None, "unsupported_tensor_layout"))
                continue

            try:
                storage = tensor.untyped_storage()
                token = int(storage._cdata)
                nbytes = int(storage.nbytes())
                device = str(storage.device)
                data_ptr = int(storage.data_ptr())
                stride = tuple(int(item) for item in tensor.stride())
                storage_offset = int(tensor.storage_offset())
            except (AttributeError, RuntimeError, TypeError) as exc:
                walker.issues.append(
                    TraversalIssue(
                        path=rooted.path,
                        reason="storage_identity_unavailable:%s" % type(exc).__name__,
                        object_type=_qualified_type(tensor),
                    )
                )
                view_specs.append((view_id, rooted, None, None, None, "unavailable"))
                continue

            group = groups.get(token)
            if group is None:
                group = _StorageGroup(
                    token=token,
                    storage=storage,
                    device=device,
                    nbytes=nbytes,
                    data_ptr=data_ptr,
                    rooted_tensors=[],
                    view_ids=[],
                )
                groups[token] = group
            elif (group.device, group.nbytes, group.data_ptr) != (device, nbytes, data_ptr):
                walker.issues.append(
                    TraversalIssue(
                        path=rooted.path,
                        reason="storage_metadata_conflict",
                        object_type=_qualified_type(tensor),
                    )
                )
            group.rooted_tensors.append(rooted)
            group.view_ids.append(view_id)
            view_specs.append(
                (
                    view_id,
                    rooted,
                    token,
                    stride,
                    storage_offset,
                    "pytorch_storage_impl_token_and_cached_wrapper_identity",
                )
            )

        storage_identities = self._storage_identities_for_boundary(groups, walker.issues)
        views = tuple(
            TensorViewObservation(
                view_id=view_id,
                root_path=rooted.path,
                root_provenance=rooted.provenance,
                storage_id=(
                    storage_identities[token].storage_id
                    if token is not None
                    else None
                ),
                tensor_object_token=id(rooted.tensor),
                shape=tuple(int(item) for item in rooted.tensor.shape),
                stride=stride,
                storage_offset=storage_offset,
                dtype=str(rooted.tensor.dtype),
                layout=str(rooted.tensor.layout),
                device=str(rooted.tensor.device),
                requires_grad=bool(rooted.tensor.requires_grad),
                storage_identity_evidence=evidence,
            )
            for view_id, rooted, token, stride, storage_offset, evidence in view_specs
        )

        storages: List[StorageObservation] = []
        for token, group in groups.items():
            digest: Optional[str] = None
            algorithm: Optional[str] = None
            hash_evidence = "not_requested"
            if self.hash_contents:
                try:
                    digest = self._hash_full_storage(group.storage, group.device, group.nbytes)
                    algorithm = "sha256"
                    hash_evidence = "full_pytorch_storage_bytes"
                except (RuntimeError, TypeError, ValueError) as exc:
                    hash_evidence = "failed:%s" % type(exc).__name__
                    walker.issues.append(
                        TraversalIssue(
                            path=group.rooted_tensors[0].path,
                            reason="content_hash_failed:%s" % type(exc).__name__,
                            object_type=_qualified_type(group.storage),
                        )
                    )
            storages.append(
                StorageObservation(
                    storage_id=storage_identities[token].storage_id,
                    storage_epoch=storage_identities[token].storage_epoch,
                    implementation_token=token,
                    identity_evidence="pytorch_storage_impl_token_and_cached_wrapper_identity",
                    nbytes=group.nbytes,
                    device=group.device,
                    data_ptr=group.data_ptr,
                    data_ptr_evidence="diagnostic_only_not_identity",
                    root_paths=tuple(item.path for item in group.rooted_tensors),
                    root_provenance=tuple(item.provenance for item in group.rooted_tensors),
                    view_ids=tuple(group.view_ids),
                    content_digest=digest,
                    content_hash_algorithm=algorithm,
                    content_hash_evidence=hash_evidence,
                )
            )

        snapshot = BoundarySnapshot(
            run_id=self.run_id,
            boundary_id=boundary_id,
            sequence_index=self._sequence_index,
            captured_at_ns=time.time_ns(),
            storages=tuple(storages),
            views=views,
            issues=tuple(walker.issues),
            limitations=_LIMITATIONS,
        )
        self._active_storages = {
            token: _ActiveStorage(
                storage_id=storage_identities[token].storage_id,
                storage_epoch=storage_identities[token].storage_epoch,
                wrapper_ref=weakref.ref(group.storage),
            )
            for token, group in groups.items()
        }
        self._captured_boundary_ids.add(boundary_id)
        self._sequence_index += 1
        return snapshot

    def _storage_identities_for_boundary(
        self,
        groups: Mapping[int, _StorageGroup],
        issues: List[TraversalIssue],
    ) -> Dict[int, _StorageIdentity]:
        identities: Dict[int, _StorageIdentity] = {}
        for token, group in groups.items():
            active = self._active_storages.get(token)
            if active is not None and active.wrapper_ref() is group.storage:
                identities[token] = _StorageIdentity(
                    storage_id=active.storage_id,
                    storage_epoch=active.storage_epoch,
                )
                continue

            if active is not None:
                issues.append(
                    TraversalIssue(
                        path=group.rooted_tensors[0].path,
                        reason="storage_token_reused",
                        object_type=_qualified_type(group.storage),
                    )
                )
            storage_epoch = self._last_storage_epochs.get(token, -1) + 1
            storage_id = "storage-%08d" % self._next_storage_number
            self._next_storage_number += 1
            self._last_storage_epochs[token] = storage_epoch
            identities[token] = _StorageIdentity(
                storage_id=storage_id,
                storage_epoch=storage_epoch,
            )
        return identities

    @staticmethod
    def _synchronize_cuda_devices(rooted_tensors: Sequence[_RootedTensor]) -> None:
        devices = {
            tensor.tensor.device
            for tensor in rooted_tensors
            if tensor.tensor.device.type == "cuda"
        }
        for device in sorted(devices, key=lambda item: (-1 if item.index is None else item.index)):
            torch.cuda.synchronize(device=device)

    def _hash_full_storage(self, storage: object, device: str, nbytes: int) -> str:
        hasher = hashlib.sha256()
        if nbytes == 0:
            return hasher.hexdigest()
        byte_view = torch.empty(0, dtype=torch.uint8, device=torch.device(device))
        byte_view = byte_view.set_(storage, 0, (nbytes,), (1,))
        for offset in range(0, nbytes, self.hash_chunk_bytes):
            chunk = byte_view[offset : min(offset + self.hash_chunk_bytes, nbytes)]
            hasher.update(chunk.detach().cpu().numpy().tobytes(order="C"))
        return hasher.hexdigest()
