"""State-free, schema-certified AOTInductor admission for V4."""
from __future__ import annotations

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, replace
import hashlib
import io
import inspect
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import torch

from .contract import (
    ExecutionSlot, ProgramPlan, PublicationCandidate, ResourceBounds,
    TerminalCompletion, V4ContractError, _canonical,
)


class CertificationError(V4ContractError):
    pass


@dataclass(frozen=True)
class TensorPortSpec:
    """Sealed tensor ABI facts independent of a physical allocation address."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    device_type: str
    device_index: int | None
    requires_grad: bool
    alias_group: str

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            raise CertificationError("tensor port name is invalid")
        if type(self.dtype) is not str or not self.dtype:
            raise CertificationError("tensor port dtype is invalid")
        if self.device_type not in {"cpu", "cuda"}:
            raise CertificationError("tensor port device is unsupported")
        if self.device_type == "cuda" and (
            type(self.device_index) is not int or self.device_index < 0
        ):
            raise CertificationError("CUDA tensor port lacks a concrete device")
        if self.device_type == "cpu" and self.device_index is not None:
            raise CertificationError("CPU tensor port cannot carry a device index")
        if (
            type(self.storage_offset) is not int or self.storage_offset < 0
            or type(self.requires_grad) is not bool
            or type(self.alias_group) is not str or not self.alias_group
        ):
            raise CertificationError("tensor port topology is invalid")
        if any(type(value) is not int or value < 0 for value in self.shape):
            raise CertificationError("tensor port shape is invalid")
        if len(self.shape) != len(self.stride) or any(
            type(value) is not int or value < 0 for value in self.stride
        ):
            raise CertificationError("tensor port stride is invalid")

    @classmethod
    def from_tensor(
        cls, *, name: str, value: torch.Tensor, alias_group: str,
    ) -> "TensorPortSpec":
        device = value.device
        index = (
            torch.cuda.current_device()
            if device.type == "cuda" and device.index is None
            else device.index
        )
        return cls(
            name=name, dtype=str(value.dtype), shape=tuple(value.shape),
            stride=tuple(value.stride()), storage_offset=value.storage_offset(),
            device_type=device.type, device_index=index,
            requires_grad=bool(value.requires_grad), alias_group=alias_group,
        )

    def validate(
        self, value: Any, *, role: str, allow_storage_offset: bool = False,
    ) -> None:
        if not isinstance(value, torch.Tensor):
            raise CertificationError(f"sealed {role} port {self.name!r} is not a tensor")
        device = value.device
        device_index = (
            torch.cuda.current_device()
            if device.type == "cuda" and device.index is None
            else device.index
        )
        if (
            str(value.dtype) != self.dtype
            or tuple(value.shape) != self.shape
            or tuple(value.stride()) != self.stride
            or (
                not allow_storage_offset
                and value.storage_offset() != self.storage_offset
            )
            or device.type != self.device_type
            or device_index != self.device_index
            or bool(value.requires_grad) != self.requires_grad
        ):
            raise CertificationError(
                f"sealed {role} port {self.name!r} differs from its tensor ABI"
            )

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name, "dtype": self.dtype, "shape": self.shape,
            "stride": self.stride, "storage_offset": self.storage_offset,
            "device_type": self.device_type, "device_index": self.device_index,
            "requires_grad": self.requires_grad, "alias_group": self.alias_group,
        }


@dataclass(frozen=True)
class OutputOwnershipSpec:
    """Sealed alias/ownership policy for one executable output tensor."""

    name: str
    owns_exact_allocation: bool
    aliases_input_ports: tuple[str, ...]
    alias_group: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "aliases_input_ports", tuple(self.aliases_input_ports))
        if (
            type(self.name) is not str or not self.name
            or type(self.owns_exact_allocation) is not bool
            or type(self.alias_group) is not str or not self.alias_group
            or any(type(port) is not str or not port for port in self.aliases_input_ports)
        ):
            raise CertificationError("output ownership specification is invalid")
        if len(self.aliases_input_ports) != len(set(self.aliases_input_ports)):
            raise CertificationError("output ownership repeats an input alias")

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name,
            "owns_exact_allocation": self.owns_exact_allocation,
            "aliases_input_ports": self.aliases_input_ports,
            "alias_group": self.alias_group,
        }


def _export_digest(exported: Any) -> str:
    """Hash PyTorch's versioned serialization, never an FX string rendering."""
    buffer = io.BytesIO()
    try:
        torch.export.save(exported, buffer)
    except BaseException as exc:
        raise CertificationError("export lineage is not serializable") from exc
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _sha256_file(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_device(values: Sequence[Any]) -> torch.device:
    devices = {value.device for value in values if isinstance(value, torch.Tensor)}
    if len(devices) > 1:
        raise CertificationError("one sealed variant cannot span devices")
    return next(iter(devices), torch.device("cpu"))


def _tensor_port_specs(
    names: Sequence[str], values: Sequence[Any], *, role: str,
) -> tuple[TensorPortSpec, ...]:
    if len(names) != len(values):
        raise CertificationError(f"sealed {role} port count differs from values")
    storage_groups: dict[int, str] = {}
    specs: list[TensorPortSpec] = []
    for name, value in zip(names, values, strict=True):
        if not isinstance(value, torch.Tensor):
            raise CertificationError(
                f"sealed {role} port {name!r} is not a tensor; V4 ABI is tensor-only"
            )
        storage = int(value.untyped_storage()._cdata)
        alias_group = storage_groups.setdefault(storage, f"{role}-alias-{len(storage_groups)}")
        specs.append(TensorPortSpec.from_tensor(
            name=name, value=value, alias_group=alias_group,
        ))
    return tuple(specs)


def _output_ownership_specs(
    output_specs: Sequence[TensorPortSpec], output_values: Sequence[torch.Tensor],
    input_specs: Sequence[TensorPortSpec], input_values: Sequence[torch.Tensor],
    writable_ports: frozenset[str],
    alias_contract: Mapping[str, tuple[str, ...]],
) -> tuple[OutputOwnershipSpec, ...]:
    input_storage_to_ports: dict[int, list[str]] = {}
    for spec, value in zip(input_specs, input_values, strict=True):
        input_storage_to_ports.setdefault(
            int(value.untyped_storage()._cdata), [],
        ).append(spec.name)
    result: list[OutputOwnershipSpec] = []
    for spec, value in zip(output_specs, output_values, strict=True):
        storage = value.untyped_storage()
        aliases = set(input_storage_to_ports.get(int(storage._cdata), ()))
        # Export functionalization may materialize a mutation result during
        # admission even though the loaded AOTI package returns the writable
        # input.  Resolve that *explicitly* through the supplied contract.
        # Treating every compatible writable port as an optional alias makes a
        # promised alias fail open into a fresh, uncharged output allocation.
        declared = tuple(sorted(alias_contract.get(spec.name, ())))
        if declared:
            if aliases and aliases != set(declared):
                raise CertificationError(
                    f"admission output {spec.name!r} violates its input alias contract"
                )
            aliases = set(declared)
        elif not aliases:
            # Mutation outputs without an explicit hand-off contract retain
            # the legacy schema-derived policy, but it is still exact at
            # runtime (a fresh output will now refuse rather than pass).
            for input_spec in input_specs:
                if input_spec.name in writable_ports and (
                    input_spec.dtype == spec.dtype
                    and input_spec.shape == spec.shape
                    and input_spec.stride == spec.stride
                    and input_spec.storage_offset == spec.storage_offset
                    and input_spec.device_type == spec.device_type
                    and input_spec.device_index == spec.device_index
                ):
                    aliases.add(input_spec.name)
        owns_exact = (
            value._base is None
            and value.storage_offset() == 0
            and value.is_contiguous()
            and storage.nbytes() == value.nbytes
        )
        result.append(OutputOwnershipSpec(
            name=spec.name, owns_exact_allocation=owns_exact,
            aliases_input_ports=tuple(sorted(aliases)), alias_group=spec.alias_group,
        ))
    return tuple(result)


static_input_pairwise_scans = 0


def _validate_tensor_ports(
    specs: Sequence[TensorPortSpec], values: Mapping[str, Any], *, role: str,
    dynamic_storage_offset_ports: frozenset[str] = frozenset(),
    dynamic_alias_groups: tuple[tuple[str, ...], ...] = (),
) -> None:
    if not specs:
        return
    if tuple(values) != tuple(spec.name for spec in specs):
        raise CertificationError(f"sealed {role} port names differ from the artifact ABI")
    if role == "input":
        global static_input_pairwise_scans
        static_input_pairwise_scans += 1
    expected_groups: dict[str, int] = {}
    identities: dict[str, int] = {}
    for spec in specs:
        value = values[spec.name]
        spec.validate(
            value, role=role,
            allow_storage_offset=spec.name in dynamic_storage_offset_ports,
        )
        identity = int(value.untyped_storage()._cdata)
        expected = expected_groups.setdefault(spec.alias_group, identity)
        if expected != identity:
            raise CertificationError(
                f"sealed {role} alias group {spec.alias_group!r} diverged"
            )
        identities[spec.name] = identity
    names = tuple(spec.name for spec in specs)
    port_alias_groups = {spec.name: spec.alias_group for spec in specs}
    allowed_dynamic_pairs = {
        frozenset((left, right))
        for group in dynamic_alias_groups
        for left_index, left in enumerate(group)
        for right in group[left_index + 1:]
    }
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            expected_same = (
                port_alias_groups[left] == port_alias_groups[right]
            )
            actual_same = identities[left] == identities[right]
            if actual_same and not expected_same and frozenset((left, right)) not in allowed_dynamic_pairs:
                raise CertificationError(
                    f"sealed {role} ports gained an undeclared alias"
                )
            if expected_same and not actual_same:
                raise CertificationError(
                    f"sealed {role} alias group diverged"
                )
    for group in dynamic_alias_groups:
        if len({identities[name] for name in group}) != 1:
            raise CertificationError(
                f"sealed {role} dynamic alias group diverged"
            )


def _validate_output_ownership(
    specs: Sequence[OutputOwnershipSpec], outputs: Mapping[str, Any],
    inputs: Mapping[str, Any],
) -> None:
    if not specs:
        return
    by_name = {spec.name: spec for spec in specs}
    if tuple(outputs) != tuple(by_name):
        raise CertificationError("sealed output ownership names differ from the artifact ABI")
    input_storage_to_ports: dict[int, set[str]] = {}
    for name, value in inputs.items():
        if isinstance(value, torch.Tensor):
            input_storage_to_ports.setdefault(
                int(value.untyped_storage()._cdata), set(),
            ).add(name)
    groups: dict[str, int] = {}
    identities: set[int] = set()
    for spec in specs:
        value = outputs[spec.name]
        if not isinstance(value, torch.Tensor):
            raise CertificationError(
                f"sealed output port {spec.name!r} is not a tensor"
            )
        storage = value.untyped_storage()
        identity = int(storage._cdata)
        aliases = tuple(sorted(input_storage_to_ports.get(identity, ())))
        # Alias policy is exact.  An empty observed set is not an acceptable
        # substitute for a declared alias: it changes both custody semantics
        # and the allocator/resource envelope.
        if aliases != spec.aliases_input_ports:
            raise CertificationError(
                f"sealed output port {spec.name!r} changed its input aliases"
            )
        if spec.owns_exact_allocation and (
            value._base is not None
            or value.storage_offset() != 0
            or not value.is_contiguous()
            or storage.nbytes() != value.nbytes
        ):
            raise CertificationError(
                f"sealed output port {spec.name!r} no longer owns its allocation"
            )
        expected = groups.setdefault(spec.alias_group, identity)
        if expected != identity:
            raise CertificationError(
                f"sealed output alias group {spec.alias_group!r} diverged"
            )
        identities.add(identity)
    if len(groups) != len(identities):
        raise CertificationError("sealed outputs gained an undeclared alias")


@dataclass(frozen=True)
class StaticExecutableBinding:
    """Admission-sealed runner ABI: static Text facts plus dynamic port policy."""

    executable_id: int
    runner_id: int
    text_authority: int
    text_generation: int
    input_names: tuple[str, ...]
    static_names: tuple[str, ...]
    dynamic_names: tuple[str, ...]
    name_to_index: Mapping[str, int]
    static_name_set: frozenset[str]
    static_ports: tuple[TensorPortSpec, ...]
    dynamic_ports: tuple[TensorPortSpec, ...]
    static_storage: Mapping[str, int]
    static_storage_ids: frozenset[int]
    static_storage_to_ports: Mapping[int, tuple[str, ...]]
    dynamic_storage_offset_ports: frozenset[str]
    dynamic_alias_groups: tuple[tuple[str, ...], ...]
    allowed_dynamic_pairs: frozenset[frozenset[str]]
    output_ports: tuple[TensorPortSpec, ...]
    output_ownership: tuple[OutputOwnershipSpec, ...]
    port_alias_groups: Mapping[str, str]


class BoxedInputFrame:
    """Durable positional input vector owned by one execution frame."""

    __slots__ = (
        "_slots", "_static_restore", "_run_restore", "_binding", "_in_use",
        "_sealed", "_complete",
    )

    def __init__(self) -> None:
        self._slots: list[Any] | None = None
        self._static_restore: list[Any] | None = None
        self._run_restore: list[Any] | None = None
        self._binding: StaticExecutableBinding | None = None
        self._in_use = False
        self._sealed = False
        self._complete = False

    @property
    def binding(self) -> StaticExecutableBinding | None:
        return self._binding

    @property
    def slots(self) -> list[Any]:
        if self._slots is None:
            raise CertificationError("boxed input frame is not armed")
        return self._slots

    @property
    def in_use(self) -> bool:
        return self._in_use

    def arm(self, binding: StaticExecutableBinding) -> "BoundInputView":
        if not isinstance(binding, StaticExecutableBinding):
            raise CertificationError("boxed input frame requires a static binding")
        if self._in_use:
            raise CertificationError(
                "boxed input frame reused before terminal safety"
            )
        if self._binding is not None and (
            self._binding.executable_id != binding.executable_id
            or self._binding.runner_id != binding.runner_id
            or self._binding.text_authority != binding.text_authority
            or self._binding.input_names != binding.input_names
        ):
            raise CertificationError("boxed input frame belongs to another runner")
        if self._slots is None:
            width = len(binding.input_names)
            self._slots = [None] * width
            self._static_restore = [None] * width
            self._binding = binding
        self._in_use = True
        self._sealed = False
        self._complete = False
        self._run_restore = None
        assert self._binding is not None
        for name in self._binding.dynamic_names:
            self._slots[self._binding.name_to_index[name]] = None
        return BoundInputView(self)

    def install_static(
        self, tensors: Mapping[str, Any], *, generation: int,
        text_authority: int,
    ) -> None:
        binding = self._require_armed()
        if self._sealed:
            raise CertificationError("boxed input frame is sealed")
        if text_authority != binding.text_authority:
            raise CertificationError("foreign Text arena")
        if generation != binding.text_generation:
            raise CertificationError("stale Text generation")
        for name in binding.static_names:
            if name not in tensors:
                raise CertificationError(
                    f"sealed static port {name!r} is missing"
                )
            value = tensors[name]
            if not isinstance(value, torch.Tensor):
                raise CertificationError(
                    f"sealed static port {name!r} is not a tensor"
                )
            identity = int(value.untyped_storage()._cdata)
            if identity != binding.static_storage[name]:
                raise CertificationError("foreign Text arena")
            index = binding.name_to_index[name]
            current = self._slots[index]
            if current is None or current is not value:
                self._slots[index] = value
                self._static_restore[index] = value

    def write_dynamic(self, values: Mapping[str, Any]) -> None:
        binding = self._require_armed()
        if self._sealed:
            raise CertificationError("boxed input frame is sealed")
        static_collision = binding.static_name_set.intersection(values)
        if static_collision:
            raise CertificationError(
                "caller attempted to override protected ports: "
                f"{sorted(static_collision)}"
            )
        unknown = set(values).difference(binding.name_to_index)
        if unknown:
            raise CertificationError(
                f"submission differs from the sealed input ABI: {sorted(unknown)}"
            )
        for name, value in values.items():
            self._slots[binding.name_to_index[name]] = value

    def mark_complete(self) -> None:
        self._require_armed()
        self._complete = True

    def seal(self) -> None:
        self._require_armed()
        self._complete = True
        self._sealed = True

    def release(self) -> None:
        self._in_use = False
        self._sealed = False
        self._complete = False

    def snapshot_for_run(self) -> None:
        self._require_armed()
        self._run_restore = list(self._slots)

    def restore_after_boxed_run(self) -> None:
        if self._slots is None or self._run_restore is None:
            return
        if len(self._slots) != len(self._run_restore):
            del self._slots[:]
            self._slots.extend(self._run_restore)
            return
        for index, value in enumerate(self._run_restore):
            self._slots[index] = value

    def _require_armed(self) -> StaticExecutableBinding:
        if not self._in_use or self._binding is None or self._slots is None:
            raise CertificationError("boxed input frame is not armed")
        return self._binding


class BoundInputView(MappingABC):
    """Read-only named view over a boxed frame; it does not copy Text."""

    __slots__ = ("_frame",)

    def __init__(self, frame: BoxedInputFrame) -> None:
        self._frame = frame

    @property
    def frame(self) -> BoxedInputFrame:
        return self._frame

    def __getitem__(self, name: str) -> Any:
        binding = self._frame.binding
        if binding is None:
            raise KeyError(name)
        index = binding.name_to_index.get(name)
        if index is None:
            raise KeyError(name)
        value = self._frame.slots[index]
        if value is None:
            raise KeyError(name)
        return value

    def __iter__(self):
        binding = self._frame.binding
        if binding is None:
            return iter(())
        if self._frame._complete:
            return iter(binding.input_names)
        slots = self._frame.slots
        return (
            name for name in binding.input_names
            if slots[binding.name_to_index[name]] is not None
        )

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def write_dynamic(self, values: Mapping[str, Any]) -> None:
        self._frame.write_dynamic(values)

    def mark_complete(self) -> None:
        self._frame.mark_complete()

    def seal(self) -> None:
        self._frame.seal()


def seal_static_executable_binding(
    *, executable: "CertifiedTorchExecutable",
    text_tensors: Mapping[str, Any], text_generation: int,
    text_authority: int,
) -> StaticExecutableBinding:
    """Validate static Text once and cache identities for the boxed hot path."""
    input_names = executable.input_names
    text_ids = tuple(executable.descriptor().text_ids)
    static_name_set = frozenset(text_ids)
    if static_name_set.difference(input_names):
        raise CertificationError("admitted Text is absent from the artifact ABI")
    if set(text_tensors) != static_name_set:
        raise CertificationError("static Text binding differs from the plan")
    name_to_index = MappingProxyType(
        {name: index for index, name in enumerate(input_names)}
    )
    static_names = tuple(name for name in input_names if name in static_name_set)
    dynamic_names = tuple(name for name in input_names if name not in static_name_set)
    manifest = executable.manifest
    static_ports = tuple(
        spec for spec in manifest.input_ports if spec.name in static_name_set
    )
    dynamic_ports = tuple(
        spec for spec in manifest.input_ports if spec.name not in static_name_set
    )
    if static_ports:
        static_values = {
            spec.name: text_tensors[spec.name] for spec in static_ports
        }
        _validate_tensor_ports(static_ports, static_values, role="input")
    static_storage = {}
    static_storage_to_ports: dict[int, list[str]] = {}
    for name in static_names:
        value = text_tensors[name]
        if not isinstance(value, torch.Tensor):
            raise CertificationError(
                f"sealed static port {name!r} is not a tensor"
            )
        identity = int(value.untyped_storage()._cdata)
        static_storage[name] = identity
        static_storage_to_ports.setdefault(identity, []).append(name)
    dynamic_alias_groups = tuple(manifest.dynamic_input_alias_groups)
    allowed_dynamic_pairs = frozenset(
        frozenset((left, right))
        for group in dynamic_alias_groups
        for left_index, left in enumerate(group)
        for right in group[left_index + 1:]
    )
    port_alias_groups = MappingProxyType({
        spec.name: spec.alias_group for spec in manifest.input_ports
    })
    return StaticExecutableBinding(
        executable_id=id(executable), runner_id=id(executable._runner),
        text_authority=text_authority, text_generation=text_generation,
        input_names=input_names, static_names=static_names,
        dynamic_names=dynamic_names, name_to_index=name_to_index,
        static_name_set=static_name_set, static_ports=static_ports,
        dynamic_ports=dynamic_ports,
        static_storage=MappingProxyType(static_storage),
        static_storage_ids=frozenset(static_storage.values()),
        static_storage_to_ports=MappingProxyType({
            identity: tuple(names)
            for identity, names in static_storage_to_ports.items()
        }),
        dynamic_storage_offset_ports=frozenset(
            manifest.dynamic_storage_offset_ports,
        ),
        dynamic_alias_groups=dynamic_alias_groups,
        allowed_dynamic_pairs=allowed_dynamic_pairs,
        output_ports=tuple(manifest.output_ports),
        output_ownership=tuple(manifest.output_ownership),
        port_alias_groups=port_alias_groups,
    )


def _validate_dynamic_input_ports(
    binding: StaticExecutableBinding, slots: Sequence[Any],
) -> dict[str, int]:
    """Validate only dynamic ports against cached static storage identities."""
    identities: dict[str, int] = {}
    offset_ports = binding.dynamic_storage_offset_ports
    if not binding.dynamic_ports:
        for name in binding.dynamic_names:
            value = slots[binding.name_to_index[name]]
            if isinstance(value, torch.Tensor):
                identities[name] = int(value.untyped_storage()._cdata)
        return identities
    for spec in binding.dynamic_ports:
        index = binding.name_to_index[spec.name]
        value = slots[index]
        spec.validate(
            value, role="input",
            allow_storage_offset=spec.name in offset_ports,
        )
        identity = int(value.untyped_storage()._cdata)
        identities[spec.name] = identity
        for static_spec in binding.static_ports:
            if static_spec.alias_group == spec.alias_group:
                if identity != binding.static_storage[static_spec.name]:
                    raise CertificationError(
                        f"sealed input alias group {spec.alias_group!r} diverged"
                    )
                break
        if (
            identity in binding.static_storage_ids
            and all(
                frozenset((spec.name, static_name)) not in binding.allowed_dynamic_pairs
                for static_name in binding.static_storage_to_ports.get(identity, ())
            )
        ):
            raise CertificationError("sealed input ports gained an undeclared alias")
    dynamic_names = binding.dynamic_names
    for left_index, left in enumerate(dynamic_names):
        left_identity = identities.get(left)
        if left_identity is None:
            continue
        for right in dynamic_names[left_index + 1:]:
            right_identity = identities.get(right)
            if right_identity is None:
                continue
            expected_same = (
                binding.port_alias_groups.get(left)
                == binding.port_alias_groups.get(right)
            )
            actual_same = left_identity == right_identity
            allowed = frozenset((left, right)) in binding.allowed_dynamic_pairs
            if actual_same and not expected_same and not allowed:
                raise CertificationError(
                    "sealed input ports gained an undeclared alias"
                )
            if expected_same and not actual_same:
                raise CertificationError("sealed input alias group diverged")
    for group in binding.dynamic_alias_groups:
        group_ids = []
        for name in group:
            if name in binding.static_name_set:
                group_ids.append(binding.static_storage[name])
            elif name in identities:
                group_ids.append(identities[name])
            else:
                raise CertificationError(
                    "sealed input dynamic alias group diverged"
                )
        if len(set(group_ids)) != 1:
            raise CertificationError(
                "sealed input dynamic alias group diverged"
            )
    return identities


def _validate_output_ownership_hot(
    binding: StaticExecutableBinding, outputs: Mapping[str, Any],
    dynamic_storage_to_ports: Mapping[int, set[str]],
) -> None:
    specs = binding.output_ownership
    if not specs:
        return
    by_name = {spec.name: spec for spec in specs}
    if tuple(outputs) != tuple(by_name):
        raise CertificationError(
            "sealed output ownership names differ from the artifact ABI"
        )
    groups: dict[str, int] = {}
    identities: set[int] = set()
    for spec in specs:
        value = outputs[spec.name]
        if not isinstance(value, torch.Tensor):
            raise CertificationError(
                f"sealed output port {spec.name!r} is not a tensor"
            )
        storage = value.untyped_storage()
        identity = int(storage._cdata)
        aliases = tuple(sorted(
            set(binding.static_storage_to_ports.get(identity, ()))
            | set(dynamic_storage_to_ports.get(identity, ()))
        ))
        if aliases != spec.aliases_input_ports:
            raise CertificationError(
                f"sealed output port {spec.name!r} changed its input aliases"
            )
        if spec.owns_exact_allocation and (
            value._base is not None
            or value.storage_offset() != 0
            or not value.is_contiguous()
            or storage.nbytes() != value.nbytes
        ):
            raise CertificationError(
                f"sealed output port {spec.name!r} no longer owns its allocation"
            )
        expected = groups.setdefault(spec.alias_group, identity)
        if expected != identity:
            raise CertificationError(
                f"sealed output alias group {spec.alias_group!r} diverged"
            )
        identities.add(identity)
    if len(groups) != len(identities):
        raise CertificationError("sealed outputs gained an undeclared alias")

def _named_outputs(value: Any, names: Sequence[str]) -> dict[str, Any]:
    if isinstance(value, Mapping):
        if tuple(value) != tuple(names):
            raise CertificationError("sealed artifact output ABI changed")
        return dict(value)
    if isinstance(value, (tuple, list)):
        if len(value) != len(names):
            raise CertificationError("sealed artifact output ABI changed")
        return dict(zip(names, value, strict=True))
    if len(names) != 1:
        raise CertificationError("sealed artifact output ABI changed")
    return {names[0]: value}


def observed_toolchain_identity(device: torch.device) -> dict[str, Any]:
    """Derive the load-bearing runtime identity from the running process."""
    identity: dict[str, Any] = {
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(torch.version.cuda),
        "python_abi": str(getattr(sys.implementation, "cache_tag", "unknown")),
        "platform": platform.platform(),
        "libc": list(platform.libc_ver()),
        "device_type": device.type,
        "default_dtype": str(torch.get_default_dtype()),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "torch_build_config_digest": hashlib.sha256(
            torch.__config__.show().encode("utf-8")
        ).hexdigest(),
    }
    configured_cxx = str(
        os.environ.get("CXX") or sysconfig.get_config_var("CXX") or "c++"
    ).split()[0]
    compiler = shutil.which(configured_cxx) or configured_cxx
    try:
        compiler_version = subprocess.run(
            [compiler, "--version"], check=True, capture_output=True, text=True,
        ).stdout
    except BaseException:
        compiler_version = "unavailable"
    try:
        compiler_libstdcxx = subprocess.run(
            [compiler, "-print-file-name=libstdc++.so.6"], check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        compiler_libstdcxx_path = Path(compiler_libstdcxx).resolve()
    except BaseException:
        compiler_libstdcxx_path = Path("unavailable")
    loaded_libstdcxx = _loaded_shared_library("libstdc++")
    identity.update({
        "cxx_path_digest": hashlib.sha256(compiler.encode("utf-8")).hexdigest(),
        "cxx_version_digest": hashlib.sha256(
            compiler_version.encode("utf-8")
        ).hexdigest(),
        "compiler_include_path_digest": hashlib.sha256(
            os.environ.get("CPATH", "").encode("utf-8")
        ).hexdigest(),
        "compiler_library_path_digest": hashlib.sha256(
            os.environ.get("LIBRARY_PATH", "").encode("utf-8")
        ).hexdigest(),
        "dynamic_library_path_digest": hashlib.sha256(
            os.environ.get("LD_LIBRARY_PATH", "").encode("utf-8")
        ).hexdigest(),
        "cxx_binary_digest": (
            _sha256_file(compiler) if Path(compiler).is_file() else "unavailable"
        ),
        "compiler_libstdcxx_digest": (
            _sha256_file(compiler_libstdcxx_path)
            if compiler_libstdcxx_path.is_file() else "unavailable"
        ),
        "loaded_libstdcxx_digest": (
            _sha256_file(loaded_libstdcxx)
            if loaded_libstdcxx is not None else "unavailable"
        ),
    })
    if device.type == "cuda":
        from torch.utils.cpp_extension import CUDA_HOME
        index = torch.cuda.current_device() if device.index is None else device.index
        properties = torch.cuda.get_device_properties(index)
        cuda_home = Path(CUDA_HOME) if CUDA_HOME is not None else None
        header_candidates = () if cuda_home is None else (
            cuda_home / "include" / "cuda.h",
            cuda_home / "targets" / "x86_64-linux" / "include" / "cuda.h",
        )
        cuda_header = next((path for path in header_candidates if path.is_file()), None)
        identity.update({
            "device_index": int(index),
            "compute_capability": [int(properties.major), int(properties.minor)],
            "device_name": str(properties.name),
            "cudnn_version": int(torch.backends.cudnn.version() or 0),
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "cuda_home_digest": hashlib.sha256(
                str(cuda_home).encode("utf-8")
            ).hexdigest(),
            "cuda_header_digest": (
                _sha256_file(cuda_header) if cuda_header is not None else "missing"
            ),
        })
    return identity


def _loaded_shared_library(fragment: str) -> Path | None:
    """Locate one mapped runtime object so its bytes can be sealed."""
    try:
        lines = Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    candidates = {
        Path(line.rsplit(maxsplit=1)[-1]).resolve()
        for line in lines
        if fragment in line and "/" in line.rsplit(maxsplit=1)[-1]
    }
    if len(candidates) != 1:
        return None
    return next(iter(candidates))


def _state_free(exported: Any) -> None:
    signature = getattr(exported, "graph_signature", None)
    if signature is None:
        raise CertificationError("export produced no graph signature")
    forbidden = []
    for spec in signature.input_specs:
        kind = getattr(getattr(spec, "kind", None), "name", "")
        if kind != "USER_INPUT":
            forbidden.append(kind or "UNKNOWN")
    tensor_constants = tuple(
        name for name, value in getattr(exported, "constants", {}).items()
        if isinstance(value, torch.Tensor)
    )
    if forbidden or getattr(exported, "state_dict", {}) or tensor_constants:
        raise CertificationError(
            "V4 artifact retained parameters, buffers, or tensor constants; "
            "all authoritative state must be an explicit user port"
        )


def _input_name(node: Any) -> str | None:
    if getattr(node, "op", None) == "placeholder":
        return str(getattr(node, "name", "")) or None
    return None


def _certify_operators(
    exported: Any, *, writable_data: frozenset[str], pure: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    graph = getattr(exported, "graph", None)
    if graph is None:
        raise CertificationError("export produced no graph")
    effects: set[str] = set()
    schemas: set[str] = set()
    forbidden_storage_ops = {
        "aten::resize_", "aten::resize_as_", "aten::set_", "aten::as_strided_",
    }
    nondeterministic = getattr(torch.Tag, "nondeterministic_seeded", None)
    for node in graph.nodes:
        if getattr(node, "op", None) != "call_function":
            continue
        target = getattr(node, "target", None)
        if not isinstance(target, torch._ops.OpOverload):
            if str(target) == "<built-in function getitem>":
                continue
            raise CertificationError(
                "custom or Python operator has no registered V4 effect contract"
            )
        schema = target._schema
        schemas.add(str(schema))
        namespace = str(schema.name).split("::", 1)[0]
        if namespace not in {"aten", "prims"}:
            raise CertificationError("unknown operator namespace is unsupported")
        if schema.name in forbidden_storage_ops:
            raise CertificationError("dynamic storage mutation is unsupported")
        if nondeterministic is not None and nondeterministic in target.tags:
            raise CertificationError("uncontrolled RNG is unsupported in V4")
        for index, argument in enumerate(schema.arguments):
            alias = argument.alias_info
            if alias is None or not alias.is_write:
                continue
            if index >= len(node.args):
                raise CertificationError("writable operator argument is not positional")
            name = _input_name(node.args[index])
            if name is None or name not in writable_data:
                raise CertificationError(
                    "schema-visible write is not an explicit private Data port"
                )
            effects.add(name)
    if pure and effects:
        raise CertificationError("pure region has writable Data")
    return tuple(sorted(effects)), tuple(sorted(schemas))


def _reject_writable_input_aliases(
    exported: Any, args: tuple[Any, ...], writable_data: frozenset[str],
) -> None:
    """AOTI 2.8 cannot functionalize a mutated input with live aliases."""
    names = tuple(str(spec.arg.name) for spec in exported.graph_signature.input_specs)
    storage_to_names: dict[int, list[str]] = {}
    for name, value in zip(names, args):
        if not isinstance(value, torch.Tensor):
            continue
        storage_to_names.setdefault(int(value.untyped_storage()._cdata), []).append(name)
    for aliases in storage_to_names.values():
        if len(aliases) > 1 and writable_data.intersection(aliases):
            raise CertificationError(
                "writable aliased input ports are unsupported by the sealed AOTI subset"
            )


def _reject_named_writable_aliases(
    names: Sequence[str], args: tuple[Any, ...], writable_data: frozenset[str],
) -> None:
    storage_to_names: dict[int, list[str]] = {}
    for name, value in zip(names, args):
        if isinstance(value, torch.Tensor):
            storage_to_names.setdefault(
                int(value.untyped_storage()._cdata), [],
            ).append(name)
    if any(
        len(aliases) > 1 and writable_data.intersection(aliases)
        for aliases in storage_to_names.values()
    ):
        raise CertificationError(
            "writable aliased input ports are unsupported by the sealed AOTI subset"
        )


@dataclass(frozen=True)
class SealedArtifactManifest:
    raw_export_digest: str
    effect_witness_digest: str
    package_digest: str
    operator_schemas: tuple[str, ...]
    mutations: tuple[str, ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    toolchain_identity: Mapping[str, Any]
    admission_runtime_identity: Mapping[str, Any]
    inductor_configs: Mapping[str, Any]
    input_ports: tuple[TensorPortSpec, ...] = ()
    output_ports: tuple[TensorPortSpec, ...] = ()
    output_ownership: tuple[OutputOwnershipSpec, ...] = ()
    dynamic_storage_offset_ports: tuple[str, ...] = ()
    dynamic_input_alias_groups: tuple[tuple[str, ...], ...] = ()
    digest: str = ""

    def __post_init__(self) -> None:
        from .contract import _deep_freeze
        object.__setattr__(self, "operator_schemas", tuple(self.operator_schemas))
        object.__setattr__(self, "mutations", tuple(self.mutations))
        object.__setattr__(self, "input_names", tuple(self.input_names))
        object.__setattr__(self, "output_names", tuple(self.output_names))
        object.__setattr__(self, "input_ports", tuple(self.input_ports))
        object.__setattr__(self, "output_ports", tuple(self.output_ports))
        object.__setattr__(self, "output_ownership", tuple(self.output_ownership))
        object.__setattr__(
            self, "dynamic_storage_offset_ports",
            tuple(self.dynamic_storage_offset_ports),
        )
        try:
            dynamic_alias_groups = tuple(
                tuple(group) for group in self.dynamic_input_alias_groups
            )
        except TypeError as exc:
            raise CertificationError(
                "sealed dynamic input-alias policy is invalid"
            ) from exc
        object.__setattr__(
            self, "dynamic_input_alias_groups", dynamic_alias_groups,
        )
        if any(type(name) is not str or not name for name in self.input_names):
            raise CertificationError("sealed artifact input ABI is invalid")
        if (
            not self.output_names
            or any(type(name) is not str or not name for name in self.output_names)
            or len(self.output_names) != len(set(self.output_names))
        ):
            raise CertificationError("sealed artifact output ABI is invalid")
        if any(not isinstance(spec, TensorPortSpec) for spec in self.input_ports):
            raise CertificationError("sealed artifact tensor input ports are invalid")
        if any(not isinstance(spec, TensorPortSpec) for spec in self.output_ports):
            raise CertificationError("sealed artifact tensor output ports are invalid")
        if any(
            not isinstance(spec, OutputOwnershipSpec)
            for spec in self.output_ownership
        ):
            raise CertificationError("sealed artifact output ownership ports are invalid")
        if self.input_ports and (
            tuple(spec.name for spec in self.input_ports) != self.input_names
            or len({spec.name for spec in self.input_ports}) != len(self.input_ports)
        ):
            raise CertificationError("sealed artifact tensor input ABI is invalid")
        if self.output_ports and (
            tuple(spec.name for spec in self.output_ports) != self.output_names
            or len({spec.name for spec in self.output_ports}) != len(self.output_ports)
        ):
            raise CertificationError("sealed artifact tensor output ABI is invalid")
        if self.output_ownership and (
            tuple(spec.name for spec in self.output_ownership) != self.output_names
            or len(self.output_ownership) != len(self.output_names)
            or not self.output_ports
        ):
            raise CertificationError("sealed artifact output ownership ABI is invalid")
        if (
            any(
                type(name) is not str or not name
                for name in self.dynamic_storage_offset_ports
            )
            or len(self.dynamic_storage_offset_ports)
            != len(set(self.dynamic_storage_offset_ports))
            or not set(self.dynamic_storage_offset_ports).issubset(self.input_names)
        ):
            raise CertificationError("sealed dynamic storage-offset policy is invalid")
        if (
            any(
                isinstance(group, str)
                or len(group) < 2
                or len(group) != len(set(group))
                or any(type(name) is not str or not name for name in group)
                or not set(group).issubset(self.input_names)
                for group in self.dynamic_input_alias_groups
            )
            or len({frozenset(group) for group in self.dynamic_input_alias_groups})
            != len(self.dynamic_input_alias_groups)
        ):
            raise CertificationError("sealed dynamic input-alias policy is invalid")
        object.__setattr__(self, "toolchain_identity", _deep_freeze(self.toolchain_identity))
        object.__setattr__(
            self, "admission_runtime_identity", _deep_freeze(self.admission_runtime_identity),
        )
        object.__setattr__(self, "inductor_configs", _deep_freeze(self.inductor_configs))
        computed = hashlib.sha256(_canonical({
            "schema": "djinn-v4-aoti-artifact-v2",
            "raw_export_digest": self.raw_export_digest,
            "effect_witness_digest": self.effect_witness_digest,
            "package_digest": self.package_digest,
            "operator_schemas": self.operator_schemas,
            "mutations": self.mutations,
            "input_names": self.input_names,
            "output_names": self.output_names,
            "toolchain_identity": self.toolchain_identity,
            "admission_runtime_identity": self.admission_runtime_identity,
            "inductor_configs": self.inductor_configs,
            "input_ports": [spec.identity() for spec in self.input_ports],
            "output_ports": [spec.identity() for spec in self.output_ports],
            "output_ownership": [
                spec.identity() for spec in self.output_ownership
            ],
            "dynamic_storage_offset_ports": self.dynamic_storage_offset_ports,
            "dynamic_input_alias_groups": self.dynamic_input_alias_groups,
        })).hexdigest()
        if self.digest and self.digest != computed:
            raise CertificationError("forged sealed artifact manifest")
        object.__setattr__(self, "digest", computed)


@dataclass(frozen=True)
class CertifiedLineage:
    raw_graph_digest: str
    decomposed_graph_digest: str
    runtime_digest: str
    artifact_digest: str = ""

    def verify(self, *, raw_graph_digest: str, runtime_identity: Mapping[str, Any]) -> None:
        if raw_graph_digest != self.raw_graph_digest:
            raise CertificationError("raw/functional lineage mismatch")
        if hashlib.sha256(_canonical(dict(runtime_identity))).hexdigest() != self.runtime_digest:
            raise CertificationError("runtime/configuration drift")


def _sealed_execution_device(manifest: SealedArtifactManifest) -> torch.device:
    device_type = manifest.toolchain_identity.get("device_type")
    device_index = manifest.toolchain_identity.get("device_index")
    if device_type == "cpu" and device_index is None:
        return torch.device("cpu")
    if device_type == "cuda" and type(device_index) is int and device_index >= 0:
        return torch.device("cuda", device_index)
    raise CertificationError("sealed artifact device identity is missing or invalid")


class CertifiedTorchExecutable:
    """A loaded state-free AOTI package with no hot-path compilation."""

    is_sealed_v4_artifact = True

    def __init__(
        self, *, plan: ProgramPlan, lineage: CertifiedLineage,
        manifest: SealedArtifactManifest, runner: Callable[..., Any],
        parameter_names: Sequence[str], package_path: str,
        artifact_owner: tempfile.TemporaryDirectory[str] | None,
        runner_count: int = 1,
        allow_test_artifact: bool = False,
    ) -> None:
        self._plan = plan
        self.lineage = lineage
        self._manifest = manifest
        self._runner = runner
        self._parameter_names = tuple(parameter_names)
        self.package_path = package_path
        self._artifact_owner = artifact_owner
        self.runner_count = runner_count
        _sealed_execution_device(manifest)
        has_full_abi = bool(
            manifest.input_ports
            and manifest.output_ports
            and manifest.output_ownership
        )
        if not has_full_abi and not allow_test_artifact:
            raise CertificationError(
                "production sealed artifacts require tensor and output ownership ABI"
            )
        self.is_test_artifact = not has_full_abi

    def descriptor(self) -> ProgramPlan:
        return self._plan

    @property
    def input_names(self) -> tuple[str, ...]:
        return self._parameter_names

    @property
    def manifest(self) -> SealedArtifactManifest:
        """Write-once artifact manifest reference."""
        return self._manifest

    @property
    def execution_device(self) -> torch.device:
        """Device sealed by the observed artifact toolchain identity."""
        return _sealed_execution_device(self.manifest)

    def resource_bounds(self) -> ResourceBounds:
        return self._plan.resource_bounds

    def prepare_slot(self, slot: ExecutionSlot, plan: ProgramPlan) -> None:
        if plan.plan_digest != self._plan.plan_digest:
            raise CertificationError("plan or artifact identity drift")
        del slot

    def submit(
        self, slot: ExecutionSlot, inputs: Mapping[str, Any],
        terminal_sink: TerminalCompletion,
    ) -> Mapping[str, Any]:
        return self._submit_impl(
            slot, inputs, terminal_sink, defer_terminal=False,
        )

    def _submit_deferred_terminal(
        self, slot: ExecutionSlot, inputs: Mapping[str, Any],
        terminal_sink: TerminalCompletion,
    ) -> Mapping[str, Any]:
        """Run a sealed region whose owner will append work on the same stream.

        The caller must record or complete ``terminal_sink`` after that work.
        This is used by representation backends so execution plus private Data
        adoption expose exactly one terminal event.
        """
        return self._submit_impl(
            slot, inputs, terminal_sink, defer_terminal=True,
        )

    def _submit_impl(
        self, slot: ExecutionSlot, inputs: Mapping[str, Any],
        terminal_sink: TerminalCompletion, *, defer_terminal: bool,
    ) -> Mapping[str, Any]:
        boxed = getattr(slot, "boxed_frame", None)
        if isinstance(boxed, BoxedInputFrame) and boxed.binding is not None:
            return self._submit_boxed(
                slot, inputs, terminal_sink, boxed,
                defer_terminal=defer_terminal,
            )
        if tuple(inputs) != self._parameter_names:
            raise CertificationError("inputs are not in the sealed artifact ABI")
        try:
            _validate_tensor_ports(
                self.manifest.input_ports, inputs, role="input",
                dynamic_storage_offset_ports=frozenset(
                    self.manifest.dynamic_storage_offset_ports,
                ),
                dynamic_alias_groups=self.manifest.dynamic_input_alias_groups,
            )
            values = tuple(inputs[name] for name in self._parameter_names)
            if slot.stream is not None:
                with torch.cuda.stream(slot.stream):
                    value = self._runner(*values)
            else:
                value = self._runner(*values)
            outputs = _named_outputs(value, self.manifest.output_names)
            _validate_tensor_ports(
                self.manifest.output_ports, outputs, role="output",
            )
            _validate_output_ownership(
                self.manifest.output_ownership, outputs, inputs,
            )
            if not defer_terminal:
                if slot.stream is not None:
                    terminal_sink.record_on_cuda(stream=slot.stream)
                else:
                    terminal_sink.succeed()
            return outputs
        except BaseException as exc:
            if terminal_sink.failure is None and not terminal_sink.done:
                if slot.stream is not None:
                    terminal_sink.fail_after_cuda(stream=slot.stream, error=exc)
                else:
                    terminal_sink.fail(exc)
            raise

    def _submit_boxed(
        self, slot: ExecutionSlot, inputs: Mapping[str, Any],
        terminal_sink: TerminalCompletion, boxed: BoxedInputFrame, *,
        defer_terminal: bool,
    ) -> Mapping[str, Any]:
        binding = boxed.binding
        if binding is None:
            raise CertificationError("boxed input frame is not armed")
        if (
            binding.executable_id != id(self)
            or binding.runner_id != id(self._runner)
        ):
            raise CertificationError("foreign runner")
        try:
            if isinstance(inputs, BoundInputView):
                if inputs.frame is not boxed:
                    raise CertificationError("foreign runner")
            else:
                if tuple(inputs) != self._parameter_names:
                    raise CertificationError(
                        "inputs are not in the sealed artifact ABI"
                    )
                boxed.write_dynamic({
                    name: inputs[name] for name in binding.dynamic_names
                })
                for name in binding.static_names:
                    value = inputs[name]
                    if not isinstance(value, torch.Tensor):
                        raise CertificationError(
                            f"sealed static port {name!r} is not a tensor"
                        )
                    identity = int(value.untyped_storage()._cdata)
                    if identity != binding.static_storage[name]:
                        raise CertificationError("foreign Text arena")
                    index = binding.name_to_index[name]
                    if boxed.slots[index] is None:
                        boxed.slots[index] = value
                        boxed._static_restore[index] = value
            boxed.seal()
            slots = boxed.slots
            for name in binding.input_names:
                if slots[binding.name_to_index[name]] is None:
                    raise CertificationError(
                        f"sealed input port {name!r} is missing"
                    )
            boxed.snapshot_for_run()
            dynamic_identities = _validate_dynamic_input_ports(binding, slots)
            run_boxed = getattr(self._runner, "run_boxed", None)
            if callable(run_boxed):
                def _run() -> Any:
                    return run_boxed(slots)
            else:
                positional = tuple(slots)

                def _run() -> Any:
                    return self._runner(*positional)
            if slot.stream is not None:
                with torch.cuda.stream(slot.stream):
                    value = _run()
            else:
                value = _run()
            boxed.restore_after_boxed_run()
            outputs = _named_outputs(value, self.manifest.output_names)
            _validate_tensor_ports(
                self.manifest.output_ports, outputs, role="output",
            )
            dynamic_storage_to_ports: dict[int, set[str]] = {}
            for name, identity in dynamic_identities.items():
                dynamic_storage_to_ports.setdefault(identity, set()).add(name)
            _validate_output_ownership_hot(
                binding, outputs, dynamic_storage_to_ports,
            )
            if not defer_terminal:
                if slot.stream is not None:
                    terminal_sink.record_on_cuda(stream=slot.stream)
                else:
                    terminal_sink.succeed()
            return outputs
        except BaseException as exc:
            boxed.restore_after_boxed_run()
            if terminal_sink.failure is None and not terminal_sink.done:
                if slot.stream is not None:
                    terminal_sink.fail_after_cuda(stream=slot.stream, error=exc)
                else:
                    terminal_sink.fail(exc)
            raise

    def validate_successor(
        self, slot: ExecutionSlot, outputs: Mapping[str, Any],
    ) -> PublicationCandidate:
        if slot.terminal is None:
            raise CertificationError("missing terminal completion")
        identity = hashlib.sha256(_canonical({
            "plan": self._plan.plan_digest,
            "artifact": self.manifest.digest,
            "slot_generation": slot.generation,
            "output_names": sorted(outputs),
        })).hexdigest()
        return PublicationCandidate(identity, identity, slot.terminal)


class V4Compiler:
    """Strict explicit-port export followed by sealed AOTI packaging."""

    def __init__(
        self, *, runtime_identity: Mapping[str, Any],
        builder_authority: object,
        artifact_directory: os.PathLike[str] | str | None = None,
        inductor_configs: Mapping[str, Any] | None = None,
    ) -> None:
        self._runtime_identity = dict(runtime_identity)
        if builder_authority is None:
            raise TypeError("V4Compiler requires administrative builder authority")
        self._builder_authority = builder_authority
        self._artifact_directory = Path(artifact_directory) if artifact_directory is not None else None
        self._inductor_configs = dict(inductor_configs or {})

    def certify(
        self, module: torch.nn.Module, args: tuple[Any, ...], *, plan: ProgramPlan,
        writable_data: Sequence[str] = (), kwargs: Mapping[str, Any] | None = None,
        builder_authority: object | None = None,
        runner_count: int = 1,
        output_alias_contract: Mapping[str, Sequence[str]] | None = None,
        dynamic_storage_offset_ports: Sequence[str] = (),
        dynamic_input_alias_groups: Sequence[Sequence[str]] = (),
    ) -> CertifiedTorchExecutable:
        if not isinstance(module, torch.nn.Module):
            raise CertificationError("V4 requires a torch module")
        if not isinstance(args, tuple):
            raise CertificationError("example args must be a tuple")
        if type(runner_count) is not int or runner_count < 1:
            raise CertificationError("AOTI runner count must be positive")
        if not isinstance(dynamic_storage_offset_ports, Sequence) or isinstance(
            dynamic_storage_offset_ports, (str, bytes),
        ):
            raise CertificationError("dynamic storage-offset policy must be a sequence")
        if not isinstance(dynamic_input_alias_groups, Sequence) or isinstance(
            dynamic_input_alias_groups, (str, bytes),
        ):
            raise CertificationError("dynamic input-alias policy must be a sequence")
        if _canonical(dict(plan.runtime_identity)) != _canonical(self._runtime_identity):
            raise CertificationError("runtime/configuration drift")
        if builder_authority is not self._builder_authority:
            raise CertificationError("capture requires registered builder authority")
        options = dict(kwargs or {})
        if options:
            raise CertificationError("keyword artifact ABI is not yet supported")
        writable = frozenset(writable_data)
        planned_writable = frozenset(
            plan.read_before_write_groups + plan.full_overwrite_groups
        )
        if writable != planned_writable:
            raise CertificationError(
                "compiler writable ports differ from the admitted Data groups"
            )
        if plan.full_overwrite_groups:
            raise CertificationError(
                "full-overwrite Data requires a registered static proof contract"
            )
        forward_names = tuple(inspect.signature(module.forward).parameters)
        if len(forward_names) != len(args):
            raise CertificationError("example arguments do not match the artifact ABI")
        text_names = frozenset(plan.text_ids)
        if not text_names.issubset(forward_names):
            raise CertificationError("admitted Text is absent from the artifact ABI")
        if text_names.intersection(writable):
            raise CertificationError("an artifact port cannot be both Text and writable Data")
        named_args = dict(zip(forward_names, args))
        input_ports = _tensor_port_specs(
            forward_names, args, role="input",
        )
        if any(not isinstance(named_args.get(name), torch.Tensor) for name in writable):
            raise CertificationError("every writable Data port must be a tensor")
        _reject_named_writable_aliases(forward_names, args, writable)
        if writable:
            from .topology import describe_tensor_topology
            observed_topology = describe_tensor_topology({
                name: named_args[name] for name in sorted(writable)
            }).digest
            if observed_topology != plan.data_topology_digest:
                raise CertificationError(
                    "writable Data topology differs from the admitted plan"
                )
        try:
            raw = torch.export.export(module, args, strict=True)
            witness = raw.run_decompositions()
        except BaseException as exc:
            raise CertificationError(
                "strict export refused the program; eager fallback is forbidden"
            ) from exc
        _state_free(raw)
        _state_free(witness)
        _reject_writable_input_aliases(raw, args, writable)
        pure = plan.executable_kind.value == "pure_region"
        raw_effects, raw_schemas = _certify_operators(raw, writable_data=writable, pure=pure)
        witness_effects, witness_schemas = _certify_operators(
            witness, writable_data=writable, pure=pure,
        )
        if frozenset(raw_effects) != writable:
            raise CertificationError(
                "schema-visible mutations differ from admitted writable Data"
            )
        if not set(witness_effects).issubset(raw_effects):
            raise CertificationError("raw/functional mutation lineage mismatch")
        parameter_names = tuple(
            str(spec.arg.name) for spec in raw.graph_signature.input_specs
        )
        if parameter_names != forward_names:
            raise CertificationError(
                "exported input ABI differs from the admitted callable ABI"
            )
        dynamic_offsets = tuple(dynamic_storage_offset_ports)
        if (
            any(type(name) is not str or not name for name in dynamic_offsets)
            or len(dynamic_offsets) != len(set(dynamic_offsets))
            or not set(dynamic_offsets).issubset(parameter_names)
        ):
            raise CertificationError("dynamic storage-offset policy differs from input ABI")
        try:
            dynamic_aliases = tuple(
                tuple(group) for group in dynamic_input_alias_groups
            )
        except TypeError as exc:
            raise CertificationError(
                "dynamic input-alias policy differs from input ABI"
            ) from exc
        if (
            any(
                isinstance(group, str)
                or len(group) < 2
                or len(group) != len(set(group))
                or any(type(name) is not str or name not in parameter_names for name in group)
                for group in dynamic_aliases
            )
            or len({frozenset(group) for group in dynamic_aliases}) != len(dynamic_aliases)
        ):
            raise CertificationError("dynamic input-alias policy differs from input ABI")
        try:
            sample_output = raw.module()(*tuple(
                _clone_for_admission(value) for value in args
            ))
        except BaseException as exc:
            raise CertificationError("exported output ABI cannot be inspected") from exc
        if isinstance(sample_output, Mapping):
            output_names = tuple(sample_output)
            if any(type(name) is not str or not name for name in output_names):
                raise CertificationError("mapping output names must be non-empty strings")
        elif isinstance(sample_output, (tuple, list)):
            output_names = tuple(
                f"output_{index}" for index in range(len(sample_output))
            )
        else:
            output_names = ("output",)
        if output_alias_contract is not None and not isinstance(
            output_alias_contract, Mapping,
        ):
            raise CertificationError("output alias contract must be a mapping")
        try:
            alias_contract = {
                name: tuple(ports)
                for name, ports in dict(output_alias_contract or {}).items()
            }
        except TypeError as exc:
            raise CertificationError(
                "output alias contract differs from the sealed ABI"
            ) from exc
        if (
            any(type(name) is not str or name not in output_names for name in alias_contract)
            or any(
                type(port) is not str or port not in parameter_names
                for ports in alias_contract.values() for port in ports
            )
            or any(len(ports) != len(set(ports)) for ports in alias_contract.values())
        ):
            raise CertificationError("output alias contract differs from the sealed ABI")
        named_sample_output = _named_outputs(sample_output, output_names)
        output_values = tuple(named_sample_output[name] for name in output_names)
        output_ports = _tensor_port_specs(
            output_names, output_values, role="output",
        )
        output_ownership = _output_ownership_specs(
            output_ports, output_values, input_ports, args, writable,
            alias_contract,
        )
        raw_digest = _export_digest(raw)
        witness_digest = _export_digest(witness)
        device = _tensor_device(args)
        toolchain = observed_toolchain_identity(device)

        owner: tempfile.TemporaryDirectory[str] | None = None
        if self._artifact_directory is None:
            owner = tempfile.TemporaryDirectory(prefix="djinn-v4-aoti-")
            artifact_dir = Path(owner.name)
        else:
            artifact_dir = self._artifact_directory
            artifact_dir.mkdir(parents=True, exist_ok=True)
        package_path = artifact_dir / f"{raw_digest}.pt2"
        try:
            generated = torch._inductor.aoti_compile_and_package(
                raw, package_path=str(package_path),
                inductor_configs=self._inductor_configs,
            )
            generated_path = str(generated)
            package_digest = _sha256_file(generated_path)
            runner = _load_aoti_package(
                generated_path, runner_count=runner_count,
                device_index=(device.index if device.type == "cuda" and device.index is not None else -1),
            )
            runner = _PinnedBoxedAOTIRunner(runner)
            warm_args = tuple(
                value.detach().clone() if isinstance(value, torch.Tensor) else value
                for value in args
            )
            runner(*warm_args)
        except BaseException as exc:
            if owner is not None:
                owner.cleanup()
            raise CertificationError(
                "AOTI packaging or load refused; eager fallback is forbidden"
            ) from exc
        manifest = SealedArtifactManifest(
            raw_export_digest=raw_digest,
            effect_witness_digest=witness_digest,
            package_digest=package_digest,
            operator_schemas=tuple(sorted(set(raw_schemas) | set(witness_schemas))),
            mutations=raw_effects,
            input_names=parameter_names,
            output_names=output_names,
            toolchain_identity=toolchain,
            admission_runtime_identity=self._runtime_identity,
            inductor_configs=self._inductor_configs,
            input_ports=input_ports,
            output_ports=output_ports,
            output_ownership=output_ownership,
            dynamic_storage_offset_ports=dynamic_offsets,
            dynamic_input_alias_groups=dynamic_aliases,
        )
        sealed_runtime = dict(self._runtime_identity)
        sealed_runtime.update({
            "sealed_artifact_manifest": manifest.digest,
            "observed_toolchain": toolchain,
        })
        sealed_plan = replace(plan, runtime_identity=sealed_runtime, plan_digest="")
        lineage = CertifiedLineage(
            raw_digest, witness_digest,
            hashlib.sha256(_canonical(sealed_runtime)).hexdigest(), manifest.digest,
        )
        return CertifiedTorchExecutable(
            plan=sealed_plan, lineage=lineage, manifest=manifest, runner=runner,
            parameter_names=parameter_names, package_path=generated_path,
            artifact_owner=owner, runner_count=runner_count,
        )

    def load_sealed(
        self, *, plan: ProgramPlan, manifest: SealedArtifactManifest,
        package_path: os.PathLike[str] | str, example_args: tuple[Any, ...],
        runner_count: int = 1,
    ) -> CertifiedTorchExecutable:
        """Verify and load an existing PT2 without invoking any compiler."""
        if not isinstance(manifest, SealedArtifactManifest):
            raise CertificationError("sealed load requires an artifact manifest")
        if not isinstance(example_args, tuple):
            raise CertificationError("sealed load example args must be a tuple")
        if type(runner_count) is not int or runner_count < 1:
            raise CertificationError("AOTI runner count must be positive")
        if _canonical(dict(manifest.admission_runtime_identity)) != _canonical(self._runtime_identity):
            raise CertificationError("sealed artifact admission runtime drift")
        if _canonical(dict(manifest.inductor_configs)) != _canonical(self._inductor_configs):
            raise CertificationError("sealed artifact Inductor configuration drift")
        if plan.runtime_identity.get("sealed_artifact_manifest") != manifest.digest:
            raise CertificationError("plan is not bound to the sealed artifact")
        path = str(package_path)
        if not Path(path).is_file() or _sha256_file(path) != manifest.package_digest:
            raise CertificationError("sealed PT2 package digest mismatch")
        if len(example_args) != len(manifest.input_names):
            raise CertificationError("sealed artifact input ABI changed")
        _validate_tensor_ports(
            manifest.input_ports,
            dict(zip(manifest.input_names, example_args, strict=True)),
            role="input",
            dynamic_storage_offset_ports=frozenset(
                manifest.dynamic_storage_offset_ports,
            ),
            dynamic_alias_groups=manifest.dynamic_input_alias_groups,
        )
        device = _tensor_device(example_args)
        observed = observed_toolchain_identity(device)
        if _canonical(observed) != _canonical(dict(manifest.toolchain_identity)):
            raise CertificationError("sealed artifact toolchain or device drift")
        try:
            runner = _load_aoti_package(
                path, runner_count=runner_count,
                device_index=(
                    device.index
                    if device.type == "cuda" and device.index is not None else -1
                ),
            )
            runner = _PinnedBoxedAOTIRunner(runner)
            runner(*tuple(_clone_for_admission(value) for value in example_args))
        except BaseException as exc:
            raise CertificationError("sealed PT2 load or warmup failed") from exc
        lineage = CertifiedLineage(
            manifest.raw_export_digest, manifest.effect_witness_digest,
            hashlib.sha256(_canonical(dict(plan.runtime_identity))).hexdigest(),
            manifest.digest,
        )
        return CertifiedTorchExecutable(
            plan=plan, lineage=lineage, manifest=manifest, runner=runner,
            parameter_names=manifest.input_names, package_path=path,
            artifact_owner=None, runner_count=runner_count,
        )


def _clone_for_admission(value: Any) -> Any:
    return value.detach().clone() if isinstance(value, torch.Tensor) else value


class _PinnedBoxedAOTIRunner:
    """Cache PT2 call metadata and use the pinned 2.8 boxed runner directly."""

    def __init__(self, compiled: Any) -> None:
        from torch.utils import _pytree
        loader = getattr(compiled, "loader", None)
        if loader is None or not hasattr(loader, "boxed_run"):
            raise CertificationError("AOTI package exposes no boxed runner")
        try:
            call_spec = loader.get_call_spec()
            self._out_spec = _pytree.treespec_loads(call_spec[1])
        except BaseException as exc:
            raise CertificationError("AOTI package call ABI is unreadable") from exc
        self._loader = loader

    def __call__(self, *args: Any) -> Any:
        from torch.utils import _pytree
        flat_inputs = [value for value in args if isinstance(value, torch.Tensor)]
        flat_outputs = self._loader.boxed_run(flat_inputs)
        return _pytree.tree_unflatten(flat_outputs, self._out_spec)

    def run_boxed(self, slots: list[Any]) -> Any:
        """Run the pinned boxed ABI against a durable preallocated frame."""
        from torch.utils import _pytree
        flat_outputs = self._loader.boxed_run(slots)
        return _pytree.tree_unflatten(flat_outputs, self._out_spec)


def _load_aoti_package(
    path: str, *, runner_count: int, device_index: int,
) -> Any:
    """Use the pinned package API that exposes its internal runner pool."""
    try:
        from torch._inductor.package import load_package
        return load_package(
            path, num_runners=runner_count, device_index=device_index,
        )
    except BaseException as exc:
        raise CertificationError("AOTI runner-pool load failed") from exc


__all__ = [
    "BoundInputView", "BoxedInputFrame", "CertificationError",
    "CertifiedLineage", "CertifiedTorchExecutable", "OutputOwnershipSpec",
    "SealedArtifactManifest", "StaticExecutableBinding", "TensorPortSpec",
    "V4Compiler", "observed_toolchain_identity",
    "seal_static_executable_binding", "static_input_pairwise_scans",
]
