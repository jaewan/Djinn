"""Canonical admitted-transaction identity and complete resource bounds."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import Any, Mapping, Sequence

import torch

from djinn.core.dtype_registry import resolve_torch_dtype
from djinn.tensor_process.artifact import ArtifactError
from djinn.tensor_process.artifact_executable import (
    ArtifactTransactionExecutable, RegionTensorSpec,
)


class TransactionContractError(ArtifactError):
    pass


class PortRole(str, Enum):
    TEXT_READ = "TEXT_READ"
    DATA_READ = "DATA_READ"
    DATA_SUCCESSOR = "DATA_SUCCESSOR"
    DATA_APPEND_DELTA = "DATA_APPEND_DELTA"
    EPHEMERAL = "EPHEMERAL"
    PUBLIC_OUTPUT = "PUBLIC_OUTPUT"


@dataclass(frozen=True)
class TensorPort:
    name: str
    role: PortRole
    tensor: RegionTensorSpec
    target: str | None = None


@dataclass(frozen=True)
class TransactionResources:
    text_bytes: int
    committed_data_bytes: int
    candidate_data_bytes: int
    stack_bytes: int
    ingress_bytes: int
    compile_bytes: int = 0
    retiring_bytes: int = 0
    public_output_bytes: int = 0

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if type(value) is not int or value < 0:
                raise TransactionContractError(
                    f"transaction resource {name} must be a non-negative exact int"
                )


def _json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")


def _port_body(port: TensorPort) -> dict[str, Any]:
    return {
        "name": port.name, "role": port.role.value, "target": port.target,
        "tensor": port.tensor.__dict__,
    }


def _tensor_nbytes(spec: RegionTensorSpec) -> int:
    dtype = resolve_torch_dtype(spec.dtype)
    if dtype is None:
        raise TransactionContractError(f"unsupported port dtype {spec.dtype!r}")
    elements = 1
    for size in spec.shape:
        elements *= int(size)
    return elements * torch.empty((), dtype=dtype).element_size()


@dataclass(frozen=True)
class TransactionContract:
    schema: str
    program_digest: str
    manifest_digest: str
    text_bindings: tuple[tuple[str, str], ...]
    inputs: tuple[TensorPort, ...]
    outputs: tuple[TensorPort, ...]
    guards: tuple[str, ...]
    effects: tuple[str, ...]
    resources: TransactionResources
    digest: str

    @classmethod
    def from_program(
        cls, *, program: ArtifactTransactionExecutable,
        input_ports: Sequence[tuple[str, PortRole]],
        output_ports: Sequence[tuple[str, PortRole, str | None]],
        resources: TransactionResources,
        effects: Sequence[str] = (),
    ) -> "TransactionContract":
        if not isinstance(program, ArtifactTransactionExecutable):
            raise TransactionContractError(
                "transaction contract requires a whole-transition executable"
            )
        executable = program.executable
        if len(input_ports) != len(executable.contract.inputs):
            raise TransactionContractError("transaction input port arity differs")
        if len(output_ports) != len(executable.contract.outputs):
            raise TransactionContractError("transaction output port arity differs")
        inputs = tuple(
            TensorPort(name, role, spec)
            for (name, role), spec in zip(input_ports, executable.contract.inputs)
        )
        outputs = tuple(
            TensorPort(name, role, spec, target)
            for (name, role, target), spec in zip(
                output_ports, executable.contract.outputs,
            )
        )
        cls._validate_ports(inputs, outputs)
        if resources.text_bytes != program.text_bytes:
            raise TransactionContractError(
                "transaction Text bytes differ from the complete manifest"
            )
        candidate_bytes = sum(
            _tensor_nbytes(port.tensor) for port in outputs
            if port.role in (PortRole.DATA_SUCCESSOR, PortRole.DATA_APPEND_DELTA)
        )
        public_bytes = sum(
            _tensor_nbytes(port.tensor) for port in outputs
            if port.role is PortRole.PUBLIC_OUTPUT
        )
        if candidate_bytes > resources.candidate_data_bytes:
            raise TransactionContractError(
                "transaction candidate outputs exceed their resource bound"
            )
        if public_bytes > resources.public_output_bytes:
            raise TransactionContractError(
                "transaction public outputs exceed their resource bound"
            )
        bindings = tuple(program.stages[0].weight_bindings)
        body = {
            "schema": "djinn.transaction-contract/v1",
            "program": program.program_digest,
            "manifest": program.manifest_digest,
            "text_bindings": list(bindings),
            "inputs": [_port_body(port) for port in inputs],
            "outputs": [_port_body(port) for port in outputs],
            "guards": list(executable.contract.guards),
            "effects": sorted(set(effects)),
            "resources": resources.__dict__,
        }
        return cls(
            schema=body["schema"], program_digest=program.program_digest,
            manifest_digest=program.manifest_digest, text_bindings=bindings,
            inputs=inputs, outputs=outputs,
            guards=tuple(executable.contract.guards),
            effects=tuple(body["effects"]), resources=resources,
            digest=hashlib.sha256(_json(body)).hexdigest(),
        )

    @staticmethod
    def _validate_ports(
        inputs: tuple[TensorPort, ...], outputs: tuple[TensorPort, ...],
    ) -> None:
        all_names = [port.name for port in inputs] + [port.name for port in outputs]
        if any(type(name) is not str or not name for name in all_names):
            raise TransactionContractError("transaction port names must be non-empty")
        if len(all_names) != len(set(all_names)):
            raise TransactionContractError("transaction port names must be unique")
        if any(
            port.role not in (PortRole.DATA_READ, PortRole.EPHEMERAL)
            for port in inputs
        ):
            raise TransactionContractError("transaction input has an invalid role")
        if any(
            port.role not in (
                PortRole.DATA_SUCCESSOR, PortRole.DATA_APPEND_DELTA,
                PortRole.PUBLIC_OUTPUT,
            )
            for port in outputs
        ):
            raise TransactionContractError("transaction output has an invalid role")
        data_names = {port.name for port in inputs if port.role is PortRole.DATA_READ}
        for port in outputs:
            if port.role in (PortRole.DATA_SUCCESSOR, PortRole.DATA_APPEND_DELTA):
                if type(port.target) is not str or port.target not in data_names:
                    raise TransactionContractError(
                        "Data output must target a declared Data read"
                    )
            elif port.target is not None:
                raise TransactionContractError(
                    "public output cannot target persistent Data"
                )

    def inventory(self) -> Mapping[str, Any]:
        return {
            "schema": self.schema, "digest": self.digest,
            "program_digest": self.program_digest,
            "manifest_digest": self.manifest_digest,
            "input_roles": [port.role.value for port in self.inputs],
            "output_roles": [port.role.value for port in self.outputs],
            "effects": list(self.effects), "resources": self.resources.__dict__.copy(),
        }


__all__ = [
    "PortRole", "TensorPort", "TransactionContract",
    "TransactionContractError", "TransactionResources",
]
