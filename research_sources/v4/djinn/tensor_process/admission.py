"""Explicit fail-closed public admission helpers for Tensor Process v1."""

from __future__ import annotations

from typing import Mapping, Sequence

import torch

from djinn.tensor_process.artifact import ArtifactManifest
from djinn.tensor_process.artifact_executable import ArtifactTransactionExecutable
from djinn.tensor_process.process_image import ProcessImage, TensorProcessProgram
from djinn.tensor_process.transaction_contract import (
    PortRole, TransactionContract, TransactionContractError,
    TransactionResources,
)


def compile(
    transition: torch.nn.Module,
    example_args: Sequence[torch.Tensor], *,
    text_manifest: ArtifactManifest,
    input_ports: Sequence[tuple[str, PortRole]],
    output_ports: Sequence[tuple[str, PortRole, str | None]],
    resources: TransactionResources,
    weight_bindings: Mapping[str, str] | None = None,
    compile_graph: bool = True,
    mode: str = "inference",
    dynamic_shapes=None,
) -> TensorProcessProgram:
    """Strictly capture one complete transition and return an inspectable program.

    Version one deliberately supports fixed-shape inference only. It refuses
    unsupported modes or dynamic domains instead of silently falling back.
    """

    if mode != "inference":
        raise TransactionContractError("Tensor Process v1 admits inference only")
    if dynamic_shapes not in (None, {}, ()):
        raise TransactionContractError(
            "Tensor Process v1 has no admitted dynamic guard domain"
        )
    executable = ArtifactTransactionExecutable.capture(
        transition, example_args, manifest=text_manifest,
        weight_bindings=weight_bindings, compile_graph=compile_graph,
    )
    contract = TransactionContract.from_program(
        program=executable, input_ports=input_ports,
        output_ports=output_ports, resources=resources,
    )
    return TensorProcessProgram(executable, contract)


def admit(
    *, text_manifest: ArtifactManifest,
    programs: Mapping[str, TensorProcessProgram],
) -> ProcessImage:
    """Bind admitted transactions and immutable Text into one ProcessImage."""

    return ProcessImage.build(manifest=text_manifest, programs=programs)


__all__ = ["admit", "compile"]
