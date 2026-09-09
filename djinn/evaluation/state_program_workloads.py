"""Declarative DAGs for the frozen GRU, Kalman, and CG transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch


@dataclass(frozen=True)
class StateProgramSpec:
    state_inputs: dict[int, str]
    ordinary_inputs: dict[int, str]
    operations: list[dict]
    state_outputs: dict[str, int]


def derived_read_only_state(
    workload: str, constants: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    if workload in {"gru", "kalman", "conjugate_gradient"}:
        return {}
    raise ValueError(f"unknown workload: {workload}")


def state_program_spec(workload: str) -> StateProgramSpec:
    if workload == "gru":
        return StateProgramSpec(
            state_inputs={
                2: "hidden",
                3: "weight_ih",
                4: "weight_hh",
                5: "bias_ih",
                6: "bias_hh",
            },
            ordinary_inputs={1: "input"},
            operations=[
                {
                    "op_id": 7,
                    "operation": "aten::gru_cell",
                    "inputs": [1, 2, 3, 4, 5, 6],
                    "kwargs": {},
                }
            ],
            state_outputs={"hidden": 7},
        )

    if workload == "kalman":
        state_inputs = {
            2: "state",
            3: "covariance",
            4: "transition_matrix",
            6: "observation",
            8: "process_noise",
            9: "measurement_noise",
            10: "identity",
        }
        operations = [
            # Preserve the reference's transpose views. Persisting a derived
            # transpose would make it contiguous and can select a numerically
            # different GEMM path despite equal values.
            _op(30, "t", 4),
            _op(31, "t", 6),
            _op(11, "matmul", 2, 30),
            _op(12, "matmul", 4, 3),
            _op(13, "matmul", 12, 30),
            _op(14, "add", 13, 8),
            _op(15, "matmul", 11, 31),
            _op(16, "sub", 1, 15),
            _op(17, "matmul", 6, 14),
            _op(18, "matmul", 17, 31),
            _op(19, "add", 18, 9),
            _op(20, "linalg_inv", 19),
            _op(21, "matmul", 14, 31),
            _op(22, "matmul", 21, 20),
            _op(23, "unsqueeze", 16, _scalar(-1)),
            _op(24, "matmul", 22, 23),
            _op(25, "squeeze", 24, _scalar(-1)),
            _op(26, "add", 11, 25),
            _op(27, "matmul", 22, 6),
            _op(28, "sub", 10, 27),
            _op(29, "matmul", 28, 14),
        ]
        return StateProgramSpec(
            state_inputs=state_inputs,
            ordinary_inputs={1: "measurement"},
            operations=operations,
            state_outputs={"state": 26, "covariance": 29},
        )

    if workload == "conjugate_gradient":
        operations = [
            _op(22, "t", 6),
            _op(8, "mul", 5, 3),
            _op(9, "matmul", 22, 3),
            _op(10, "matmul", 6, 9),
            _op(11, "add", 8, 10),
            _op(12, "dot", 3, 11),
            _op(13, "div", 4, 12),
            _op(14, "mul", 13, 3),
            _op(15, "add", 1, 14),
            _op(16, "mul", 13, 11),
            _op(17, "sub", 2, 16),
            _op(18, "dot", 17, 17),
            _op(19, "div", 18, 4),
            _op(20, "mul", 19, 3),
            _op(21, "add", 17, 20),
        ]
        return StateProgramSpec(
            state_inputs={
                1: "x",
                2: "residual",
                3: "direction",
                4: "residual_norm",
                5: "diagonal",
                6: "low_rank",
            },
            # The iteration is not a mathematical operand, but it is the
            # prospectively frozen per-step input to the transition digest chain.
            ordinary_inputs={23: "iteration"},
            operations=operations,
            state_outputs={
                "x": 15,
                "residual": 17,
                "direction": 21,
                "residual_norm": 18,
            },
        )
    raise ValueError(f"unknown workload: {workload}")


def _op(op_id: int, name: str, *inputs) -> dict:
    return {
        "op_id": op_id,
        "operation": f"aten::{name}",
        "inputs": list(inputs),
        "kwargs": {},
    }


def _scalar(value) -> dict:
    return {"type": "scalar", "value": value}
