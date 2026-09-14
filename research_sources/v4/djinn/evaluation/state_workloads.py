"""Deterministic state-evolving workload kernels for the frozen evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from djinn.core.state_transition import state_transition_digest
from djinn.server.persistent_state_store import PersistentStateStore


@dataclass(frozen=True)
class WorkloadResult:
    tensors: dict[str, torch.Tensor]
    versions: dict[str, int]


def gru_reference_and_transactional(
    *, seed: int, batch: int, input_width: int, hidden_width: int, steps: int,
    device: torch.device | str = "cpu",
) -> tuple[WorkloadResult, WorkloadResult]:
    device = torch.device(device)
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(steps, batch, input_width, generator=generator).to(device)
    weight_ih = torch.randn(3 * hidden_width, input_width, generator=generator).to(device)
    weight_hh = torch.randn(3 * hidden_width, hidden_width, generator=generator).to(device)
    bias_ih = torch.randn(3 * hidden_width, generator=generator).to(device)
    bias_hh = torch.randn(3 * hidden_width, generator=generator).to(device)

    def transition(value, item):
        return torch._VF.gru_cell(item, value, weight_ih, weight_hh, bias_ih, bias_hh)

    initial = torch.zeros(batch, hidden_width, device=device)
    reference = initial.clone()
    for item in inputs:
        reference = transition(reference, item)

    store = PersistentStateStore(device=device, session_manager=None)
    entry = store.persist(state_id="hidden", session_id="gru", tensor=initial)
    for step, item in enumerate(inputs):
        with store.borrow_for_execution(state_id="hidden", session_id="gru") as hidden:
            replacement = transition(hidden, item)
        transition_id = f"gru-{step}"
        expected_versions = {"hidden": entry.version}
        tensors = {"hidden": replacement}
        receipt = store.compare_and_swap_many(
            session_id="gru",
            updates={"hidden": (entry.version, replacement)},
            transition_id=transition_id,
            transition_digest=state_transition_digest(
                session_id="gru", transition_id=transition_id,
                expected_versions=expected_versions, tensors=tensors,
            ),
        )
        entry.version = receipt["versions"]["hidden"]
    actual, version = store.read_versioned(state_id="hidden", session_id="gru")
    return (
        WorkloadResult({"hidden": reference.cpu()}, {"hidden": steps}),
        WorkloadResult({"hidden": actual}, {"hidden": version}),
    )


def kalman_reference_and_transactional(
    *, seed: int, tracks: int, steps: int, device: torch.device | str = "cpu"
) -> tuple[WorkloadResult, WorkloadResult]:
    device = torch.device(device)
    generator = torch.Generator().manual_seed(seed)
    measurements = torch.randn(steps, tracks, 2, generator=generator).to(device)
    dt = 0.1
    transition_matrix = torch.tensor(
        [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt],
         [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    ).to(device)
    observation = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], device=device
    )
    process_noise = torch.eye(4, device=device) * 0.01
    measurement_noise = torch.eye(2, device=device) * 0.05
    identity = torch.eye(4, device=device).expand(tracks, 4, 4)

    def transition(state, covariance, measurement):
        predicted_state = state @ transition_matrix.T
        predicted_covariance = (
            transition_matrix @ covariance @ transition_matrix.T + process_noise
        )
        innovation = measurement - predicted_state @ observation.T
        innovation_covariance = (
            observation @ predicted_covariance @ observation.T + measurement_noise
        )
        gain = predicted_covariance @ observation.T @ torch.linalg.inv(
            innovation_covariance
        )
        next_state = predicted_state + (gain @ innovation.unsqueeze(-1)).squeeze(-1)
        next_covariance = (identity - gain @ observation) @ predicted_covariance
        return next_state, next_covariance

    initial_state = torch.zeros(tracks, 4, device=device)
    initial_covariance = torch.eye(4, device=device).expand(tracks, 4, 4).clone()
    reference_state, reference_covariance = initial_state, initial_covariance
    for measurement in measurements:
        reference_state, reference_covariance = transition(
            reference_state, reference_covariance, measurement
        )

    store = PersistentStateStore(device=device, session_manager=None)
    state_entry = store.persist(
        state_id="state", session_id="kalman", tensor=initial_state
    )
    covariance_entry = store.persist(
        state_id="covariance", session_id="kalman", tensor=initial_covariance
    )
    for step, measurement in enumerate(measurements):
        with store.borrow_for_execution(state_id="state", session_id="kalman") as state:
            with store.borrow_for_execution(
                state_id="covariance", session_id="kalman"
            ) as covariance:
                next_state, next_covariance = transition(
                    state, covariance, measurement
                )
        transition_id = f"kalman-{step}"
        expected_versions = {
            "state": state_entry.version,
            "covariance": covariance_entry.version,
        }
        tensors = {"state": next_state, "covariance": next_covariance}
        receipt = store.compare_and_swap_many(
            session_id="kalman",
            updates={
                "state": (state_entry.version, next_state),
                "covariance": (covariance_entry.version, next_covariance),
            },
            transition_id=transition_id,
            transition_digest=state_transition_digest(
                session_id="kalman", transition_id=transition_id,
                expected_versions=expected_versions, tensors=tensors,
            ),
        )
        state_entry.version = receipt["versions"]["state"]
        covariance_entry.version = receipt["versions"]["covariance"]
    actual_state, state_version = store.read_versioned(
        state_id="state", session_id="kalman"
    )
    actual_covariance, covariance_version = store.read_versioned(
        state_id="covariance", session_id="kalman"
    )
    return (
        WorkloadResult(
            {"state": reference_state.cpu(), "covariance": reference_covariance.cpu()},
            {"state": steps, "covariance": steps},
        ),
        WorkloadResult(
            {"state": actual_state, "covariance": actual_covariance},
            {"state": state_version, "covariance": covariance_version},
        ),
    )


def conjugate_gradient_reference_and_transactional(
    *, seed: int, width: int, rank: int, steps: int,
    device: torch.device | str = "cpu",
) -> tuple[WorkloadResult, WorkloadResult]:
    device = torch.device(device)
    generator = torch.Generator().manual_seed(seed)
    diagonal = (torch.rand(width, generator=generator) + 1.0).to(device)
    low_rank = (torch.randn(width, rank, generator=generator) / width**0.5).to(device)
    target = torch.randn(width, generator=generator).to(device)

    def matrix_vector(value):
        return diagonal * value + low_rank @ (low_rank.T @ value)

    def transition(x, residual, direction, residual_norm):
        product = matrix_vector(direction)
        alpha = residual_norm / torch.dot(direction, product)
        next_x = x + alpha * direction
        next_residual = residual - alpha * product
        next_norm = torch.dot(next_residual, next_residual)
        beta = next_norm / residual_norm
        next_direction = next_residual + beta * direction
        return next_x, next_residual, next_direction, next_norm

    initial_x = torch.zeros(width, device=device)
    initial_residual = target - matrix_vector(initial_x)
    initial_direction = initial_residual.clone()
    initial_norm = torch.dot(initial_residual, initial_residual)
    reference = (initial_x, initial_residual, initial_direction, initial_norm)
    for _ in range(steps):
        reference = transition(*reference)

    names = ("x", "residual", "direction", "residual_norm")
    store = PersistentStateStore(device=device, session_manager=None)
    entries = {
        name: store.persist(state_id=name, session_id="cg", tensor=value)
        for name, value in zip(names, (initial_x, initial_residual, initial_direction, initial_norm))
    }
    for step in range(steps):
        with store.borrow_for_execution(state_id="x", session_id="cg") as x:
            with store.borrow_for_execution(state_id="residual", session_id="cg") as residual:
                with store.borrow_for_execution(state_id="direction", session_id="cg") as direction:
                    with store.borrow_for_execution(
                        state_id="residual_norm", session_id="cg"
                    ) as residual_norm:
                        replacements = transition(x, residual, direction, residual_norm)
        transition_id = f"cg-{step}"
        expected_versions = {name: entries[name].version for name in names}
        tensors = dict(zip(names, replacements))
        receipt = store.compare_and_swap_many(
            session_id="cg",
            updates={
                name: (entries[name].version, value)
                for name, value in zip(names, replacements)
            },
            transition_id=transition_id,
            transition_digest=state_transition_digest(
                session_id="cg", transition_id=transition_id,
                expected_versions=expected_versions, tensors=tensors,
            ),
        )
        for name in names:
            entries[name].version = receipt["versions"][name]
    actual = {}
    versions = {}
    for name in names:
        actual[name], versions[name] = store.read_versioned(
            state_id=name, session_id="cg"
        )
    return (
        WorkloadResult(
            {name: value.cpu() for name, value in zip(names, reference)},
            {name: steps for name in names},
        ),
        WorkloadResult(actual, versions),
    )
