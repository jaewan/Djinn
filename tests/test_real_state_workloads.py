"""Reduced-size exact oracles for the prospectively selected real workloads."""

import pytest
import torch

from djinn.evaluation.state_workloads import (
    conjugate_gradient_reference_and_transactional,
    gru_reference_and_transactional,
    kalman_reference_and_transactional,
)


@pytest.mark.parametrize(
    "runner,kwargs",
    [
        (
            gru_reference_and_transactional,
            {"seed": 2026081501, "batch": 3, "input_width": 8, "hidden_width": 16, "steps": 7},
        ),
        (
            kalman_reference_and_transactional,
            {"seed": 2026081501, "tracks": 5, "steps": 7},
        ),
        (
            conjugate_gradient_reference_and_transactional,
            {"seed": 2026081501, "width": 64, "rank": 4, "steps": 12},
        ),
    ],
)
def test_state_evolving_workload_matches_complete_native_reference(runner, kwargs):
    reference, actual = runner(**kwargs)

    assert actual.versions == reference.versions
    assert actual.tensors.keys() == reference.tensors.keys()
    for name in reference.tensors:
        assert actual.tensors[name].dtype == torch.float32
        assert torch.equal(actual.tensors[name], reference.tensors[name]), name
