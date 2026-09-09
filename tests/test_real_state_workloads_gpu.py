"""A40 correctness checks for state-evolving workload publication."""

import pytest
import torch

from djinn.evaluation.state_workloads import (
    conjugate_gradient_reference_and_transactional,
    gru_reference_and_transactional,
    kalman_reference_and_transactional,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize(
    "runner,kwargs",
    [
        (gru_reference_and_transactional, {"batch": 3, "input_width": 8, "hidden_width": 16, "steps": 7}),
        (kalman_reference_and_transactional, {"tracks": 5, "steps": 7}),
        (conjugate_gradient_reference_and_transactional, {"width": 64, "rank": 4, "steps": 12}),
    ],
)
def test_cuda_state_evolution_is_bit_exact_to_cuda_reference(runner, kwargs):
    reference, actual = runner(seed=2026081501, device="cuda:0", **kwargs)

    assert actual.versions == reference.versions
    for name, expected in reference.tensors.items():
        assert torch.equal(actual.tensors[name], expected), name
