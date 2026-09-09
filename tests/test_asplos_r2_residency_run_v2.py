from __future__ import annotations

import torch

from scripts.asplos_r2_residency_run_v2 import SEEDS, _nonzero_tensor, incumbent


def test_three_seeds_are_frozen_and_distinct():
    assert SEEDS == (2026081901, 2026081902, 2026081903)


def test_zero_float_input_is_replaced_deterministically_with_nonzero_content():
    source = torch.zeros(4, 4)
    first = _nonzero_tensor(source, SEEDS[0])
    second = _nonzero_tensor(source, SEEDS[0])
    assert torch.equal(first, second)
    assert torch.count_nonzero(first) == first.numel()


def test_nonzero_structural_mask_is_not_changed():
    source = torch.ones(2, 3)
    assert _nonzero_tensor(source, SEEDS[0]) is source


def test_incumbent_assignment_is_outcome_independent():
    assert "Diffusers" in incumbent("huggingface_diffusers")
    assert "Accelerate" in incumbent("huggingface")
    assert "public-module" in incumbent("torchvision")
