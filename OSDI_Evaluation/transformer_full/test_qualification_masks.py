"""Client qualification masks support site counts beyond the old workload."""
import pytest
import torch

from .qualify import selection_masks
from .workflow import HEADS, LAYERS, composite_masks


@pytest.mark.parametrize("selection", [
    ((1, 2), (3, 2)),
    [[0, 1], [5, 6], [11, 11]],
    ((0, 0),),
    tuple((layer, head) for layer in range(LAYERS) for head in range(HEADS)),
])
def test_selection_masks_preserve_exact_sites_at_last_token(selection):
    mask = selection_masks(torch, 4, selection)
    assert mask.dtype is torch.bool
    assert mask.shape == (LAYERS, 1, 4, HEADS, 1)
    assert not mask[:, :, :-1].any()
    actual = {tuple(row) for row in mask[:, 0, -1, :, 0].nonzero().tolist()}
    assert actual == {tuple(site) for site in selection}
    if len(selection) == 3:
        assert torch.equal(mask, composite_masks(torch, 4, selection))


@pytest.mark.parametrize("selection", [
    (), ((1, 2), (1, 2)), ((-1, 0),), ((LAYERS, 0),),
    ((0, -1),), ((0, HEADS),), ((True, 0),), ((0, False),),
    ((1.0, 2),), (("1", 2),), ((0,),), ((0, 1, 2),),
    {"layer": 0, "head": 1}, ((0, 0),) * (LAYERS * HEADS + 1),
])
def test_selection_masks_reject_invalid_selection(selection):
    with pytest.raises(ValueError):
        selection_masks(torch, 4, selection)


@pytest.mark.parametrize("sequence", [0, -1, True, 4.0])
def test_selection_masks_require_positive_integer_sequence(sequence):
    with pytest.raises(ValueError):
        selection_masks(torch, sequence, ((0, 0),))
