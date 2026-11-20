import pytest

from .workflow import exploration_mask_batches, normalize_selection, select_top_three


def test_selection_is_effect_ranked_with_lexicographic_ties():
    scores = [[0.0, 0.0] for _ in range(144)]
    scores[13] = [3.0, 0.0]
    scores[2] = [2.0, 0.0]
    selected, effects = select_top_three([0.0, 0.0], scores)
    assert selected == ((1, 1), (0, 2), (0, 0))
    assert effects[13] == 3.0


@pytest.mark.parametrize("selection", [[], [(0, 0)] * 3, [(12, 0), (0, 1), (0, 2)]])
def test_invalid_composite_selection_is_rejected(selection):
    with pytest.raises(ValueError):
        normalize_selection(selection)


def test_bounded_exploration_batches_cover_each_candidate_once():
    torch = pytest.importorskip("torch")
    batches = exploration_mask_batches(torch, sequence=3, batch_heads=6)
    assert len(batches) == 24
    sites = []
    for masks in batches:
        assert tuple(masks.shape) == (12, 6, 3, 12, 1)
        positions = masks.nonzero().tolist()
        assert len(positions) == 6
        sites.extend((layer, head) for layer, _row, token, head, _ in positions
                     if token == 2)
    assert sites == [(layer, head) for layer in range(12) for head in range(12)]
