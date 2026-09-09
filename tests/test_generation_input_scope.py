"""Reject unsupported generation inputs before the model can mutate its cache."""
from types import SimpleNamespace

import pytest
import torch

from djinn.server.hybrid_executor import run_generation_loop


class Counter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.config = SimpleNamespace(eos_token_id=None)

    def forward(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(logits=torch.tensor([[[0., 1., 0.]]]), past_key_values=None)


@pytest.mark.parametrize("key,value", [
    ("attention_mask", torch.tensor([[0, 1]])),
    ("attention_mask", torch.tensor([[1, 1]])),
    ("position_ids", torch.tensor([[5, 6]])),
    ("cache_position", torch.tensor([5, 6])),
])
def test_explicit_position_or_mask_refused_before_forward(key, value):
    model = Counter()
    with pytest.raises(ValueError, match="GENERATION_INPUT_UNSUPPORTED.*" + key):
        run_generation_loop(model, {"input_ids": torch.tensor([[0, 1]]), key: value},
                            {"max_new_tokens": 1})
    assert model.calls == 0


@pytest.mark.parametrize("ids", [torch.tensor([1, 2]), torch.tensor([[1], [2]]),
                                  torch.empty((1, 0), dtype=torch.long)])
def test_invalid_sequence_shape_refused_before_forward(ids):
    model = Counter()
    with pytest.raises(ValueError, match="GENERATION_INPUT_UNSUPPORTED"):
        run_generation_loop(model, {"input_ids": ids}, {"max_new_tokens": 1})
    assert model.calls == 0


def test_unpadded_single_sequence_and_absent_optional_inputs_still_work():
    model = Counter()
    out = run_generation_loop(model, {"input_ids": torch.tensor([[0, 1]]),
                              "attention_mask": None, "position_ids": None,
                              "cache_position": None}, {"max_new_tokens": 2})
    assert model.calls == 2
    assert out["generated_ids"].tolist() == [[1, 1]]
