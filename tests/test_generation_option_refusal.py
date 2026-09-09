"""Accepted transport keys must not silently select an unimplemented algorithm."""
import pytest
import torch
from types import SimpleNamespace

from djinn.server.hybrid_executor import run_generation_loop


class Counter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.config = SimpleNamespace(eos_token_id=None)

    def forward(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(logits=torch.tensor([[[0., 1., 0.]]]), past_key_values=None)


@pytest.mark.parametrize("options", [
    {"top_p": 0.9}, {"top_p": 0.0}, {"top_p": float("nan")},
    {"num_beams": 4}, {"num_beams": 0}, {"num_beams": False},
])
def test_unsupported_generation_options_refused_before_forward(options):
    model = Counter()
    with pytest.raises(ValueError, match="GENERATION_OPTION_UNSUPPORTED"):
        run_generation_loop(model, {"input_ids": torch.tensor([[0, 1]])},
                            {"max_new_tokens": 2, **options})
    assert model.calls == 0


def test_explicit_default_options_preserve_greedy():
    model = Counter()
    result = run_generation_loop(model, {"input_ids": torch.tensor([[0, 1]])},
                                 {"max_new_tokens": 2, "top_p": 1.0, "num_beams": 1})
    assert result["generated_ids"].tolist() == [[1, 1]]
