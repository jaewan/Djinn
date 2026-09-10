import torch

from djinn.core.types import ExecutionPhase
from djinn.server.hybrid_executor import HybridExecutor


def test_materialization_preserves_worker_owned_kv_container(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    kv = ((torch.tensor([1.0]), torch.tensor([2.0])),)
    logits = torch.tensor([3.0])
    output = {"logits": logits, "past_key_values": kv}

    converted = HybridExecutor._materialize_to_cpu(None, output)

    assert converted["past_key_values"] is kv
    assert converted["logits"] is not logits
    assert torch.equal(converted["logits"], logits)
    logits.fill_(99)
    assert converted["logits"].item() == 3


def test_decode_preparation_preserves_multitoken_suffix_and_attention_mask():
    input_ids = torch.tensor([[11, 12, 13, 14]])
    attention_mask = torch.ones((1, 7), dtype=torch.long)
    past_key_values = ((torch.tensor([1.0]), torch.tensor([2.0])),)
    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
    }

    prepared = HybridExecutor._prepare_inputs_for_phase(
        None, ExecutionPhase.LLM_DECODE, inputs
    )

    assert prepared is inputs
    assert prepared["input_ids"] is input_ids
    assert prepared["input_ids"].shape == (1, 4)
    assert prepared["attention_mask"] is attention_mask
    assert prepared["attention_mask"].shape == (1, 7)
    assert prepared["past_key_values"] is past_key_values
