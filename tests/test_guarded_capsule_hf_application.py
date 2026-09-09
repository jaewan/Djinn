"""A second real model family for H-GSC1: pinned HuggingFace causal LM."""

from __future__ import annotations

import copy

import pytest
import torch

from djinn.server.guarded_compiled_capsule import GuardedCompiledReadOnlyCapsule
from djinn.server.guarded_semantic_capsule import GuardedSemanticCapsule


DISTILGPT2_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"


def hf_causal_lm_forward(model, state, input_ids, attention_mask):
    del state
    with torch.no_grad():
        return model(
            input_ids=input_ids, attention_mask=attention_mask,
            use_cache=False, return_dict=True,
    ).logits


class CausalLMLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask,
            use_cache=False, return_dict=False,
        )[0]


@pytest.mark.gpu
def test_pinned_distilgpt2_native_capsule_matches_reference_and_tied_weights():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "distilbert/distilgpt2", revision=DISTILGPT2_REVISION,
        local_files_only=True,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "distilbert/distilgpt2", revision=DISTILGPT2_REVISION,
        local_files_only=True, torch_dtype=torch.float16,
    ).to("cuda:0").eval()
    reference = copy.deepcopy(model)
    encoded = tokenizer(
        "Djinn executes ordinary PyTorch on a remote accelerator.",
        return_tensors="pt",
    )
    input_ids = encoded.input_ids.to("cuda:0")
    attention_mask = encoded.attention_mask.to("cuda:0")
    with torch.no_grad():
        expected = reference(
            input_ids=input_ids, attention_mask=attention_mask,
            use_cache=False, return_dict=True,
        ).logits

    capsule = GuardedSemanticCapsule(
        module=model, persistent_state={}, body=hf_causal_lm_forward,
        example_inputs=(input_ids, attention_mask),
        # PyTorch tags FlashAttention as nondeterministic_seeded even with
        # dropout_p=0.  The capsule therefore carries the RNG authority rather
        # than silently treating the optimized kernel as pure.
        certified_no_external_effects=True, carry_rng=True,
        expect_read_only_module=True,
    )
    actual, receipt = capsule.execute(
        input_ids, attention_mask, request_id="distilgpt2-forward",
    )
    assert torch.equal(actual, expected)
    active = capsule.module
    assert (
        active.transformer.wte.weight.untyped_storage()._cdata
        == active.lm_head.weight.untyped_storage()._cdata
    )
    reads = {
        logical for operation in receipt.operations
        for logical in operation.authoritative_reads
    }
    assert "parameter:transformer.wte.weight" in reads
    assert "parameter:lm_head.weight" in reads
    assert receipt.changed == ()
    assert capsule.module_slots_shared
    assert any(
        operation.operator == "aten::_scaled_dot_product_flash_attention.default"
        for operation in receipt.operations
    )
    warm, warm_receipt = capsule.execute(
        input_ids, attention_mask, request_id="distilgpt2-forward-warm",
    )
    assert torch.equal(warm, expected)
    assert warm_receipt.staged_module_bytes == 0


@pytest.mark.gpu
def test_pinned_distilgpt2_static_full_graph_fast_path_matches_native():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "distilbert/distilgpt2", revision=DISTILGPT2_REVISION,
        local_files_only=True,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "distilbert/distilgpt2", revision=DISTILGPT2_REVISION,
        local_files_only=True, torch_dtype=torch.float16,
    ).to("cuda:0").eval()
    wrapper = CausalLMLogits(model)
    encoded = tokenizer(
        "Djinn executes ordinary PyTorch on a remote accelerator.",
        return_tensors="pt",
    )
    input_ids = encoded.input_ids.to("cuda:0")
    attention_mask = encoded.attention_mask.to("cuda:0")
    with torch.no_grad():
        expected = wrapper(input_ids, attention_mask)
    capsule = GuardedCompiledReadOnlyCapsule(
        module=wrapper, example_inputs=(input_ids, attention_mask),
        certified_no_external_effects=True, carry_rng=True,
    )
    actual, receipt = capsule.execute(
        input_ids, attention_mask, request_id="distilgpt2-static",
    )
    assert torch.equal(actual, expected)
    assert receipt.evidence_class == "STATIC_GRAPH"
    assert receipt.staged_module_bytes == 0
    assert capsule.graph_count == 1
    assert any(
        operation.operator == "aten::_scaled_dot_product_flash_attention.default"
        for operation in capsule.certificate.source_audit_operations
    )
