"""Real pinned PyTorch word-LM application gate for guarded capsules."""

from __future__ import annotations

import pytest
import torch

from djinn.server.guarded_semantic_capsule import GuardedSemanticCapsule
from experiments.g4.workloads import BPTT, build_word_lm, native_word_lm_step
from experiments.guarded_capsule_word_lm import word_lm_native_transaction


@pytest.mark.gpu
def test_two_native_word_lm_steps_match_and_keep_optimized_cudnn():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda:0")
    reference = build_word_lm(device, warm_up=False)
    candidate = build_word_lm(device, warm_up=False)
    first_data = candidate.train_data[:BPTT]
    first_target = candidate.train_data[1:BPTT + 1].reshape(-1)
    capsule = GuardedSemanticCapsule(
        module=candidate.model,
        persistent_state={
            "hidden": candidate.hidden[0], "cell": candidate.hidden[1],
        },
        body=word_lm_native_transaction,
        example_inputs=(first_data, first_target),
        certified_no_external_effects=True,
        carry_rng=True,
        allow_guard_variants=True,
        enable_cached_write_fast_path=True,
        certified_static_tensor_control_flow=True,
    )

    for step in range(2):
        index = step * BPTT
        data = candidate.train_data[index:index + BPTT]
        target = candidate.train_data[index + 1:index + BPTT + 1].reshape(-1)
        expected_loss = native_word_lm_step(reference, step)
        actual_loss, receipt = capsule.execute(
            data, target, request_id=f"word-lm-{step}",
        )
        assert actual_loss.detach().item() == expected_loss
        for expected, actual in zip(reference.model.parameters(), capsule.module.parameters()):
            assert torch.equal(actual, expected)
        assert torch.equal(capsule.persistent_state["hidden"], reference.hidden[0])
        assert torch.equal(capsule.persistent_state["cell"], reference.hidden[1])

        operators = [item.operator for item in receipt.operations]
        assert operators.count("aten::_cudnn_rnn.default") == 1
        assert operators.count("aten::_cudnn_rnn_backward.default") == 1
        assert not any(
            item.operator.startswith("aten::set_") and item.authoritative_writes
            for item in receipt.operations
        )
        cudnn_forward = next(
            item for item in receipt.operations
            if item.operator == "aten::_cudnn_rnn.default"
        )
        rnn_parameters = {
            f"parameter:{name}" for name, _ in capsule.module.named_parameters()
            if name.startswith("rnn.")
        }
        assert rnn_parameters <= set(cudnn_forward.authoritative_reads)
        assert {"state:hidden", "state:cell"} <= set(receipt.changed)
        assert receipt.evidence_class == (
            "OBSERVED_RUNTIME" if step == 0 else "CACHED_WRITE_CLOSURE"
        )
