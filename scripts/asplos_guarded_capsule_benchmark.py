#!/usr/bin/env python3
"""Descriptive local A40 overhead probe for the guarded capsule.

This is not a confirmatory performance experiment.  It reports the cost of the
current conservative mutable-state implementation so an optimization decision
is made from measured costs rather than from the preserved cuDNN operator alone.
"""

from __future__ import annotations

import json
import statistics
import time

import torch

from djinn.server.guarded_semantic_capsule import GuardedSemanticCapsule
from experiments.g4.workloads import BPTT, build_word_lm, native_word_lm_step
from experiments.guarded_capsule_word_lm import word_lm_native_transaction

DISTILGPT2_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"


def _timed(callable_):
    torch.cuda.synchronize()
    started = time.perf_counter_ns()
    value = callable_()
    torch.cuda.synchronize()
    return value, time.perf_counter_ns() - started


def _hf_forward(model, state, input_ids, attention_mask):
    del state
    with torch.no_grad():
        return model(
            input_ids=input_ids, attention_mask=attention_mask,
            use_cache=False, return_dict=True,
        ).logits


def _benchmark_hf(device: torch.device) -> dict[str, object]:
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "distilbert/distilgpt2", revision=DISTILGPT2_REVISION,
        local_files_only=True,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "distilbert/distilgpt2", revision=DISTILGPT2_REVISION,
        local_files_only=True, torch_dtype=torch.float16,
    ).to(device).eval()
    encoded = tokenizer(
        "Djinn executes ordinary PyTorch on a remote accelerator.",
        return_tensors="pt",
    )
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device)
    capsule = GuardedSemanticCapsule(
        module=model, persistent_state={}, body=_hf_forward,
        example_inputs=(input_ids, attention_mask),
        certified_no_external_effects=True, carry_rng=True,
        expect_read_only_module=True,
    )
    # First execution certifies immutability and is excluded from warm timing.
    capsule.execute(input_ids, attention_mask, request_id="hf-cold")
    native_ns, capsule_ns, execution_ns = [], [], []
    for index in range(5):
        _, elapsed = _timed(
            lambda: _hf_forward(model, {}, input_ids, attention_mask)
        )
        native_ns.append(elapsed)
        (_, receipt), elapsed = _timed(
            lambda index=index: capsule.execute(
                input_ids, attention_mask, request_id=f"hf-warm-{index}",
            )
        )
        capsule_ns.append(elapsed)
        execution_ns.append(receipt.execution_ns)
        if receipt.staged_module_bytes != 0:
            raise AssertionError("warm read-only capsule duplicated model state")
    return {
        "model": "distilbert/distilgpt2",
        "revision": DISTILGPT2_REVISION,
        "samples": 5,
        "native_median_ms": statistics.median(native_ns) / 1e6,
        "capsule_median_ms": statistics.median(capsule_ns) / 1e6,
        "capsule_over_native": statistics.median(capsule_ns) / statistics.median(native_ns),
        "receipt_execution_median_ms": statistics.median(execution_ns) / 1e6,
        "warm_staged_module_bytes": 0,
    }


def main() -> int:
    device = torch.device("cuda:0")
    native = build_word_lm(device, warm_up=False)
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
    )

    native_ns: list[int] = []
    capsule_ns: list[int] = []
    sync_ns: list[int] = []
    execution_ns: list[int] = []
    staged_bytes: list[int] = []
    losses = []
    for step in range(6):
        index = step * BPTT
        data = candidate.train_data[index:index + BPTT]
        target = candidate.train_data[index + 1:index + BPTT + 1].reshape(-1)
        expected, native_elapsed = _timed(lambda step=step: native_word_lm_step(native, step))
        (actual, receipt), capsule_elapsed = _timed(
            lambda data=data, target=target, step=step: capsule.execute(
                data, target, request_id=f"descriptive-{step}",
            )
        )
        if actual.item() != expected:
            raise AssertionError("capsule and native losses diverged")
        # Treat step zero as cold/warm-up for the descriptive steady summary.
        if step:
            native_ns.append(native_elapsed)
            capsule_ns.append(capsule_elapsed)
            sync_ns.append(receipt.synchronization_ns)
            execution_ns.append(receipt.execution_ns)
            staged_bytes.append(
                receipt.staged_module_bytes + receipt.staged_persistent_bytes
            )
        losses.append(expected)

    report = {
        "status": "DESCRIPTIVE_DEVELOPMENT_ONLY",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "samples_after_one_warmup": len(native_ns),
        "native_median_ms": statistics.median(native_ns) / 1e6,
        "capsule_median_ms": statistics.median(capsule_ns) / 1e6,
        "capsule_over_native": statistics.median(capsule_ns) / statistics.median(native_ns),
        "receipt_sync_median_ms": statistics.median(sync_ns) / 1e6,
        "receipt_execution_median_ms": statistics.median(execution_ns) / 1e6,
        "staged_bytes_median": statistics.median(staged_bytes),
        "native_operators_required": ["aten::_cudnn_rnn.default", "aten::_cudnn_rnn_backward.default"],
        "limitations": [
            "local in-process A40; no transport or concurrency",
            "thresholds were not prospectively frozen; no confirmatory verdict",
            "current mutable capsule still stages full reachable model state",
        ],
        "losses": losses,
        "read_only_hf": _benchmark_hf(device),
    }
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
