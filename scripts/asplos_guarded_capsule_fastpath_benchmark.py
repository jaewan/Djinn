#!/usr/bin/env python3
"""Frozen H-GSC2 paired A40 engineering benchmark."""

from __future__ import annotations

import json
import random
import statistics
import time

import torch

from djinn.server.guarded_compiled_capsule import GuardedCompiledReadOnlyCapsule
from djinn.server.guarded_semantic_capsule import GuardedSemanticCapsule
from experiments.g4.workloads import BPTT, build_word_lm, native_word_lm_step
from experiments.guarded_capsule_word_lm import word_lm_native_transaction

DISTILGPT2_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
SAMPLES = 20
WARMUPS = 2
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260820


def _timed(callable_):
    torch.cuda.synchronize()
    started = time.perf_counter_ns()
    value = callable_()
    torch.cuda.synchronize()
    return value, time.perf_counter_ns() - started


def _summary(native_ns: list[int], fast_ns: list[int]) -> dict[str, object]:
    ratios = [fast / native for native, fast in zip(native_ns, fast_ns)]
    generator = random.Random(BOOTSTRAP_SEED)
    estimates = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [ratios[generator.randrange(len(ratios))] for _ in ratios]
        estimates.append(statistics.median(sample))
    estimates.sort()
    return {
        "samples": len(ratios),
        "native_median_ms": statistics.median(native_ns) / 1e6,
        "fast_median_ms": statistics.median(fast_ns) / 1e6,
        "ratio_of_medians": statistics.median(fast_ns) / statistics.median(native_ns),
        "paired_ratio_median": statistics.median(ratios),
        "paired_ratio_bootstrap_95": [
            estimates[int(0.025 * len(estimates))],
            estimates[int(0.975 * len(estimates)) - 1],
        ],
    }


def _word_lm(device: torch.device) -> dict[str, object]:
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
        certified_no_external_effects=True, carry_rng=True,
        enable_cached_write_fast_path=True,
        certified_static_tensor_control_flow=True,
    )
    native_ns, fast_ns, staging_bytes = [], [], []
    evidence = []
    for step in range(WARMUPS + SAMPLES):
        index = step * BPTT
        data = candidate.train_data[index:index + BPTT]
        target = candidate.train_data[index + 1:index + BPTT + 1].reshape(-1)

        def native_call(step=step):
            return native_word_lm_step(native, step)

        def fast_call(step=step, data=data, target=target):
            return capsule.execute(data, target, request_id=f"h-gsc2-word-{step}")

        if step % 2 == 0:
            expected, native_elapsed = _timed(native_call)
            (actual, receipt), fast_elapsed = _timed(fast_call)
        else:
            (actual, receipt), fast_elapsed = _timed(fast_call)
            expected, native_elapsed = _timed(native_call)
        if actual.item() != expected:
            raise AssertionError(f"word-LM loss diverged at step {step}")
        if step >= WARMUPS:
            native_ns.append(native_elapsed)
            fast_ns.append(fast_elapsed)
            staging_bytes.append(
                receipt.staged_module_bytes + receipt.staged_persistent_bytes
            )
            evidence.append(receipt.evidence_class)

    for expected, actual in zip(native.model.parameters(), capsule.module.parameters()):
        if not torch.equal(expected, actual):
            raise AssertionError("word-LM parameter state diverged")
    if not torch.equal(native.hidden[0], capsule.persistent_state["hidden"]):
        raise AssertionError("word-LM hidden state diverged")
    if not torch.equal(native.hidden[1], capsule.persistent_state["cell"]):
        raise AssertionError("word-LM cell state diverged")
    result = _summary(native_ns, fast_ns)
    result.update({
        "threshold": 1.50,
        "passes_ratio_of_medians": result["ratio_of_medians"] <= 1.50,
        "median_staged_bytes": statistics.median(staging_bytes),
        "evidence_classes": sorted(set(evidence)),
    })
    return result


class _CausalLMLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask,
            use_cache=False, return_dict=False,
        )[0]


def _distilgpt2(device: torch.device) -> dict[str, object]:
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "distilbert/distilgpt2", revision=DISTILGPT2_REVISION,
        local_files_only=True,
    )
    base = transformers.AutoModelForCausalLM.from_pretrained(
        "distilbert/distilgpt2", revision=DISTILGPT2_REVISION,
        local_files_only=True, torch_dtype=torch.float16,
    ).to(device).eval()
    native = _CausalLMLogits(base)
    encoded = tokenizer(
        "Djinn executes ordinary PyTorch on a remote accelerator.",
        return_tensors="pt",
    )
    inputs = (encoded.input_ids.to(device), encoded.attention_mask.to(device))
    capsule = GuardedCompiledReadOnlyCapsule(
        module=native, example_inputs=inputs,
        certified_no_external_effects=True, carry_rng=True,
    )
    native_ns, fast_ns, staged = [], [], []
    validation_ns, execution_ns, output_ns = [], [], []
    for sample in range(WARMUPS + SAMPLES):
        def native_call():
            with torch.no_grad():
                return native(*inputs)
        fast_call = lambda sample=sample: capsule.execute(
            *inputs, request_id=f"h-gsc2-hf-{sample}",
        )
        if sample % 2 == 0:
            expected, native_elapsed = _timed(native_call)
            (actual, receipt), fast_elapsed = _timed(fast_call)
        else:
            (actual, receipt), fast_elapsed = _timed(fast_call)
            expected, native_elapsed = _timed(native_call)
        if not torch.equal(actual, expected):
            raise AssertionError(f"DistilGPT2 logits diverged at sample {sample}")
        if receipt.evidence_class != "STATIC_GRAPH":
            raise AssertionError("fast receipt mislabeled its evidence")
        if sample >= WARMUPS:
            native_ns.append(native_elapsed)
            fast_ns.append(fast_elapsed)
            staged.append(receipt.staged_module_bytes)
            validation_ns.append(receipt.validation_ns)
            execution_ns.append(receipt.execution_ns)
            output_ns.append(receipt.output_snapshot_ns)
    result = _summary(native_ns, fast_ns)
    result.update({
        "threshold": 1.25,
        "passes_ratio_of_medians": result["ratio_of_medians"] <= 1.25,
        "warm_staged_module_bytes": sorted(set(staged)),
        "graph_count": capsule.graph_count,
        "source_audit_has_flash_attention": any(
            operation.operator == "aten::_scaled_dot_product_flash_attention.default"
            for operation in capsule.certificate.source_audit_operations
        ),
        "validation_median_ms": statistics.median(validation_ns) / 1e6,
        "execution_median_ms": statistics.median(execution_ns) / 1e6,
        "output_snapshot_median_ms": statistics.median(output_ns) / 1e6,
    })
    return result


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("H-GSC2 requires CUDA")
    device = torch.device("cuda:0")
    report = {
        "status": "H_GSC2_CONFIRMATORY_ENGINEERING_GATE",
        "protocol_commit": "311aabe",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device),
        "warmups": WARMUPS,
        "paired_order": "alternating native-first / fast-first",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "word_lm": _word_lm(device),
        "distilgpt2": _distilgpt2(device),
    }
    report["overall_pass"] = bool(
        report["word_lm"]["passes_ratio_of_medians"]
        and report["distilgpt2"]["passes_ratio_of_medians"]
    )
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
