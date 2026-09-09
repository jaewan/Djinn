"""Explicit checks for the two bounded R9-T diagnostic contracts.

These validate supplied observations and tensors. They do not run a model,
observe physical pinning independently, or grant monitoring/numerical approval.
"""
from __future__ import annotations

import torch


IMAGE_BYTES = 469_819_392
VOCAB_SIZE = 152_064
RETURNED_SHAPE = [1, 1, VOCAB_SIZE]


def teardown_checks(observed, expected_count):
    """Require the selected nonempty footprint and literal success booleans."""
    data = observed if type(observed) is dict else {}
    valid_expected = type(expected_count) is int and expected_count > 0
    return {
        "expected_count_valid": valid_expected,
        "image_count": valid_expected and type(data.get("count")) is int
        and data["count"] == expected_count,
        "image_bytes": valid_expected and type(data.get("bytes")) is int
        and data["bytes"] == expected_count * IMAGE_BYTES,
        "all_pinned": data.get("all_pinned") is True,
        "endpoint_contents": data.get("endpoint_contents") is True,
    }


def _token_ids(value, length=None):
    return (
        type(value) is list
        and bool(value)
        and (length is None or len(value) == length)
        and all(type(token) is int and 0 <= token < VOCAB_SIZE for token in value)
    )


def _vocabulary_vector(tensor):
    """The pinned Qwen forward returns finite, dense FP32 vocabulary rows."""
    if not (
        torch.is_tensor(tensor)
        and tensor.layout == torch.strided
        and list(tensor.shape) == RETURNED_SHAPE
        and tensor.dtype == torch.float32
    ):
        return False
    try:
        return bool(torch.isfinite(tensor).all())
    except (RuntimeError, NotImplementedError):
        return False


def generation_checks(row, step_tensors, final_tensor):
    """Validate fixed G=2, greedy, no-EOS-stop output and observed vectors.

This checks each sampled ID against its actual stored step vector and the final
payload against the last observed step. Independent cached-native equality and
FP32 score lineage remain separate obligations.
"""
    data = row if type(row) is dict else {}
    ids = data.get("generated_ids")
    prompt = data.get("full_prompt_ids")
    ids_valid = _token_ids(ids, 2)
    prompt_valid = _token_ids(prompt)
    pending_valid = _token_ids(data.get("pending_suffix"), 1)
    steps_present = type(step_tensors) in (list, tuple) and len(step_tensors) == 2
    steps_valid = steps_present and all(_vocabulary_vector(t) for t in step_tensors)
    final_valid = _vocabulary_vector(final_tensor)
    shape = data.get("returned_shape")
    recorded_shape_valid = (
        type(shape) is list
        and len(shape) == 3
        and all(type(dimension) is int for dimension in shape)
        and shape == RETURNED_SHAPE
    )
    return {
        "generated_ids": ids_valid,
        "full_prompt_ids": prompt_valid,
        "pending_suffix": ids_valid and pending_valid and data["pending_suffix"] == ids[-1:],
        "cached_generated_tokens": type(data.get("cached_generated_tokens")) is int
        and data["cached_generated_tokens"] == 1,
        "cache_length": prompt_valid and type(data.get("cache_length")) is int
        and data["cache_length"] == len(prompt) + 1,
        "returned_shape": recorded_shape_valid and final_valid,
        "step_tensor_count": steps_present,
        "step_vectors": steps_valid,
        "final_vector": final_valid,
        "step_argmax_ids": ids_valid and steps_valid
        and all(int(vector.argmax()) == token for vector, token in zip(step_tensors, ids)),
        "final_matches_last_step": final_valid and steps_valid
        and torch.equal(final_tensor, step_tensors[-1]),
        "stop_reason": data.get("stop_reason") == "max_new_tokens",
    }
