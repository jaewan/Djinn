"""CPU mutation controls for the actual R9-T observation reducers."""
import copy

import pytest
import torch

from contract_checks import IMAGE_BYTES, VOCAB_SIZE, generation_checks, teardown_checks


@pytest.mark.parametrize("count", [1, 80])
def test_teardown_accepts_selected_complete_observations(count):
    observed = {"count": count, "bytes": count * IMAGE_BYTES,
                "all_pinned": True, "endpoint_contents": True}
    checks = teardown_checks(observed, count)
    assert checks and all(type(value) is bool for value in checks.values())
    assert all(checks.values())


@pytest.mark.parametrize("field,value", [
    ("count", 1), ("count", True), ("bytes", IMAGE_BYTES),
    ("all_pinned", False), ("all_pinned", 1),
    ("endpoint_contents", False), ("endpoint_contents", "true"),
])
def test_teardown_rejects_wrong_footprint_or_content_observation(field, value):
    observed = {"count": 80, "bytes": 80 * IMAGE_BYTES,
                "all_pinned": True, "endpoint_contents": True}
    observed[field] = value
    assert not all(teardown_checks(observed, 80).values())


@pytest.mark.parametrize("expected", [0, -1, True, "80", None])
def test_teardown_cannot_pass_an_empty_or_malformed_expected_footprint(expected):
    assert not all(teardown_checks({}, expected).values())


@pytest.fixture
def generated():
    first = torch.zeros(1, 1, VOCAB_SIZE, dtype=torch.float32)
    second = torch.zeros_like(first)
    first[0, 0, 7] = 2.0
    second[0, 0, 11] = 3.0
    row = {
        "generated_ids": [7, 11], "full_prompt_ids": [2, 3, 4],
        "pending_suffix": [11], "cached_generated_tokens": 1,
        "cache_length": 4, "returned_shape": [1, 1, VOCAB_SIZE],
        "stop_reason": "max_new_tokens",
    }
    return row, [first, second], second.clone()


def test_generation_accepts_complete_g2_contract(generated):
    checks = generation_checks(*generated)
    assert checks and all(type(value) is bool for value in checks.values())
    assert all(checks.values())


@pytest.mark.parametrize("field,value", [
    ("pending_suffix", []), ("pending_suffix", [11, 11]),
    ("pending_suffix", [7]), ("pending_suffix", None),
    ("generated_ids", [7]), ("generated_ids", [7, 11, 13]),
    ("generated_ids", [True, 11]), ("generated_ids", [7, 12]),
    ("generated_ids", [7, VOCAB_SIZE]),
    ("full_prompt_ids", []), ("full_prompt_ids", [True, 3, 4]),
    ("cached_generated_tokens", 0), ("cached_generated_tokens", True),
    ("cache_length", 3), ("returned_shape", [1, VOCAB_SIZE]),
    ("returned_shape", [True, 1, VOCAB_SIZE]),
    ("stop_reason", "eos"),
])
def test_generation_rejects_response_mutations(generated, field, value):
    row, steps, final = generated
    changed = copy.deepcopy(row)
    changed[field] = value
    assert not all(generation_checks(changed, steps, final).values())


def test_generation_rejects_omitted_pending(generated):
    row, steps, final = generated
    del row["pending_suffix"]
    assert not generation_checks(row, steps, final)["pending_suffix"]


@pytest.mark.parametrize("selection", [[], [0], [0, 1, 1]])
def test_generation_rejects_empty_missing_or_duplicated_step_vectors(generated, selection):
    row, steps, final = generated
    supplied = [steps[index] for index in selection]
    checks = generation_checks(row, supplied, final)
    assert not checks["step_tensor_count"]
    assert not checks["step_argmax_ids"]
    assert not all(checks.values())


def test_generation_rejects_same_elements_in_wrong_tensor_shape(generated):
    row, steps, final = generated
    checks = generation_checks(row, [steps[0].reshape(1, VOCAB_SIZE), steps[1]],
                               final.reshape(1, VOCAB_SIZE))
    assert not checks["step_vectors"]
    assert not checks["returned_shape"]


@pytest.mark.parametrize("target,value", [("step", float("nan")), ("final", float("inf"))])
def test_generation_rejects_nonfinite_observed_contents(generated, target, value):
    row, steps, final = generated
    (steps[0] if target == "step" else final)[0, 0, 0] = value
    assert not all(generation_checks(row, steps, final).values())


def test_generation_rejects_finite_final_payload_corruption(generated):
    row, steps, final = generated
    final[0, 0, 100] = 0.5  # Shape, finiteness and winning ID still agree.
    checks = generation_checks(row, steps, final)
    assert checks["final_vector"] and checks["step_argmax_ids"]
    assert not checks["final_matches_last_step"]


def test_generation_does_not_accept_missing_objects():
    assert not any(generation_checks(None, None, None).values())
