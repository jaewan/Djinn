"""The opt-in last-token-logits response contract.

The request-path profile found the warm path response-serialization-bound: a
512-token prompt returns ``[1, 512, 50257]`` fp32, 51 MB, which is most of the
measured 448 ms. A client sampling the next token needs one of those rows.

Reducing the payload under the same ``logits`` field name is exactly the kind of
change that silently invalidates comparisons, so these tests pin three things: it
happens only when asked, the worker reports what it did, and the client refuses a
response that does not match what it requested -- in *both* directions.

The end-to-end measurement against the production worker is
``scripts/asplos_last_token_logits.py``.
"""

import pytest
import torch

import djinn
from djinn.frontend.core.response_contract import (
    CONTRACT_HINT_KEY,
    REDUCTION_FULL,
    REDUCTION_LAST_TOKEN,
    ResponseContractError,
    describe_active_contract,
    requested_reduction,
    verify_response,
)
from djinn.server.server import DjinnServer


def _descriptor(**kwargs):
    return {"output_descriptor": dict(kwargs)}


# --- client-side scoping ---------------------------------------------------


def test_no_reduction_is_requested_by_default():
    """The default must be unchanged: several oracles compare full logits."""
    assert requested_reduction() is None
    assert describe_active_contract() == {"logits_reduction": REDUCTION_FULL}


def test_the_context_requests_the_reduction_and_restores_on_exit():
    with djinn.last_token_logits():
        assert requested_reduction() == REDUCTION_LAST_TOKEN
    assert requested_reduction() is None


def test_nesting_is_idempotent_and_unwinds_correctly():
    """An inner context keeps the reduction in force without deepening it."""
    with djinn.last_token_logits():
        with djinn.last_token_logits():
            assert requested_reduction() == REDUCTION_LAST_TOKEN
        assert requested_reduction() == REDUCTION_LAST_TOKEN
    assert requested_reduction() is None


def test_an_exception_does_not_leave_the_reduction_latched():
    with pytest.raises(RuntimeError):
        with djinn.last_token_logits():
            raise RuntimeError("boom")
    assert requested_reduction() is None


def test_the_reduction_does_not_leak_across_threads():
    """One thread's decode loop must not reduce another thread's forward."""
    import threading

    seen = {}

    def observer():
        seen["other"] = requested_reduction()

    with djinn.last_token_logits():
        thread = threading.Thread(target=observer)
        thread.start()
        thread.join()
    assert seen["other"] is None


# --- contract verification ------------------------------------------------


def test_a_matching_response_verifies():
    verify_response(_descriptor(payload_reduction="last_token"), REDUCTION_LAST_TOKEN)
    verify_response(_descriptor(payload_field="logits"), None)


def test_an_ignored_request_is_refused():
    """A worker that silently returns full logits would invalidate the measurement."""
    with pytest.raises(ResponseContractError, match="returned 'full' logits"):
        verify_response(_descriptor(payload_field="logits"), REDUCTION_LAST_TOKEN)


def test_a_worker_that_predates_the_contract_is_refused():
    """No descriptor at all is indistinguishable from "asked and ignored"."""
    with pytest.raises(ResponseContractError, match="Check that the worker supports"):
        verify_response({"duration_ms": 1.0}, REDUCTION_LAST_TOKEN)
    with pytest.raises(ResponseContractError):
        verify_response(None, REDUCTION_LAST_TOKEN)


def test_an_unrequested_reduction_is_refused():
    """The dangerous direction: fewer rows under the same field name."""
    with pytest.raises(ResponseContractError, match="without being asked"):
        verify_response(_descriptor(payload_reduction="last_token"), None)


def test_a_refused_reduction_reports_full_and_is_treated_as_ignored():
    """The worker declining is still a failure for a caller that asked."""
    metrics = _descriptor(
        payload_reduction="full", payload_reduction_refused="payload is not a logits tensor"
    )
    with pytest.raises(ResponseContractError):
        verify_response(metrics, REDUCTION_LAST_TOKEN)
    # ...and fine for a caller that did not.
    verify_response(metrics, None)


# --- worker-side reduction ------------------------------------------------


@pytest.fixture
def apply_reduction():
    """The worker's reduction, exercised without booting a server."""
    return DjinnServer._apply_logits_reduction.__get__(object(), object)


def test_the_reduction_keeps_the_last_row_exactly(apply_reduction):
    """It slices, so retained values must be bit-identical."""
    logits = torch.randn(2, 7, 11)
    payload, descriptor = apply_reduction(
        logits, {"payload_field": "logits"}, "last_token"
    )
    assert list(payload.shape) == [2, 1, 11]
    assert torch.equal(payload[:, 0, :], logits[:, -1, :])
    assert descriptor["payload_reduction"] == "last_token"
    assert descriptor["original_sequence_length"] == 7


def test_the_sequence_dimension_is_kept_so_indexing_still_works(apply_reduction):
    """``logits[:, -1, :]`` must mean the same thing either way."""
    logits = torch.randn(1, 5, 9)
    payload, _ = apply_reduction(logits, {"payload_field": "logits"}, "last_token")
    assert torch.equal(payload[:, -1, :], logits[:, -1, :])
    # And a non-last position raises rather than silently reading the wrong row.
    with pytest.raises(IndexError):
        payload[:, 3, :]


def test_nothing_happens_without_a_request(apply_reduction):
    logits = torch.randn(1, 4, 6)
    for reduction in (None, "", "full"):
        payload, descriptor = apply_reduction(
            logits, {"payload_field": "logits"}, reduction
        )
        assert payload is logits
        assert (descriptor or {}).get("payload_reduction") in (None, "full")


def test_a_non_logits_payload_is_refused_not_sliced(apply_reduction):
    """A generation response returns generated_ids; slicing it would corrupt it."""
    generated = torch.randint(0, 100, (1, 12))
    payload, descriptor = apply_reduction(
        generated, {"payload_field": "generated_ids"}, "last_token"
    )
    assert payload is generated
    assert descriptor["payload_reduction"] == "full"
    assert "not a logits tensor" in descriptor["payload_reduction_refused"]


def test_an_unknown_payload_shape_is_refused(apply_reduction):
    """Only (batch, sequence, vocab) has a meaningful last row."""
    flat = torch.randn(5, 7)
    payload, descriptor = apply_reduction(flat, {"payload_field": "logits"}, "last_token")
    assert payload is flat
    assert descriptor["payload_reduction"] == "full"
    assert "2 dimensions" in descriptor["payload_reduction_refused"]


def test_an_unsupported_reduction_name_is_refused(apply_reduction):
    payload, descriptor = apply_reduction(
        torch.randn(1, 3, 4), {"payload_field": "logits"}, "first_token"
    )
    assert list(payload.shape) == [1, 3, 4]
    assert descriptor["payload_reduction"] == "full"
    assert "unsupported" in descriptor["payload_reduction_refused"]


def test_the_refusal_is_visible_to_the_client_verifier(apply_reduction):
    """End to end within one process: a refusal must surface, not pass silently."""
    _, descriptor = apply_reduction(
        torch.randint(0, 9, (1, 4)), {"payload_field": "generated_ids"}, "last_token"
    )
    with pytest.raises(ResponseContractError):
        verify_response({"output_descriptor": descriptor}, REDUCTION_LAST_TOKEN)


def test_the_hint_key_matches_the_serializer_allowlist():
    """The extras dict is an allowlist; a key missing from it is dropped silently.

    That exact mismatch is how the first activation-patching run reached the worker
    with no directives at all, so it is pinned rather than trusted.
    """
    import inspect

    from djinn.core.model_execution_serializer import ModelExecutionSerializer

    source = inspect.getsource(ModelExecutionSerializer.deserialize_execute_request)
    assert f"'{CONTRACT_HINT_KEY}'" in source, (
        f"{CONTRACT_HINT_KEY} is not in the deserializer's extras allowlist, so the "
        "client's request would be silently dropped"
    )
