"""Opt-in reductions of the response payload.

The request-path profile (``ASPLOS_PROFILE_FINDINGS.md``) found the warm path is
response-serialization-bound: the worker returns full-sequence logits, so a
512-token prompt ships ``[1, 512, 50257]`` fp32 -- 51 MB per request at roughly
100 MB/s effective over loopback, which is most of the measured 448 ms. An
application that only samples the next token needs one of those 512 rows.

This is the application-facing opt-in::

    with djinn.last_token_logits():
        outputs = model(input_ids)
        next_id = outputs.logits[:, -1, :].argmax(-1)

``logits[:, -1, :]`` is the same value whether the tensor has one row or 512, so
the idiomatic access pattern is unchanged. Indexing a *non-last* position raises
``IndexError`` rather than reading the wrong row, because the reduced tensor keeps
its sequence dimension at length 1.

Why opt-in and scoped rather than a global default: the reduction is lossy, and
several oracles in this repository compare full-sequence logits against fully
resident references. Silently returning fewer rows under the same ``logits`` field
name is exactly the class of degradation that has repeatedly cost this project
debugging time, so the default is unchanged and the request carries the contract
explicitly.

The contract is **verified on return**, in both directions -- a request that asked
for a reduction and did not get one, or got one without asking, raises rather than
handing back a payload whose meaning is not what the caller believes. Without that
check a stale or partially deployed worker would silently invalidate both the perf
claim and any correctness comparison built on it.

Scope: logits returned by **model invocation** only. This is deliberately not a
general projection or slicing facility; it exists because one specific reduction
dominates one specific measurement.

In particular it does not touch ``LazyTensor.materialize()``. A captured tensor
program has no logits and no sequence dimension to reduce, so a subgraph
materialization inside this context is unaffected -- which matters because a decode
loop may legitimately materialize a small tensor while sampling. The reduction is
also scoped, never latched: a forward after the context returns the full sequence
again, and ``scripts/asplos_last_token_logits.py`` checks that end to end, since a
sticky reduction would quietly shorten every later response and invalidate the
oracles that compare full sequences.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Optional

from ...errors import DjinnError

logger = logging.getLogger(__name__)

# Metadata key carrying the requested contract, and the descriptor key by which
# the worker reports what it actually did.
CONTRACT_HINT_KEY = "logits_reduction"
DESCRIPTOR_REDUCTION_KEY = "payload_reduction"
DESCRIPTOR_ORIGINAL_LENGTH_KEY = "original_sequence_length"

REDUCTION_LAST_TOKEN = "last_token"
REDUCTION_FULL = "full"


class ResponseContractError(DjinnError):
    """The worker's response did not match the contract the client requested."""


class _State(threading.local):
    """Per-thread, so one thread's decode loop cannot reduce another's forward."""

    def __init__(self) -> None:
        self.depth = 0


_state = _State()


@contextmanager
def last_token_logits() -> Iterator[None]:
    """Ask the worker to return only the final position's logits.

    Inside this context, ``outputs.logits`` has shape ``(batch, 1, vocab)`` instead
    of ``(batch, sequence, vocab)``. The values are identical to the last row of the
    unreduced result: the worker slices, it does not recompute, so this changes
    what is transferred and nothing about what was computed.

    Nesting is allowed and idempotent -- an inner context does not deepen the
    reduction, it just keeps it in force.

    Raises:
        ResponseContractError: on return, if the worker did not confirm the
            reduction. A silently unreduced response would invalidate any
            measurement taken through this context.
    """
    _state.depth += 1
    try:
        yield
    finally:
        _state.depth -= 1


def requested_reduction() -> Optional[str]:
    """The reduction to request for a forward starting now, or None."""
    return REDUCTION_LAST_TOKEN if _state.depth > 0 else None


def verify_response(metrics: Any, requested: Optional[str]) -> None:
    """Check the worker did what was asked, in both directions.

    Args:
        metrics: The response metrics, carrying ``output_descriptor``.
        requested: What this call asked for, from :func:`requested_reduction`.

    Raises:
        ResponseContractError: if the honoured reduction differs from the request.

    A worker that predates this contract reports no reduction at all. That is
    indistinguishable from "asked and ignored", and both are failures when a
    reduction was requested, so both raise.
    """
    descriptor: Mapping[str, Any] = {}
    if isinstance(metrics, Mapping):
        candidate = metrics.get("output_descriptor")
        if isinstance(candidate, Mapping):
            descriptor = candidate

    honoured = descriptor.get(DESCRIPTOR_REDUCTION_KEY)
    # Absent means unreduced: older workers say nothing, and there is no reduction
    # to report on the ordinary path.
    if honoured is None:
        honoured = REDUCTION_FULL
    wanted = requested or REDUCTION_FULL

    if honoured == wanted:
        return

    if wanted == REDUCTION_LAST_TOKEN:
        raise ResponseContractError(
            "djinn.last_token_logits() was requested but the worker returned "
            f"{honoured!r} logits. The payload is the full sequence, so any "
            "measurement or comparison taken through this context would be wrong. "
            "Check that the worker supports the logits_reduction contract."
        )
    raise ResponseContractError(
        f"the worker reduced the response to {honoured!r} logits without being "
        "asked. Application code outside djinn.last_token_logits() expects the "
        "full sequence, so this would silently change what outputs.logits means."
    )


def describe_active_contract() -> dict:
    """Diagnostics: what a forward starting now would request."""
    return {"logits_reduction": requested_reduction() or REDUCTION_FULL}
