"""What the Djinn arm tells the worker, and why it is allowed to.

The arm hard-coded `--registration-attention eager`. Eager materialises the
full [heads, queries, keys] score matrix per layer, so at the 4k contexts this
experiment runs it costs both time and several GB of transient buffers that a
fused kernel never allocates -- and those buffers are what the worker's
admission estimator observes as the cost of a prefill, which is how an arm
option ended up deciding the measured capacity.

Eager is required by exactly one component, the hook-based continuation
executor. These controls pin that the arm can be configured, that it defaults
to the fused kernel, and -- the load-bearing part -- that the request shape
this arm sends can never reach the component that needs eager.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dormancy.arm_djinn import DjinnArm, _LiveDjinn, ArmFailure
from dormancy.cell import build_arm


def test_the_arm_defaults_to_the_fused_kernel():
    assert DjinnArm().attention == "sdpa"
    assert build_arm({"arm": "djinn_declared"}).attention == "sdpa"


def test_a_plan_may_still_ask_for_eager():
    """Comparability with earlier runs must stay reachable, and recorded."""
    assert build_arm({"arm": "djinn_declared", "attention": "eager"}).attention == "eager"


def test_an_unsupported_kernel_is_refused_before_a_worker_starts():
    with pytest.raises(ArmFailure):
        _LiveDjinn(attention="flash_attention_2")


def test_the_worker_command_carries_the_configured_kernel():
    import inspect

    source = inspect.getsource(_LiveDjinn)
    assert '"--registration-attention", self.attention,' in source, (
        "the worker command no longer passes the arm's configured attention")
    assert '"--registration-attention", "eager"' not in source, (
        "the kernel is hard-coded again")


def test_the_arm_request_shape_cannot_reach_the_eager_only_executor():
    """The reason sdpa is safe here, asserted rather than argued.

    `_execute_model_impl` routes to the continuation executor only for a
    request carrying `_continuation`, and that route refuses outright when the
    phase is prefill/decode or `use_generate` is set. This arm sends both on
    every turn, so the eager-only adapter is unreachable for it.
    """
    import inspect
    import djinn.server.server as server_module

    source = inspect.getsource(server_module.DjinnServer._execute_model_impl)
    gate = source[source.index("elif continuation is not None:"):]
    gate = gate[:gate.index("inputs = dict(inputs)")]
    for refusal in ("phase_alias in decode_phases.union(prefill_phases)",
                    "request.get('use_generate')",
                    "raise ContinuationError"):
        assert refusal in gate, (
            f"the continuation route no longer refuses on {refusal!r}; an arm "
            "sending generation requests could now reach the eager-only adapter")

    hints = inspect.getsource(_LiveDjinn.execute)
    assert '"use_generate": True' in hints and '"execution_phase": "llm_prefill"' in hints, (
        "the arm no longer sends the request shape this argument rests on")


def test_the_arm_declares_that_it_restates_the_whole_conversation():
    """The hint that lets the server reconcile rather than re-prefill.

    This arm sends the full conversation every turn. Without the declaration
    the server treats the restated prompt as new tokens and appends it behind
    the cache it already holds, so each turn re-prefills a context that grows
    twice as fast as the conversation -- and reusing state costs more than
    recomputing it, which is the opposite of what the experiment measures.
    """
    import inspect

    hints = inspect.getsource(_LiveDjinn.execute)
    assert '"session_prompt": "full"' in hints, (
        "the arm no longer tells the server that its prompt restates the "
        "session's history")
