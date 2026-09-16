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
from dormancy.workload import Workload

WORK_FOR_SURVIVAL = Workload(sessions=1, turns=3, think_seconds=0.0,
                             prompt_tokens=4, generated_tokens=1,
                             suffix_tokens=1, model="stub", revision="0" * 40)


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


# --- C' must be able to report state survival at all -------------------------

def test_the_arm_falls_back_to_the_servers_own_kv_report(monkeypatch):
    """Arm C' never signals, so it has no resume answer to reduce.

    Before this, state_survival for C' was always None -- the harness was right
    to refuse to guess, but the consequence was that the arm built to answer
    "Djinn is told when sessions go idle" could not report the one metric the
    comparison turns on. The server always knew what it did with the session's
    state; it simply never said so on an ordinary execution.
    """
    from dormancy.arm_djinn import DjinnArm

    class _Endpoint:
        def __init__(self):
            self._last_kv_action = None
            # One per execute() call, and turn 0 consumes the first.
            self._answers = ["already_resident", "restored", "no_kv_state"]

        def start(self, work):
            return object(), [1]

        def execute(self, model, handle, prompt_ids, generated_tokens):
            self._last_kv_action = self._answers.pop(0)
            return [7]

    arm = DjinnArm(declare=False, endpoint=_Endpoint())      # arm C'
    arm.setup(WORK_FOR_SURVIVAL)
    handle = arm.open_session(0)

    arm.turn(handle, 0, [1, 2, 3])                            # turn 0: nothing to reuse
    kept = arm.turn(handle, 1, [1, 2, 3, 7])
    assert kept.reused_state is True, (
        "C' reported no survival answer even though the server said 'restored'")
    lost = arm.turn(handle, 2, [1, 2, 3, 7, 8])
    assert lost.reused_state is False, "a lost session must read as lost, not unknown"


def test_turn_zero_still_has_no_survival_answer(monkeypatch):
    """Turn 0 has nothing to resume; claiming otherwise flatters every arm."""
    from dormancy.arm_djinn import DjinnArm

    class _Endpoint:
        _last_kv_action = "already_resident"

        def start(self, work):
            return object(), [1]

        def execute(self, *a, **k):
            return [7]

    arm = DjinnArm(declare=False, endpoint=_Endpoint())
    arm.setup(WORK_FOR_SURVIVAL)
    handle = arm.open_session(0)
    assert arm.turn(handle, 0, [1, 2]).reused_state is None
