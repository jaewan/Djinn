"""Every hint the dormancy arms send must survive the serializer's allowlist.

`extras` in `deserialize_execute_request` is an explicit allowlist, and its own
comments record two occasions when a key absent from it was dropped silently:
activation directives that reached the worker as none at all, and a logits
reduction the worker ignored while returning the full sequence. It then
happened a third time -- `session_prompt="full"` was declared by the arm,
dropped here, and the server reconciled in delta mode, so the explicit mismatch
refusal and the history-recovery path were both unreachable in the live system
while every unit test passed.

A per-key test would have to be remembered for each new hint, which is exactly
what failed three times. This derives the keys from the arm instead, so adding
a hint to a client without adding it to the allowlist fails here.
"""

import inspect
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "OSDI_Evaluation"
                       / "resubmission_replay"))

from djinn.core.model_execution_serializer import ModelExecutionSerializer


def _allowlisted_keys():
    """Keys `deserialize_execute_request` is willing to carry to the worker."""
    source = inspect.getsource(ModelExecutionSerializer.deserialize_execute_request)
    body = source[source.index("extras = {"):]
    body = body[:body.index("}")]
    return set(re.findall(r"'([A-Za-z0-9_]+)':", body))


def _arm_hint_keys():
    """Hints the Djinn dormancy arm actually sends, read from the arm itself."""
    from dormancy.arm_djinn import _LiveDjinn

    source = inspect.getsource(_LiveDjinn.execute)
    block = source[source.index("hints = {"):]
    block = block[:block.index("}")]
    return set(re.findall(r'"([A-Za-z0-9_]+)":', block))


#: Hints consumed by the client or the coordinator before the wire, so their
#: absence from the server allowlist is correct rather than a dropped key.
CLIENT_SIDE = {
    "use_generate", "max_new_tokens", "do_sample", "stop_on_eos",
    "generation_response", "temperature", "top_k", "top_p", "num_beams",
    "eos_token_id", "pad_token_id", "generation_projection",
}


def test_every_arm_hint_survives_the_allowlist():
    missing = _arm_hint_keys() - _allowlisted_keys() - CLIENT_SIDE
    assert not missing, (
        f"the arm sends {sorted(missing)} but the serializer's extras allowlist "
        "does not name them, so the worker will never see them -- the failure "
        "mode is silent: the request succeeds and the feature is simply absent")


def test_session_prompt_specifically_is_carried():
    """The third instance, pinned by name as well as by the rule above."""
    assert "session_prompt" in _allowlisted_keys()


def test_the_derivation_is_not_vacuous():
    """If either side stops being readable this test must fail, not pass."""
    allow, arm = _allowlisted_keys(), _arm_hint_keys()
    assert len(allow) > 8, f"allowlist parse looks wrong: {sorted(allow)}"
    assert {"session_id", "execution_phase"} <= arm, (
        f"arm hint parse looks wrong: {sorted(arm)}")
    assert {"session_id", "execution_phase"} <= allow
