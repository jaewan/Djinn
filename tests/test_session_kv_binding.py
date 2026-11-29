from types import SimpleNamespace

import torch

from djinn.server.server import _bind_session_kv


def _presents_without_copy(bound_cache, legacy):
    """A legacy session tuple is presented as-is, or wrapped (no copy) in a
    request-private DynamicCache carrying the append update."""
    if bound_cache is legacy:
        return True
    from transformers.cache_utils import DynamicCache
    return (type(bound_cache) is DynamicCache and len(bound_cache.key_cache) == len(legacy)
            and all(bound_cache.key_cache[i] is pair[0] and bound_cache.value_cache[i] is pair[1]
                    for i, pair in enumerate(legacy)))



def session(**overrides):
    values = {
        "session_id": "session-a",
        "kv_cache": None,
        "is_swapped": False,
        "step_count": 1,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_multi_token_prefill_continuation_receives_authoritative_kv():
    cache = ((torch.zeros(1, 1, 3, 2), torch.zeros(1, 1, 3, 2)),)
    original = {"input_ids": "four tool tokens"}
    bound, error = _bind_session_kv(
        original,
        session(kv_cache=cache, step_count=3),
        restore_attempted=False,
    )
    assert error is None
    assert bound is not original
    assert bound["input_ids"] == original["input_ids"]
    assert _presents_without_copy(bound["past_key_values"], cache)


def test_fresh_prefill_without_history_does_not_invent_kv():
    original = {"input_ids": "initial prompt"}
    bound, error = _bind_session_kv(
        original, session(), restore_attempted=False
    )
    assert error is None
    assert bound is original
    assert "past_key_values" not in bound


def test_missing_continuation_kv_fails_closed():
    bound, error = _bind_session_kv(
        {"input_ids": "continuation"},
        session(step_count=2),
        restore_attempted=False,
    )
    assert bound is None
    assert error["code"] == "SESSION_STATE_LOST"
    assert error["reason"] == "kv_cache_missing_for_continuation"


def test_missing_restored_kv_fails_closed_even_without_step_history():
    bound, error = _bind_session_kv(
        {"input_ids": "continuation"},
        session(step_count=1),
        restore_attempted=True,
    )
    assert bound is None
    assert error["code"] == "SESSION_STATE_LOST"
