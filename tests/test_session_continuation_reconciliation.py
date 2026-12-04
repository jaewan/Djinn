"""A continuation is reconciled against the history its session actually holds.

The defect these controls exist for: a client that restates the whole
conversation each turn -- the natural shape, and what the dormancy arm and every
OpenAI-style client send -- had its full prompt bound alongside the session's
existing KV. transformers places new tokens AFTER the cached ones, so the model
saw `[prompt, reply, prompt, reply, suffix]`: every turn cost a fresh full
prefill over a context that grew twice as fast as the conversation, and the
tokens it produced were answers to a doubled prompt. Both symptoms were silent.
The session knows exactly which tokens its cache covers, so the reconciliation
is exact -- no hashing, no block matching, no heuristics.
"""

import logging
from types import SimpleNamespace

import pytest
import torch

import djinn.server.server as server_module
from djinn.server.multi_tenant.kv_session_manager import kv_seq_length


def _presents_without_copy(bound_cache, legacy):
    """A legacy session tuple is presented as-is, or wrapped (no copy) in a
    request-private DynamicCache carrying the append update."""
    if bound_cache is legacy:
        return True
    from transformers.cache_utils import DynamicCache
    return (type(bound_cache) is DynamicCache and len(bound_cache.key_cache) == len(legacy)
            and all(bound_cache.key_cache[i] is pair[0] and bound_cache.value_cache[i] is pair[1]
                    for i, pair in enumerate(legacy)))



def _cache(seq_len, layers=2):
    """A legacy-format KV cache covering ``seq_len`` tokens."""
    return tuple((torch.zeros(1, 2, seq_len, 4), torch.zeros(1, 2, seq_len, 4))
                 for _ in range(layers))


def _session(history, *, cache_len=None, session_id="dormancy-000"):
    """A session whose cache covers exactly ``history`` unless told otherwise."""
    ids = None if history is None else torch.tensor(history, dtype=torch.long)
    length = cache_len if cache_len is not None else (0 if ids is None else int(ids.numel()))
    return SimpleNamespace(
        session_id=session_id,
        kv_cache=_cache(length),
        token_ids=ids,
        is_swapped=False,
        had_authoritative_kv=True,
        step_count=2,
    )


def _bind(inputs, session, *, prompt_mode="delta", restore_attempted=False):
    return server_module._bind_session_kv(
        inputs, session, restore_attempted=restore_attempted, prompt_mode=prompt_mode)


HISTORY = list(range(100, 140))          # 40 tokens the session already absorbed
NEW = [7, 8, 9]


def test_a_restated_prompt_is_trimmed_to_the_tokens_not_yet_cached():
    """The whole defect, in one assertion."""
    session = _session(HISTORY)
    inputs = {"input_ids": torch.tensor([HISTORY + NEW])}

    bound, error = _bind(inputs, session, prompt_mode="full")

    assert error is None
    assert bound["input_ids"].tolist() == [NEW], (
        "the already-cached prefix was fed to the model a second time")
    assert _presents_without_copy(bound["past_key_values"], session.kv_cache)
    assert bound["_djinn_trimmed_prefix"] == len(HISTORY)


def test_a_restated_prompt_is_trimmed_in_delta_mode_too_but_says_so(caplog):
    """An exact 40-token match is not a coincidence; trim, and be loud."""
    session = _session(HISTORY)
    inputs = {"input_ids": torch.tensor([HISTORY + NEW])}

    with caplog.at_level(logging.WARNING, logger="djinn.server.server"):
        bound, error = _bind(inputs, session, prompt_mode="delta")

    assert error is None
    assert bound["input_ids"].tolist() == [NEW]
    assert any("restates" in record.message or "restate" in record.getMessage()
               for record in caplog.records), (
        f"a silently trimmed resend teaches the client nothing: {caplog.text!r}")


def test_a_genuine_delta_is_passed_through_untouched():
    session = _session(HISTORY)
    inputs = {"input_ids": torch.tensor([NEW])}

    bound, error = _bind(inputs, session, prompt_mode="delta")

    assert error is None
    assert bound["input_ids"].tolist() == [NEW]
    assert "_djinn_trimmed_prefix" not in bound


def test_a_prompt_that_diverges_from_the_history_is_refused_in_full_mode():
    """Computing on a mismatched context is worse than failing the request."""
    session = _session(HISTORY)
    divergent = HISTORY[:20] + [999] + HISTORY[21:] + NEW
    inputs = {"input_ids": torch.tensor([divergent])}

    bound, error = _bind(inputs, session, prompt_mode="full")

    assert bound is None
    assert error["code"] == "SESSION_STATE_MISMATCH"
    assert "dormancy-000"[:12] in error["message"]


def test_a_divergent_prompt_in_delta_mode_keeps_the_legacy_behaviour():
    """Delta mode promises nothing about the prefix, so it may not refuse."""
    session = _session(HISTORY)
    inputs = {"input_ids": torch.tensor([[555, 556]])}

    bound, error = _bind(inputs, session, prompt_mode="delta")

    assert error is None
    assert bound["input_ids"].tolist() == [[555, 556]]


def test_a_history_that_disagrees_with_its_cache_is_refused():
    """Trimming against a length the cache does not have would corrupt state."""
    session = _session(HISTORY, cache_len=len(HISTORY) - 5)
    inputs = {"input_ids": torch.tensor([HISTORY + NEW])}

    bound, error = _bind(inputs, session, prompt_mode="full")

    assert bound is None
    assert error["code"] == "SESSION_STATE_INCONSISTENT"
    assert kv_seq_length(session.kv_cache) == len(HISTORY) - 5


def test_an_unknown_history_degrades_instead_of_guessing_in_delta_mode(caplog):
    """``token_ids is None`` means unknown, never empty.

    In delta mode there is nothing to reconcile against and nothing the client
    has claimed, so the only honest answer is to leave the request alone.
    """
    session = _session(None, cache_len=40)
    inputs = {"input_ids": torch.tensor([HISTORY + NEW])}

    with caplog.at_level(logging.WARNING, logger="djinn.server.server"):
        bound, error = _bind(inputs, session, prompt_mode="delta")

    assert error is None, "an unknown history is not an error, only unreconcilable"
    assert bound["input_ids"].tolist() == [HISTORY + NEW], "nothing may be trimmed"
    assert "_djinn_trimmed_prefix" not in bound
    assert caplog.records, "silently declining to reconcile hides a real regression"


def test_a_lost_history_is_recovered_from_a_declared_full_prompt(caplog):
    """One missed update must not disable reconciliation for the session's life.

    A single `update_kv` that could not compose the history clears it, and
    without recovery every later turn silently returns to the doubled-context
    defect behind nothing but a warning. Under `session_prompt="full"` the
    client has asserted its prompt IS the whole conversation, and the cache
    knows its own length -- which is enough to resume.

    This is the one place the reconciliation trusts a claim instead of
    verifying it, so the control states that plainly: it is confined to the
    declared mode, it is logged, and it is never worse than the alternative,
    because a false claim means the cached prefix belonged to another
    conversation either way.
    """
    session = _session(None, cache_len=len(HISTORY))
    inputs = {"input_ids": torch.tensor([HISTORY + NEW])}

    with caplog.at_level(logging.WARNING, logger="djinn.server.server"):
        bound, error = _bind(inputs, session, prompt_mode="full")

    assert error is None
    assert bound["input_ids"].tolist() == [NEW], "the session did not resume"
    assert bound["_djinn_trimmed_prefix"] == len(HISTORY)
    assert any("lost its token history" in r.getMessage() for r in caplog.records), (
        f"trusting a declaration must be announced: {caplog.text!r}")


def test_recovery_declines_when_the_cache_cannot_say_how_long_it_is():
    """No length, no recovery: there would be nothing to trim by."""
    session = SimpleNamespace(session_id="s", kv_cache=object(), token_ids=None,
                              is_swapped=False, had_authoritative_kv=True,
                              step_count=2)
    # Reconciliation and cache lending have separate contracts. An opaque
    # cache may have no recoverable history, but execution must now refuse its
    # unknown mutation semantics instead of lending it to a model.
    bound, error = server_module._reconcile_continuation_prompt(
        {"input_ids": torch.tensor([HISTORY + NEW])}, session, session.kv_cache,
        "full")

    assert error is None
    assert bound["input_ids"].tolist() == [HISTORY + NEW]
    assert "_djinn_trimmed_prefix" not in bound


def test_recovery_declines_when_the_prompt_is_not_longer_than_the_cache():
    """A prompt no longer than the cache cannot be that cache plus new tokens."""
    session = _session(None, cache_len=len(HISTORY) + len(NEW))
    bound, error = _bind({"input_ids": torch.tensor([HISTORY + NEW])},
                         session, prompt_mode="full")

    assert error is None
    assert bound["input_ids"].tolist() == [HISTORY + NEW]
    assert "_djinn_trimmed_prefix" not in bound


def test_a_resend_with_no_new_tokens_is_refused_rather_than_run_empty():
    """Trimming everything would hand the model a zero-length sequence."""
    session = _session(HISTORY)
    inputs = {"input_ids": torch.tensor([HISTORY])}

    bound, error = _bind(inputs, session, prompt_mode="full")

    assert bound is None
    assert error["code"] == "CONTINUATION_EMPTY"


def test_reconciliation_does_not_disturb_the_first_forward():
    """A session with no cache yet is not a continuation at all."""
    session = SimpleNamespace(session_id="fresh", kv_cache=None, token_ids=None,
                              is_swapped=False, had_authoritative_kv=False,
                              step_count=0)
    inputs = {"input_ids": torch.tensor([HISTORY])}

    bound, error = _bind(inputs, session, prompt_mode="full")

    assert error is None
    assert bound["input_ids"].tolist() == [HISTORY]
    assert "past_key_values" not in bound


def test_batched_input_is_never_trimmed():
    """The generation contract is batch-1; a batch here means we cannot know."""
    session = _session(HISTORY)
    inputs = {"input_ids": torch.tensor([HISTORY + NEW, HISTORY + NEW])}

    bound, error = _bind(inputs, session, prompt_mode="full")

    assert error is None
    assert bound["input_ids"].shape[0] == 2
    assert "_djinn_trimmed_prefix" not in bound


@pytest.mark.asyncio
async def test_update_kv_records_the_history_it_was_given():
    """The other half: what the session remembers after absorbing tokens."""
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager

    manager = KVSessionManager()
    # The device move is not the subject and this suite never touches a GPU.
    manager._move_structure_to_device = lambda data, device: data
    session = await manager.get_or_create("s", 0)
    absorbed = torch.tensor([[1, 2, 3, 4]])

    await manager.update_kv("s", _cache(4), absorbed_token_ids=absorbed)
    assert session.token_ids.tolist() == [1, 2, 3, 4], "history not recorded"
    assert session.token_ids.dim() == 1, "history must be flat"

    await manager.update_kv("s", _cache(4))
    assert session.token_ids is None, (
        "a caller that could not compose the history must clear it, not keep a "
        "stale one -- a wrong history trims the wrong tokens")


# --- the other end: what the session records after absorbing tokens -----------

def _absorbed(session, inputs, result, cache):
    return server_module.DjinnServer._absorbed_token_ids(session, inputs, result, cache)


def test_the_recorded_history_counts_fed_tokens_not_restated_ones():
    """Compose from what the model was FED, after trimming, never the raw prompt.

    Counting the client's restated prompt would record a history twice as long
    as the cache, and the next turn would trim real tokens away.
    """
    session = _session(HISTORY)
    fed = torch.tensor([NEW])                     # post-trim: only the new tokens
    inputs = {"input_ids": fed, "past_key_values": session.kv_cache}
    generated = torch.tensor([[61, 62, 63]])
    result = {"generated_ids": generated}
    # The cache now covers history + fed + all but the last generated token.
    cache = _cache(len(HISTORY) + len(NEW) + 2)

    absorbed = _absorbed(session, inputs, result, cache)

    assert absorbed.tolist() == HISTORY + NEW + [61, 62], (
        "the last generated token is the client-owned pending suffix and was "
        "never fed back, so its KV does not exist")


def test_a_first_forward_records_just_its_own_prompt():
    session = SimpleNamespace(session_id="fresh", token_ids=None)
    inputs = {"input_ids": torch.tensor([HISTORY])}

    absorbed = _absorbed(session, inputs, {}, _cache(len(HISTORY)))

    assert absorbed.tolist() == HISTORY


def test_a_length_that_disagrees_with_the_cache_records_nothing():
    """An overcount would delete real tokens from the next turn; refuse to guess."""
    session = _session(HISTORY)
    inputs = {"input_ids": torch.tensor([NEW]), "past_key_values": session.kv_cache}

    assert _absorbed(session, inputs, {}, _cache(999)) is None


def test_continuing_an_unrecorded_history_records_nothing():
    session = SimpleNamespace(session_id="s", token_ids=None)
    inputs = {"input_ids": torch.tensor([NEW]), "past_key_values": _cache(40)}

    assert _absorbed(session, inputs, {}, _cache(43)) is None, (
        "a composition missing its own prefix must not be recorded as complete")


def test_batched_or_absent_input_records_nothing():
    session = _session(HISTORY)
    for inputs in ({"input_ids": torch.tensor([NEW, NEW])}, {}, {"input_ids": None}):
        assert _absorbed(session, inputs, {}, None) is None


# --- wiring ------------------------------------------------------------------

def test_the_prompt_mode_hint_reaches_the_bind(monkeypatch):
    server = server_module.DjinnServer.__new__(server_module.DjinnServer)
    for claimed, expected in (("full", "full"), ("DELTA", "delta"), (None, None)):
        request = {}
        server._normalize_qos_metadata(
            request, {"session_prompt": claimed} if claimed else {})
        assert request.get("_session_prompt") == expected

    with pytest.raises(ValueError):
        server._normalize_qos_metadata({}, {"session_prompt": "whatever"})


# --- end to end: the control that would have caught the original defect -------

@pytest.mark.asyncio
async def test_a_second_turn_feeds_the_model_only_its_new_tokens(monkeypatch):
    """Two real turns through the real `_execute_model_impl`.

    Every direct control above tests the reconciliation in isolation, and the
    defect this replaces lived precisely in the wiring: the pieces were each
    defensible and the composition re-prefilled the whole conversation every
    turn. So this drives the actual method twice against a stub model that
    records the sequence length it was handed, and fails if turn two sees the
    restated prompt rather than the tokens that are genuinely new.
    """
    import contextlib

    import djinn.server.model_cache_v23 as model_cache_module
    import djinn.server.hybrid_executor as executor_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    from tests.request_lifetime_harness import build_harness

    harness = build_harness(monkeypatch)
    # build_harness turns the V1 profile on; this control is about the ordinary
    # continuation path, which every profile shares.
    monkeypatch.setenv("DJINN_REQUEST_LIFETIME_V1", "0")
    server = harness.server
    server.capabilities = None
    server._estimate_vram_usage = lambda fingerprint, inputs: 0.01

    manager = kv_module.KVSessionManager()
    manager._move_structure_to_device = lambda data, device: data
    monkeypatch.setattr(kv_module, "_global_kv_session_manager", manager)
    monkeypatch.setattr(kv_module, "get_kv_session_manager", lambda: manager)
    monkeypatch.setattr(server_module, "get_kv_session_manager", lambda: manager,
                        raising=False)

    class _Cache:
        def get_model(self, fingerprint):
            return object()

        @contextlib.contextmanager
        def placement_lease(self, fingerprint, expected_model=None):
            yield

    monkeypatch.setattr(model_cache_module, "get_model_cache_v23", lambda: _Cache())
    monkeypatch.setattr(server_module, "get_model_cache_v23", lambda: _Cache(),
                        raising=False)

    seen = []

    class _Executor:
        async def execute_with_lazy_outputs(self, *, model, inputs, session_id,
                                            return_lazy, execution_phase):
            fed = int(inputs["input_ids"].shape[1])
            prior = inputs.get("past_key_values")
            covered = kv_seq_length(prior) or 0
            seen.append(fed)
            result = {"generated_ids": torch.tensor([[900, 901]]),
                      "past_key_values": _cache(covered + fed + 1)}
            return result, SimpleNamespace(memory_peak_mb=0.0, duration_ms=0.0)

    # The VMU stats block runs after the KV update and is not the subject.
    monkeypatch.setattr(server_module, "get_vmu",
                        lambda: SimpleNamespace(get_stats=lambda: {}), raising=False)
    monkeypatch.setattr(executor_module, "get_hybrid_executor", lambda: _Executor())
    monkeypatch.setattr(server_module, "get_hybrid_executor", lambda: _Executor(),
                        raising=False)

    prompt = list(range(200, 232))          # 32-token "conversation so far"
    try:
        first = await server._execute_model_impl({
            "session_id": "conv", "_session_id": "conv", "fingerprint": "fp",
            "inputs": {"input_ids": torch.tensor([prompt])},
            "_execution_phase": "llm_prefill", "_session_prompt": "full"})
        assert not (isinstance(first, dict) and first.get("status") == "error"), first

        assert seen, f"the model was never called; turn one returned {first!r}"
        assert "conv" in manager._sessions, (
            f"the request used a different session: {list(manager._sessions)}")
        session = manager._sessions["conv"]
        assert session.token_ids is not None, "turn one recorded no history"
        absorbed = session.token_ids.tolist()
        assert absorbed == prompt + [900], (
            "turn one's history must be its prompt plus the generated tokens "
            f"whose KV exists: {absorbed[-4:]}")

        # Turn two restates the whole conversation, exactly as the client does.
        restated = absorbed + [901] + [777, 778]
        second = await server._execute_model_impl({
            "session_id": "conv", "_session_id": "conv", "fingerprint": "fp",
            "inputs": {"input_ids": torch.tensor([restated])},
            "_execution_phase": "llm_prefill", "_session_prompt": "full"})
        assert not (isinstance(second, dict) and second.get("status") == "error"), second
    finally:
        harness.shutdown()

    assert seen[0] == len(prompt), f"turn one should prefill its whole prompt: {seen}"
    assert seen[1] == len(restated) - len(absorbed), (
        f"turn two re-prefilled the conversation instead of continuing it: fed "
        f"{seen[1]} tokens where only {len(restated) - len(absorbed)} are new")


# --- the inference must not fire where a match could be a coincidence ---------

def test_a_short_history_is_never_inferred_to_be_restated():
    """A one-token prompt equal to a one-token history is not a restatement.

    Found by a pre-existing suite rather than by this one: a session whose
    cache covered a single token, sent that same token as genuinely new, had
    it trimmed to nothing and the request refused. Over a long prefix an exact
    match is evidence; over a short one it is chance.
    """
    session = _session([1])
    inputs = {"input_ids": torch.tensor([[1]])}

    bound, error = _bind(inputs, session, prompt_mode="delta")

    assert error is None, f"a plausible coincidence was treated as proof: {error}"
    assert bound["input_ids"].tolist() == [[1]], "a real token was trimmed away"


def test_a_short_history_is_still_reconciled_when_the_client_declares_full():
    """Declaring "full" is a claim about the prompt, so no inference is needed."""
    session = _session([1, 2])
    bound, error = _bind({"input_ids": torch.tensor([[1, 2, 3]])},
                         session, prompt_mode="full")
    assert error is None and bound["input_ids"].tolist() == [[3]]

    bound, error = _bind({"input_ids": torch.tensor([[1, 2]])},
                         session, prompt_mode="full")
    assert bound is None and error["code"] == "CONTINUATION_EMPTY"


# --- what travels with the trimmed prompt ------------------------------------

def test_the_attention_mask_is_left_covering_the_whole_kv_length():
    """HuggingFace's mask covers `past + new`, so a full-prompt mask is correct.

    An earlier version of this function trimmed the mask to the new tokens,
    having written the convention down backwards. That raises inside the
    attention -- "size of tensor a (43) must match tensor b (3)" -- turning a
    request that was merely wrong into one that fails outright.
    """
    session = _session(HISTORY)
    total = len(HISTORY) + len(NEW)
    inputs = {"input_ids": torch.tensor([HISTORY + NEW]),
              "attention_mask": torch.ones(1, total, dtype=torch.long)}

    bound, error = _bind(inputs, session, prompt_mode="full")

    assert error is None
    assert bound["input_ids"].shape[1] == len(NEW)
    assert bound["attention_mask"].shape[1] == total, (
        "the mask must still describe the cached prefix plus the new tokens")


def test_position_ids_built_for_the_untrimmed_prompt_are_dropped():
    """They describe the fed tokens, so the model must derive them itself."""
    session = _session(HISTORY)
    total = len(HISTORY) + len(NEW)
    inputs = {"input_ids": torch.tensor([HISTORY + NEW]),
              "position_ids": torch.arange(total).unsqueeze(0),
              "cache_position": torch.arange(total)}

    bound, error = _bind(inputs, session, prompt_mode="full")

    assert error is None
    assert "position_ids" not in bound, (
        "stale position_ids are both the wrong length and the wrong values")
    assert "cache_position" not in bound


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_a_trimmed_continuation_reproduces_the_uncached_reference(attention):
    """The arithmetic, against a real model rather than an argument.

    Everything else here asserts what the reconciliation *does*. This asserts
    that what it does is correct: feeding the trimmed tail against the cached
    prefix must produce the same logits as feeding the whole prompt with no
    cache at all -- and that the old behaviour, appending the restated prompt
    behind the cache, does not.
    """
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(20260916)
    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=4, max_position_embeddings=256,
                         attn_implementation=attention)
    model = LlamaForCausalLM(config).eval()

    prompt = torch.randint(0, 128, (1, 40))
    tail = torch.randint(0, 128, (1, 3))
    whole = torch.cat([prompt, tail], dim=1)

    with torch.no_grad():
        reference = model(input_ids=whole, use_cache=False).logits[:, -1, :]
        cache = model(input_ids=prompt, use_cache=True).past_key_values

    session = SimpleNamespace(
        session_id="numeric", kv_cache=cache, token_ids=prompt[0].clone(),
        is_swapped=False, had_authoritative_kv=True, step_count=2)
    inputs = {"input_ids": whole,
              "attention_mask": torch.ones(1, whole.shape[1], dtype=torch.long)}

    bound, error = _bind(inputs, session, prompt_mode="full")
    assert error is None
    assert bound["input_ids"].shape[1] == 3, "the prefix was not trimmed"

    with torch.no_grad():
        got = model(input_ids=bound["input_ids"],
                    past_key_values=bound["past_key_values"],
                    attention_mask=bound["attention_mask"],
                    use_cache=True).logits[:, -1, :]
    assert torch.allclose(got, reference, atol=1e-5), (
        f"trimmed continuation diverges from the uncached reference: "
        f"max |diff| = {(got - reference).abs().max().item():.3e}")

    # And the behaviour this replaced: the whole prompt appended behind the
    # cache, which is what the client's restatement used to produce.
    with torch.no_grad():
        stale = model(input_ids=prompt, use_cache=True).past_key_values
        doubled = model(input_ids=whole, past_key_values=stale,
                        use_cache=True).logits[:, -1, :]
    assert not torch.allclose(doubled, reference, atol=1e-3), (
        "the control is vacuous: the doubled context happens to agree here, so "
        "this model cannot distinguish the defect from the fix")


def test_the_inference_threshold_suppresses_a_short_plausible_match():
    """Pin the threshold itself, not a case another branch already handles.

    The first control written for this passed with the threshold set to 1,
    because its fixture (a prompt equal to the whole history) is caught by the
    separate "nothing new" early-out. This one sends a SHORT history plus a
    genuinely new token: only the threshold stops that being read as a
    restatement and trimmed.
    """
    short = [41, 42, 43]
    session = _session(short)
    inputs = {"input_ids": torch.tensor([short + [44]])}

    bound, error = _bind(inputs, session, prompt_mode="delta")

    assert error is None
    assert bound["input_ids"].tolist() == [short + [44]], (
        "a 3-token prefix match is a plausible coincidence and was acted on")

    # The same prompt above the threshold IS acted on.
    long_history = list(range(300, 320))          # 20 tokens, over the bound
    session = _session(long_history)
    bound, error = _bind({"input_ids": torch.tensor([long_history + [44]])},
                         session, prompt_mode="delta")
    assert bound["input_ids"].tolist() == [[44]]
    assert server_module._INFERRED_RESTATEMENT_MIN_PREFIX <= len(long_history)


def test_composing_without_a_recorded_prefix_records_nothing_even_when_lengths_agree():
    """Pin the guard, not a length check that happens to catch the same case.

    The earlier control's fixture failed the cache-length cross-check anyway,
    so deleting the `prior is None` guard changed nothing and the control could
    not tell. Here the lengths agree, so only the guard can refuse -- and it
    must, because a history composed without its own prefix is short by exactly
    that prefix, and the next turn would trim real tokens away.
    """
    session = SimpleNamespace(session_id="s", token_ids=None)
    fed = torch.tensor([[7, 8, 9]])
    inputs = {"input_ids": fed, "past_key_values": _cache(40)}

    # A cache whose length matches the composition that OMITS the prefix.
    assert _absorbed(session, inputs, {}, _cache(3)) is None, (
        "a history missing its own 40-token prefix was recorded as complete")


@pytest.mark.asyncio
async def test_reconciliation_metadata_never_reaches_the_model(monkeypatch):
    """The forward path splats inputs straight into `gpu_model(**gpu_inputs)`.

    So a private marker left in the inputs dict is not a harmless annotation --
    it is an unexpected keyword argument and a hard failure on every ordinary
    forward continuation. The generation path hides it (it reads by key rather
    than splatting), which is exactly why this needs its own control.
    """
    import contextlib

    import djinn.server.model_cache_v23 as model_cache_module
    import djinn.server.hybrid_executor as executor_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    from tests.request_lifetime_harness import build_harness

    harness = build_harness(monkeypatch)
    monkeypatch.setenv("DJINN_REQUEST_LIFETIME_V1", "0")
    server = harness.server
    server.capabilities = None
    server._estimate_vram_usage = lambda fingerprint, inputs: 0.01

    manager = kv_module.KVSessionManager()
    manager._move_structure_to_device = lambda data, device: data
    monkeypatch.setattr(kv_module, "_global_kv_session_manager", manager)
    monkeypatch.setattr(kv_module, "get_kv_session_manager", lambda: manager)
    monkeypatch.setattr(server_module, "get_kv_session_manager", lambda: manager,
                        raising=False)

    class _Cache:
        def get_model(self, fingerprint):
            return object()

        @contextlib.contextmanager
        def placement_lease(self, fingerprint, expected_model=None):
            yield

    monkeypatch.setattr(model_cache_module, "get_model_cache_v23", lambda: _Cache())
    monkeypatch.setattr(server_module, "get_model_cache_v23", lambda: _Cache(),
                        raising=False)
    monkeypatch.setattr(server_module, "get_vmu",
                        lambda: SimpleNamespace(get_stats=lambda: {}), raising=False)

    seen_keys = []

    class _Executor:
        async def execute_with_lazy_outputs(self, *, model, inputs, session_id,
                                            return_lazy, execution_phase):
            seen_keys.append(sorted(inputs))
            covered = kv_seq_length(inputs.get("past_key_values")) or 0
            return ({"past_key_values": _cache(covered + int(inputs["input_ids"].shape[1]))},
                    SimpleNamespace(memory_peak_mb=0.0, duration_ms=0.0))

    monkeypatch.setattr(executor_module, "get_hybrid_executor", lambda: _Executor())
    monkeypatch.setattr(server_module, "get_hybrid_executor", lambda: _Executor(),
                        raising=False)

    prompt = list(range(400, 440))
    try:
        for extra in ([], [77, 78]):
            await server._execute_model_impl({
                "session_id": "keys", "_session_id": "keys", "fingerprint": "fp",
                "inputs": {"input_ids": torch.tensor([prompt + extra])},
                "_execution_phase": "llm_prefill", "_session_prompt": "full"})
    finally:
        harness.shutdown()

    assert len(seen_keys) == 2, f"the second turn never executed: {seen_keys}"
    leaked = [k for keys in seen_keys for k in keys if k.startswith("_djinn_")]
    assert not leaked, (
        f"reconciliation metadata was handed to the model as kwargs: {leaked}")
    assert "past_key_values" in seen_keys[1], "the second turn was not a continuation"


# --- a recovered history is trusted, not verified ------------------------------

def test_a_recovered_history_may_trim_but_may_never_refuse(caplog):
    """Recovery must not launder an unverified claim into a verified fact.

    Found by reviewing the recovery path rather than by a failing test. A
    history recovered from a client's declared full prompt is a *claim*: the
    server never fed those prefix tokens and cannot confirm them. The first
    version recorded it exactly like a composed history, so the session then
    issued hard `SESSION_STATE_MISMATCH` refusals on the strength of it — and
    the earlier claim that recovery is "never worse than degrading" was wrong
    in precisely that respect, because degrading stays loudly unverified
    forever while this wears a verified badge.

    A trusted history may still TRIM, which is right whenever the client told
    the truth. It may not REFUSE.
    """
    session = _session(HISTORY)
    session.token_ids_trusted = True
    divergent = list(range(900, 960))

    with caplog.at_level(logging.WARNING, logger="djinn.server.server"):
        bound, error = _bind({"input_ids": torch.tensor([divergent])},
                             session, prompt_mode="full")

    assert error is None, (
        "a request was rejected on the strength of a history nobody verified")
    assert bound["input_ids"].tolist() == [divergent], "nothing may be trimmed"
    assert bound.get("_djinn_discredited_history") is True
    assert any("unverified" in r.getMessage() for r in caplog.records), caplog.text

    # A *verified* history still refuses, which is the whole point of recording one.
    session.token_ids_trusted = False
    bound, error = _bind({"input_ids": torch.tensor([divergent])},
                         session, prompt_mode="full")
    assert bound is None and error["code"] == "SESSION_STATE_MISMATCH"


@pytest.mark.asyncio
async def test_trust_is_inherited_by_every_history_built_on_it():
    """A history composed on top of an unverified prefix is itself unverified."""
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager

    manager = KVSessionManager()
    manager._move_structure_to_device = lambda data, device: data
    session = await manager.get_or_create("t", 0)

    await manager.update_kv("t", _cache(4), absorbed_token_ids=torch.tensor([1, 2, 3, 4]))
    assert session.token_ids_trusted is False, "a composed history is verified"

    await manager.update_kv("t", _cache(4), absorbed_token_ids=torch.tensor([1, 2, 3, 4]),
                            history_trusted=True)
    assert session.token_ids_trusted is True

    # Inherited: the next turn composes on top of the trusted prefix.
    await manager.update_kv("t", _cache(6), absorbed_token_ids=torch.tensor([1, 2, 3, 4, 5, 6]))
    assert session.token_ids_trusted is True, (
        "trust must propagate; nothing can retroactively verify the prefix")

    # Cleared with the history itself.
    await manager.update_kv("t", _cache(6))
    assert session.token_ids is None and session.token_ids_trusted is False


def test_the_recovery_path_marks_what_it_recorded_as_trusted():
    """Pin the wiring: recovery must flag the history it hands downstream."""
    session = _session(None, cache_len=len(HISTORY))
    bound, error = _bind({"input_ids": torch.tensor([HISTORY + NEW])},
                         session, prompt_mode="full")
    assert error is None
    assert bound.get("_djinn_history_trusted") is True, (
        "a recovered history would be recorded as if it had been verified")

    import inspect
    source = inspect.getsource(server_module.DjinnServer._execute_model_steps_inner)
    assert "history_trusted=bool(" in source, (
        "the trust flag no longer reaches update_kv")


# --- restore must cover the same continuations the bind does -----------------

def test_a_swapped_session_schedules_its_restore_for_any_continuation():
    """Found by arm C' (inferred dormancy), which could not complete a turn.

    `_bind_session_kv` was generalized to prefill-phase continuations because a
    tool result is several tokens yet still a continuation. The restore that
    must precede it stayed on decode only. While a client always signals
    COMPUTE before resuming, that explicit path restores and the gap is
    invisible; with dormancy INFERRED there is no signal, so the idle detector
    parks the state and nothing ever brings it back. The next turn is refused
    with "no authoritative KV cache for a continuation" -- parked, then
    unreachable.
    """
    import inspect

    source = inspect.getsource(server_module.DjinnServer._execute_model_steps_inner)
    branch = source[source.index("scheduling async restore") - 900:
                    source.index("scheduling async restore")]
    assert "decode_phases.union(prefill_phases)" in branch, (
        "the restore is gated more narrowly than the bind it feeds; an evicted "
        "session that resumes with a multi-token turn can never be restored")
