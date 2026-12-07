"""Step 1 of matched7b FIX_PLAN: live in-place append, exact KV accounting,
turn forecast and workspace floor. CPU and meta tensors only.

Regression target (matched7b p-djinn-next16): sessions admitted under a
22 GiB balloon could not take one more 16-token turn, because the legacy tuple
session KV never reached the append path (F1), copy-on-grow was charged as
persistent (F2), the next turn was forecast as a repeat of the first prefill
(F3) and unseen shapes fell back to the largest observed workspace (F4).
"""
import random
import types
from contextlib import contextmanager, nullcontext

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from djinn.server import kv_append
from djinn.server.gpu_reservation import GpuReservationController, GpuReservationRejected
from djinn.server.server import (_next_turn_kv, _plan_step_admission,
                                 _request_private_session_kv, _workspace_from_peak)

GB = 1e9
MIB = 1024 ** 2


@pytest.fixture(autouse=True)
def chunk(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "4")
    monkeypatch.delenv("DJINN_NEXT_TURN_TOKENS_DEFAULT", raising=False)


def legacy(length=4, layers=1, value=1.0):
    return tuple((torch.full((1, 1, length, 2), value), torch.full((1, 1, length, 2), -value))
                 for _ in range(layers))


def step(cache, n=1, value=2.0):
    for layer in range(len(cache.key_cache)):
        cache.update(torch.full((1, 1, n, 2), value), torch.full((1, 1, n, 2), -value), layer)
    return cache


# -- F1: the legacy tuple session reaches the append path ---------------------

def test_legacy_tuple_is_presented_as_a_bound_private_cache_without_copy():
    session = legacy(layers=2)
    private = _request_private_session_kv(session)
    assert type(private) is DynamicCache and kv_append.bound_append(private)
    assert all(private.key_cache[i] is pair[0] and private.value_cache[i] is pair[1]
               for i, pair in enumerate(session))
    assert private._seen_tokens == 4
    assert _request_private_session_kv(session, lend_append=False) is session


def test_non_kv_layout_tuple_keeps_the_old_pass_through():
    odd = ((torch.ones(1), torch.zeros(1)),)
    assert _request_private_session_kv(odd) is odd


def test_append_disabled_keeps_the_tuple(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "0")
    session = legacy()
    assert _request_private_session_kv(session) is session


def test_first_continuation_copies_once_then_appends_in_place():
    session = legacy()
    first = step(_request_private_session_kv(session))           # publish -> authoritative
    assert kv_append.is_owned(first.key_cache[0])
    assert torch.equal(session[0][0], torch.ones(1, 1, 4, 2))      # tuple untouched
    second = step(_request_private_session_kv(first), value=3.0)
    same = second.key_cache[0].untyped_storage()._cdata == first.key_cache[0].untyped_storage()._cdata
    assert same and second.key_cache[0].shape[-2] == 6


def test_real_llama_legacy_session_matches_stock_logits_and_becomes_owned():
    torch.manual_seed(5)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128)).eval()
    prompt, tokens = torch.tensor([[2, 3, 4, 5]]), [7, 8, 9, 10, 11, 12]
    with torch.no_grad():
        stock = model(input_ids=prompt, use_cache=True).past_key_values
        session = model(input_ids=prompt, use_cache=True).past_key_values
        assert type(session) is tuple                       # 4.44.2 return_legacy_cache
        for token in tokens:
            ids = torch.tensor([[token]])
            a = model(input_ids=ids, past_key_values=stock, use_cache=True)
            b = model(input_ids=ids, past_key_values=_request_private_session_kv(session),
                      use_cache=True)
            assert torch.allclose(a.logits, b.logits, atol=1e-6)
            stock, session = a.past_key_values, b.past_key_values     # publish
    assert type(session) is DynamicCache and kv_append.is_owned(session.key_cache[0])


def test_empty_dynamic_cache_is_extracted_not_dropped():
    from djinn.server.server import DjinnServer
    empty = DynamicCache()
    assert not empty                                         # falsy
    assert DjinnServer._extract_past_key_values(object(), {"past_key_values": empty}) is empty


def test_session_size_counts_reserved_capacity():
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
    manager = object.__new__(KVSessionManager)
    owned = kv_append.allocate_prefix((1, 1, 4, 2), torch.float32, "cpu")
    assert manager._estimate_size_bytes((owned,)) == owned.untyped_storage().nbytes() == 8 * 2 * 4


# -- F2: exact KV accounting --------------------------------------------------

def oracle(cache, n, steps):
    """Run the real updates; measure request-allocated storage (ids pinned)."""
    # Pin the originals: a freed storage's address can be reused by a new one.
    held = [t for pair in zip(cache.key_cache, cache.value_cache) for t in pair]
    originals = {t.untyped_storage()._cdata: t.untyped_storage().nbytes() for t in held}
    live_after = []
    for forward, tokens in enumerate([n] + [1] * (steps - 1)):
        step(cache, tokens, value=float(forward))
        current = [t for pair in zip(cache.key_cache, cache.value_cache) for t in pair]
        held.extend(current)
        live = {t.untyped_storage()._cdata: t.untyped_storage().nbytes()
                for t in current if t.untyped_storage()._cdata not in originals}
        live_after.append(sum(live.values()))
    final = {t.untyped_storage()._cdata for pair in zip(cache.key_cache, cache.value_cache)
             for t in pair}
    released = sum(b for s, b in originals.items() if s not in final)
    return live_after, live_after[-1] - released


@pytest.mark.parametrize("seed", range(12))
def test_growth_split_matches_an_independent_replay(seed):
    rng = random.Random(seed)
    if rng.random() < 0.5:
        base = DynamicCache()
        base.key_cache = [kv_append.allocate_prefix((1, 1, 4, 2), torch.float32, "cpu")
                          for _ in range(2)]
        base.value_cache = [kv_append.allocate_prefix((1, 1, 4, 2), torch.float32, "cpu")
                            for _ in range(2)]
        base._seen_tokens = 4
        candidate = _request_private_session_kv(base)
    else:
        candidate = _request_private_session_kv(legacy(layers=2))
    n, steps = rng.randint(1, 7), rng.randint(1, 9)
    predicted = kv_append.growth_split(candidate, n, generation_steps=steps)
    live_after, persistent = oracle(candidate, n, steps)
    assert predicted.first == live_after[0]
    assert predicted.persistent == persistent
    assert max(live_after) <= predicted.peak <= max(live_after) + 2 * 8 * 2 * (4 + n + steps + 4)


@pytest.mark.parametrize("slack", [0, 1, 3])
@pytest.mark.parametrize("bind_first", [False, True])
def test_shared_storage_growth_across_publications(slack, bind_first):
    base = DynamicCache()
    prefix = kv_append.allocate_prefix((1, 1, 4, 2), torch.float32, "cpu", slack=slack)
    # The detached views share storage across layers without sharing the append tag.
    base.key_cache = [prefix, prefix.detach()]
    base.value_cache = [prefix, prefix.detach()]
    base._seen_tokens = 4
    if bind_first:
        assert kv_append.lend(base)
    initial_bytes = kv_append.resident_bytes(base)
    split = kv_append.growth_split(base, 1)
    first, following = kv_append.step_and_turn_after(base, 1, 2)
    step(base, 1)
    first_bytes = kv_append.resident_bytes(base)
    published = _request_private_session_kv(base)
    step(published, 2)
    second_bytes = kv_append.resident_bytes(published)
    assert split.persistent == first.persistent == first_bytes - initial_bytes
    assert following.persistent == second_bytes - first_bytes


def test_stock_copy_is_transient_and_only_new_tokens_persist(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "0")                  # stock torch.cat path
    split = kv_append.growth_split(legacy(length=2048, layers=1), 16)
    per_token = 2 * 1 * 1 * 2 * 4
    assert split.persistent == 16 * per_token
    assert split.transient == 2048 * per_token               # the old image, during the step


def test_in_place_append_costs_nothing_and_regrow_keeps_old_image_transient():
    owned = DynamicCache()
    owned.key_cache = [kv_append.allocate_prefix((1, 1, 4, 2), torch.float32, "cpu")]
    owned.value_cache = [kv_append.allocate_prefix((1, 1, 4, 2), torch.float32, "cpu")]
    owned._seen_tokens = 4
    private = _request_private_session_kv(owned)
    fits = kv_append.growth_split(private, 4)
    assert (fits.peak, fits.persistent, fits.transient) == (0, 0, 0)
    regrow = kv_append.growth_split(private, 5)              # 9 > capacity 8 -> 13
    per_token = 1 * 1 * 2 * 4                                  # B*H*D*float32
    assert regrow.peak == 2 * 13 * per_token and regrow.persistent == 2 * (13 - 8) * per_token
    assert regrow.transient == 2 * 8 * per_token             # old buffers coexist


def test_fresh_first_prefill_is_all_persistent():
    model = types.SimpleNamespace(config=LlamaConfig(num_hidden_layers=2, num_attention_heads=2,
                                                     num_key_value_heads=2, hidden_size=8),
                                  parameters=lambda: iter([torch.empty(1, dtype=torch.float16)]))
    split = kv_append.growth_split(None, 10, model=model)
    assert split.persistent == split.peak == 10 * 2 * 2 * 2 * 4 * 2 and split.transient == 0


def test_learned_workspace_subtracts_only_first_forward_kv():
    private = _request_private_session_kv(legacy())          # unowned: first forward copies
    split = kv_append.growth_split(private, 1, generation_steps=6)
    assert split.first > 0
    owned = step(_request_private_session_kv(legacy()))       # owned, extent 5, capacity 9
    late = kv_append.growth_split(_request_private_session_kv(owned), 1, generation_steps=6)
    assert late.first == 0 and late.peak > 0                  # regrow only in a later forward
    assert _workspace_from_peak(100, late.first) == 100      # nothing subtracted


# -- F3: next-turn forecast ----------------------------------------------------

def test_turn_forecast_excludes_first_turn_and_uses_window_max(monkeypatch):
    c = GpuReservationController()
    assert c.next_turn_tokens("s", "prefill", 2048, 0) == 2048          # no history, no default
    monkeypatch.setenv("DJINN_NEXT_TURN_TOKENS_DEFAULT", "64")
    assert c.next_turn_tokens("s", "prefill", 2048, 0) == 64
    c.commit_session_step(c.begin_session_step("s", "prefill", 2048, 2048, 0,
                                               next_tokens=64, step_context=0))
    # Turn 2 starts at context 2,055 (2,048 prefill + 7 decodes): first turn excluded.
    assert c.next_turn_tokens("s", "prefill", 17, 2055) == 64
    c.commit_session_step(c.begin_session_step("s", "prefill", 17, 2072, 0,
                                               next_tokens=64, step_context=2055))
    # Turn 3 starts at 2,079: the completed turn 2 added 24 tokens; the declared
    # 64 floors the forecast (a deployment promise), larger observed turns raise it.
    assert c.next_turn_tokens("s", "prefill", 17, 2079) == 64
    c.commit_session_step(c.begin_session_step("s", "prefill", 17, 2096, 0,
                                               next_tokens=64, step_context=2079))
    assert c._turn_history["s"] == [24]
    assert c.next_turn_tokens("s", "prefill", 90, 2186) == 107     # 2,186 - 2,079
    monkeypatch.delenv("DJINN_NEXT_TURN_TOKENS_DEFAULT")
    assert c.next_turn_tokens("s", "decode", 1, 2097) == 24


def test_aborted_step_does_not_change_the_forecast():
    c = GpuReservationController()
    c.commit_session_step(c.begin_session_step("s", "prefill", 8, 8, 0, step_context=0))
    c.commit_session_step(c.begin_session_step("s", "prefill", 4, 20, 0, step_context=16))
    ticket = c.begin_session_step("s", "prefill", 900, 950, 0, step_context=40)
    c.abort_session_step(ticket)
    assert c._turn_history.get("s", []) == [] and c._turn_start["s"] == 16
    c.session_closed("s")
    assert "s" not in c._turn_start and "s" not in c._turn_history


# -- F4: geometry floor ----------------------------------------------------------

def llama7b():
    config = LlamaConfig()                                    # 7B geometry defaults
    config._attn_implementation = "eager"
    return types.SimpleNamespace(config=config,
                                 parameters=lambda: iter([torch.empty(1, dtype=torch.float16)]))


@pytest.mark.parametrize("tokens,context,measured", [
    (2048, 0, 1.150e9), (2048, 2048, 2.232e9), (16, 2048, 0.009e9)])
def test_floor_covers_measured_workspace(tokens, context, measured):
    from djinn.server.workspace_floor import eager_workspace_floor_fn
    floor = eager_workspace_floor_fn(llama7b())(tokens, context)
    assert floor >= measured
    if measured > 1e9:
        assert floor <= 1.35 * measured                       # not grossly pessimistic


def test_floor_only_for_eager():
    from djinn.server.workspace_floor import eager_workspace_floor_fn
    model = llama7b()
    model.config._attn_implementation = "sdpa"
    assert eager_workspace_floor_fn(model) is None


def test_estimate_uses_floor_for_unseen_shapes_and_raises_observations():
    from djinn.server.workspace_floor import eager_workspace_floor_fn
    c = GpuReservationController()
    c.observe_workspace_shape("prefill", 2048, 0, int(1.159e9))
    assert c.workspace_estimate("prefill", 16, 2048) == c.workspace_bytes("prefill")  # old fallback
    c.register_workspace_floor("chat", eager_workspace_floor_fn(llama7b()))
    small = c.workspace_estimate("prefill", 16, 2048)
    assert small < 0.1e9                                      # was 1.159 GB
    big = c.workspace_estimate("prefill", 2048, 2048)
    assert big >= 2.232e9                                     # was 1.159 GB (an OOM risk)
    assert c.workspace_estimate("prefill", 2048, 0) >= 1.159e9


# -- The regression: admitted sessions can take one more turn ---------------------

class FakeDevice:
    def __init__(self, free):
        self.free = int(free)


@contextmanager
def fake_cuda(monkeypatch, device):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (device.free, 48 * 1024 ** 3))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    yield


def meta_tuple(model, length):
    cfg = model.config
    shape = (1, cfg.num_key_value_heads, length, cfg.hidden_size // cfg.num_attention_heads)
    return tuple((torch.empty(shape, dtype=torch.float16, device="meta"),
                  torch.empty(shape, dtype=torch.float16, device="meta"))
                 for _ in range(cfg.num_hidden_layers))


PINNED = []          # keep produced caches alive: storage ids must not be reused


def storages(cache):
    pairs = cache if isinstance(cache, tuple) else zip(cache.key_cache, cache.value_cache)
    return {t.untyped_storage()._cdata: t.untyped_storage().nbytes() for pair in pairs for t in pair}


def kv_bytes(cache):
    pairs = cache if isinstance(cache, tuple) else zip(cache.key_cache, cache.value_cache)
    return sum(t.untyped_storage().nbytes() for pair in pairs for t in pair)


def run_step(controller, device, model, sid, cache, tokens, phase):
    """Mirror the server: plan, reserve, produce, account, begin/commit."""
    inputs = {"input_ids": torch.zeros(1, tokens, dtype=torch.long)}
    if cache is not None:
        inputs["past_key_values"] = _request_private_session_kv(cache)
    plan = _plan_step_admission(controller, model, inputs, sid, phase, "chat", 0)
    with controller.reservation(**plan.reservation_kwargs):
        pass
    before = storages(cache) if cache is not None else {}
    if cache is None:
        produced = meta_tuple(model, tokens)
    else:
        produced = inputs["past_key_values"]
        cfg = model.config
        new = torch.empty((1, cfg.num_key_value_heads, tokens, cfg.hidden_size // cfg.num_attention_heads),
                          dtype=torch.float16, device="meta")
        for layer in range(cfg.num_hidden_layers):
            produced.update(new, new, layer)
    after = storages(produced)
    # Publication replaces the authoritative cache: storages no longer
    # referenced are released, new ones are resident.
    device.free -= (sum(b for s, b in after.items() if s not in before)
                    - sum(b for s, b in before.items() if s not in after))
    PINNED.append(produced)
    nxt = _next_turn_kv(produced, plan.next_tokens, model)
    controller.commit_session_step(controller.begin_session_step(
        sid, phase, tokens, kv_append.kv_tokens(produced), nxt.peak,
        next_tokens=plan.next_tokens, step_context=plan.step_context,
        next_growth_bytes=max(0, nxt.persistent)))
    return produced


@pytest.mark.parametrize("margin_gib,minimum", [(0, 6), (2.5, 4)])
def test_admitted_7b_sessions_can_all_take_one_more_turn(monkeypatch, margin_gib, minimum):
    monkeypatch.setenv(kv_append.ENV, "128")
    monkeypatch.setenv("DJINN_NEXT_TURN_TOKENS_DEFAULT", "64")   # declared turn size
    model = llama7b()
    device = FakeDevice(9.7e9)                                # free under the 22 GiB balloon
    controller = GpuReservationController(safety_margin_bytes=int(margin_gib * 1024 ** 3))
    controller._observe_boundary = lambda *a, **k: None
    controller.observe_workspace_shape("prefill", 2048, 0, int(2.233e9 - 1.074e9))
    sessions = {}
    with fake_cuda(monkeypatch, device):
        for k in range(16):
            try:
                sessions[f"s{k}"] = run_step(controller, device, model, f"s{k}", None, 2048, "prefill")
            except GpuReservationRejected:
                break
        assert len(sessions) >= minimum                       # was 5 (m=0) / 3 (m=2.5 GiB)
        for sid, cache in list(sessions.items()):             # one more 16-token turn each
            sessions[sid] = run_step(controller, device, model, sid, cache, 17, "prefill")
        for sid, cache in list(sessions.items()):             # and one more after that
            sessions[sid] = run_step(controller, device, model, sid, cache, 17, "prefill")
    assert device.free >= controller.safety_margin_bytes
