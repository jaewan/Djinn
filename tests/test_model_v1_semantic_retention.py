"""Behavioral regressions for retained V1 KV and prompt interpretation."""

import asyncio
from contextlib import nullcontext
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from djinn.core.deployment_profile import configured_profile
from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.core.secure_serializer import SecureSerializer
from djinn.server import server as server_module
from djinn.server.multi_tenant.kv_session_manager import KVSession, KVSessionManager
from djinn.server.session_manager import SessionManager, SessionState
from djinn.server.state_publication import CompletedState, StateCompletion
from tests.request_lifetime_harness import build_harness


@pytest.fixture
def model():
    torch.manual_seed(481)
    return GPT2LMHeadModel(GPT2Config(
        vocab_size=97, n_positions=96, n_ctx=96, n_embd=16, n_layer=2,
        n_head=2, attn_pdrop=0.0, embd_pdrop=0.0, resid_pdrop=0.0,
    )).eval()


def tokens(values):
    return torch.tensor([values], dtype=torch.long)


def make_session(cache, history, *, trusted=False):
    return SimpleNamespace(
        session_id="test-session", kv_cache=cache,
        token_ids=None if history is None else torch.tensor(history, dtype=torch.long),
        token_ids_trusted=trusted, is_swapped=False, had_authoritative_kv=cache is not None,
        content_version=1, retained_charge=object(),
    )


def bind(inputs, session, mode="delta"):
    return server_module._bind_session_kv(
        inputs, session, restore_attempted=False, prompt_mode=mode, strict_session=True)


def v1_guard(owners, hold):
    def guarded():
        return owners.request_publication_guard(hold)
    guarded.lease = hold.lease
    guarded.manager = owners
    return guarded


@pytest.mark.parametrize("include_extra", [False, True])
def test_literal_delta_can_echo_the_complete_history(model, include_extra):
    history = list(range(1, 17))
    delta = history + ([17] if include_extra else [])
    with torch.inference_mode():
        prefill = model(input_ids=tokens(history), use_cache=True)
        session = make_session(prefill.past_key_values, history)
        bound, error = bind({"input_ids": tokens(delta)}, session)
        assert error is None and bound["input_ids"].tolist() == [delta]
        actual = model(input_ids=bound["input_ids"],
                       past_key_values=bound["past_key_values"], use_cache=True)
        expected = model(input_ids=tokens(history + delta), use_cache=True)
    torch.testing.assert_close(actual.logits, expected.logits[:, -len(delta):, :],
                               atol=1e-6, rtol=1e-5)
    assert actual.past_key_values[0][0].shape[-2] == len(history) + len(delta)
    assert session.content_version == 1 and session.kv_cache is prefill.past_key_values


def test_verified_full_prompt_preserves_pending_and_tool_tokens(model):
    history, suffix = [1, 2, 3, 4], [5, 6, 7]
    with torch.inference_mode():
        prefill = model(input_ids=tokens(history), use_cache=True)
        session = make_session(prefill.past_key_values, history)
        request = {"input_ids": tokens(history + suffix),
                   "attention_mask": torch.ones(1, len(history + suffix), dtype=torch.long)}
        bound, error = bind(request, session, "full")
        assert error is None and bound["input_ids"].tolist() == [suffix]
        actual = model(input_ids=bound["input_ids"], attention_mask=bound["attention_mask"],
                       past_key_values=bound["past_key_values"], use_cache=True)
        expected = model(input_ids=request["input_ids"],
                         attention_mask=request["attention_mask"], use_cache=True)
    torch.testing.assert_close(actual.logits, expected.logits[:, -len(suffix):, :],
                               atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("kind, expected_code", [
    ("missing", "SESSION_HISTORY_UNVERIFIABLE"),
    ("unverified", "SESSION_HISTORY_UNVERIFIABLE"),
    ("mismatch", "SESSION_STATE_MISMATCH"),
    ("empty", "CONTINUATION_EMPTY"),
    ("bad_length", "SESSION_STATE_INCONSISTENT"),
    ("bad_history_shape", "SESSION_STATE_INCONSISTENT"),
    ("unknown_cache_length", "SESSION_STATE_INCONSISTENT"),
    ("masked_prefix", "SESSION_CONTEXT_UNSUPPORTED"),
    ("explicit_positions", "SESSION_CONTEXT_UNSUPPORTED"),
    ("token_types", "SESSION_CONTEXT_UNSUPPORTED"),
    ("wrong_mask_length", "SESSION_CONTEXT_UNSUPPORTED"),
    ("batch", "SESSION_CONTEXT_UNSUPPORTED"),
    ("client_cache", "SESSION_CONTEXT_UNSUPPORTED"),
])
def test_strict_full_refusals_leave_prior_state_untouched(model, kind, expected_code):
    history = [1, 2, 3, 4]
    with torch.inference_mode():
        past = model(input_ids=tokens(history), use_cache=True).past_key_values
    session = make_session(past, history)
    inputs = {"input_ids": tokens(history + [5])}
    if kind == "missing":
        session.token_ids = None
    elif kind == "unverified":
        session.token_ids_trusted = True
    elif kind == "mismatch":
        inputs["input_ids"] = tokens([1, 2, 8, 4, 5])
    elif kind == "empty":
        inputs["input_ids"] = tokens(history)
    elif kind == "bad_length":
        session.token_ids = torch.tensor(history[:-1], dtype=torch.long)
    elif kind == "bad_history_shape":
        session.token_ids = tokens(history)
    elif kind == "unknown_cache_length":
        session.kv_cache = ()
    elif kind == "masked_prefix":
        inputs["attention_mask"] = torch.tensor([[0, 1, 1, 1, 1]])
    elif kind == "explicit_positions":
        inputs["position_ids"] = tokens([0, 1, 2, 3, 4])
    elif kind == "token_types":
        inputs["token_type_ids"] = torch.zeros(1, 5, dtype=torch.long)
    elif kind == "wrong_mask_length":
        inputs["attention_mask"] = torch.ones(1, 1, dtype=torch.long)
    elif kind == "batch":
        inputs["input_ids"] = torch.tensor([history + [5], history + [6]])
    elif kind == "client_cache":
        inputs["past_key_values"] = past
    old_cache, old_history, old_charge = session.kv_cache, session.token_ids, session.retained_charge
    result, error = bind(inputs, session, "full")
    assert result is None and error["code"] == expected_code
    assert session.kv_cache is old_cache and session.token_ids is old_history
    assert session.retained_charge is old_charge and session.content_version == 1


def test_fresh_prefill_rejects_unsupported_conditioning_and_unknown_history(model):
    fresh = make_session(None, None)
    valid, error = bind({"input_ids": tokens([1, 2]),
                         "attention_mask": torch.ones(1, 2)}, fresh, "full")
    assert error is None and valid["input_ids"].tolist() == [[1, 2]]
    for extra in ("position_ids", "token_type_ids", "inputs_embeds", "past_key_values"):
        _, error = bind({"input_ids": tokens([1, 2]), extra: torch.ones(1, 2)}, fresh)
        assert error["code"] == "SESSION_CONTEXT_UNSUPPORTED"
    _, error = bind({"input_ids": tokens([1, 2]), "attention_mask": tokens([0, 1])}, fresh)
    assert error["code"] == "SESSION_CONTEXT_UNSUPPORTED"
    with torch.inference_mode():
        past = model(input_ids=tokens([1, 2]), use_cache=True).past_key_values
    unknown = make_session(past, None)
    _, error = bind({"input_ids": tokens([3])}, unknown, "delta")
    assert error["code"] == "SESSION_HISTORY_UNVERIFIABLE"
    _, error = bind({"input_ids": tokens([1, 2, 3])}, unknown, "full")
    assert error["code"] == "SESSION_HISTORY_UNVERIFIABLE"


def test_public_serializers_and_manifest_expose_literal_prompt_contract(monkeypatch):
    monkeypatch.setenv("DJINN_REQUEST_LIFETIME_V1", "1")
    worker = server_module.DjinnServer.__new__(server_module.DjinnServer)
    binary = ModelExecutionSerializer.serialize_execute_request(
        "fp", {"input_ids": tokens([1])}, extra_metadata={"session_prompt": "full"})
    _, _, _, extras = ModelExecutionSerializer.deserialize_execute_request(binary)
    request = {}
    worker._normalize_qos_metadata(request, extras)
    assert request["_session_prompt"] == "full"
    raw = SecureSerializer.serialize_request({"session_prompt": "delta"})
    request = SecureSerializer.deserialize_request(raw)
    worker._normalize_qos_metadata(request)
    assert request["_session_prompt"] == "delta"
    for fields in ({"_session_prompt": "full"},
                   {"session_prompt": "delta", "_session_prompt": "full"},
                   {"_execution_phase": "PREFILL"}):
        raw = SecureSerializer.serialize_request(fields)
        with pytest.raises(ValueError, match="reserved"):
            worker._normalize_qos_metadata(SecureSerializer.deserialize_request(raw))
        binary = ModelExecutionSerializer.serialize_execute_request(
            "fp", {"input_ids": tokens([1])}, extra_metadata=fields)
        *_, extras = ModelExecutionSerializer.deserialize_execute_request(binary)
        with pytest.raises(ValueError, match="reserved"):
            worker._normalize_qos_metadata({}, extras)
    for bad in ("", False, 0, "unknown", None):
        with pytest.raises(ValueError):
            worker._normalize_qos_metadata({"session_prompt": bad})
        binary = ModelExecutionSerializer.serialize_execute_request(
            "fp", {"input_ids": tokens([1])}, extra_metadata={"session_prompt": bad})
        *_, extras = ModelExecutionSerializer.deserialize_execute_request(binary)
        with pytest.raises(ValueError):
            worker._normalize_qos_metadata({}, extras)
    for bad in ("", False, 0, None):
        with pytest.raises(ValueError):
            worker._normalize_qos_metadata({"execution_phase": bad})
        binary = ModelExecutionSerializer.serialize_execute_request(
            "fp", {"input_ids": tokens([1])}, extra_metadata={"execution_phase": bad})
        *_, extras = ModelExecutionSerializer.deserialize_execute_request(binary)
        with pytest.raises(ValueError):
            worker._normalize_qos_metadata({}, extras)
    normalized = {"execution_phase": " PREFILL "}
    worker._normalize_qos_metadata(normalized)
    assert normalized["_execution_phase"] == "prefill"
    binary = ModelExecutionSerializer.serialize_execute_request("fp", {"input_ids": tokens([1])})
    *_, extras = ModelExecutionSerializer.deserialize_execute_request(binary)
    absent = {}
    worker._normalize_qos_metadata(absent, extras)
    assert "_session_prompt" not in absent
    profile = configured_profile({"DJINN_DEPLOYMENT_PROFILE": "model-v1",
                                  "DJINN_REQUEST_LIFETIME_V1": "1",
                                  "DJINN_SERIALIZE_GPU_EXECUTION": "1",
                                  "DJINN_REMOTE_TENSOR": "0"})
    assert profile.manifest()["semantic_kv"]["prompt_delta"] == "literal_append"


@pytest.mark.asyncio
async def test_explicit_prompt_mode_without_semantic_phase_refuses_before_admission(monkeypatch):
    harness = build_harness(monkeypatch)
    launched = []

    async def launch(_request):
        launched.append(True)
        return {"status": "success"}

    harness.server._execute_model_impl = launch
    try:
        for phase in (None, "forward", "prefil"):
            request = {"session_id": "owner", "epoch": 1,
                       "fingerprint": "fp", "session_prompt": "delta"}
            if phase is not None:
                request["execution_phase"] = phase
            harness.server._normalize_qos_metadata(request)
            response = await harness.server._handle_execute_model(request)
            assert response["status"] == "error" and response["code"] == "SESSION_PHASE_REQUIRED"
        assert launched == [] and not harness.manager.sessions
        sid, epoch, error = harness.server._validate_v1_request(
            {"session_id": "stateless", "epoch": 1})
        assert (sid, epoch, error) == ("stateless", 1, None)
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_live_protected_idle_session_keeps_exact_kv_and_unprotected_session_expires(model):
    owners = SessionManager(vmu=None, heartbeat_timeout_secs=300, monitor_interval_secs=3600)
    caches = KVSessionManager()
    first = second = None
    try:
        first = owners.admit_request("owner", 1, "first", time.monotonic() + 30)
        first.grant_started()
        guard = v1_guard(owners, first)
        original = await caches.get_or_create("owner", -1, publication_guard=guard)
        identity = await caches.capture_publication_identity("owner", publication_guard=guard)
        history = tokens([1, 2, 3])
        with torch.inference_mode():
            prefill = model(input_ids=history, use_cache=True)
        cache = prefill.past_key_values
        completed = CompletedState.capture(identity, cache, owner=cache,
                                           completion=StateCompletion.cpu())
        await caches.update_kv("owner", cache, publication_guard=guard,
                               expected_identity=identity, completed_state=completed,
                               absorbed_token_ids=history)
        abandoned = KVSession("abandoned", -1, kv_cache=cache)
        caches._sessions["abandoned"] = abandoned
        original.last_access = abandoned.last_access = time.time() - 61
        await caches._cleanup_idle_sessions()
        assert caches._sessions["owner"] is original and "abandoned" not in caches._sessions
        first.release()
        await caches._cleanup_idle_sessions()
        assert caches._sessions["owner"] is original and original.content_version == 1
        assert original.had_authoritative_kv and original.token_ids.tolist() == [1, 2, 3]
        second = owners.admit_request("owner", 1, "second", time.monotonic() + 30)
        second.grant_started()
        assert second.lease is first.lease
        bound, error = bind({"input_ids": tokens([4])}, original)
        assert error is None
        with torch.inference_mode():
            actual = model(input_ids=bound["input_ids"],
                           past_key_values=bound["past_key_values"], use_cache=True)
            expected = model(input_ids=tokens([1, 2, 3, 4]), use_cache=True)
        torch.testing.assert_close(actual.logits[:, -1, :], expected.logits[:, -1, :],
                                   atol=1e-6, rtol=1e-5)
        second.lease.last_heartbeat_monotonic -= 301
        assert second.lease.state is SessionState.ACTIVE and second.lease.is_expired
        await caches._cleanup_idle_sessions()
        assert caches._sessions["owner"] is original
    finally:
        if second is not None:
            second.release()
        if first is not None:
            first.release()
        await caches.close_session("owner")
        owners.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["explicit_close", "lease_expiry"])
async def test_owned_close_or_expiry_reclaims_protected_kv_before_reopen(monkeypatch, termination):
    import djinn.server.multi_tenant.kv_session_manager as kv_module

    harness = build_harness(monkeypatch)
    caches = KVSessionManager()
    monkeypatch.setattr(kv_module, "_global_kv_session_manager", caches)
    monkeypatch.setattr(kv_module, "get_kv_session_manager", lambda: caches)
    monkeypatch.setattr(server_module, "get_kv_session_manager", lambda: caches, raising=False)
    await harness.start_cleanup_loop()
    hold = replacement_hold = None
    released = []

    class Charge:
        async def release(self):
            released.append("old")

    try:
        hold = harness.manager.admit_request("owner", 1, "first", time.monotonic() + 30)
        hold.grant_started()
        lease, guard = hold.lease, v1_guard(harness.manager, hold)
        original = await caches.get_or_create("owner", -1, publication_guard=guard)
        identity = await caches.capture_publication_identity("owner", publication_guard=guard)
        cache = ((torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2)),)
        completed = CompletedState.capture(identity, cache, owner=cache,
                                           completion=StateCompletion.cpu())
        await caches.update_kv("owner", cache, publication_guard=guard,
                               expected_identity=identity, completed_state=completed,
                               absorbed_token_ids=tokens([1, 2]))
        original.retained_charge = Charge()
        original.last_access = time.time() - 61
        hold.release()
        await caches._cleanup_idle_sessions()
        assert caches._sessions["owner"] is original
        assert caches.stats["kv_bytes_pinned"] > 0 and released == []

        if termination == "explicit_close":
            await asyncio.wait_for(harness.server._close_v1_session(
                "owner", 1, expected_lease=lease), 4)
        else:
            harness.expire("owner")
            await asyncio.wait_for(asyncio.to_thread(
                harness.manager.kill_session, "owner", only_if_expired=True), 4)
        assert lease.state is SessionState.CLEANED
        assert "owner" not in caches._sessions
        assert caches.stats["kv_bytes_pinned"] == 0 and released == ["old"]
        assert "owner" not in harness.vmu.live_generations()

        replacement_hold = harness.manager.admit_request(
            "owner", 2, "replacement", time.monotonic() + 30)
        replacement_hold.grant_started()
        replacement = await caches.get_or_create(
            "owner", -1, publication_guard=v1_guard(harness.manager, replacement_hold))
        assert replacement_hold.lease is not lease and replacement is not original
        assert await caches._close_session("owner", idle_candidate=original) is None
        assert await caches._close_session("owner", inconsistent_candidate=original) is None
        assert caches._sessions["owner"] is replacement
        replacement_hold.release()
        await harness.server._close_v1_session("owner", 2,
                                               expected_lease=replacement_hold.lease)
        assert "owner" not in caches._sessions and released == ["old"]
    finally:
        if replacement_hold is not None:
            replacement_hold.release()
        if hold is not None:
            hold.release()
        await harness.stop_cleanup_loop()
        harness.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_mapping", [False, True])
async def test_inconsistent_protected_swap_is_not_silently_recreated(monkeypatch, missing_mapping):
    from djinn.server import host_swap_pool_v2

    class Pool:
        def __init__(self):
            self._lock = threading.Lock()
            self.swapped_sessions = {} if missing_mapping else {"owner": object()}
            self.released = []

        def release_session(self, sid):
            self.released.append(sid)
            return bool(self.swapped_sessions.pop(sid, None))

        def get_swapped_size_bytes(self, sid):
            return 16 if sid in self.swapped_sessions else 0

        def is_swapped(self, sid):
            return sid in self.swapped_sessions

    pool = Pool()
    monkeypatch.setattr(host_swap_pool_v2, "_global_swap_pool", pool)
    owners = SessionManager(vmu=None, heartbeat_timeout_secs=300, monitor_interval_secs=3600)
    caches = KVSessionManager()
    hold = None
    try:
        hold = owners.admit_request("owner", 1, "first", time.monotonic() + 30)
        hold.grant_started()
        session = await caches.get_or_create("owner", -1, publication_guard=v1_guard(owners, hold))
        session.kv_cache = (None if missing_mapping else
                            ((torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2)),))
        session.is_swapped = True  # Deliberately inconsistent placement metadata.
        session.had_authoritative_kv = True
        hold.release()
        assert await caches.cleanup_orphaned_resources() == 0
        assert caches._sessions["owner"] is session and pool.released == []
        message = "no host mapping" if missing_mapping else "conflicting resident and swapped"
        with pytest.raises(RuntimeError, match=message):
            await caches.restore_kv_from_host("owner")
        assert await caches.phase_residency("owner") == ("missing" if missing_mapping else "unknown")
        if missing_mapping:
            _, error = bind({"input_ids": tokens([3])}, session)
            assert error["code"] == "SESSION_STATE_LOST"
        await caches.close_session("owner")
        assert pool.released == ["owner"] and "owner" not in caches._sessions
    finally:
        if hold is not None:
            hold.release()
        await caches.close_session("owner")
        owners.close()


@pytest.mark.asyncio
async def test_no_cache_model_refuses_without_replacing_a_prior_valid_cache(monkeypatch, model):
    """Exercise the actual V1 handler with real GPT-2 and CPU placement shim."""
    import djinn.server.hybrid_executor as executor_module
    import djinn.server.model_cache_v23 as model_cache_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module

    harness = build_harness(monkeypatch)
    harness.vmu.device = torch.device("cpu")
    harness.server.capabilities = None
    caches = KVSessionManager()
    monkeypatch.setattr(kv_module, "_global_kv_session_manager", caches)
    monkeypatch.setattr(kv_module, "get_kv_session_manager", lambda: caches)
    monkeypatch.setattr(server_module, "get_kv_session_manager", lambda: caches, raising=False)
    monkeypatch.setattr(server_module, "get_vmu",
                        lambda: SimpleNamespace(get_stats=lambda: {}), raising=False)

    class Cache:
        def get_model(self, fingerprint):
            return model

        def placement_lease(self, fingerprint, expected_model=None):
            return nullcontext()

    behavior = {"stale_cache": False, "truncate_layers": False,
                "bad_batch": False, "bad_heads": False, "bad_seen": False}

    class CpuExecutor:
        async def execute_with_lazy_outputs(self, *, model, inputs, **_kwargs):
            with torch.inference_mode():
                result = model(**inputs)
            if behavior["stale_cache"]:
                result["past_key_values"] = inputs["past_key_values"]
            if behavior["truncate_layers"]:
                result["past_key_values"] = result["past_key_values"][:1]
            if behavior["bad_batch"]:
                result["past_key_values"] = tuple(
                    (key.expand(2, -1, -1, -1), value.expand(2, -1, -1, -1))
                    for key, value in result["past_key_values"])
            if behavior["bad_heads"]:
                result["past_key_values"] = tuple(
                    (key[:, :1], value[:, :1]) for key, value in result["past_key_values"])
            if behavior["bad_seen"]:
                from transformers.cache_utils import DynamicCache
                cache = DynamicCache.from_legacy_cache(result["past_key_values"])
                cache._seen_tokens -= 1
                result["past_key_values"] = cache
            return result, SimpleNamespace(memory_peak_mb=0.0, duration_ms=0.0, success=True)

    monkeypatch.setattr(model_cache_module, "get_model_cache_v23", lambda: Cache())
    monkeypatch.setattr(executor_module, "get_hybrid_executor", lambda: CpuExecutor())

    async def request(values, phase="prefill"):
        return await harness.server._handle_execute_model({
            "session_id": "owner", "_session_id": "owner", "epoch": 1,
            "fingerprint": "fp", "inputs": {"input_ids": tokens(values)},
            "_execution_phase": phase, "_session_prompt": "delta",
        })

    try:
        model.config.use_cache = False
        refused = await request([1, 2, 3], phase="PREFILL")
        assert refused["status"] == "error" and refused["code"] == "KV_PUBLICATION_REFUSED"
        session = caches._sessions["owner"]
        assert session.content_version == 0 and not session.had_authoritative_kv

        model.config.use_cache = True
        first = await request([1, 2, 3])
        assert first["status"] == "success", first
        prior_cache, prior_history, prior_charge = session.kv_cache, session.token_ids, session.retained_charge
        assert session.content_version == 1 and prior_history.tolist() == [1, 2, 3]

        model.config.use_cache = False
        refused = await request([4])
        assert refused["status"] == "error" and refused["code"] == "KV_PUBLICATION_REFUSED"
        assert session.kv_cache is prior_cache and session.token_ids is prior_history
        assert session.retained_charge is prior_charge and session.content_version == 1

        model.config.use_cache = True
        behavior["stale_cache"] = True
        refused = await request([4])
        assert refused["status"] == "error" and refused["code"] == "KV_PUBLICATION_REFUSED"
        assert session.kv_cache is prior_cache and session.token_ids is prior_history
        assert session.retained_charge is prior_charge and session.content_version == 1
        behavior["stale_cache"] = False
        behavior["truncate_layers"] = True
        refused = await request([4])
        assert refused["status"] == "error" and refused["code"] == "KV_PUBLICATION_REFUSED"
        assert session.kv_cache is prior_cache and session.token_ids is prior_history
        assert session.retained_charge is prior_charge and session.content_version == 1
        behavior["truncate_layers"] = False
        for invalid in ("bad_batch", "bad_heads", "bad_seen"):
            behavior[invalid] = True
            refused = await request([4])
            assert refused["status"] == "error" and refused["code"] == "KV_PUBLICATION_REFUSED"
            assert session.kv_cache is prior_cache and session.token_ids is prior_history
            assert session.retained_charge is prior_charge and session.content_version == 1
            behavior[invalid] = False
        retried = await request([4])
        assert retried["status"] == "success", retried
        with torch.inference_mode():
            expected = model(input_ids=tokens([1, 2, 3, 4])).logits[:, -1:, :]
        torch.testing.assert_close(retried["result"], expected, atol=1e-6, rtol=1e-5)
        assert session.content_version == 2 and session.token_ids.tolist() == [1, 2, 3, 4]
    finally:
        await caches.close_session("owner")
        harness.shutdown()
