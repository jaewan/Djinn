"""Architecture step 4c: probe steps (hooks on a continuation that never publishes)."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from djinn.core.deployment_profile import V1_ACTIVATION_ENV, configured_profile, configure_launch_profile
from djinn.server import server as server_module
from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
from djinn.server.server import DjinnServer
from tests.request_lifetime_harness import build_harness


def _server(monkeypatch, enabled=True):
    env = {}
    configure_launch_profile("model-v1", env)
    for key in list(env) + [V1_ACTIVATION_ENV]:
        monkeypatch.delenv(key, raising=False)
    if enabled:
        env[V1_ACTIVATION_ENV] = "1"
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    server = object.__new__(DjinnServer)
    server._deployment_profile = configured_profile()
    return server


CAPTURE = {"capture": [{"module": "0", "state_id": "a", "session_id": "s"}]}


def _request(**extra):
    return dict(session_id="s", epoch=1, **extra)


def test_probe_accepts_directives_on_a_prefill_continuation(monkeypatch):
    server = _server(monkeypatch)
    ok = _request(_activation_directives=CAPTURE, _execution_phase="prefill", _kv_probe=True)
    assert server._validate_v1_request(ok)[2] is None
    # Without the probe mark a hooked semantic step would publish patched state: still refused.
    refused = _request(_activation_directives=CAPTURE, _execution_phase="prefill")
    assert server._validate_v1_request(refused)[2]["code"] == "REQUEST_LIFETIME_UNSUPPORTED"
    # A probe without hooks is a read-only continuation: allowed.
    assert server._validate_v1_request(_request(_execution_phase="prefill", _kv_probe=True))[2] is None


@pytest.mark.parametrize("extra", [
    {"_execution_phase": "decode"},
    {"_execution_phase": None},
    {"_execution_phase": "prefill", "_generation_params": {"max_new_tokens": 2}},
    {"_execution_phase": "prefill", "use_generate": True},
    {"_execution_phase": "prefill", "_model_step": {"sequence": 1}},
    {"_execution_phase": "prefill", "_capture_attempt": {"sequence": 1}},
    {"_execution_phase": "prefill", "_session_prompt": "full"},
])
def test_probe_refusals(monkeypatch, extra):
    server = _server(monkeypatch)
    request = _request(_kv_probe=True, **{k: v for k, v in extra.items() if v is not None})
    error = server._validate_v1_request(request)[2]
    assert error is not None and error["code"] == "REQUEST_LIFETIME_UNSUPPORTED", extra


def test_probe_needs_the_activation_opt_in(monkeypatch):
    server = _server(monkeypatch, enabled=False)
    error = server._validate_v1_request(_request(_execution_phase="prefill", _kv_probe=True))[2]
    assert error is not None and error["code"] == "REQUEST_LIFETIME_UNSUPPORTED"


def test_probe_mark_travels_from_request_metadata():
    server = object.__new__(DjinnServer)
    request = {}
    server._attach_stage_metadata(request, {"kv_probe": True})
    assert request["_kv_probe"] is True
    request = {}
    server._attach_stage_metadata(request, {"kv_probe": "yes"})   # only a real boolean true marks a probe
    assert "_kv_probe" not in request or request["_kv_probe"] != True  # noqa: E712


@pytest.fixture
def model():
    torch.manual_seed(481)
    return GPT2LMHeadModel(GPT2Config(
        vocab_size=97, n_positions=96, n_ctx=96, n_embd=16, n_layer=2,
        n_head=2, attn_pdrop=0.0, embd_pdrop=0.0, resid_pdrop=0.0)).eval()


def _handler(monkeypatch, model):
    import djinn.server.hybrid_executor as executor_module
    import djinn.server.model_cache_v23 as model_cache_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module

    monkeypatch.setenv(V1_ACTIVATION_ENV, "1")
    harness = build_harness(monkeypatch)
    harness.vmu.device = torch.device("cpu")
    harness.server.capabilities = None
    # The lifetime harness runs the compatibility profile with V1 on; grant it the step 4b/4c opt-in.
    monkeypatch.setattr(type(harness.server._route_profile()), "v1_activation_directives",
                        property(lambda self: True))
    caches = KVSessionManager()
    monkeypatch.setattr(kv_module, "_global_kv_session_manager", caches)
    monkeypatch.setattr(kv_module, "get_kv_session_manager", lambda: caches)
    monkeypatch.setattr(server_module, "get_kv_session_manager", lambda: caches, raising=False)
    monkeypatch.setattr(server_module, "get_vmu", lambda: SimpleNamespace(get_stats=lambda: {}), raising=False)

    class Cache:
        def get_model(self, fingerprint):
            return model

        def placement_lease(self, fingerprint, expected_model=None):
            return nullcontext()

    class CpuExecutor:
        async def execute_with_lazy_outputs(self, *, model, inputs, **_kwargs):
            # Like HybridExecutor: directives and their inline values become hooks; everything
            # else private is dropped before the model call.
            from djinn.server.activation_hooks import ActivationSession, values_from_inputs
            from djinn.server.persistent_state_store import get_persistent_state_store
            directives = inputs.get("_activation_directives")
            values = values_from_inputs(dict(inputs)) if directives else {}
            plain = {k: v for k, v in inputs.items() if not k.startswith("_")}
            store = get_persistent_state_store() if directives else None
            scope = (store.request_scope(inputs.get("_activation_request_hold"))
                     if hasattr(store, "request_scope") else nullcontext())
            with scope, ActivationSession(model, directives, store=store, values=values) as hooks, torch.inference_mode():
                result = model(**plain)
            return result, SimpleNamespace(memory_peak_mb=0.0, duration_ms=0.0, success=True,
                                           activation_captures=hooks.captures, activation_reads=hooks.reads)

    monkeypatch.setattr(model_cache_module, "get_model_cache_v23", lambda: Cache())
    monkeypatch.setattr(executor_module, "get_hybrid_executor", lambda: CpuExecutor())

    async def request(session, values, probe=False, **extra):
        body = {"session_id": session, "_session_id": session, "epoch": 1, "fingerprint": "fp",
                "inputs": {"input_ids": torch.tensor([values], dtype=torch.long)},
                "_execution_phase": "prefill", **extra}
        if probe:
            body["_kv_probe"] = True
        else:
            body["_session_prompt"] = "delta"
        return await harness.server._handle_execute_model(body)

    return harness, caches, request


def _logits(response):
    result = response["result"]
    if torch.is_tensor(result):
        return result
    return result["logits"] if isinstance(result, dict) else result.logits


@pytest.mark.asyncio
async def test_exact_read_checks_owner_version_worker_and_concurrent_write(monkeypatch, model):
    from djinn.core.choice_read import select_choice
    import time

    harness, caches, request = _handler(monkeypatch, model)
    env = {'DJINN_MODEL_STEP_REQUIRED': '0'}
    configure_launch_profile('model-v1', env)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    harness.server._deployment_profile = configured_profile()
    harness.server._resource_reporter = SimpleNamespace(process_epoch="test-worker")
    spec = {"worker_epoch": "test-worker", "version": 1}

    async def read(**kwargs):
        options = dict(_binary_protocol=True, _kv_read=spec, _session_prompt="delta",
                       _choice_ids=[9, 4, 2, 7], _logits_reduction="last_token")
        options.update(kwargs)
        return await request("read", [4, 5], probe=True, **options)

    try:
        for sid in ("read", "isolated"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        actual = await read()
        assert actual["status"] == "success", actual
        isolated = await request("isolated", [4, 5])
        token, _ = select_choice(_logits(isolated), [9, 4, 2, 7])
        assert actual["result"].item() == token and actual["metrics"]["kv_read"] == spec
        full = await request(
            "read", [4, 5], probe=True, _binary_protocol=True, _kv_read=spec,
            _session_prompt="delta", _logits_reduction="last_token")
        assert full['status'] == 'success' and full['result'].shape == (1, 1, 97)
        assert full['metrics']['output_descriptor']['payload_field'] == 'logits'
        assert select_choice(torch.zeros(1, 1, 10), [9, 4, 2, 7])[0] == 9
        assert (await read(_kv_read={**spec, "worker_epoch": "old"}))["code"] == "KV_READ_WORKER_EPOCH"
        assert (await read(tenant_id="other"))["code"] == "KV_OWNER_MISMATCH"
        hold = harness.manager.admit_request("read", 1, "concurrent-append", time.monotonic() + 10)
        try:
            busy = await read()
            assert busy["code"] == "REQUEST_ADMISSION_REFUSED" and "SESSION_BUSY" in busy["message"]
        finally:
            hold.release()
        assert caches._sessions["read"].content_version == 1
        appended = await request("read", [4, 5])
        assert torch.equal(_logits(appended), _logits(isolated))
        assert (await read())["code"] == "KV_READ_VERSION_CONFLICT"
        # A compatibility worker must not certify a caller-supplied epoch or version.
        monkeypatch.setenv('DJINN_REQUEST_LIFETIME_V1', '0')
        assert (await read())['code'] == 'KV_READ_UNSUPPORTED'
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_exact_full_read_rejects_hidden_states(monkeypatch):
    from transformers import GPT2Model

    model = GPT2Model(GPT2Config(vocab_size=97, n_positions=96, n_embd=16,
                                 n_layer=2, n_head=2)).eval()
    harness, caches, request = _handler(monkeypatch, model)
    env = {'DJINN_MODEL_STEP_REQUIRED': '0'}
    configure_launch_profile('model-v1', env)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    harness.server._deployment_profile = configured_profile()
    harness.server._resource_reporter = SimpleNamespace(process_epoch='test-worker')
    try:
        assert (await request('hidden', [1, 2, 3]))['status'] == 'success'
        result = await request('hidden', [4, 5], probe=True, _binary_protocol=True,
                               _kv_read={'worker_epoch': 'test-worker', 'version': 1},
                               _session_prompt='delta', _logits_reduction='last_token')
        assert result['code'] == 'KV_READ_INVALID_OUTPUT'
        assert caches._sessions['hidden'].content_version == 1
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_exact_read_holds_out_real_append_and_reopen_fences_old_epoch(monkeypatch, model):
    import asyncio

    harness, caches, request = _handler(monkeypatch, model)
    env = {'DJINN_MODEL_STEP_REQUIRED': '0'}
    configure_launch_profile('model-v1', env)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    harness.server._deployment_profile = configured_profile()
    harness.server._resource_reporter = SimpleNamespace(process_epoch='test-worker')
    identity = {'worker_epoch': 'test-worker', 'version': 1}
    entered, release = asyncio.Event(), asyncio.Event()
    original = harness.server._run_with_qos

    async def delayed(packet):
        if packet.get('_kv_read'):
            entered.set()
            await release.wait()
        return await original(packet)
    monkeypatch.setattr(harness.server, '_run_with_qos', delayed)

    async def read(epoch=1):
        return await request('owner', [4, 5], probe=True, epoch=epoch,
                             _binary_protocol=True, _kv_read=identity,
                             _session_prompt='delta', _logits_reduction='last_token')
    try:
        assert (await request('owner', [1, 2, 3]))['status'] == 'success'
        task = asyncio.create_task(read())
        await asyncio.wait_for(entered.wait(), 2)
        blocked = await request('owner', [6])
        assert blocked['status'] == 'error' and 'SESSION_BUSY' in blocked['message']
        release.set()
        answer = await task
        assert answer['status'] == 'success' and answer['metrics']['kv_read'] == identity
        assert (await request('owner', [6]))['status'] == 'success'
        assert (await read())['code'] == 'KV_READ_VERSION_CONFLICT'
        closed = await harness.server._handle_close_session({'session_id': 'owner', 'epoch': 1})
        assert closed['status'] == 'success'
        reopened = await request('owner', [1, 2, 3], epoch=2)
        assert reopened['status'] == 'success'
        assert (await read())['code'] == 'STALE_EPOCH'
        assert (await read(epoch=2))['metrics']['kv_read'] == identity
        assert caches._sessions['owner'].content_version == 1
    finally:
        release.set()
        harness.shutdown()


@pytest.mark.asyncio
async def test_absent_patch_source_returns_typed_failure_and_preserves_prefix(monkeypatch, model):
    from djinn.server import persistent_state_store as stores
    harness, caches, request = _handler(monkeypatch, model)
    store = stores.PersistentStateStore(device="cpu", session_manager=harness.manager)
    monkeypatch.setattr(stores, "get_persistent_state_store", lambda: store)
    try:
        assert (await request("s", [2, 3, 5]))["status"] == "success"
        version = caches._sessions["s"].content_version
        directive = {"patch": [{"module": "transformer.h.0", "session_id": "s",
                                 "state_id": "missing-clean", "positions": [0]}]}
        reply = await request("s", [7], probe=True, _activation_directives=directive)
        assert reply.get("code") == "STATE_NOT_FOUND", reply
        assert caches._sessions["s"].content_version == version
        assert (await request("s", [7], probe=True))["status"] == "success"
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_probe_leaves_the_session_untouched_and_later_steps_bitwise_equal(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        for owner in ("probed", "twin"):
            assert (await request(owner, [1, 2, 3]))["status"] == "success"
        session = caches._sessions["probed"]
        before = (session.kv_cache, session.token_ids, session.content_version, session.retained_charge)
        probe = await request("probed", [4, 5], probe=True)
        assert probe["status"] == "success", probe
        assert (session.kv_cache, session.token_ids, session.content_version,
                session.retained_charge) == before                       # invariant I9
        assert session.token_ids.tolist() == [1, 2, 3]
        # The probe computed the continuation: same logits as a publishing step on the twin.
        published = await request("twin", [4, 5])
        assert torch.equal(_logits(probe), _logits(published))
        assert caches._sessions["twin"].token_ids.tolist() == [1, 2, 3, 4, 5]
        # A second probe and then a publishing step on the probed session behave as if no probe ran.
        again = await request("probed", [4, 5], probe=True)
        assert torch.equal(_logits(again), _logits(probe))
        step = await request("probed", [4, 5])
        assert step["status"] == "success" and torch.equal(_logits(step), _logits(published))
        assert session.token_ids.tolist() == [1, 2, 3, 4, 5] and session.content_version == before[2] + 1
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_probe_on_a_session_without_kv_is_refused(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        refused = await request("fresh", [1, 2], probe=True)
        assert refused["status"] == "error" and refused["code"] == "PROBE_REQUIRES_SESSION_KV", refused
        assert "fresh" not in caches._sessions or not caches._sessions["fresh"].had_authoritative_kv
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_model_v1_profile_does_not_demand_a_model_step_for_a_probe(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        harness.server._deployment_profile = SimpleNamespace(
            name="model-v1", v1_activation_directives=True)
        monkeypatch.setattr(harness.server, "_route_profile", lambda: harness.server._deployment_profile,
                            raising=False)
        plain = await request("owner", [1, 2, 3])
        assert plain["status"] == "error" and plain["code"] == "MODEL_STEP_REQUIRED"
        probe = await request("owner", [4], probe=True)
        assert probe.get("code") != "MODEL_STEP_REQUIRED"
        assert probe["code"] == "PROBE_REQUIRES_SESSION_KV"
    finally:
        harness.shutdown()


def test_hooks_on_a_continuation_address_the_new_tokens():
    """The executor wraps any model call in the hook session; with past_key_values the hooked
    module sees only the new tokens, so directive positions index them."""
    from djinn.server.activation_hooks import ActivationSession
    torch.manual_seed(7)
    net = GPT2LMHeadModel(GPT2Config(vocab_size=97, n_positions=96, n_embd=16, n_layer=2, n_head=2,
                                     attn_pdrop=0.0, embd_pdrop=0.0, resid_pdrop=0.0)).eval()
    kept = {}

    class Store:
        def persist(self, state_id, session_id, tensor, name=None):
            kept[state_id] = tensor.detach().clone()
            return SimpleNamespace(nbytes=tensor.numel() * tensor.element_size())

    prefix, new = torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([[6, 7, 8]])
    with torch.no_grad():
        past = net(input_ids=prefix, use_cache=True).past_key_values
        full = {}
        handle = net.transformer.h[0].register_forward_hook(lambda m, a, out: full.__setitem__("h", out[0]))
        reference = net(input_ids=torch.cat([prefix, new], dim=1)).logits
        handle.remove()
        directives = {"capture": [{"module": "transformer.h.0", "state_id": "c", "session_id": "s",
                                   "positions": [1, 2]}]}
        with ActivationSession(net, directives, store=Store()):
            probe = net(input_ids=new, past_key_values=past, use_cache=True).logits
    assert kept["c"].shape == (1, 2, 16)
    torch.testing.assert_close(kept["c"], full["h"][:, [6, 7], :], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(probe, reference[:, -3:, :], atol=1e-5, rtol=1e-4)
    with torch.no_grad(), pytest.raises(Exception, match="outside the sequence length"):
        bad = {"capture": [{"module": "transformer.h.0", "state_id": "c", "session_id": "s", "positions": [5]}]}
        with ActivationSession(net, bad, store=Store()):
            net(input_ids=new, past_key_values=past, use_cache=True)   # 5 would be a prefix position


@pytest.fixture
def llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(5)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=97, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=96)).eval()


def _owned_session(model):
    """A session whose cache owns in-place-appendable buffers (as after a publishing continuation)."""
    with torch.no_grad():
        first = model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=True).past_key_values
        private = server_module._request_private_session_kv(first)
        cache = model(input_ids=torch.tensor([[4]]), past_key_values=private, use_cache=True).past_key_values
    return SimpleNamespace(
        session_id="owned", kv_cache=cache, token_ids=torch.tensor([1, 2, 3, 4]), token_ids_trusted=False,
        is_swapped=False, had_authoritative_kv=True, content_version=2, retained_charge=object())


@pytest.mark.parametrize("lend", [False, True])
def test_probe_binding_never_claims_or_writes_the_sessions_append_buffers(llama, lend):
    model = llama
    """Review finding: with the in-place append lent, a probe wrote past the authoritative length and
    advanced the buffers' write extent, so the next real step lost its in-place append."""
    from djinn.server import kv_append
    assert kv_append.enabled()
    session = _owned_session(model)
    keys = list(session.kv_cache.key_cache)
    assert all(kv_append.writable_in_place(k) for k in keys), "precondition: owned, in-place appendable"
    extents = [kv_append.buffer_record(k).extent for k in keys]
    bound, error = server_module._bind_session_kv(
        {"input_ids": torch.tensor([[5, 6]])}, session, restore_attempted=False,
        prompt_mode="delta", strict_session=True, lend_append=lend)
    assert error is None
    with torch.no_grad():
        model(**{k: v for k, v in bound.items() if not k.startswith("_")}, use_cache=True)
    untouched = ([kv_append.buffer_record(k).extent for k in keys] == extents
                 and all(kv_append.writable_in_place(k) for k in keys))
    assert untouched is (not lend)      # lent: the hazard exists; probes bind with lend_append=False


@pytest.mark.asyncio
async def test_handler_binds_probes_without_the_in_place_append(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    seen, real = [], server_module._bind_session_kv

    def spy(*args, **kwargs):
        seen.append(kwargs.get("lend_append", True))
        return real(*args, **kwargs)

    monkeypatch.setattr(server_module, "_bind_session_kv", spy)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        assert (await request("owner", [4], probe=True))["status"] == "success"
        assert seen == [True, False]
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_refused_probe_creates_no_session_and_a_probe_claims_no_owner(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        refused = await request("ghost", [1], probe=True)
        assert refused["code"] == "PROBE_REQUIRES_SESSION_KV" and "ghost" not in caches._sessions
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        session = caches._sessions["owner"]
        owner = session._v1_model_owner
        session._v1_model_owner = None
        assert (await request("owner", [4], probe=True))["status"] == "success"
        assert session._v1_model_owner is None                       # a probe does not claim the session
        session._v1_model_owner = owner
    finally:
        harness.shutdown()


def test_probe_mark_survives_the_wire_serializer():
    """GPU check g-r2: the request decoder is an allowlist and dropped kv_probe, so the server saw a
    hooked publishing prefill and refused it. The mark must reach _attach_stage_metadata."""
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as wire
    data = wire.serialize_execute_request("fp", {"input_ids": torch.tensor([[1, 2]])}, extra_metadata={
        "session_id": "s", "epoch": 1, "execution_phase": "prefill", "kv_probe": True,
        "activation_directives": CAPTURE})
    _fingerprint, _inputs, _profile, extras = wire.deserialize_execute_request(data)
    assert extras.get("kv_probe") is True
    server, request = object.__new__(DjinnServer), {}
    server._attach_stage_metadata(request, extras)
    assert request["_kv_probe"] is True and extras["execution_phase"] == "prefill"
    absent = wire.deserialize_execute_request(wire.serialize_execute_request(
        "fp", {"input_ids": torch.tensor([[1]])}, extra_metadata={"session_id": "s"}))[3]
    assert "kv_probe" not in absent


def test_probe_is_admitted_on_a_model_step_session_without_changing_its_protocol():
    """GPU check g-r3: probes were refused with MODEL_STEP_PROTOCOL_MISMATCH on a session opened by
    the model-step client; admitting them as plain requests would also have flipped the session's
    protocol. A probe never publishes, so it is admitted under either protocol and changes neither."""
    import time
    from djinn.server.session_manager import SessionManager
    owners = SessionManager(vmu=None, heartbeat_timeout_secs=300, monitor_interval_secs=3600)
    try:
        step = owners.admit_request("s", 1, "model-step-1", time.monotonic() + 30,
                                    uses_vmu_arena=False, model_step=True)
        step.release()
        with pytest.raises(RuntimeError, match="MODEL_STEP_PROTOCOL_MISMATCH"):
            owners.admit_request("s", 1, "plain", time.monotonic() + 30, uses_vmu_arena=False)
        probe = owners.admit_request("s", 1, "probe-1", time.monotonic() + 30,
                                     uses_vmu_arena=False, probe=True)
        probe.release()
        assert owners.sessions["s"].model_step_protocol is True
        again = owners.admit_request("s", 1, "model-step-2", time.monotonic() + 30,
                                     uses_vmu_arena=False, model_step=True)
        again.release()
        # A probe never opens a session by itself in the handler (PROBE_REQUIRES_SESSION_KV), but the
        # manager rule is protocol-neutral either way.
        with pytest.raises(ValueError):
            owners.admit_request("s", 1, "bad", time.monotonic() + 30, uses_vmu_arena=False,
                                 model_step=True, probe=True)
    finally:
        owners.stop() if hasattr(owners, "stop") else None


@pytest.mark.asyncio
async def test_patched_probe_with_an_inline_value_applies_the_patch_and_leaves_the_session(monkeypatch, model):
    """GPU check g-r4: an inline patch value (an extra request input) was refused by the strict
    semantic-KV prompt check. Red team: the earlier test ran no patch. Now a real patch directive:
    the probe succeeds, the patch changes the logits, and the session is unchanged."""
    from djinn.server.activation_hooks import VALUE_INPUT_PREFIX
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        session = caches._sessions["owner"]
        before = (session.kv_cache, session.token_ids, session.content_version)
        plain = await request("owner", [4, 5], probe=True)
        value = torch.full((1, 2, 16), 3.0)
        patched = await request("owner", [4, 5], probe=True, _activation_directives={"patch": [
            {"module": "transformer.h.0", "value": "v", "session_id": "owner"}]}, **{"inputs": {
            "input_ids": torch.tensor([[4, 5]]), VALUE_INPUT_PREFIX + "v": value}})
        assert plain["status"] == "success" and patched["status"] == "success", patched
        assert not torch.equal(_logits(plain), _logits(patched))
        assert (session.kv_cache, session.token_ids, session.content_version) == before
    finally:
        harness.shutdown()



# --- red team redteam_20261201 (R1): each test below failed at d73bfc2 ---

@pytest.mark.asyncio
async def test_refused_probe_creates_no_session_lease(monkeypatch, model):
    import time
    harness, caches, request = _handler(monkeypatch, model)
    try:
        refused = await request("ghost", [1], probe=True)
        assert refused["status"] == "error" and refused["code"] == "PROBE_REQUIRES_SESSION_KV", refused
        assert "ghost" not in harness.manager.sessions and "ghost" not in caches._sessions
        hold = harness.manager.admit_request("ghost", 1, "model-step-1", time.monotonic() + 30,
                                             model_step=True)
        hold.release()
    finally:
        harness.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{"_session_finalize": True},
                                   {"_session_finalize": True, "fingerprint": "other", "tenant_id": "m"},
                                   {"_async_mode": True, "execution_id": "x1"}])
async def test_probe_refuses_finalize_and_async_and_never_closes_the_session(monkeypatch, model, extra):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        lease, session = harness.manager.sessions["owner"], caches._sessions["owner"]
        before = (session.kv_cache, session.token_ids, session.content_version)
        out = await request("owner", [4], probe=True, **extra)
        assert out["status"] == "error" and out["code"] == "REQUEST_LIFETIME_UNSUPPORTED", out
        assert lease.state.name == "ACTIVE"
        assert (session.kv_cache, session.token_ids, session.content_version) == before
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_handler_admits_a_probe_on_a_model_step_session(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        lease = harness.manager.sessions["owner"]
        lease.model_step_protocol = True              # as if opened by the model-step client
        out = await request("owner", [4], probe=True)
        assert out["status"] == "success", out
        assert lease.model_step_protocol is True
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_probe_on_a_kv_session_without_a_cache_is_refused(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("empty", [1, 2, 3]))["status"] == "success"
        session = caches._sessions["empty"]
        session.kv_cache, session.had_authoritative_kv = None, False
        out = await request("empty", [4], probe=True)
        assert out["status"] == "error" and out["code"] == "PROBE_REQUIRES_SESSION_KV", out
    finally:
        harness.shutdown()


# --- second review (review2_20261201, F1): each test below failed at f6de806 ---

@pytest.mark.asyncio
async def test_probe_on_a_parked_session_is_refused_and_does_not_restore_it(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        session = caches._sessions["owner"]
        host = session.kv_cache
        session.kv_cache, session.is_swapped, session.park_ticket = None, True, "T"   # as after IO_WAIT
        calls = []

        async def restore(session_id, *, publication_guard=None, expected_ticket=None):
            calls.append(session_id)
            s = caches._sessions[session_id]
            s.kv_cache, s.is_swapped, s.park_ticket = host, False, None
            return 1
        monkeypatch.setattr(caches, "restore_kv_from_host", restore)
        out = await request("owner", [4], probe=True)
        assert out["status"] == "error" and out["code"] == "PROBE_REQUIRES_RESIDENT_KV", out
        assert calls == [] and session.is_swapped is True and session.park_ticket == "T"
    finally:
        harness.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", [True, False])
async def test_a_failed_hooked_forward_publishes_none_of_its_captures(monkeypatch, model, probe):
    """A capture taken before a later hook fails must not be persisted (or replace an old value)."""
    from djinn.server.activation_hooks import VALUE_INPUT_PREFIX
    import djinn.server.persistent_state_store as store_module
    persisted = []

    class Store:
        _entries = {}

        def persist(self, *, state_id, session_id, tensor, name=None):
            persisted.append(state_id)
            return SimpleNamespace(nbytes=tensor.numel() * tensor.element_size())

        def release(self, **kw):
            pass

        def release_session(self, sid):
            return 0
    harness, caches, request = _handler(monkeypatch, model)
    monkeypatch.setattr(store_module, "get_persistent_state_store", lambda: Store())
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        directives = {"capture": [{"module": "transformer.h.0", "state_id": "cap", "session_id": "owner"}],
                      "patch": [{"module": "transformer.h.1", "value": "v", "session_id": "owner"}]}
        bad = torch.zeros((1, 2, 7))        # wrong hidden size: the patch hook raises after the capture ran
        extra = {"_activation_directives": directives,
                 "inputs": {"input_ids": torch.tensor([[4, 5]]), VALUE_INPUT_PREFIX + "v": bad}}
        try:
            out = await request("owner", [4, 5], probe=probe, **extra) if probe else \
                await harness.server._handle_execute_model({
                    "session_id": "owner", "_session_id": "owner", "epoch": 1, "fingerprint": "fp", **extra})
        except Exception as exc:          # noqa: BLE001 - an untyped failure still must not publish
            out = {"status": "raised", "error": repr(exc)}
        assert out.get("status") != "success"
        assert persisted == []
        good = await request("owner", [4, 5], probe=True, _activation_directives={
            "capture": [{"module": "transformer.h.0", "state_id": "cap", "session_id": "owner"}]})
        assert good["status"] == "success" and persisted == ["cap"]
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_invalid_directive_is_a_typed_refusal_and_a_probe_is_not_activity(monkeypatch, model):
    from djinn.server.activation_hooks import VALUE_INPUT_PREFIX
    harness, caches, request = _handler(monkeypatch, model)
    seen = []
    harness.tracker.record_operation = lambda sid, **kw: seen.append(sid)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        seen.clear()
        assert (await request("owner", [4], probe=True))["status"] == "success"
        assert seen == []
        bad = await request("owner", [4, 5], probe=True, _activation_directives={
            "patch": [{"module": "transformer.h.1", "value": "v", "session_id": "owner"}]},
            **{"inputs": {"input_ids": torch.tensor([[4, 5]]), VALUE_INPUT_PREFIX + "v": torch.zeros(1, 2, 7)}})
        assert bad["status"] == "error" and bad.get("code") == "ACTIVATION_DIRECTIVE_INVALID", bad
    finally:
        harness.shutdown()


def test_probe_kv_copy_is_dropped_from_the_model_output():
    from djinn.server.server import _drop_probe_kv
    out = {"logits": torch.ones(1), "past_key_values": ((torch.ones(1), torch.ones(1)),)}
    _drop_probe_kv(out)
    assert out["past_key_values"] is None and torch.equal(out["logits"], torch.ones(1))


@pytest.mark.asyncio
async def test_patch_from_missing_state_is_a_typed_refusal(monkeypatch, model):
    # nsweep_20261206 n32-s3: a tenant whose clean (capturing) step never succeeded
    # later patched from the capture it does not have and got an untyped error.
    import contextlib
    from djinn.server.persistent_state_store import StateNotFound
    harness, caches, request = _handler(monkeypatch, model)

    @contextlib.contextmanager
    def borrow_for_execution(*, state_id, session_id):
        raise StateNotFound(f"state {state_id} not found")   # what the real store's _require raises
        yield  # pragma: no cover

    import djinn.server.persistent_state_store as store_module
    fake = store_module.get_persistent_state_store()
    monkeypatch.setattr(fake, "borrow_for_execution", borrow_for_execution, raising=False)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        missing = await request("owner", [4, 5], probe=True, _activation_directives={
            "patch": [{"module": "transformer.h.0", "state_id": "never-captured", "session_id": "owner"}]})
        assert missing["status"] == "error" and missing.get("code") == "STATE_NOT_FOUND", missing
        assert missing["message"] == "state never-captured not found"
        # The refusal leaves the session usable.
        assert (await request("owner", [4], probe=True))["status"] == "success"
    finally:
        harness.shutdown()


def test_only_the_lookup_miss_is_typed_state_not_found():
    # Other StateNotFound raises (a state being released, a race) are not "you never captured
    # this": they keep the generic, logged error path (code review 7 Dec).
    from djinn.server.persistent_state_store import StateNotFound
    from djinn.server.server import _is_missing_state
    assert _is_missing_state(StateNotFound("state t26-clean-0 not found"))
    assert not _is_missing_state(StateNotFound("state t26-clean-0 is being released"))
    assert not _is_missing_state(StateNotFound("state changed while capturing execution snapshot"))
    assert not _is_missing_state(StateNotFound())
