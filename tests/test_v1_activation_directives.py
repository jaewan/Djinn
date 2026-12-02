"""Architecture step 4b: activation directives under V1 (opt-in, own session only)."""
import contextlib

import pytest

from djinn.core.deployment_profile import V1_ACTIVATION_ENV, configured_profile, configure_launch_profile
from djinn.server.server import DjinnServer


def _server(monkeypatch, enabled):
    env = {}
    configure_launch_profile("model-v1", env)
    for key in list(env) + [V1_ACTIVATION_ENV]:
        monkeypatch.delenv(key, raising=False)
    if enabled:
        env[V1_ACTIVATION_ENV] = "1"
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    server = object.__new__(DjinnServer)
    server._deployment_profile = configured_profile(env)
    return server


def _request(directives, **extra):
    return dict(session_id="s", epoch=1, _activation_directives=directives, **extra)


CAPTURE = {"capture": [{"module": "0", "state_id": "a", "session_id": "s"}]}


@pytest.mark.parametrize("operation", ["patch", "capture"])
@pytest.mark.parametrize("positions", [[1.5], [True], ["2"], [3, 3]])
def test_v1_refuses_invalid_positions_before_execution(monkeypatch, operation, positions):
    server = _server(monkeypatch, enabled=True)
    directive = dict(module="0", state_id="a", session_id="s", positions=positions)
    error = server._validate_v1_request(_request({operation: [directive]}))[2]
    assert error["code"] == "REQUEST_LIFETIME_UNSUPPORTED"
    assert f"invalid {operation} positions" in error["message"]


def test_flag_off_keeps_the_refusal_and_flag_is_in_the_manifest(monkeypatch):
    server = _server(monkeypatch, enabled=False)
    assert server._route_profile().manifest()["v1_activation_directives"] is False
    _, _, error = server._validate_v1_request(_request(CAPTURE))
    assert error["code"] == "REQUEST_LIFETIME_UNSUPPORTED"
    server = _server(monkeypatch, enabled=True)
    assert server._route_profile().manifest()["v1_activation_directives"] is True


def test_flag_on_accepts_own_session_plain_forwards_only(monkeypatch):
    server = _server(monkeypatch, enabled=True)
    session, epoch, error = server._validate_v1_request(_request(CAPTURE))
    assert (session, epoch, error) == ("s", 1, None)
    patch = {"patch": [{"module": "0", "state_id": "a", "session_id": "s"}]}
    assert server._validate_v1_request(_request(patch))[2] is None
    refused = [
        _request({"capture": [{"module": "0", "state_id": "a", "session_id": "other"}]}),
        _request({"capture": [{"module": "0", "state_id": "a"}]}),
        _request({"capture": []}),
        _request({"stage": []}),
        _request(CAPTURE, _execution_phase="decode"),
        _request(CAPTURE, _generation_params={"max_new_tokens": 2}),
    ]
    for request in refused:
        _, _, error = server._validate_v1_request(request)
        assert error is not None and error["code"] == "REQUEST_LIFETIME_UNSUPPORTED", request


def test_executor_lends_the_request_hold_to_the_store(monkeypatch):
    import djinn.server.persistent_state_store as stores
    from djinn.server.hybrid_executor import HybridExecutor
    lent = []

    class Store:
        @contextlib.contextmanager
        def request_scope(self, hold):
            lent.append(hold)
            yield

    monkeypatch.setattr(stores, "get_persistent_state_store", lambda: Store())
    with HybridExecutor._activation_request_scope(None):
        pass
    hold = object()
    with HybridExecutor._activation_request_scope(hold):
        pass
    assert lent == [hold]


@pytest.mark.asyncio
async def test_v1_capture_persists_only_under_the_request_hold(monkeypatch):
    """A real capture on a V1 session: refused without the request scope (the
    store will not mint state for a lease-bound V1 session), persisted under
    the hold's authority with it, and the hold's session only."""
    import time
    import torch
    import djinn.server.persistent_state_store as stores
    from djinn.server.activation_hooks import ActivationSession
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.persistent_state_store import PersistentStateStore
    from tests.request_lifetime_harness import build_harness
    monkeypatch.setenv("DJINN_OFFLOOP_MODEL_LAUNCH", "0")
    harness = build_harness(monkeypatch)
    store = PersistentStateStore(device="cpu", host_capacity_bytes=1024 ** 2,
                                 session_manager=harness.manager)
    monkeypatch.setattr(stores, "get_persistent_state_store", lambda: store)
    model = torch.nn.Sequential(torch.nn.Identity())
    value = torch.arange(8.).reshape(1, 2, 4)
    hold = harness.manager.admit_request("s", 1, "capture", time.monotonic() + 60)
    hold.grant_started()
    try:
        with pytest.raises(Exception):
            with ActivationSession(model, CAPTURE, store=store):
                model(value)
        assert not store._entries
        with HybridExecutor._activation_request_scope(hold), ActivationSession(model, CAPTURE):
            model(value)
        assert set(store._entries) == {"a"} and store._entries["a"].session_id == "s"
        assert torch.equal(store.read(state_id="a", session_id="s"), value)
        foreign = {"capture": [{"module": "0", "state_id": "b", "session_id": "other"}]}
        with pytest.raises(Exception):
            with HybridExecutor._activation_request_scope(hold), ActivationSession(model, foreign):
                model(value)
        assert set(store._entries) == {"a"}
    finally:
        store.release_session("s")
        hold.release()
        harness.manager.discharge_terminal_obligation(hold)
        harness.shutdown()


# -- D6: inline patch values and returned captures -----------------------------

def test_v1_validator_accepts_inline_values_and_returns(monkeypatch):
    server = _server(monkeypatch, enabled=True)
    ok = {"capture": [{"module": "0", "state_id": "a", "session_id": "s", "return": True}],
          "patch": [{"module": "1", "value": "v", "session_id": "s"}]}
    assert server._validate_v1_request(_request(ok))[2] is None
    for bad in ({"patch": [{"module": "0", "value": "v", "state_id": "a", "session_id": "s"}]},
                {"patch": [{"module": "0", "session_id": "s"}]},
                {"capture": [{"module": "0", "state_id": "a", "session_id": "s", "return": "yes"}]},
                {"patch": [{"module": "0", "value": ["v"], "session_id": "s"}]}):
        assert server._validate_v1_request(_request(bad))[2]["code"] == "REQUEST_LIFETIME_UNSUPPORTED"


def test_inline_patch_value_equals_state_patch_and_values_are_popped():
    import torch
    from djinn.server.activation_hooks import ActivationSession, VALUE_INPUT_PREFIX, values_from_inputs
    from djinn.server.persistent_state_store import PersistentStateStore
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    x, source = torch.randn(1, 3, 4), torch.randn(1, 3, 4)
    store = PersistentStateStore(device="cpu")
    store.persist(state_id="p", session_id="s", tensor=source)
    with torch.no_grad():
        with ActivationSession(model, {"patch": [{"module": "0", "state_id": "p", "session_id": "s"}]},
                               store=store):
            via_state = model(x)
        inputs = {"input_ids": x, VALUE_INPUT_PREFIX + "v": source.clone()}
        values = values_from_inputs(inputs)
        assert list(inputs) == ["input_ids"] and set(values) == {"v"}
        with ActivationSession(model, {"patch": [{"module": "0", "value": "v", "session_id": "s"}]},
                               store=store, values=values):
            via_value = model(x)
    assert torch.equal(via_state, via_value)


def test_returned_captures_are_read_back_within_the_cap(monkeypatch):
    import torch
    import djinn.server.persistent_state_store as stores
    from djinn.server.activation_hooks import ActivationSession
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.server import DjinnServer
    from djinn.server.persistent_state_store import PersistentStateStore
    store = PersistentStateStore(device="cpu")
    monkeypatch.setattr(stores, "get_persistent_state_store", lambda: store)
    model = torch.nn.Sequential(torch.nn.Identity())
    value = torch.arange(8.).reshape(1, 2, 4)
    directives = {"capture": [{"module": "0", "state_id": "a", "session_id": "s", "return": True}]}
    session = ActivationSession(model, directives, store=store)
    with session:
        model(value)
    assert session.returned_states == [("a", "s")]
    executor = object.__new__(HybridExecutor)
    values, omitted = executor._returned_captures(session.returned_states, None)
    assert omitted is None and torch.equal(values["a"], value)
    monkeypatch.setenv("DJINN_V1_CAPTURE_RETURN_MAX_BYTES", "16")
    assert executor._returned_captures(session.returned_states, None) == (None, "returned captures exceed 16 bytes")
    merged = DjinnServer._attach_returned_activations(torch.ones(2), values)
    assert set(merged) == {"output", "activation:a"}
    assert DjinnServer._attach_returned_activations(torch.ones(2), None).shape == (2,)


def test_d6_tensors_round_trip_over_the_execution_wire():
    """Inline values ride as request tensors; returned captures as response tensors."""
    import torch
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as wire
    from djinn.server.activation_hooks import VALUE_INPUT_PREFIX
    directives = {"patch": [{"module": "0", "value": "v", "session_id": "s"}]}
    value = torch.randn(1, 3, 4)
    data = wire.serialize_execute_request(
        "fp", {"input_ids": torch.ones(1, 3, dtype=torch.long), VALUE_INPUT_PREFIX + "v": value},
        extra_metadata={"activation_directives": directives, "session_id": "s", "epoch": 1})
    fingerprint, inputs, _profile, extras = wire.deserialize_execute_request(data)
    assert torch.equal(inputs[VALUE_INPUT_PREFIX + "v"], value) and extras["activation_directives"] == directives
    result = {"output": torch.ones(2), "activation:a": torch.arange(4.)}
    decoded, _metrics, status, _message = wire.deserialize_execute_response(wire.serialize_execute_response(result))
    assert status == "success" and set(decoded) == set(result)
    assert torch.equal(decoded["activation:a"], result["activation:a"])


def test_unknown_directive_fields_are_refused_not_ignored(monkeypatch):
    """Fail-open gap (emerging_cpu_20261130): an unknown field was silently ignored, so
    {"where": "input"} captured the module's OUTPUT. V1 must refuse what it cannot honour."""
    server = _server(monkeypatch, enabled=True)
    full_capture = {"module": "0", "state_id": "a", "session_id": "s", "name": "n", "positions": [0],
                    "output_index": 0, "return": True}
    full_patch = {"module": "0", "state_id": "a", "session_id": "s", "positions": [0], "output_index": 0}
    inline_patch = {"module": "0", "value": "v", "session_id": "s", "positions": [0], "output_index": 0}
    for ok in ({"capture": [full_capture]}, {"patch": [full_patch]}, {"patch": [inline_patch]}):
        assert server._validate_v1_request(_request(ok))[2] is None, ok
    refused = [
        {"capture": [{**full_capture, "where": "input"}]},
        {"capture": [{**full_capture, "value": "v"}]},          # a capture has no inline source
        {"patch": [{**full_patch, "return": True}]},             # a patch returns nothing
        {"patch": [{**full_patch, "name": "n"}]},
        {"patch": [{**inline_patch, "mode": "add"}]},
    ]
    for directives in refused:
        _, _, error = server._validate_v1_request(_request(directives))
        assert error is not None and error["code"] == "REQUEST_LIFETIME_UNSUPPORTED", directives
