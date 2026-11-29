"""CPU controls for the generic central comparator, including real framing."""
import contextlib
import json
import socket
import threading

import pytest
import torch

from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from OSDI_Evaluation.transformer_full.central_generic import (
    CentralSession, GenericCentralRuntime, SCHEMA, deduplicate_model_state, serve_connection,
)


@contextlib.contextmanager
def running(runtime):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.settimeout(0.05)
    stopped = threading.Event()
    failures = []

    def loop():
        try:
            while not stopped.is_set():
                try:
                    connection, _ = listener.accept()
                except socket.timeout:
                    continue
                with connection:
                    serve_connection(connection, runtime)
        except Exception as error:
            failures.append(error)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield "%s:%s" % listener.getsockname()
    finally:
        stopped.set()
        thread.join(timeout=5)
        listener.close()
        assert not thread.is_alive()
        assert not failures


def request(runtime, session_id=None, payload=b"", **fields):
    value = dict(schema=SCHEMA, request_id="test", **fields)
    if session_id is not None:
        value["session_id"] = session_id
    return runtime.handle(value, payload)


def test_generic_real_rpc_nested_repeated_outputs_and_rebinding():
    runtime = GenericCentralRuntime({"weight": torch.arange(4.)})
    with running(runtime) as address, CentralSession(address) as session:
        assert session.model_names == ("weight",)
        value = session.tensor(torch.arange(4.))

        def program(item, weight):
            first = item + weight
            second = item + 10
            return {"z": [second, first, second], "a": (first.sum(), second.view(2, 2))}

        plan = session.capture(program, value, *session.model_state)
        observed = plan.observe(session, value, *session.model_state)
        assert torch.equal(observed["z"][0], torch.arange(4.) + 10)
        assert torch.equal(observed["z"][1], torch.arange(4.) * 2)
        assert observed["z"][0] is observed["z"][2]
        assert observed["a"][0].item() == 12
        other = session.tensor(torch.arange(4.) + 100)
        many = plan.observe_many(session, [(value, *session.model_state), (other, *session.model_state)])
        assert torch.equal(many[1]["z"][1], torch.arange(4.) * 2 + 100)
        assert many[1]["z"][0] is many[1]["z"][2]
        retained = plan.run(session, other, *session.model_state)
        assert torch.equal(retained["z"][0].materialize(), torch.arange(4.) + 110)
        assert retained["z"][0] is retained["z"][2]
        assert retained["z"][0].storage_id == retained["a"][1].storage_id
        session.release(retained["z"][0], retained["z"][1], retained["a"][0], retained["a"][1])
        assert session.stats()["handles"] == 3
        assert session.bytes_received > 0 and session.bytes_sent > 0
        assert not torch.cuda.is_initialized()
    assert session.close_stats["private_tensor_bytes"] == 0
    assert runtime.stats()["sessions"] == runtime.stats()["handles"] == 0
    assert runtime.stats()["model_bytes"] == runtime.stats()["unique_tensor_bytes"] == 16


def test_generic_real_rpc_lexicographic_export_order_and_typed_factories():
    runtime = GenericCentralRuntime({})
    with running(runtime) as address, CentralSession(address) as session:
        value = session.tensor(torch.ones(4))
        mask = session.tensor(torch.tensor([True, False, True, False]))

        def program(item, condition):
            values = tuple(item + index for index in range(12))
            indices = torch.arange(0, 4, dtype=torch.int64)
            return values, torch.where(condition, values[3], values[7]), indices

        plan = session.capture(program, value, mask)
        outputs = plan.observe_many(session, [(value, mask), (value, mask)])
        assert [item[0].item() for item in outputs[0][0]] == list(range(1, 13))
        assert torch.equal(outputs[1][1], torch.tensor([4., 8., 4., 8.]))
        assert outputs[0][2].dtype == torch.int64


def test_generic_shared_model_survives_independent_session_close():
    base = torch.arange(8.)
    runtime = GenericCentralRuntime({"whole": base, "view": base[:4]})
    with running(runtime) as address, CentralSession(address) as first, CentralSession(address) as second:
        assert first.model_state[0].storage_id == second.model_state[0].storage_id
        assert runtime.stats()["unique_tensor_bytes"] == 32
        assert runtime.stats()["logical_tensor_bytes"] == 64
        first.close()
        plan = second.capture(lambda weight: weight + 2, second.model_state[0])
        assert torch.equal(plan.observe(second, second.model_state[0]), base + 2)
    assert runtime.stats()["unique_tensor_bytes"] == 32
    assert runtime.stats()["private_tensor_bytes"] == 0
    assert runtime.stats()["plans"] == 0


def test_model_content_dedup_preserves_typed_values_and_capture_aliases():
    original = torch.arange(4.)
    cpu_state = {"first": original, "equal": original.clone(),
                 "reshaped": original.clone().view(2, 2),
                 "other": original + 1,
                 "integer": original.to(torch.int64),
                 "bias_a": torch.tensor(-10000.), "bias_b": torch.tensor(-10000.)}
    state, diagnostics = deduplicate_model_state(cpu_state, "cpu")
    assert tuple(state) == tuple(cpu_state)
    for name in state:
        assert torch.equal(state[name], cpu_state[name])
    assert state["first"].untyped_storage()._cdata == state["equal"].untyped_storage()._cdata
    assert state["first"].untyped_storage()._cdata == state["reshaped"].untyped_storage()._cdata
    assert state["first"].untyped_storage()._cdata != original.untyped_storage()._cdata
    assert diagnostics["model_unique_uploads"] == 4
    assert diagnostics["model_deduplicated_bindings"] == 3
    assert diagnostics["model_uploaded_unique_bytes"] == 68
    runtime = GenericCentralRuntime(state)
    with running(runtime) as address, CentralSession(address) as session:
        first, equal, reshaped = session.model_state[:3]
        assert first is not equal
        assert first.storage_id == equal.storage_id == reshaped.storage_id
        plan = session.capture(lambda a, b, matrix: (a + b, matrix + 2), first, equal, reshaped)
        outputs = plan.observe(session, first, equal, reshaped)
        assert torch.equal(outputs[0], original * 2)
        assert torch.equal(outputs[1], original.view(2, 2) + 2)
        assert plan.capture._spec["guards"][0]["backing"] == plan.capture._spec["guards"][1]["backing"]
    assert runtime.stats()["private_tensor_bytes"] == 0
    assert runtime.stats()["unique_tensor_bytes"] == 68


def test_generic_rejects_bad_invocation_before_execution():
    runtime = GenericCentralRuntime({})
    with running(runtime) as address, CentralSession(address) as session:
        value = session.tensor(torch.ones(4))
        plan = session.capture(lambda item: item + 1, value)
        with pytest.raises(ValueError, match="bounded"):
            plan.observe_many(session, [(value,)] * 9)
        other = session.tensor(torch.ones(5))
        with pytest.raises(ValueError, match="metadata"):
            plan.observe(session, other)
        with pytest.raises(RemoteTensorV2Error, match="capture"):
            value + 1
        assert runtime.executions == 0
        assert torch.equal(plan.observe(session, value), torch.full((4,), 2.))


def test_generic_run_preserves_existing_input_and_repeated_objects():
    runtime = GenericCentralRuntime({})
    with running(runtime) as address, CentralSession(address) as session:
        value = session.tensor(torch.ones(4))
        plan = session.capture(lambda item: (item, item + 2, item), value)
        existing, result, repeated = plan.run(session, value)
        assert existing is repeated is value
        assert session.stats()["handles"] == 2
        assert torch.equal(result.materialize(), torch.full((4,), 3.))


@pytest.mark.parametrize("change", ["schema", "operator", "shape", "arity", "write", "export_order"])
def test_generic_refuses_malformed_or_mutating_ir(change):
    runtime = GenericCentralRuntime({})
    with running(runtime) as address, CentralSession(address) as session:
        value = session.tensor(torch.ones(4))
        captured = RemoteTensorPlan.capture(session, lambda item: (item + 1, item + 2), value)
        spec = json.loads(captured._serialized)
        if change == "schema":
            spec["schema"] = "wrong"
        elif change == "operator":
            spec["nodes"][0]["operator"]["name"] = "sin"
        elif change == "shape":
            spec["exports"][spec["export_order"][0]]["shape"] = [5]
        elif change == "arity":
            spec["nodes"][0]["outputs"].append("group:extra")
        elif change == "write":
            mutated = RemoteTensorPlan.capture(session, lambda item: (item + 1).add_(1), value)
            spec = json.loads(mutated._serialized)
        elif change == "export_order":
            spec["export_order"].reverse()
        with pytest.raises((ValueError, KeyError, TypeError)):
            request(runtime, session.session_id, op="define_region", payload=json.dumps(spec).encode())
        assert runtime.definitions == runtime.executions == 0


def test_generic_enforces_owned_backing_and_host_response_budgets():
    runtime = GenericCentralRuntime({}, worker_bytes=24, host_bytes=8)
    with running(runtime) as address, CentralSession(address) as session:
        value = session.tensor(torch.ones(4))
        plan = session.capture(lambda item: item + 1, value)
        with pytest.raises(ValueError, match="host response"):
            request(runtime, session.session_id, op="invoke", plan=plan.key,
                    mode="observe", invocations=[[value.handle_id]])
        assert runtime.executions == 0
        with pytest.raises(ValueError, match="retained-backing"):
            request(runtime, session.session_id, op="upload", dtype="torch.float32",
                    shape=[4], immutable=False, payload=torch.ones(4).numpy().tobytes())
        with pytest.raises(ValueError, match="retained-backing"):
            request(runtime, session.session_id, op="invoke", plan=plan.key,
                    mode="run", invocations=[[value.handle_id]])
        assert runtime.stats()["unique_tensor_bytes"] == 16
        assert runtime.stats()["handles"] == 1


def test_generic_rejects_duplicate_json_and_unknown_operations():
    runtime = GenericCentralRuntime({})
    opened, _ = request(runtime, op="open")
    with pytest.raises(ValueError, match="duplicate"):
        request(runtime, opened["session_id"], op="define_region", payload=b'{"schema":1,"schema":2}')
    with pytest.raises(ValueError, match="unsupported"):
        request(runtime, opened["session_id"], op="head_intervention")
