"""Declarative server-side compute-and-publish contract."""

from contextlib import nullcontext

import pytest
import torch

from djinn.core.state_program import (
    STATE_PROGRAM_SCHEMA_VERSION,
    state_program_batch_digest,
    state_program_digest,
)
from djinn.core.state_transition_chain import transition_chain_link
from djinn.core import persistent_state
from djinn.core.secure_serializer import SecureSerializer
from djinn.server.persistent_state_store import (
    PersistentStateStore,
    StateTransitionCollision,
    StateVersionConflict,
)
from djinn.server.state_program_executor import (
    InvalidStateProgram,
    execute_state_program,
    execute_state_program_batch,
    validate_state_program,
)


class TinyExecutor:
    def __init__(self):
        self.calls = 0

    def execute(self, request, input_data, *, return_device=False):
        assert return_device is True
        self.calls += 1
        values = {int(key): tensor for key, tensor in input_data.items()}
        for operation in request["operations"]:
            inputs = []
            for item in operation["inputs"]:
                if isinstance(item, dict):
                    inputs.append(item["value"])
                else:
                    inputs.append(values[item])
            if operation["operation"] == "aten::add":
                result = inputs[0] + inputs[1]
            elif operation["operation"] == "aten::mul":
                result = inputs[0] * inputs[1]
            else:  # pragma: no cover - validator is tested independently
                raise AssertionError(operation["operation"])
            values[operation["op_id"]] = result
        return {output_id: values[output_id] for output_id in request["output_ids"]}


def _request(*, input_value=3.0, transition_id="step-1"):
    request = {
        "schema_version": STATE_PROGRAM_SCHEMA_VERSION,
        "session_id": "session",
        "transition_id": transition_id,
        "expected_versions": {"a": 0, "b": 0},
        "state_inputs": {1: "a", 2: "b"},
        "input_tensors": {3: torch.tensor([input_value])},
        "operations": [
            {"op_id": 4, "operation": "aten::add", "inputs": [1, 3], "kwargs": {}},
            {
                "op_id": 5,
                "operation": "aten::mul",
                "inputs": [2, {"type": "scalar", "value": 2.0}],
                "kwargs": {},
            },
        ],
        "state_outputs": {"a": 4, "b": 5},
        "result_outputs": {"new_a": 4},
    }
    request["program_digest"] = state_program_digest(
        session_id=request["session_id"],
        transition_id=request["transition_id"],
        expected_versions=request["expected_versions"],
        operations=request["operations"],
        state_inputs=request["state_inputs"],
        state_outputs=request["state_outputs"],
        input_tensors=request["input_tensors"],
        result_outputs=request["result_outputs"],
    )
    return request


@pytest.fixture
def store():
    value = PersistentStateStore(device=torch.device("cpu"), session_manager=None)
    value.persist(state_id="a", session_id="session", tensor=torch.tensor([1.0]))
    value.persist(state_id="b", session_id="session", tensor=torch.tensor([2.0]))
    return value


def test_state_program_computes_once_publishes_all_and_replays_receipt(store):
    executor = TinyExecutor()
    request = _request()

    first = execute_state_program(
        store=store, executor=executor, request=request, publication_guard=nullcontext
    )
    replay = execute_state_program(
        store=store, executor=executor, request=request, publication_guard=nullcontext
    )

    assert executor.calls == 1
    assert first["versions"] == replay["versions"] == {"a": 1, "b": 1}
    assert first["replayed"] is False and replay["replayed"] is True
    assert first["program_digest"] == request["program_digest"]
    assert first["output_digest"] == replay["output_digest"]
    assert first["server_resource_receipt"] == {
        "device_type": "cpu",
        "resident_state_bytes_before": 8,
        "ordinary_input_bytes": 4,
        "replacement_bytes": 8,
        "complete_tensor_accounting": True,
    }
    assert replay["server_resource_receipt"] == first["server_resource_receipt"]
    assert torch.equal(first["results"]["new_a"], torch.tensor([4.0]))
    assert torch.equal(replay["results"]["new_a"], torch.tensor([4.0]))
    assert store.read(state_id="a", session_id="session").item() == 4.0
    assert store.read(state_id="b", session_id="session").item() == 4.0


def _batch_request(*, second_input=5.0):
    template = _request()
    steps = [
        {
            "transition_id": "batch-step-1",
            "expected_versions": {"a": 0, "b": 0},
            "input_tensors": {3: torch.tensor([3.0])},
            "chain_step": None,
        },
        {
            "transition_id": "batch-step-2",
            "expected_versions": {"a": 1, "b": 1},
            "input_tensors": {3: torch.tensor([second_input])},
            "chain_step": None,
        },
    ]
    request = {
        "schema_version": STATE_PROGRAM_SCHEMA_VERSION,
        "session_id": "session",
        "state_inputs": template["state_inputs"],
        "operations": template["operations"],
        "state_outputs": template["state_outputs"],
        "result_outputs": {},
        "steps": steps,
    }
    request["batch_digest"] = state_program_batch_digest(
        session_id=request["session_id"],
        operations=request["operations"],
        state_inputs=request["state_inputs"],
        state_outputs=request["state_outputs"],
        result_outputs=request["result_outputs"],
        steps=steps,
    )
    return request


def test_state_program_batch_publishes_each_step_and_replays_committed_prefix(store):
    executor = TinyExecutor()
    request = _batch_request()

    first = execute_state_program_batch(
        store=store, executor=executor, request=request, publication_guard=nullcontext
    )
    replay = execute_state_program_batch(
        store=store, executor=executor, request=request, publication_guard=nullcontext
    )

    assert executor.calls == 2
    assert first["versions"] == replay["versions"] == {"a": 2, "b": 2}
    assert first["replayed_steps"] == 0
    assert replay["replayed_steps"] == 2
    assert [item["replayed"] for item in replay["receipts"]] == [True, True]
    assert store.read(state_id="a", session_id="session").item() == 9.0
    assert store.read(state_id="b", session_id="session").item() == 8.0

    changed_suffix = _batch_request(second_input=6.0)
    with pytest.raises(StateTransitionCollision):
        execute_state_program_batch(
            store=store,
            executor=executor,
            request=changed_suffix,
            publication_guard=nullcontext,
        )
    assert executor.calls == 2


def test_state_program_batch_rejects_malformed_suffix_before_publication(store):
    executor = TinyExecutor()
    request = _batch_request()
    request["steps"][1]["input_tensors"] = {1: torch.tensor([5.0])}
    request["batch_digest"] = state_program_batch_digest(
        session_id=request["session_id"],
        operations=request["operations"],
        state_inputs=request["state_inputs"],
        state_outputs=request["state_outputs"],
        result_outputs=request["result_outputs"],
        steps=request["steps"],
    )

    with pytest.raises(InvalidStateProgram):
        execute_state_program_batch(
            store=store, executor=executor, request=request, publication_guard=nullcontext
        )

    assert executor.calls == 0
    assert store.read(state_id="a", session_id="session").item() == 1.0
    assert store.read(state_id="b", session_id="session").item() == 2.0


def test_state_program_batch_retry_replays_prefix_after_mid_batch_failure(store):
    class FailOnSecond(TinyExecutor):
        def execute(self, request, input_data, *, return_device=False):
            if self.calls == 1:
                raise RuntimeError("injected second-step failure")
            return super().execute(
                request, input_data, return_device=return_device
            )

    request = _batch_request()
    failing = FailOnSecond()
    with pytest.raises(RuntimeError, match="injected second-step failure"):
        execute_state_program_batch(
            store=store,
            executor=failing,
            request=request,
            publication_guard=nullcontext,
        )
    assert failing.calls == 1
    assert store.read(state_id="a", session_id="session").item() == 4.0
    assert store.read(state_id="b", session_id="session").item() == 4.0

    resumed = TinyExecutor()
    result = execute_state_program_batch(
        store=store,
        executor=resumed,
        request=request,
        publication_guard=nullcontext,
    )
    assert resumed.calls == 1
    assert [item["replayed"] for item in result["receipts"]] == [True, False]
    assert result["versions"] == {"a": 2, "b": 2}
    assert store.read(state_id="a", session_id="session").item() == 9.0
    assert store.read(state_id="b", session_id="session").item() == 8.0


def test_state_program_batch_wire_roundtrip_reconstructs_nested_step_tensors(store):
    request = _batch_request()
    batch_inputs = {}
    wire_steps = []
    for index, step in enumerate(request["steps"]):
        keys = {}
        for tensor_id, tensor in step["input_tensors"].items():
            wire_key = f"{index}:{tensor_id}"
            keys[str(tensor_id)] = wire_key
            batch_inputs[wire_key] = tensor
        wire_steps.append(
            {key: value for key, value in step.items() if key != "input_tensors"}
            | {"input_tensor_keys": keys}
        )
    wire_request = {
        **{key: value for key, value in request.items() if key != "steps"},
        "steps": wire_steps,
        "batch_input_tensors": batch_inputs,
    }
    decoded = SecureSerializer.deserialize_request(
        SecureSerializer.serialize_request(wire_request)
    )

    result = execute_state_program_batch(
        store=store,
        executor=TinyExecutor(),
        request=decoded,
        publication_guard=nullcontext,
    )

    assert result["versions"] == {"a": 2, "b": 2}
    assert store.read(state_id="a", session_id="session").item() == 9.0


def test_state_program_collision_and_stale_version_do_not_execute_or_publish(store):
    executor = TinyExecutor()
    execute_state_program(store=store, executor=executor, request=_request())
    with pytest.raises(StateTransitionCollision):
        execute_state_program(
            store=store, executor=executor, request=_request(input_value=9.0)
        )
    assert executor.calls == 1

    stale = _request(transition_id="step-2")
    with pytest.raises(StateVersionConflict):
        execute_state_program(store=store, executor=executor, request=stale)
    assert executor.calls == 1
    assert store.read(state_id="a", session_id="session").item() == 4.0
    assert store.read(state_id="b", session_id="session").item() == 4.0


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda request: request["operations"][0].update(operation="python::eval"), "aten"),
        (lambda request: request["operations"][0].update(inputs=[99]), "unavailable"),
        (lambda request: request.update(state_outputs={"unknown": 4}), "subset"),
        (lambda request: request.update(schema_version=99), "schema"),
    ],
)
def test_state_program_validation_fails_closed(mutation, match):
    request = _request()
    mutation(request)
    with pytest.raises(InvalidStateProgram, match=match):
        validate_state_program(request)


def test_program_digest_binds_graph_versions_and_complete_input_bytes():
    base = _request()
    changed = _request(input_value=4.0)
    reordered_versions = _request()
    reordered_versions["expected_versions"] = {"b": 0, "a": 0}
    assert base["program_digest"] != changed["program_digest"]
    assert base["program_digest"] == state_program_digest(
        session_id=reordered_versions["session_id"],
        transition_id=reordered_versions["transition_id"],
        expected_versions=reordered_versions["expected_versions"],
        operations=reordered_versions["operations"],
        state_inputs=reordered_versions["state_inputs"],
        state_outputs=reordered_versions["state_outputs"],
        input_tensors=reordered_versions["input_tensors"],
        result_outputs=reordered_versions["result_outputs"],
    )


def test_worker_transition_chain_receipt_matches_complete_reference_and_replays(store):
    executor = TinyExecutor()
    request = _request()
    prior = "0" * 64
    request.update(
        chain_step=0,
        prior_chain_digest=prior,
        chain_input_names={3: "input"},
        chain_state_names={"a": "a", "b": "b"},
    )
    request["program_digest"] = state_program_digest(
        session_id=request["session_id"],
        transition_id=request["transition_id"],
        expected_versions=request["expected_versions"],
        operations=request["operations"],
        state_inputs=request["state_inputs"],
        state_outputs=request["state_outputs"],
        input_tensors=request["input_tensors"],
        result_outputs=request["result_outputs"],
        chain_step=0,
        prior_chain_digest=prior,
        chain_input_names={3: "input"},
        chain_state_names={"a": "a", "b": "b"},
    )
    expected = transition_chain_link(
        step=0,
        prior_digest=prior,
        inputs={"input": torch.tensor([3.0])},
        state={"a": torch.tensor([4.0]), "b": torch.tensor([4.0])},
    )

    first = execute_state_program(store=store, executor=executor, request=request)
    replay = execute_state_program(store=store, executor=executor, request=request)

    assert first["transition_chain_digest"] == expected
    assert replay["transition_chain_digest"] == expected
    assert executor.calls == 1


def test_public_state_program_binds_handles_and_updates_versions(monkeypatch):
    observed = {}

    class Coordinator:
        async def execute_remote_state_program(self, **kwargs):
            observed.update(kwargs)
            return {
                "status": "success",
                "versions": {"a": 3, "b": 5},
                "results": {"visible": torch.tensor([9.0])},
            }

    monkeypatch.setattr(persistent_state, "_require_coordinator", lambda: Coordinator())
    monkeypatch.setattr(persistent_state, "_current_session_id", lambda: "session")
    first = persistent_state.PersistentTensor(
        state_id="a", session_id="session", name="a", shape=torch.Size([1]),
        dtype=torch.float32, epoch=4, version=2,
    )
    second = persistent_state.PersistentTensor(
        state_id="b", session_id="session", name="b", shape=torch.Size([1]),
        dtype=torch.float32, epoch=4, version=4,
    )
    operations = [
        {"op_id": 4, "operation": "aten::add", "inputs": [1, 3], "kwargs": {}},
        {"op_id": 5, "operation": "aten::mul", "inputs": [2, 3], "kwargs": {}},
    ]

    receipt = persistent_state.execute_state_program(
        state_inputs={1: first, 2: second},
        input_tensors={3: torch.tensor([2.0])},
        operations=operations,
        state_outputs={first: 4, second: 5},
        result_outputs={"visible": 4},
        transition_id="program-step",
    )

    assert receipt["results"]["visible"].item() == 9.0
    assert observed["expected_versions"] == {"a": 2, "b": 4}
    assert observed["state_inputs"] == {1: "a", 2: "b"}
    assert observed["state_outputs"] == {"a": 4, "b": 5}
    assert observed["epoch"] == 4
    assert first.version == 3 and second.version == 5


def test_public_state_program_batch_predicts_each_version_and_updates_handles(monkeypatch):
    observed = {}

    class Coordinator:
        async def execute_remote_state_program_batch(self, **kwargs):
            observed.update(kwargs)
            return {
                "status": "success",
                "versions": {"a": 4, "b": 6},
                "receipts": [{"replayed": False}, {"replayed": False}],
            }

    monkeypatch.setattr(persistent_state, "_require_coordinator", lambda: Coordinator())
    monkeypatch.setattr(persistent_state, "_current_session_id", lambda: "session")
    first = persistent_state.PersistentTensor(
        state_id="a", session_id="session", name="a", shape=torch.Size([1]),
        dtype=torch.float32, epoch=4, version=2,
    )
    second = persistent_state.PersistentTensor(
        state_id="b", session_id="session", name="b", shape=torch.Size([1]),
        dtype=torch.float32, epoch=4, version=4,
    )

    receipt = persistent_state.execute_state_program_batch(
        state_inputs={1: first, 2: second},
        input_steps=[{3: torch.tensor([2.0])}, {3: torch.tensor([3.0])}],
        operations=[
            {"op_id": 4, "operation": "aten::add", "inputs": [1, 3], "kwargs": {}},
            {"op_id": 5, "operation": "aten::mul", "inputs": [2, 3], "kwargs": {}},
        ],
        state_outputs={first: 4, second: 5},
        transition_ids=["step-1", "step-2"],
    )

    assert receipt["versions"] == {"a": 4, "b": 6}
    assert observed["steps"][0]["expected_versions"] == {"a": 2, "b": 4}
    assert observed["steps"][1]["expected_versions"] == {"a": 3, "b": 5}
    assert observed["epoch"] == 4
    assert first.version == 4 and second.version == 6
