"""Version, digest, and public-handle contract for atomic state transitions."""

import asyncio
from contextlib import contextmanager
import time

import torch

from djinn.core import persistent_state
from djinn.core.state_transition import state_transition_digest
from djinn.server import persistent_state_store
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.server import DjinnServer
import djinn.server.server as server_module
from djinn.errors import StateTransitionCollisionError


def test_transition_digest_binds_versions_metadata_and_complete_tensor_bytes():
    tensors = {
        "a": torch.tensor([1.0, 2.0]),
        "b": torch.tensor([3, 4], dtype=torch.int64),
    }
    base = state_transition_digest(
        session_id="session",
        transition_id="step",
        expected_versions={"a": 0, "b": 4},
        tensors=tensors,
    )

    assert base == state_transition_digest(
        session_id="session",
        transition_id="step",
        expected_versions={"b": 4, "a": 0},
        tensors={"b": tensors["b"], "a": tensors["a"]},
    )
    changed = tensors["a"].clone()
    changed[-1] = 9.0
    assert base != state_transition_digest(
        session_id="session",
        transition_id="step",
        expected_versions={"a": 0, "b": 4},
        tensors={"a": changed, "b": tensors["b"]},
    )
    assert base != state_transition_digest(
        session_id="session",
        transition_id="step",
        expected_versions={"a": 1, "b": 4},
        tensors=tensors,
    )

    scalar = state_transition_digest(
        session_id="session",
        transition_id="scalar-step",
        expected_versions={"residual_norm": 2},
        tensors={"residual_norm": torch.tensor(1.25)},
    )
    assert scalar != state_transition_digest(
        session_id="session",
        transition_id="scalar-step",
        expected_versions={"residual_norm": 2},
        tensors={"residual_norm": torch.tensor(1.5)},
    )


def test_public_multi_handle_commit_uses_observed_versions_and_updates_handles(monkeypatch):
    observed = {}

    class Coordinator:
        async def compare_and_swap_remote_states(self, **kwargs):
            observed.update(kwargs)
            return {
                "status": "success",
                "versions": {state_id: version + 1 for state_id, (version, _) in kwargs["updates"].items()},
                "replayed": False,
            }

    monkeypatch.setattr(persistent_state, "_require_coordinator", lambda: Coordinator())
    monkeypatch.setattr(persistent_state, "_current_session_id", lambda: "session")
    first = persistent_state.PersistentTensor(
        state_id="a", session_id="session", name="a", shape=torch.Size([1]),
        dtype=torch.float32, epoch=7, version=2,
    )
    second = persistent_state.PersistentTensor(
        state_id="b", session_id="session", name="b", shape=torch.Size([1]),
        dtype=torch.float32, epoch=7, version=5,
    )

    receipt = persistent_state.commit_state_transition(
        {first: torch.tensor([10.0]), second: torch.tensor([20.0])},
        transition_id="step-8",
    )

    assert receipt["versions"] == {"a": 3, "b": 6}
    assert {key: value[0] for key, value in observed["updates"].items()} == {
        "a": 2,
        "b": 5,
    }
    assert observed["transition_id"] == "step-8"
    assert observed["epoch"] == 7
    assert first.version == 3
    assert second.version == 6


def test_worker_recomputes_digest_and_replays_identical_transition(monkeypatch):
    store = PersistentStateStore(device=torch.device("cpu"), session_manager=None)
    store.persist(state_id="a", session_id="session", tensor=torch.tensor([1.0]))
    monkeypatch.setattr(
        persistent_state_store, "get_persistent_state_store", lambda: store
    )
    class SessionManager:
        @contextmanager
        def publication_guard(self, _session_id, _epoch):
            yield

    monkeypatch.setattr(server_module, "get_session_manager", lambda: SessionManager())
    server = DjinnServer.__new__(DjinnServer)
    server._accept_request_epoch = lambda _request, _session_id: None
    tensors = {"a": torch.tensor([2.0])}
    versions = {"a": 0}
    request = {
        "session_id": "session",
        "epoch": 0,
        "tensors": tensors,
        "expected_versions": versions,
        "transition_id": "step",
        "transition_digest": state_transition_digest(
            session_id="session",
            transition_id="step",
            expected_versions=versions,
            tensors=tensors,
        ),
    }

    first = asyncio.run(server._handle_compare_and_swap_state(request))
    replay = asyncio.run(server._handle_compare_and_swap_state(request))
    corrupt = asyncio.run(
        server._handle_compare_and_swap_state(
            {**request, "tensors": {"a": torch.tensor([3.0])}}
        )
    )

    assert first["status"] == "success" and first["replayed"] is False
    assert replay["status"] == "success" and replay["replayed"] is True
    assert corrupt["code"] == "STATE_TRANSITION_DIGEST_MISMATCH"
    assert store.read(state_id="a", session_id="session").tolist() == [2.0]


def test_worker_does_not_block_event_loop_while_staging_transition(monkeypatch):
    store = PersistentStateStore(device=torch.device("cpu"), session_manager=None)
    store.persist(state_id="a", session_id="session", tensor=torch.tensor([1.0]))
    original = store.compare_and_swap_many
    staging_interval = {}

    def deliberately_slow_staging(**kwargs):
        staging_interval["start"] = time.perf_counter()
        time.sleep(0.1)
        result = original(**kwargs)
        staging_interval["end"] = time.perf_counter()
        return result

    monkeypatch.setattr(store, "compare_and_swap_many", deliberately_slow_staging)
    monkeypatch.setattr(
        persistent_state_store, "get_persistent_state_store", lambda: store
    )

    class SessionManager:
        @contextmanager
        def publication_guard(self, _session_id, _epoch):
            yield

    monkeypatch.setattr(server_module, "get_session_manager", lambda: SessionManager())
    server = DjinnServer.__new__(DjinnServer)
    server._accept_request_epoch = lambda _request, _session_id: None
    tensors = {"a": torch.tensor([2.0])}
    versions = {"a": 0}
    request = {
        "session_id": "session",
        "epoch": 0,
        "tensors": tensors,
        "expected_versions": versions,
        "transition_id": "slow-step",
        "transition_digest": state_transition_digest(
            session_id="session",
            transition_id="slow-step",
            expected_versions=versions,
            tensors=tensors,
        ),
    }

    async def exercise():
        ticks = []

        async def ticker():
            for _ in range(20):
                ticks.append(time.perf_counter())
                await asyncio.sleep(0.01)

        response, _ = await asyncio.gather(
            server._handle_compare_and_swap_state(request), ticker()
        )
        return response, ticks

    response, ticks = asyncio.run(exercise())

    assert response["status"] == "success"
    assert any(
        staging_interval["start"] < tick < staging_interval["end"]
        for tick in ticks
    )


def test_client_maps_transition_id_collision_to_public_typed_error(monkeypatch):
    from djinn.core.coordinator import DjinnCoordinator
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.wire.transport.protocol import MessageType

    coordinator = DjinnCoordinator.__new__(DjinnCoordinator)
    coordinator._address_for = lambda _worker_id: "worker:1"
    coordinator._target_request = lambda request, _worker_id: request

    async def response(*_args, **_kwargs):
        payload = SecureSerializer.serialize_response(
            {
                "status": "error",
                "code": "STATE_TRANSITION_COLLISION",
                "reason": "transition_id_collision",
                "message": "transition step was reused with different bytes",
            }
        )
        return MessageType.ERROR, payload

    coordinator._send_tcp_request = response

    async def invoke():
        return await coordinator._state_request(
            MessageType.COMPARE_AND_SWAP_STATE,
            {"type": "COMPARE_AND_SWAP_STATE", "_request_id": "collision"},
        )

    try:
        asyncio.run(invoke())
    except StateTransitionCollisionError as exc:
        assert "different bytes" in str(exc)
    else:  # pragma: no cover - fail with a clearer contract message
        raise AssertionError("transition collision was not surfaced as a typed error")
