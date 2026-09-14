from __future__ import annotations

import threading

import pytest
import torch

from djinn.core.continuation_bundle import build_continuation
from djinn.server.session_manager import SessionManager
from djinn.tensor_process import (
    AdmittedRequest,
    ProcessAuthority,
    ProcessAuthorityError,
    ProcessPlacementError,
    ReleaseReceipt,
    SeedResult,
    StateVersionToken,
)
from djinn.tensor_process.process_state import (
    IncompleteProcessState,
    PreparedTransition,
    ProcessStateDescription,
)


def v2_identity(*, tensors, metadata, inputs):
    return {"tensors": tensors, "metadata": metadata, "outputs": {}}


def _bundle(session_id: str):
    return build_continuation(
        session_id=session_id, continuation_id="v2-continuation",
        tensors={"x": torch.ones(1)}, metadata={},
    )


class MemoryV2Backend:
    name = "memory-v2"
    contract_version = 2

    def __init__(self):
        self.items = {}
        self.bad_seed_identity = False
        self.mutate_on_place = False
        self.partial_release_once = False
        self.advance_entered = threading.Event()
        self.advance_continue = threading.Event()
        self.prepared = None
        self.release_calls = 0

    def _token(self, process_id, session_id, version=0):
        return StateVersionToken(
            self.name, process_id, session_id, version,
            f"root-{version}", "topology",
        )

    def seed(self, *, process_id, session_id, continuation):
        token_session = "wrong-session" if self.bad_seed_identity else session_id
        token = self._token(process_id, token_session)
        description = ProcessStateDescription(
            token_session, continuation.continuation_id, {}, {},
            ("resident",), 1, 0, token,
        )
        handle = object()
        self.items[handle] = [continuation, description]
        return SeedResult(handle, token, description)

    def describe(self, handle):
        if handle not in self.items:
            raise IncompleteProcessState("released")
        return self.items[handle][1]

    def snapshot(self, handle):
        return self.items[handle][0]

    def advance(self, handle, *, request, publication_guard):
        assert isinstance(request, AdmittedRequest)
        assert isinstance(request.transition, PreparedTransition)
        assert not hasattr(request.transition, "registry")
        self.prepared = request.transition
        self.admitted_request = request
        self.advance_entered.set()
        assert self.advance_continue.wait(timeout=5)
        return {"status": "success"}

    def place(self, handle, *, target):
        old = self.items[handle][1]
        token = old.state_token
        if self.mutate_on_place:
            token = self._token(token.process_id, token.session_id, token.root_version + 1)
        self.items[handle][1] = ProcessStateDescription(
            old.session_id, old.continuation_id, {}, {}, (target,),
            0 if target == "parked" else 1,
            1 if target == "parked" else 0, token,
        )
        return {}

    def release(self, handle):
        self.release_calls += 1
        if self.partial_release_once and self.release_calls == 1:
            return ReleaseReceipt(0, remaining_entries=1, resident_bytes=1)
        released = int(self.items.pop(handle, None) is not None)
        return ReleaseReceipt(released)

    def stats(self):
        return {
            "entries": len(self.items), "resident_states": len(self.items),
            "parked_states": 0,
        }


@pytest.fixture
def memory_runtime():
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    backend = MemoryV2Backend()
    authority = ProcessAuthority(sessions=sessions, state_backend=backend)
    try:
        yield authority, sessions, backend
    finally:
        sessions.cleanup_all()
        if not authority._processes:
            authority.close()
        sessions.close()


def test_custom_v2_backend_needs_no_persistent_store(memory_runtime):
    authority, _sessions, _backend = memory_runtime
    capability = authority.create_process("alice", _bundle("v2-no-store"))
    assert authority.state_version(capability).backend_schema == "memory-v2"
    assert authority.destroy(capability)["released_states"] == 1


def test_wrong_seed_identity_rolls_back_without_publication(memory_runtime):
    authority, sessions, backend = memory_runtime
    backend.bad_seed_identity = True
    with pytest.raises(Exception, match="identity|session"):
        authority.create_process("alice", _bundle("v2-wrong-seed"))
    assert authority._processes == {}
    assert authority._reserved_sessions == set()
    assert backend.items == {}
    assert sessions.get_session_info("v2-wrong-seed")["state"] in {"dead", "cleaned"}


def test_invalid_seed_partial_release_is_reaped_before_identifier_cleanup(memory_runtime):
    authority, sessions, backend = memory_runtime
    backend.bad_seed_identity = True
    backend.partial_release_once = True
    with pytest.raises(Exception):
        authority.create_process("alice", _bundle("v2-seed-reaper"))
    assert backend.items == {}
    assert authority._creation_states == {}
    assert authority._reserved_sessions == set()
    assert sessions.get_session_info("v2-seed-reaper")["state"] == "cleaned"


def test_prepared_inputs_are_owned_and_registry_is_opaque(memory_runtime):
    authority, _sessions, backend = memory_runtime
    capability = authority.create_process("alice", _bundle("v2-input-owning"))
    spec = authority.register_transition(
        name="v2-identity", implementation=v2_identity,
        input_schema={"value": "tensor"}, output_schema={},
    )
    offered = torch.tensor([1.0])
    errors = []

    def run():
        try:
            authority.advance(
                capability, transition_id="request", transition_digest=spec.digest,
                schema_version=spec.schema_version,
                expected_state=authority.state_version(capability),
                inputs={"value": offered},
            )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert backend.advance_entered.wait(timeout=5)
    offered.add_(10)
    assert backend.admitted_request.inputs["value"].item() == 1.0
    backend.advance_continue.set()
    thread.join(timeout=5)
    assert errors == []
    authority.destroy(capability)


def test_placement_refuses_a_mutated_logical_token(memory_runtime):
    authority, _sessions, backend = memory_runtime
    capability = authority.create_process("alice", _bundle("v2-bad-place"))
    backend.mutate_on_place = True
    with pytest.raises(ProcessPlacementError, match="logical state token"):
        authority.park(capability)
    backend.mutate_on_place = False
    authority.destroy(capability)


def test_partial_release_keeps_destroy_retryable(memory_runtime):
    authority, _sessions, backend = memory_runtime
    capability = authority.create_process("alice", _bundle("v2-partial-release"))
    backend.partial_release_once = True
    with pytest.raises(ProcessAuthorityError, match="retryable"):
        authority.destroy(capability)
    assert capability.process_id in authority._processes
    assert authority._processes[capability.process_id].destroying is True
    with pytest.raises(Exception, match="destruction|not found|in progress"):
        authority.state_version(capability)
    assert authority.destroy(capability)["destroyed"] is True


def test_shared_session_manager_exclusively_creates_one_process_incarnation():
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    backends = [MemoryV2Backend(), MemoryV2Backend()]
    authorities = [
        ProcessAuthority(sessions=sessions, state_backend=backend)
        for backend in backends
    ]
    barrier = threading.Barrier(2)
    successes = []
    failures = []

    def create(authority):
        try:
            barrier.wait(timeout=5)
            successes.append(
                (authority, authority.create_process("alice", _bundle("shared-id")))
            )
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=create, args=(authority,)) for authority in authorities]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert len(successes) == 1
    assert len(failures) == 1
    winner, capability = successes[0]
    winner.destroy(capability)
    for authority in authorities:
        authority.close()
    sessions.cleanup_all()
    sessions.close()


def test_destroy_retains_authenticated_retry_after_cleanup_callback_failure(memory_runtime):
    authority, sessions, _backend = memory_runtime
    capability = authority.create_process("alice", _bundle("cleanup-retry"))
    fail_once = {"armed": True}

    def failing_cleanup(_session_id):
        if fail_once["armed"]:
            fail_once["armed"] = False
            raise RuntimeError("planted cleanup failure")

    sessions.register_cleanup_callback(failing_cleanup)
    with pytest.raises(ProcessAuthorityError, match="cleanup.*retryable"):
        authority.destroy(capability)
    assert capability.process_id in authority._processes
    assert authority._processes[capability.process_id].destroying is True
    with pytest.raises(Exception, match="destruction|not found|in progress"):
        authority.state_version(capability)
    assert sessions.get_session_info("cleanup-retry")["state"] == "dead"
    assert authority.destroy(capability)["destroyed"] is True
