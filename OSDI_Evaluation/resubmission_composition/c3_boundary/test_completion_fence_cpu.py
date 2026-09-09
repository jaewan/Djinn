"""CPU control-flow tests for the live state-program exception-stream fence.

Real CPU store, real bounded ATen executor, and genuine later-operation failure.
Only the CUDA branch selector and stream are simulated. These tests establish
drain-before-borrow-release ordering, not that actual queued CUDA work drains.
"""
from contextlib import nullcontext

import pytest
import torch

from djinn.core.state_program import STATE_PROGRAM_SCHEMA_VERSION, state_program_digest
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.state_program_executor import execute_state_program
from djinn.server.subgraph_executor import SubgraphExecutor


def _request(*, later_failure=False):
    operations = [dict(op_id=2, operation="aten::add.Tensor",
                       inputs=[1, {"type": "scalar", "value": 10.0}], kwargs={})]
    if later_failure:
        operations.append(dict(op_id=3, operation="aten::view.default",
                               inputs=[2, {"type": "list", "value": [3]}], kwargs={}))
    request = dict(schema_version=STATE_PROGRAM_SCHEMA_VERSION, session_id="owner",
                   transition_id="step", expected_versions={"a": 0},
                   state_inputs={1: "a"}, input_tensors={}, operations=operations,
                   state_outputs={"a": operations[-1]["op_id"]}, result_outputs={})
    request["program_digest"] = state_program_digest(**{key: request[key] for key in (
        "session_id", "transition_id", "expected_versions", "state_inputs",
        "input_tensors", "operations", "state_outputs", "result_outputs")})
    return request


class DeviceBranchFacade:
    """Select only the executor's fence branch; all storage remains real CPU."""
    device = torch.device("cuda:0")

    def __init__(self, store):
        self._store = store

    def __getattr__(self, name):
        return getattr(self._store, name)


@pytest.fixture
def observed(monkeypatch):
    assert not torch.cuda.is_initialized()
    from djinn.frontend.core import execution_mode
    monkeypatch.setattr(execution_mode, "_worker_policy", None)
    store = PersistentStateStore(device=torch.device("cpu"), session_manager=None)
    store.persist(state_id="a", session_id="owner", tensor=torch.tensor([1.0, 2.0]))
    executor = SubgraphExecutor(0)
    executor.device = torch.device("cpu")
    order = []
    native_execute = executor.execute_bounded_program
    native_finish = store._finish_borrow_locked
    native_publish = store.compare_and_swap_many

    def execute(*args, **kwargs):
        order.append("execute")
        assert store._entries["a"].active_borrows == 1
        try:
            return native_execute(*args, **kwargs)
        finally:
            order.append("execute_return_or_raise")

    def finish(entry, tensor):
        order.append("borrow_release")
        return native_finish(entry, tensor)

    def publish(*args, **kwargs):
        order.append("publish")
        assert store._entries["a"].active_borrows == 0
        return native_publish(*args, **kwargs)

    class StreamSpy:
        def synchronize(self):
            order.append("current_stream_drain")
            assert store._entries["a"].active_borrows == 1

    def current_stream(device):
        assert device == torch.device("cuda:0")
        return StreamSpy()

    def no_device_wide_sync(*_args, **_kwargs):
        raise AssertionError("state-program fence must not synchronize the whole device")

    monkeypatch.setattr(executor, "execute_bounded_program", execute)
    monkeypatch.setattr(store, "_finish_borrow_locked", finish)
    monkeypatch.setattr(store, "compare_and_swap_many", publish)
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "synchronize", no_device_wide_sync)
    yield store, executor, order
    store.release_session("owner")
    assert store.stats()["entries"] == 0
    assert not torch.cuda.is_initialized()


def test_live_success_drains_current_stream_before_release_and_publication(observed):
    store, executor, order = observed
    receipt = execute_state_program(store=DeviceBranchFacade(store), executor=executor,
                                    request=_request(), publication_guard=nullcontext)
    assert order == ["execute", "execute_return_or_raise", "current_stream_drain",
                     "borrow_release", "publish"]
    assert receipt["versions"] == {"a": 1}
    assert store.read(state_id="a", session_id="owner").tolist() == [11.0, 12.0]


def test_live_later_aten_failure_drains_before_release_without_publication(observed):
    store, executor, order = observed
    with pytest.raises(RuntimeError, match="shape '\\[3\\]' is invalid"):
        execute_state_program(store=DeviceBranchFacade(store), executor=executor,
                              request=_request(later_failure=True), publication_guard=nullcontext)
    assert order == ["execute", "execute_return_or_raise", "current_stream_drain", "borrow_release"]
    value, version = store.read_versioned(state_id="a", session_id="owner")
    assert value.tolist() == [1.0, 2.0] and version == 0
    assert store._entries["a"].active_borrows == 0
    assert not store._transition_receipts


def test_real_cpu_execution_does_not_touch_cuda_fence(observed):
    store, executor, order = observed
    execute_state_program(store=store, executor=executor,
                          request=_request(), publication_guard=nullcontext)
    assert order == ["execute", "execute_return_or_raise", "borrow_release", "publish"]
