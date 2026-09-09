"""Adversarial safety contracts for the public guarded-capsule APIs.

These tests intentionally describe the repaired contract, not the permissive
behaviour of the first feasibility prototype.  They use only capsule/server/
client entry points and state returned by public properties.  Quota tests are
strict xfails until the corresponding public policy knobs exist; an XPASS is a
deliberate reminder to remove the marker and enroll the repaired mechanism.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping

import pytest
import torch

import djinn.server.guarded_capsule_rpc as capsule_rpc
from djinn.core.continuation_bundle import build_continuation
from djinn.server.guarded_capsule_rpc import (
    GuardedCapsuleRPCClient,
    GuardedCapsuleRPCServer,
)
from djinn.server.guarded_semantic_capsule import (
    GuardedCapsuleError,
    GuardedSemanticCapsule,
)
from djinn.server.storage_graph_m0_rpc import StorageGraphRPCError


class _ScalarModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.weight


def _increment_state(module, state, value):
    output = module(value)
    state["count"].add_(1)
    return output


def _replace_state(module, state, value):
    del module
    state["a"] = state["a"] + value
    return state["a"]


def _add_state_key(module, state, value):
    del module
    state["new"] = value.clone()
    return state["a"]


def _delete_state_key(module, state, value):
    del module, value
    del state["b"]
    return state["a"]


def _realias_state(module, state, value):
    del module, value
    state["b"] = state["a"]
    return state["a"]


def _large_replay_output(module, state, value):
    state["count"].add_(1)
    return module(value).expand(4096).clone()


def _echo_and_count(module, state, value):
    del module
    state["count"].add_(1)
    return value.clone()


def _training_step(module, state, value):
    del state
    module.zero_grad(set_to_none=True)
    loss = module(value).sum()
    loss.backward()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(parameter.grad, alpha=-0.01)
    return loss.detach()


def _capsule(
    body: Callable, persistent: Mapping[str, torch.Tensor],
    *, example: torch.Tensor | None = None, **kwargs,
) -> GuardedSemanticCapsule:
    example = torch.ones(()) if example is None else example
    return GuardedSemanticCapsule(
        module=_ScalarModule(), persistent_state=persistent, body=body,
        example_inputs=(example,), certified_no_external_effects=True,
        allow_guard_variants=False, **kwargs,
    )


def _state_digest(capsule: GuardedSemanticCapsule) -> tuple[tuple[str, ...], str]:
    state = capsule.persistent_state
    names = tuple(sorted(state))
    bundle = build_continuation(
        session_id="redteam", continuation_id="persistent-state",
        tensors={name: state[name] for name in names},
    )
    return names, bundle.digest


def _call_error(callable_: Callable[[], object]) -> BaseException | None:
    try:
        callable_()
    except BaseException as exc:  # the assertion below checks the public type
        return exc
    return None


def test_empty_rpc_request_id_refuses_without_execution_or_publication():
    capsule = _capsule(_increment_state, {"count": torch.zeros(())})
    before_state = _state_digest(capsule)
    before_versions = capsule.versions
    server = GuardedCapsuleRPCServer({"counter": capsule})
    server.start()
    try:
        with GuardedCapsuleRPCClient(*server.address, persistent=True) as client:
            error = _call_error(lambda: client.execute(
                "counter", (torch.ones(()),), request_id="",
            ))
    finally:
        server.close()

    assert isinstance(error, ValueError), (
        "the public client must reject an empty identity before transport"
    )
    assert "request" in str(error).lower() and "id" in str(error).lower()
    assert _state_digest(capsule) == before_state
    assert capsule.versions == before_versions


@pytest.mark.parametrize(
    "body,persistent",
    [
        (_replace_state, {"a": torch.zeros(()), "b": torch.ones(())}),
        (_add_state_key, {"a": torch.zeros(()), "b": torch.ones(())}),
        (_delete_state_key, {"a": torch.zeros(()), "b": torch.ones(())}),
        (_realias_state, {"a": torch.zeros(()), "b": torch.ones(())}),
    ],
    ids=("replace", "add", "delete", "re-alias"),
)
def test_python_persistent_topology_changes_refuse_without_publication(
    body: Callable, persistent: Mapping[str, torch.Tensor],
):
    capsule = _capsule(body, persistent)
    before_state = _state_digest(capsule)
    before_versions = capsule.versions

    error = _call_error(lambda: capsule.execute(
        torch.ones(()), request_id=f"persistent-{body.__name__}",
    ))

    assert isinstance(error, GuardedCapsuleError), (
        "a Python-level persistent-state topology change must be a typed, "
        "fail-closed capsule error"
    )
    assert _state_digest(capsule) == before_state
    assert capsule.versions == before_versions


def test_replay_quota_refuses_before_mutable_publication():
    signature = inspect.signature(GuardedSemanticCapsule)
    assert "max_replay_output_bytes" in signature.parameters
    capsule = _capsule(
        _large_replay_output, {"count": torch.zeros(())},
        max_replay_output_bytes=0,
    )
    before_state = _state_digest(capsule)
    before_versions = capsule.versions

    error = _call_error(lambda: capsule.execute(
        torch.ones(()), request_id="replay-quota",
    ))

    assert isinstance(error, GuardedCapsuleError)
    message = str(error).lower()
    assert "replay" in message and "capacity" in message
    assert _state_digest(capsule) == before_state
    assert capsule.versions == before_versions


def test_small_view_upload_requires_explicit_whole_storage_authorization():
    backing = torch.arange(4096.0)
    small_view = backing[7:8]
    capsule = _capsule(
        _echo_and_count, {"count": torch.zeros(())}, example=small_view,
    )
    before_state = _state_digest(capsule)
    before_versions = capsule.versions
    server = GuardedCapsuleRPCServer({"view": capsule})
    server.start()
    try:
        with GuardedCapsuleRPCClient(*server.address, persistent=True) as client:
            error = _call_error(lambda: client.execute(
                "view", (small_view,), request_id="whole-storage-default",
            ))
    finally:
        server.close()

    assert isinstance(error, StorageGraphRPCError)
    assert "whole" in str(error).lower() and "storage" in str(error).lower()
    assert _state_digest(capsule) == before_state
    assert capsule.versions == before_versions


def test_input_admission_quota_refuses_before_device_materialization(monkeypatch):
    signature = inspect.signature(GuardedCapsuleRPCServer)
    assert "max_inflight_raw_bytes" in signature.parameters
    capsule = _capsule(
        _echo_and_count, {"count": torch.zeros(())},
        example=torch.ones(1024),
    )
    materialize_calls = 0
    original = capsule_rpc.materialize_continuation

    def observe_materialization(*args, **kwargs):
        nonlocal materialize_calls
        materialize_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(capsule_rpc, "materialize_continuation", observe_materialization)
    server = GuardedCapsuleRPCServer(
        {"quota": capsule}, max_inflight_raw_bytes=16,
    )
    server.start()
    try:
        with GuardedCapsuleRPCClient(*server.address) as client:
            error = _call_error(lambda: client.execute(
                "quota", (torch.ones(1024),), request_id="input-quota",
            ))
    finally:
        server.close()

    assert isinstance(error, StorageGraphRPCError)
    assert "quota" in str(error).lower()
    assert materialize_calls == 0
    assert capsule.persistent_state["count"].item() == 0


def test_module_gradients_do_not_survive_after_slot_becomes_inactive():
    capsule = _capsule(_training_step, {})
    capsule.execute(torch.ones(()), request_id="grad-step-1")
    first_committed_module = capsule.module
    assert any(parameter.grad is not None for parameter in first_committed_module.parameters())

    capsule.execute(torch.ones(()), request_id="grad-step-2")
    assert capsule.module is not first_committed_module
    assert all(
        parameter.grad is None
        for parameter in first_committed_module.parameters()
    ), "an inactive transaction slot must not retain ephemeral gradients"
