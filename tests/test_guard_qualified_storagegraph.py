"""Frozen H-GQA integration correctness, admission, and defect plants."""

from __future__ import annotations

import pytest
import torch

from djinn.frontend.core.storage_graph_session import (
    AdmissionRefused,
    LocalMirrorChanged,
    ResidentTensorView,
    StorageGraphCompiledSession,
)
from djinn.server.guard_qualified_admission import (
    AdmissionAction,
    GuardQualifiedAdmission,
    ResourceEnvelope,
)
from djinn.server.storage_graph_m0 import StorageGraphM0Error, StorageGraphM0Worker
from djinn.server.storage_graph_m0_rpc import (
    StorageGraphM0Client, StorageGraphM0Server, StorageGraphRPCError,
)
import djinn.server.storage_graph_m0_rpc as rpc_module
from experiments.lt import inputs as I
from experiments.lt import programs as P


def identity_plus_zero(a):
    return a + 0


@pytest.fixture(params=["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def runtime(request):
    worker = StorageGraphM0Worker(device=request.param, worker_generation=19)
    server = StorageGraphM0Server(worker)
    server.start()
    client = StorageGraphM0Client(*server.address, timeout=30, persistent=True)
    session = StorageGraphCompiledSession(
        worker=worker, client=client, session_id=f"compiled-{request.param}", epoch=3,
    )
    try:
        yield session
    finally:
        client.close()
        server.close()
        worker.close()


def _tokens(values):
    return [int(value.untyped_storage()._cdata) for value in values]


def _native(values, runtime):
    return {name: value.clone().to(runtime.worker.device) for name, value in values.items()}


def test_p1_ordinary_callable_matches_native(runtime):
    data = I.make()
    names = ("x", "y", "w1", "w2")
    local = {name: data[name].clone() for name in names}
    native_state = _native(local, runtime)
    expected = P.p1_forward_loss(*(native_state[name] for name in names)).cpu()
    program = runtime.compile(
        name="frontend-p1", implementation=P.p1_forward_loss,
        example_args=tuple(local[name] for name in names),
        tensor_argument_names=names, stack_upper_bound_bytes=1 << 20, certified_no_external_effects=True,
    )
    state = runtime.bind(local, continuation_id="frontend-p1-state")
    result = runtime.run(program, state)
    assert torch.equal(result.cpu(), expected)
    for name in names:
        assert torch.equal(local[name], native_state[name].cpu())
    assert state.last_metrics_ns["total_boundary"] > 0


def test_public_compile_defaults_to_no_external_effect_certification(runtime):
    with pytest.raises(StorageGraphM0Error, match="explicitly certify"):
        runtime.compile(
            name="uncertified-default", implementation=identity_plus_zero,
            example_args=(torch.ones(3),), tensor_argument_names=("a",),
            stack_upper_bound_bytes=1024,
        )


def test_p2_mutation_and_returned_aliases_match_native(runtime):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    native_base = base.clone().to(runtime.worker.device)
    native_delta = delta.clone().to(runtime.worker.device)
    expected = P.p2_view_mutation(native_base, native_delta, I.P2_K)
    program = runtime.compile(
        name="frontend-p2", implementation=P.p2_view_mutation,
        example_args=(base, delta, I.P2_K),
        tensor_argument_names=("base", "delta"), scalar_argument_names=("k",),
        stack_upper_bound_bytes=1 << 20, certified_no_external_effects=True,
    )
    state = runtime.bind({"base": base, "delta": delta}, continuation_id="p2-state")
    result = runtime.run(program, state, scalars={"k": I.P2_K})
    assert torch.equal(base, native_base.cpu())
    assert len(set(_tokens(result))) == 1
    assert _tokens(result)[0] == int(base.untyped_storage()._cdata)
    for actual, wanted in zip(result, expected):
        assert torch.equal(actual.cpu(), wanted.cpu())
        assert actual.stride() == wanted.stride()
        assert actual.storage_offset() == wanted.storage_offset()
        assert actual.is_contiguous() == wanted.is_contiguous()


def test_p3_in_place_updates_match_native(runtime):
    data = I.make()
    names = ("x", "y", "w1", "w2")
    local = {name: data[name].clone() for name in names}
    native = _native(local, runtime)
    expected = P.p3_training_step(
        *(native[name] for name in names), I.LEARNING_RATE,
    )
    program = runtime.compile(
        name="frontend-p3", implementation=P.p3_training_step,
        example_args=(*tuple(local[name] for name in names), I.LEARNING_RATE),
        tensor_argument_names=names, scalar_argument_names=("learning_rate",),
        stack_upper_bound_bytes=2 << 20, certified_no_external_effects=True,
    )
    state = runtime.bind(local, continuation_id="p3-state")
    result = runtime.run(
        program, state, scalars={"learning_rate": I.LEARNING_RATE},
    )
    for actual, wanted in zip(result, expected):
        assert torch.equal(actual.cpu(), wanted.cpu())
    assert torch.equal(local["w1"], native["w1"].cpu())
    assert torch.equal(local["w2"], native["w2"].cpu())


def test_local_mirror_mutation_refuses_before_remote_execution(runtime):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    program = runtime.compile(
        name="frontend-local-plant", implementation=P.p2_view_mutation,
        example_args=(base, delta, I.P2_K),
        tensor_argument_names=("base", "delta"), scalar_argument_names=("k",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = runtime.bind({"base": base, "delta": delta}, continuation_id="local-plant")
    count = runtime.worker.program_execution_count(program.digest)
    base.add_(1)
    with pytest.raises(LocalMirrorChanged):
        runtime.run(program, state, scalars={"k": I.P2_K})
    assert runtime.worker.program_execution_count(program.digest) == count


def test_storage_admission_changes_profile_action_but_explicit_matches():
    worker = StorageGraphM0Worker(device="cpu", worker_generation=1)
    server = StorageGraphM0Server(worker)
    server.start()
    client = StorageGraphM0Client(*server.address)
    base = torch.zeros(1024, dtype=torch.float32)
    # Three full overlapping views: naive profile charges 12 KiB; physical is 4 KiB.
    tensors = {"a": base, "b": base.view(-1), "c": base.as_strided((1024,), (1,), 0)}
    capacity = 8 * 1024
    runtime = StorageGraphCompiledSession(
        worker=worker, client=client, session_id="admission", epoch=1,
        admission=GuardQualifiedAdmission(capacity),
    )
    try:
        program = runtime.compile(
            name="admission-identity", implementation=identity_plus_zero,
            example_args=(base,), tensor_argument_names=("a",),
            stack_upper_bound_bytes=1024, certified_no_external_effects=True,
        )
        state = runtime.bind(tensors, continuation_id="admission-state")
        decisions = runtime.admission_decisions(program, state)
        assert decisions["shape_profile"].action is AdmissionAction.REFUSE_CAPACITY
        assert decisions["storage_guard"].action is AdmissionAction.ADMIT
        assert decisions["equal_information_explicit"] == decisions["storage_guard"]
    finally:
        server.close()
        worker.close()


def test_unknown_and_identity_mismatch_cannot_authorize(runtime):
    data = I.make()
    names = ("x", "y", "w1", "w2")
    local = {name: data[name].clone() for name in names}
    runtime.admission = GuardQualifiedAdmission(1 << 30)
    program = runtime.compile(
        name="frontend-unknown", implementation=P.p1_forward_loss,
        example_args=tuple(local[name] for name in names),
        tensor_argument_names=names, stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = runtime.bind(local, continuation_id="unknown-state")
    observation = runtime._observation(program, state)
    assert runtime.admission.decide(
        observation, None, use_unique_storage=True,
    ).action is AdmissionAction.REFUSE_UNKNOWN
    bad = ResourceEnvelope(
        program_digest="wrong", guard_digest=program.guard_digest,
        runtime_identity=program.envelope.runtime_identity,
        device_type=program.envelope.device_type, stack_upper_bound_bytes=0,
    )
    assert runtime.admission.decide(
        observation, bad, use_unique_storage=True,
    ).action is AdmissionAction.REFUSE_UNKNOWN


def test_capacity_refusal_precedes_execution(runtime):
    data = I.make()
    names = ("x", "y", "w1", "w2")
    local = {name: data[name].clone() for name in names}
    runtime.admission = GuardQualifiedAdmission(1)
    program = runtime.compile(
        name="frontend-capacity", implementation=P.p1_forward_loss,
        example_args=tuple(local[name] for name in names),
        tensor_argument_names=names, stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = runtime.bind(local, continuation_id="capacity-state")
    before = runtime.worker.program_execution_count(program.digest)
    with pytest.raises(AdmissionRefused) as captured:
        runtime.run(program, state)
    assert captured.value.decision.action is AdmissionAction.REFUSE_CAPACITY
    assert runtime.worker.program_execution_count(program.digest) == before


def test_persistent_transport_reuses_one_connection_and_survives_refusal(runtime):
    # Fixture construction opens the session on the persistent connection.
    assert runtime.client.connection_count == 1
    with pytest.raises(StorageGraphRPCError, match="unknown graph"):
        runtime.client.read(graph_id="missing", session_id=runtime.session_id)
    # An application-level refusal is a framed response, not transport failure.
    runtime.client.open_session(session_id=runtime.session_id, epoch=runtime.epoch)
    assert runtime.client.connection_count == 1


def test_reconnect_arm_opens_one_connection_per_call():
    worker = StorageGraphM0Worker(device="cpu", worker_generation=1)
    server = StorageGraphM0Server(worker)
    server.start()
    client = StorageGraphM0Client(*server.address, persistent=False)
    try:
        client.open_session(session_id="reconnect", epoch=1)
        client.open_session(session_id="reconnect", epoch=1)
        client.open_session(session_id="reconnect", epoch=1)
        assert client.connection_count == 3
        assert client.wire_request_bytes > 0
        assert client.wire_reply_bytes > 0
    finally:
        server.close()
        worker.close()


def test_wire_refuses_string_coercion_identity_collision():
    with pytest.raises(TypeError, match="string keys"):
        rpc_module._encode({1: "integer", "1": "string"})


def test_resident_p2_suppresses_state_payload_and_materializes_on_demand(runtime):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    expected_base, expected_delta = base.clone().to(runtime.worker.device), \
        delta.clone().to(runtime.worker.device)
    P.p2_view_mutation(expected_base, expected_delta, I.P2_K)
    P.p2_view_mutation(expected_base, expected_delta, I.P2_K)
    program = runtime.compile(
        name="frontend-resident-p2", implementation=P.p2_view_mutation,
        example_args=(base, delta, I.P2_K),
        tensor_argument_names=("base", "delta"), scalar_argument_names=("k",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = runtime.bind({"base": base, "delta": delta}, continuation_id="resident-p2")
    first = runtime.run_resident(program, state, scalars={"k": I.P2_K})
    assert all(isinstance(value, ResidentTensorView) for value in first.values)
    assert state.local_synchronized is False
    assert torch.equal(base, data["p2_base"]), "resident execution leaked state to client"
    second = runtime.run_resident(program, state, scalars={"k": I.P2_K})
    assert all(isinstance(value, ResidentTensorView) for value in second.values)
    with pytest.raises(LocalMirrorChanged, match="materialize first"):
        runtime.run(program, state, scalars={"k": I.P2_K})
    runtime.materialize(state)
    assert state.local_synchronized is True
    assert torch.equal(base, expected_base.cpu())


def test_resident_p3_returns_only_stack_loss(runtime):
    data = I.make()
    names = ("x", "y", "w1", "w2")
    local = {name: data[name].clone() for name in names}
    native = _native(local, runtime)
    expected = P.p3_training_step(
        *(native[name] for name in names), I.LEARNING_RATE,
    )
    program = runtime.compile(
        name="frontend-resident-p3", implementation=P.p3_training_step,
        example_args=(*tuple(local[name] for name in names), I.LEARNING_RATE),
        tensor_argument_names=names, scalar_argument_names=("learning_rate",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = runtime.bind(local, continuation_id="resident-p3")
    result = runtime.run_resident(
        program, state, scalars={"learning_rate": I.LEARNING_RATE},
    )
    loss, w1_view, w2_view = result.values
    assert torch.equal(loss, expected[0].cpu())
    assert isinstance(w1_view, ResidentTensorView)
    assert isinstance(w2_view, ResidentTensorView)
    runtime.materialize(state)
    assert torch.equal(local["w1"], expected[1].cpu())
    assert torch.equal(local["w2"], expected[2].cpu())
