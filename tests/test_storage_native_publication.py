"""Prospective storage-native publication correctness and write-locality plants."""

from __future__ import annotations

from dataclasses import replace
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from djinn.frontend.core.storage_graph_session import (
    ResidentTensorView,
    StorageGraphCompiledSession,
)
from djinn.server.storage_graph_m0 import StorageGraphM0Worker
from djinn.server.storage_graph_m0_rpc import (
    StorageGraphM0Client,
    StorageGraphM0Server,
    StorageGraphRPCError,
)
from experiments.lt import inputs as I
from experiments.lt import programs as P
import djinn.server.storage_graph_m0 as storage_graph_module


def mutate_then_value_failure(x, matrix):
    x.add_(1)
    return torch.linalg.cholesky(matrix)


def metadata_transpose(x):
    x.transpose_(0, 1)
    return x


def plus_one(value):
    return value + 1


def rebind_storage(x, y):
    x.set_(y)
    return x


@pytest.fixture(params=["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def native_runtime(request):
    worker = StorageGraphM0Worker(device=request.param, worker_generation=31)
    server = StorageGraphM0Server(worker)
    server.start()
    client = StorageGraphM0Client(*server.address, timeout=30, persistent=True)
    runtime = StorageGraphCompiledSession(
        worker=worker, client=client, session_id=f"native-{request.param}", epoch=4,
        publication_mode="storage_native",
    )
    try:
        yield runtime
    finally:
        client.close()
        server.close()
        worker.close()


def test_p1_stages_and_hashes_no_authoritative_storage(native_runtime):
    data = I.make()
    names = ("x", "y", "w1", "w2")
    local = {name: data[name].clone() for name in names}
    expected = P.p1_forward_loss(
        *(local[name].to(native_runtime.worker.device) for name in names)
    ).cpu()
    program = native_runtime.compile(
        name="native-p1", implementation=P.p1_forward_loss,
        example_args=tuple(local[name] for name in names),
        tensor_argument_names=names, stack_upper_bound_bytes=1024, certified_no_external_effects=True,
    )
    state = native_runtime.bind(local, continuation_id="native-p1-state")
    result = native_runtime.run_resident(program, state)
    assert torch.equal(result.values, expected)
    assert state.last_receipt["publication_engine"] == "storage_native"
    assert state.last_receipt["staged_unique_bytes"] == 0
    assert state.last_receipt["hashed_unique_bytes"] == 0
    assert state.last_receipt["writes"] == []


def test_p2_stages_only_base_and_preserves_aliases(native_runtime):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    expected_base = base.clone().to(native_runtime.worker.device)
    expected_delta = delta.clone().to(native_runtime.worker.device)
    expected = P.p2_view_mutation(expected_base, expected_delta, I.P2_K)
    program = native_runtime.compile(
        name="native-p2", implementation=P.p2_view_mutation,
        example_args=(base, delta, I.P2_K),
        tensor_argument_names=("base", "delta"), scalar_argument_names=("k",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind(
        {"base": base, "delta": delta}, continuation_id="native-p2-state",
    )
    result = native_runtime.run_resident(program, state, scalars={"k": I.P2_K})
    assert all(isinstance(value, ResidentTensorView) for value in result.values)
    base_bytes = int(base.untyped_storage().nbytes())
    assert state.last_receipt["staged_unique_bytes"] == base_bytes
    assert state.last_receipt["hashed_unique_bytes"] == base_bytes
    assert len(state.last_receipt["writes"]) == 1
    native_runtime.materialize(state)
    assert torch.equal(base, expected_base.cpu())
    assert torch.equal(delta, expected_delta.cpu())
    graph_tokens = [int(value.untyped_storage()._cdata) for value in result.values
                    if torch.is_tensor(value)]
    assert graph_tokens == []  # resident descriptors cannot accidentally egress Data
    assert expected[0].stride() == base.stride()


def test_storage_native_authority_is_cpu_control_metadata(native_runtime):
    x = torch.arange(8.0)
    state = native_runtime.bind({"x": x}, continuation_id="cpu-authority")
    graph = native_runtime.worker._graph(
        state.description["graph_id"], native_runtime.session_id,
    )
    authority_id = graph.state_ids["__authority__"]
    value, version = native_runtime.worker.authority_store.read_versioned(
        state_id=authority_id, session_id=native_runtime.session_id,
    )
    assert value.device.type == "cpu"
    assert value.numel() == 32 and version == 0
    assert state.description["authority_device"] == "cpu"
    assert state.description["authority_ledger"] == "cpu_persistent_state_store"


def test_legacy_transaction_control_is_semantically_equal_but_mechanistically_live():
    worker = StorageGraphM0Worker(device="cpu", worker_generation=32)
    server = StorageGraphM0Server(worker)
    server.start()
    arms = {}
    try:
        for engine in ("legacy_control", "optimized"):
            client = StorageGraphM0Client(*server.address, timeout=30, persistent=True)
            runtime = StorageGraphCompiledSession(
                worker=worker, client=client, session_id=f"causal-{engine}", epoch=1,
                publication_mode="storage_native",
                native_transaction_engine=engine,
            )
            base = torch.arange(20.0).reshape(4, 5)
            delta = torch.ones(2, 4)
            program = runtime.compile(
                name=f"causal-p2-{engine}", implementation=P.p2_view_mutation,
                example_args=(base, delta, 2),
                tensor_argument_names=("base", "delta"),
                scalar_argument_names=("k",), stack_upper_bound_bytes=0, certified_no_external_effects=True,
            )
            state = runtime.bind(
                {"base": base, "delta": delta},
                continuation_id=f"causal-{engine}",
            )
            runtime.run_resident(program, state, scalars={"k": 2})
            receipt = dict(state.last_receipt)
            runtime.materialize(state)
            graph = worker._graph(state.description["graph_id"], runtime.session_id)
            arms[engine] = (client, runtime, state, receipt, dict(graph.live_storage_digests))

        legacy = arms["legacy_control"]
        optimized = arms["optimized"]
        for name in ("base", "delta"):
            assert torch.equal(legacy[2].local_tensors[name], optimized[2].local_tensors[name])
        assert sorted(legacy[4].values()) == sorted(optimized[4].values())
        assert sorted(legacy[3]["logical_versions_after"].values()) == sorted(
            optimized[3]["logical_versions_after"].values()
        )
        assert len(legacy[3]["writes"]) == len(optimized[3]["writes"]) == 1
        assert legacy[3]["staged_unique_bytes"] == optimized[3]["staged_unique_bytes"]
        assert legacy[3]["hashed_unique_bytes"] == optimized[3]["hashed_unique_bytes"]
        assert legacy[3]["continuation_digest"] != optimized[3]["continuation_digest"]
        assert legacy[3]["native_transaction_engine"] == "legacy_control"
        assert legacy[3]["native_digest_primitive"] == "full_continuation_bundle"
        assert legacy[3]["native_authority_validations"] == 2
        assert optimized[3]["native_transaction_engine"] == "optimized"
        assert optimized[3]["native_digest_primitive"] == "digest_tensor_storages"
        assert optimized[3]["native_authority_validations"] == 1
    finally:
        for client, *_ in arms.values():
            client.close()
        server.close()
        worker.close()


def test_p3_stages_exactly_two_weight_storages_atomically(native_runtime):
    data = I.make()
    names = ("x", "y", "w1", "w2")
    local = {name: data[name].clone() for name in names}
    native = {
        name: value.clone().to(native_runtime.worker.device)
        for name, value in local.items()
    }
    expected = P.p3_training_step(
        *(native[name] for name in names), I.LEARNING_RATE,
    )
    program = native_runtime.compile(
        name="native-p3", implementation=P.p3_training_step,
        example_args=(*tuple(local[name] for name in names), I.LEARNING_RATE),
        tensor_argument_names=names, scalar_argument_names=("learning_rate",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind(local, continuation_id="native-p3-state")
    result = native_runtime.run_resident(
        program, state, scalars={"learning_rate": I.LEARNING_RATE},
    )
    expected_bytes = sum(int(local[name].untyped_storage().nbytes())
                         for name in ("w1", "w2"))
    assert state.last_receipt["staged_unique_bytes"] == expected_bytes
    assert state.last_receipt["hashed_unique_bytes"] == expected_bytes
    assert len(state.last_receipt["writes"]) == 2
    loss, w1, w2 = result.values
    assert torch.equal(loss, expected[0].cpu())
    assert isinstance(w1, ResidentTensorView) and isinstance(w2, ResidentTensorView)
    native_runtime.materialize(state)
    assert torch.equal(local["w1"], expected[1].cpu())
    assert torch.equal(local["w2"], expected[2].cpu())


def test_session_cleanup_reclaims_storage_native_graph(native_runtime):
    """Lease cleanup must own Data that bypasses PersistentStateStore."""
    x = torch.arange(8.0)
    state = native_runtime.bind(
        {"x": x}, continuation_id="native-cleanup-state",
    )
    graph_id = state.description["graph_id"]
    graph = native_runtime.worker._graph(graph_id, native_runtime.session_id)
    assert graph.live_tensors is not None

    native_runtime.worker.sessions.kill_session(native_runtime.session_id)

    assert graph_id not in native_runtime.worker._graphs
    assert graph.live_tensors is None
    assert graph.live_storage_digests is None
    assert graph.live_commit_digest is None
    with pytest.raises(StorageGraphRPCError, match="unknown graph"):
        native_runtime.client.read(
            graph_id=graph_id, session_id=native_runtime.session_id,
        )


def test_request_identity_is_unique_across_frontends_in_one_session(native_runtime):
    """A second frontend must not reuse the first frontend's receipt key."""
    other_client = StorageGraphM0Client(
        *native_runtime.client.address, timeout=30, persistent=True,
    )
    other = StorageGraphCompiledSession(
        worker=native_runtime.worker, client=other_client,
        session_id=native_runtime.session_id, epoch=native_runtime.epoch,
        publication_mode="storage_native",
    )
    try:
        first_x, second_x = torch.arange(4.0), torch.arange(4.0) + 10
        first_program = native_runtime.compile(
            name="request-id-first", implementation=plus_one,
            example_args=(first_x,), tensor_argument_names=("x",),
            stack_upper_bound_bytes=16, certified_no_external_effects=True,
        )
        second_program = other.compile(
            name="request-id-second", implementation=plus_one,
            example_args=(second_x,), tensor_argument_names=("x",),
            stack_upper_bound_bytes=16, certified_no_external_effects=True,
        )
        first_state = native_runtime.bind(
            {"x": first_x}, continuation_id="request-id-first",
        )
        second_state = other.bind(
            {"x": second_x}, continuation_id="request-id-second",
        )

        assert torch.equal(
            native_runtime.run_resident(first_program, first_state).values,
            first_x + 1,
        )
        assert torch.equal(
            other.run_resident(second_program, second_state).values,
            second_x + 1,
        )
        assert (
            first_state.last_receipt["transition_id"]
            != second_state.last_receipt["transition_id"]
        )
    finally:
        other_client.close()


def test_mutation_then_exception_leaves_live_graph_and_versions_unchanged(native_runtime):
    x, good = torch.zeros(4), torch.eye(2)
    program = native_runtime.compile(
        name="native-failure", implementation=mutate_then_value_failure,
        example_args=(x, good), tensor_argument_names=("x", "matrix"),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    bad = -torch.eye(2)
    state = native_runtime.bind(
        {"x": x, "matrix": bad}, continuation_id="native-failure-state",
    )
    before_description = dict(state.description)
    before_count = native_runtime.worker.program_execution_count(program.digest)
    with pytest.raises(StorageGraphRPCError, match="positive-definite"):
        native_runtime.run_resident(program, state)
    assert native_runtime.worker.program_execution_count(program.digest) == before_count + 1
    native_runtime.materialize(state)
    assert torch.equal(x, torch.zeros_like(x))
    assert state.description["logical_versions"] == before_description["logical_versions"]
    assert state.description["physical_versions"] == before_description["physical_versions"]
    assert state.description["continuation_digest"] == before_description["continuation_digest"]


def test_ack_loss_replay_and_output_mode_collision(native_runtime):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    program = native_runtime.compile(
        name="native-replay", implementation=P.p2_view_mutation,
        example_args=(base, delta, I.P2_K),
        tensor_argument_names=("base", "delta"), scalar_argument_names=("k",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind(
        {"base": base, "delta": delta}, continuation_id="native-replay-state",
    )
    request, _ = native_runtime._prepare_request(
        program, state, {"k": I.P2_K}, False,
        output_mode="resident", require_synchronized_local=False,
    )
    before = native_runtime.worker.program_execution_count(program.digest)
    first = native_runtime.client.execute(request)
    replay = native_runtime.client.execute(request)
    assert replay["replayed"] is True
    assert replay["transition_digest"] == first["transition_digest"]
    assert native_runtime.worker.program_execution_count(program.digest) == before + 1
    collision = dict(request)
    collision["output_mode"] = "materialize"
    with pytest.raises(StorageGraphRPCError, match="reused with different bytes"):
        native_runtime.client.execute(collision)


def test_public_frontend_recovers_ack_loss_with_one_execution(native_runtime, monkeypatch):
    x = torch.arange(8.0)
    program = native_runtime.compile(
        name="native-frontend-retry", implementation=plus_one,
        example_args=(x,), tensor_argument_names=("x",), stack_upper_bound_bytes=32, certified_no_external_effects=True,
    )
    state = native_runtime.bind({"x": x}, continuation_id="native-frontend-retry")
    original_call = native_runtime.client._call
    dropped = False

    def lose_first_execute_reply(envelope):
        nonlocal dropped
        result = original_call(envelope)
        if envelope.get("op") == "execute" and not dropped:
            dropped = True
            native_runtime.client.close()
            raise EOFError("planted acknowledgement loss after commit")
        return result

    monkeypatch.setattr(native_runtime.client, "_call", lose_first_execute_reply)
    before = native_runtime.worker.program_execution_count(program.digest)
    result = native_runtime.run_resident(program, state)
    assert torch.equal(result.values, x + 1)
    assert dropped is True
    assert state.last_receipt["replayed"] is True
    assert native_runtime.worker.program_execution_count(program.digest) == before + 1


def test_native_phase_telemetry_is_present_and_nonnegative(native_runtime):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    program = native_runtime.compile(
        name="native-phase-telemetry", implementation=P.p2_view_mutation,
        example_args=(base, delta, I.P2_K),
        tensor_argument_names=("base", "delta"), scalar_argument_names=("k",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind(
        {"base": base, "delta": delta}, continuation_id="native-phase-telemetry",
    )
    native_runtime.run_resident(program, state, scalars={"k": I.P2_K})
    fields = {
        "native_authority_ns", "native_clone_ns", "native_execution_ns",
        "native_digest_ns", "native_output_ns", "state_staging_ns",
        "state_publication_ns",
    }
    assert fields <= set(state.last_receipt)
    assert fields <= set(state.last_metrics_ns)
    assert all(
        isinstance(state.last_receipt[field], int)
        and not isinstance(state.last_receipt[field], bool)
        and state.last_receipt[field] >= 0
        for field in fields
    )


def test_digest_failure_does_not_publish(native_runtime, monkeypatch):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    program = native_runtime.compile(
        name="native-digest-failure", implementation=P.p2_view_mutation,
        example_args=(base, delta, I.P2_K),
        tensor_argument_names=("base", "delta"), scalar_argument_names=("k",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind(
        {"base": base, "delta": delta}, continuation_id="native-digest-failure",
    )
    before = dict(state.description)

    def fail_digest(_tensors):
        raise RuntimeError("planted digest-only failure")

    monkeypatch.setattr(storage_graph_module, "digest_tensor_storages", fail_digest)
    with pytest.raises(StorageGraphRPCError, match="planted digest-only failure"):
        native_runtime.run_resident(program, state, scalars={"k": I.P2_K})
    bundle, description = native_runtime.client.read(
        graph_id=state.description["graph_id"], session_id=native_runtime.session_id,
    )
    from djinn.core.continuation_bundle import restore_continuation
    restored, _ = restore_continuation(bundle, device="cpu")
    assert torch.equal(restored["base"], base)
    assert description["physical_versions"] == before["physical_versions"]
    assert description["logical_versions"] == before["logical_versions"]
    assert description["continuation_digest"] == before["continuation_digest"]


def test_metadata_only_write_hashes_storage_and_commits_layout(native_runtime):
    x = torch.arange(12.0).reshape(3, 4)
    program = native_runtime.compile(
        name="native-metadata", implementation=metadata_transpose,
        example_args=(x,), tensor_argument_names=("x",), stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind({"x": x}, continuation_id="native-metadata-state")
    before_version = next(iter(state.description["logical_versions"].values()))
    result = native_runtime.run_resident(program, state)
    assert isinstance(result.values, ResidentTensorView)
    receipt = state.last_receipt
    assert receipt["changed_storages"] == []
    assert receipt["staged_unique_bytes"] == x.untyped_storage().nbytes()
    assert receipt["hashed_unique_bytes"] == x.untyped_storage().nbytes()
    assert next(iter(receipt["logical_versions_after"].values())) == before_version + 1
    bundle, description = native_runtime.client.read(
        graph_id=state.description["graph_id"], session_id=native_runtime.session_id,
    )
    from djinn.core.continuation_bundle import restore_continuation
    restored, _ = restore_continuation(bundle, device="cpu")
    assert restored["x"].shape == (4, 3)
    assert restored["x"].stride() == (1, 4)
    assert tuple(description["views"]["x"]["stride"]) == (1, 4)


def test_output_construction_failure_does_not_publish(native_runtime, monkeypatch):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    program = native_runtime.compile(
        name="native-output-failure", implementation=P.p2_view_mutation,
        example_args=(base, delta, I.P2_K),
        tensor_argument_names=("base", "delta"), scalar_argument_names=("k",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind(
        {"base": base, "delta": delta}, continuation_id="native-output-failure-state",
    )
    before = dict(state.description)
    original = storage_graph_module.build_continuation

    def fail_output(*args, **kwargs):
        if str(kwargs.get("continuation_id", "")).endswith(":outputs"):
            raise RuntimeError("planted output construction failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(storage_graph_module, "build_continuation", fail_output)
    with pytest.raises(StorageGraphRPCError, match="planted output construction failure"):
        # Materialized output forces output-bundle construction for Data aliases.
        native_runtime.run(program, state, scalars={"k": I.P2_K})
    monkeypatch.setattr(storage_graph_module, "build_continuation", original)
    bundle, description = native_runtime.client.read(
        graph_id=state.description["graph_id"], session_id=native_runtime.session_id,
    )
    from djinn.core.continuation_bundle import restore_continuation
    restored, _ = restore_continuation(bundle, device="cpu")
    assert torch.equal(restored["base"], base)
    assert description["physical_versions"] == before["physical_versions"]
    assert description["logical_versions"] == before["logical_versions"]
    assert description["continuation_digest"] == before["continuation_digest"]


def test_authority_or_digest_corruption_refuses(native_runtime):
    x = torch.arange(8.0)
    program = native_runtime.compile(
        name="native-corruption", implementation=plus_one,
        example_args=(x,), tensor_argument_names=("x",), stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind({"x": x}, continuation_id="native-corruption-state")
    graph = native_runtime.worker._graph(
        state.description["graph_id"], native_runtime.session_id,
    )
    original = graph.live_commit_digest
    graph.live_commit_digest = "0" * 64
    with pytest.raises(StorageGraphRPCError, match="authority does not match"):
        native_runtime.client.read(
            graph_id=state.description["graph_id"], session_id=native_runtime.session_id,
        )
    graph.live_commit_digest = original
    logical = next(iter(graph.live_storage_digests))
    digest = graph.live_storage_digests[logical]
    graph.live_storage_digests[logical] = "f" * 64
    with pytest.raises(StorageGraphRPCError, match="content disagrees"):
        native_runtime.client.read(
            graph_id=state.description["graph_id"], session_id=native_runtime.session_id,
        )
    graph.live_storage_digests[logical] = digest


def test_omitted_static_alias_write_refuses_before_mutating_committed_data(native_runtime):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    program = native_runtime.compile(
        name="native-omitted-write", implementation=P.p2_view_mutation,
        example_args=(base, delta, I.P2_K),
        tensor_argument_names=("base", "delta"), scalar_argument_names=("k",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind(
        {"base": base, "delta": delta}, continuation_id="native-omitted-write-state",
    )
    admitted = native_runtime.worker._programs[program.digest]
    native_runtime.worker._programs[program.digest] = replace(
        admitted, write_alias_groups=(),
    )
    with pytest.raises(StorageGraphRPCError, match="attempted unstaged writes"):
        native_runtime.run_resident(program, state, scalars={"k": I.P2_K})
    native_runtime.materialize(state)
    assert torch.equal(base, data["p2_base"])
    assert all(version == 0 for version in state.description["logical_versions"].values())


def test_storage_rebind_and_stale_version_refuse_without_publication(native_runtime):
    x, y = torch.ones(4), torch.zeros(4)
    program = native_runtime.compile(
        name="native-rebind", implementation=rebind_storage,
        example_args=(x, y), tensor_argument_names=("x", "y"),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind(
        {"x": x, "y": y}, continuation_id="native-rebind-state",
    )
    with pytest.raises(StorageGraphRPCError, match="topology_changed"):
        native_runtime.run_resident(program, state)
    native_runtime.materialize(state)
    assert torch.equal(x, torch.ones_like(x))

    request, _ = native_runtime._prepare_request(
        program, state, None, False,
        output_mode="resident", require_synchronized_local=False,
    )
    request["expected_logical_versions"] = dict(request["expected_logical_versions"])
    logical = next(iter(request["expected_logical_versions"]))
    request["expected_logical_versions"][logical] += 1
    before = native_runtime.worker.program_execution_count(program.digest)
    with pytest.raises(StorageGraphRPCError, match="stale logical"):
        native_runtime.client.execute(request)
    assert native_runtime.worker.program_execution_count(program.digest) == before


def test_authority_only_change_refuses_as_unmatched_publication(native_runtime):
    x = torch.arange(4.0)
    program = native_runtime.compile(
        name="native-authority-only", implementation=plus_one,
        example_args=(x,), tensor_argument_names=("x",), stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind({"x": x}, continuation_id="native-authority-only-state")
    graph = native_runtime.worker._graph(
        state.description["graph_id"], native_runtime.session_id,
    )
    authority_id = graph.state_ids["__authority__"]
    native_runtime.worker.authority_store.write(
        state_id=authority_id, session_id=native_runtime.session_id,
        tensor=torch.zeros(32, dtype=torch.uint8),
    )
    with pytest.raises(StorageGraphRPCError, match="authority does not match"):
        native_runtime.client.read(
            graph_id=state.description["graph_id"], session_id=native_runtime.session_id,
        )


def test_reader_cannot_observe_staged_graph_before_authority_publication(
    native_runtime, monkeypatch,
):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    expected = base.clone()
    P.p2_view_mutation(expected, delta.clone(), I.P2_K)
    program = native_runtime.compile(
        name="native-interleaving", implementation=P.p2_view_mutation,
        example_args=(base, delta, I.P2_K),
        tensor_argument_names=("base", "delta"), scalar_argument_names=("k",),
        stack_upper_bound_bytes=0, certified_no_external_effects=True,
    )
    state = native_runtime.bind(
        {"base": base, "delta": delta}, continuation_id="native-interleaving-state",
    )
    reached_publication = threading.Event()
    release_publication = threading.Event()
    reader_entered = threading.Event()
    original = native_runtime.worker.authority_store.compare_and_swap_many

    def blocked_publication(**kwargs):
        reached_publication.set()
        assert release_publication.wait(timeout=20)
        return original(**kwargs)

    monkeypatch.setattr(
        native_runtime.worker.authority_store, "compare_and_swap_many", blocked_publication,
    )
    original_read = native_runtime.worker.read

    def observed_read(**kwargs):
        reader_entered.set()
        return original_read(**kwargs)

    monkeypatch.setattr(native_runtime.worker, "read", observed_read)
    reader_client = StorageGraphM0Client(
        *native_runtime.client.address, timeout=30, persistent=True,
    )
    reader_client.open_session(
        session_id=native_runtime.session_id, epoch=native_runtime.epoch,
    )

    def read_graph():
        return reader_client.read(
            graph_id=state.description["graph_id"], session_id=native_runtime.session_id,
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            writer = pool.submit(
                native_runtime.run_resident, program, state,
                scalars={"k": I.P2_K},
            )
            assert reached_publication.wait(timeout=20)
            reader = pool.submit(read_graph)
            assert reader_entered.wait(timeout=20)
            assert not reader.done(), "reader escaped the graph publication lock"
            release_publication.set()
            writer.result(timeout=20)
            bundle, _description = reader.result(timeout=20)
    finally:
        reader_client.close()
    from djinn.core.continuation_bundle import restore_continuation
    restored, _ = restore_continuation(bundle, device="cpu")
    assert torch.equal(restored["base"], expected)
