"""Frozen M0 P1--P3 correctness and adversarial TCP plants."""

from __future__ import annotations

import multiprocessing
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

import djinn.server.storage_graph_m0 as storage_graph_module
from djinn.core.continuation_bundle import build_continuation, restore_continuation
from djinn.server.registered_transition import continuation_state_values, read_continuation
from djinn.server.storage_graph_m0 import StorageGraphM0Worker
from djinn.server.storage_graph_m0_rpc import (
    StorageGraphM0Client, StorageGraphM0Server, StorageGraphRPCError,
)
from experiments.lt import inputs as I
from experiments.lt import programs as P


SESSION, EPOCH, GENERATION = "storage-graph-m0-test", 7, 11
BYPASS_CALLS = 0


def _spawned_cuda_worker(control) -> None:
    """Process entry point: code is deployed before the TCP endpoint opens."""
    worker = server = None
    try:
        worker = StorageGraphM0Worker(device="cuda:0", worker_generation=GENERATION)
        data = I.make()
        spec = worker.register_program(
            name="spawned-cuda-p2", implementation=P.p2_view_mutation,
            example_args=(data["p2_base"].cuda(), data["p2_delta"].cuda(), I.P2_K),
            certified_no_external_effects=True,
        )
        server = StorageGraphM0Server(worker)
        server.start()
        control.send({
            "ok": True, "pid": os.getpid(), "address": server.address,
            "digest": spec.digest, "schema_version": spec.schema_version,
            "device": str(worker.device),
        })
        control.recv()
    except BaseException as exc:
        try:
            control.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        except BaseException:
            pass
    finally:
        if server is not None:
            server.close()
        if worker is not None:
            worker.close()
        control.close()


def bypass_schema_write(x):
    """Intentional CPU mutation outside ATen dispatch."""
    global BYPASS_CALLS
    BYPASS_CALLS += 1
    x.numpy()[0] += 1.0
    return x


def uncarried_rng(x):
    return x + torch.rand_like(x)


def raises_after_tensor_work(x):
    unused = x + 1.0
    del unused
    raise RuntimeError("planted execution failure")


def metadata_only_transpose(x):
    x.transpose_(0, 1)
    return x


def topology_rebind(x, y):
    x.set_(y)
    return x


def value_dependent_failure(x):
    return torch.linalg.cholesky(x)


def rng_uniform(x):
    return x.uniform_()


def rng_exponential(x):
    return x.exponential_()


def rng_poisson(x):
    return torch.poisson(x)


def layout_branch(x):
    if x.is_contiguous():
        return x.transpose(0, 1)
    return x + 1.0


def alias_branch(x, y):
    if x.untyped_storage()._cdata == y.untyped_storage()._cdata:
        return x + y
    return x - y


def tensor_identity(x):
    return x + 0.0


@pytest.fixture
def remote():
    worker = StorageGraphM0Worker(device="cpu", worker_generation=GENERATION)
    data = I.make()
    examples = {
        "p1": (data["x"], data["y"], data["w1"], data["w2"]),
        "p2": (data["p2_base"], data["p2_delta"], I.P2_K),
        "p3": (data["x"], data["y"], data["w1"], data["w2"], I.LEARNING_RATE),
        "transpose_metadata": (torch.arange(12.0).reshape(3, 4),),
        "rebind": (torch.ones(2), torch.zeros(2)),
        "cholesky": (torch.eye(2),),
        "layout_branch": (torch.arange(9.0).reshape(3, 3),),
        "identity": (torch.arange(4.0).reshape(2, 2),),
    }
    alias_example = torch.ones(3)
    examples["alias_branch"] = (alias_example, alias_example)
    specs = {
        name: worker.register_program(
            name=name, implementation=program, example_args=examples[name],
            certified_no_external_effects=True,
        )
        for name, program in {
            "p1": P.p1_forward_loss, "p2": P.p2_view_mutation,
            "p3": P.p3_training_step,
            "transpose_metadata": metadata_only_transpose,
            "rebind": topology_rebind, "cholesky": value_dependent_failure,
            "layout_branch": layout_branch, "alias_branch": alias_branch,
            "identity": tensor_identity,
        }.items()
    }
    server = StorageGraphM0Server(worker)
    server.start()
    client = StorageGraphM0Client(*server.address, timeout=20)
    client.open_session(session_id=SESSION, epoch=EPOCH)
    try:
        yield worker, client, specs
    finally:
        server.close()
        worker.close()


def _seed(client, tensors, continuation="graph"):
    bundle = build_continuation(
        session_id=SESSION, continuation_id=continuation, tensors=tensors,
    )
    return client.seed(session_id=SESSION, epoch=EPOCH,
                       continuation_id=continuation, bundle=bundle)


def _request(seed, spec, args, request_id="request-0"):
    return {
        "session_id": SESSION, "graph_id": seed["graph_id"],
        "continuation_id": seed["continuation_id"],
        "request_id": request_id, "program_digest": spec.digest,
        "schema_version": spec.schema_version, "worker_generation": GENERATION,
        "session_epoch": EPOCH,
        "expected_physical_versions": seed["physical_versions"],
        "expected_logical_versions": seed["logical_versions"],
        "expected_continuation_digest": seed["continuation_digest"],
        "args": args,
    }


def _output(client, receipt):
    return restore_continuation(client.output_bundle(receipt), device="cpu")


def _storage_token(tensor):
    return int(tensor.untyped_storage()._cdata)


def test_p1_remote_is_exact_and_read_only(remote):
    _worker, client, specs = remote
    data = I.make()
    roots = {name: data[name].clone() for name in ("x", "y", "w1", "w2")}
    native_roots = {name: value.clone() for name, value in roots.items()}
    native = P.p1_forward_loss(*(native_roots[name] for name in roots))
    seed = _seed(client, roots)
    receipt = client.execute(_request(
        seed, specs["p1"], [{"tensor": name} for name in roots],
    ))
    outputs, metadata = _output(client, receipt)
    assert torch.equal(outputs["output.0"], native)
    assert receipt["writes"] == []
    assert receipt["logical_versions_after"] == seed["logical_versions"]
    assert receipt["external_effects_covered"] is False
    committed, description = client.read(graph_id=seed["graph_id"], session_id=SESSION)
    committed_tensors, _ = restore_continuation(committed, device="cpu")
    for name in roots:
        assert torch.equal(committed_tensors[name], roots[name])
    assert description["logical_versions"] == seed["logical_versions"]
    assert metadata["logical_views"][0]["storage_id"].startswith("stack:")


def test_p2_remote_preserves_committed_and_output_alias_topology(remote):
    _worker, client, specs = remote
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    native_base, native_delta = base.clone(), delta.clone()
    native = P.p2_view_mutation(native_base, native_delta, I.P2_K)
    seed = _seed(client, {"base": base, "delta": delta})
    receipt = client.execute(_request(seed, specs["p2"], [
        {"tensor": "base"}, {"tensor": "delta"}, I.P2_K,
    ]))
    outputs, metadata = _output(client, receipt)
    out = [outputs[f"output.{i}"] for i in range(3)]
    assert len({_storage_token(t) for t in out}) == 1
    for actual, expected in zip(out, native):
        assert torch.equal(actual, expected)
        assert actual.stride() == expected.stride()
        assert actual.storage_offset() == expected.storage_offset()
        assert actual.is_contiguous() == expected.is_contiguous()

    base_id = seed["logical_by_name"]["base"]
    assert [v["storage_id"] for v in metadata["logical_views"]] == [base_id] * 3
    assert [v["storage_id"] for v in receipt["output_views"]] == [base_id] * 3
    committed, description = client.read(graph_id=seed["graph_id"], session_id=SESSION)
    state, _ = restore_continuation(committed, device="cpu")
    assert torch.equal(state["base"], native_base)
    # Separate output/committed bundles are separate client allocations. The
    # promise across them is durable logical identity, not Python-object aliasing.
    assert _storage_token(state["base"]) != _storage_token(out[0])
    assert description["logical_by_name"]["base"] == base_id
    assert receipt["logical_versions_after"][base_id] == 1
    assert receipt["logical_versions_after"][seed["logical_by_name"]["delta"]] == 0


def test_p3_remote_updates_two_independent_storages_exactly(remote):
    _worker, client, specs = remote
    data = I.make()
    names = ("x", "y", "w1", "w2")
    roots = {name: data[name].clone() for name in names}
    native_roots = {name: value.clone() for name, value in roots.items()}
    native = P.p3_training_step(*(native_roots[n] for n in names), I.LEARNING_RATE)
    seed = _seed(client, roots)
    receipt = client.execute(_request(seed, specs["p3"], [
        *({"tensor": name} for name in names), I.LEARNING_RATE,
    ]))
    outputs, metadata = _output(client, receipt)
    for index, expected in enumerate(native):
        assert torch.equal(outputs[f"output.{index}"], expected)
    w1_id, w2_id = seed["logical_by_name"]["w1"], seed["logical_by_name"]["w2"]
    assert set(receipt["writes"]) == {w1_id, w2_id}
    assert receipt["logical_versions_after"][w1_id] == 1
    assert receipt["logical_versions_after"][w2_id] == 1
    assert receipt["logical_versions_after"][seed["logical_by_name"]["x"]] == 0
    assert [v["storage_id"] for v in metadata["logical_views"]][1:] == [w1_id, w2_id]
    committed, _ = client.read(graph_id=seed["graph_id"], session_id=SESSION)
    state, _ = restore_continuation(committed, device="cpu")
    assert torch.equal(state["w1"], native_roots["w1"])
    assert torch.equal(state["w2"], native_roots["w2"])


@pytest.mark.parametrize("field,mutate,match", [
    ("worker_generation", lambda value: value - 1, "stale worker generation"),
    ("session_epoch", lambda value: value - 1, "stale"),
    ("expected_continuation_digest", lambda _value: "0" * 64, "digest mismatch"),
    ("expected_physical_versions", lambda value: {k: v + 1 for k, v in value.items()}, "stale physical"),
    ("expected_logical_versions", lambda value: {k: v + 1 for k, v in value.items()}, "stale logical"),
])
def test_stale_authority_plants_are_effect_free(remote, field, mutate, match):
    worker, client, specs = remote
    data = I.make()
    names = ("x", "y", "w1", "w2")
    seed = _seed(client, {name: data[name] for name in names})
    request = _request(seed, specs["p1"], [{"tensor": name} for name in names])
    request[field] = mutate(request[field])
    calls_before = worker.program_execution_count(specs["p1"].digest)
    with pytest.raises(StorageGraphRPCError, match=match):
        client.execute(request)
    assert worker.program_execution_count(specs["p1"].digest) == calls_before
    _bundle, after = client.read(graph_id=seed["graph_id"], session_id=SESSION)
    assert after["logical_versions"] == seed["logical_versions"]
    assert after["continuation_digest"] == seed["continuation_digest"]


def test_wrong_owner_unknown_program_nan_and_execution_error_refuse(remote):
    worker, client, specs = remote
    data = I.make()
    names = ("x", "y", "w1", "w2")
    seed = _seed(client, {name: data[name] for name in names})
    with pytest.raises(StorageGraphRPCError, match="another session"):
        client.read(graph_id=seed["graph_id"], session_id="intruder")
    unknown = _request(seed, specs["p1"], [{"tensor": name} for name in names])
    unknown["program_digest"] = "0" * 64
    with pytest.raises(StorageGraphRPCError, match="not registered"):
        client.execute(unknown)
    bad_seed = _seed(client, {"matrix": torch.tensor([[1.0, 2.0], [2.0, 1.0]])}, "bad-pd")
    with pytest.raises(StorageGraphRPCError, match="positive-definite"):
        client.execute(_request(
            bad_seed, specs["cholesky"], [{"tensor": "matrix"}], "runtime-error",
        ))
    nan = _request(seed, specs["p1"], [
        {"tensor": "x"}, {"tensor": "y"}, {"tensor": "w1"}, float("nan"),
    ], "nan")
    with pytest.raises(ValueError, match="JSON compliant"):
        client.execute(nan)
    _bundle, after = client.read(graph_id=seed["graph_id"], session_id=SESSION)
    assert after["logical_versions"] == seed["logical_versions"]


def test_registration_refuses_uncertified_python_escaped_mutation_and_rng(remote):
    worker, _client, _specs = remote
    global BYPASS_CALLS
    before = BYPASS_CALLS
    with pytest.raises(Exception, match="explicitly certify"):
        worker.register_program(
            name="uncertified", implementation=bypass_schema_write,
            example_args=(torch.ones(3),), certified_no_external_effects=False,
        )
    assert BYPASS_CALLS == before

    with pytest.raises(Exception, match="changed without a captured ATen schema write"):
        worker.register_program(
            name="escaped-mutation", implementation=bypass_schema_write,
            example_args=(torch.ones(3),), certified_no_external_effects=True,
        )
    for index, function in enumerate((uncarried_rng, rng_uniform, rng_exponential, rng_poisson)):
        with pytest.raises(Exception, match="uncarried RNG"):
            worker.register_program(
                name=f"rng-{index}", implementation=function,
                example_args=(torch.ones(3),), certified_no_external_effects=True,
            )


def test_complete_specialization_guards_refuse_layout_alias_and_scalar_substitution(remote):
    worker, client, specs = remote
    noncontiguous = torch.arange(9.0).reshape(3, 3).transpose(0, 1)
    layout_seed = _seed(client, {"x": noncontiguous}, "layout-guard")
    count = worker.program_execution_count(specs["layout_branch"].digest)
    with pytest.raises(StorageGraphRPCError, match="captured tensor guard"):
        client.execute(_request(
            layout_seed, specs["layout_branch"], [{"tensor": "x"}], "layout-plant",
        ))
    assert worker.program_execution_count(specs["layout_branch"].digest) == count

    alias_seed = _seed(client, {"x": torch.ones(3), "y": torch.ones(3)}, "alias-guard")
    with pytest.raises(StorageGraphRPCError, match="captured alias partition"):
        client.execute(_request(alias_seed, specs["alias_branch"], [
            {"tensor": "x"}, {"tensor": "y"},
        ], "alias-plant"))

    data = I.make()
    scalar_seed = _seed(client, {
        "base": data["p2_base"], "delta": data["p2_delta"],
    }, "scalar-guard")
    with pytest.raises(StorageGraphRPCError, match="captured scalar guard"):
        client.execute(_request(scalar_seed, specs["p2"], [
            {"tensor": "base"}, {"tensor": "delta"}, I.P2_K - 1,
        ], "scalar-plant"))

    large_backing = torch.arange(16.0)
    compact_shape_view = large_backing.as_strided((2, 2), (2, 1), 0)
    extent_seed = _seed(client, {"x": compact_shape_view}, "extent-guard")
    with pytest.raises(StorageGraphRPCError, match="captured tensor guard"):
        client.execute(_request(
            extent_seed, specs["identity"], [{"tensor": "x"}], "extent-plant",
        ))


def test_topology_rebind_refuses_without_poisoning_committed_graph(remote):
    _worker, client, specs = remote
    x, y = torch.ones(2), torch.zeros(2)
    seed = _seed(client, {"x": x, "y": y}, "rebind-graph")
    with pytest.raises(StorageGraphRPCError, match="storage_topology_changed"):
        client.execute(_request(seed, specs["rebind"], [
            {"tensor": "x"}, {"tensor": "y"},
        ], "rebind-plant"))
    committed, after = client.read(graph_id=seed["graph_id"], session_id=SESSION)
    state, _ = restore_continuation(committed, device="cpu")
    assert torch.equal(state["x"], x)
    assert torch.equal(state["y"], y)
    assert after["logical_versions"] == seed["logical_versions"]


@pytest.mark.parametrize("table,bad", [
    ("expected_physical_versions", True),
    ("expected_physical_versions", 0.0),
    ("expected_logical_versions", True),
    ("expected_logical_versions", 0.0),
])
def test_version_types_are_exact_and_continuation_identity_is_bound(remote, table, bad):
    worker, client, specs = remote
    data = I.make()
    names = ("x", "y", "w1", "w2")
    seed = _seed(client, {name: data[name] for name in names}, "identity-graph")
    request = _request(seed, specs["p1"], [{"tensor": name} for name in names], "typed")
    request[table] = dict(request[table])
    request[table][next(iter(request[table]))] = bad
    count = worker.program_execution_count(specs["p1"].digest)
    with pytest.raises(StorageGraphRPCError, match="invalid version"):
        client.execute(request)
    assert worker.program_execution_count(specs["p1"].digest) == count

    mismatch = _request(seed, specs["p1"], [{"tensor": name} for name in names], "cont-id")
    mismatch["continuation_id"] = "different"
    with pytest.raises(StorageGraphRPCError, match="continuation identity mismatch"):
        client.execute(mismatch)

    intruder = _request(seed, specs["p1"], [{"tensor": name} for name in names], "owner")
    intruder["session_id"] = "intruder"
    with pytest.raises(StorageGraphRPCError, match="another session"):
        client.execute(intruder)


def test_ack_loss_replays_and_changed_request_content_collides(remote):
    _worker, client, specs = remote
    data = I.make()
    seed = _seed(client, {"base": data["p2_base"], "delta": data["p2_delta"]})
    request = _request(seed, specs["p2"], [
        {"tensor": "base"}, {"tensor": "delta"}, I.P2_K,
    ], "replay-me")
    first = client.execute(request)
    replay = client.execute(request)
    assert replay["replayed"] is True
    assert replay["request_digest"] == first["request_digest"]
    collision = dict(request)
    collision["args"] = [{"tensor": "base"}, {"tensor": "delta"}, I.P2_K - 1]
    with pytest.raises(StorageGraphRPCError, match="reused with different bytes"):
        client.execute(collision)
    mode_collision = dict(request)
    mode_collision["output_mode"] = "resident"
    with pytest.raises(StorageGraphRPCError, match="reused with different bytes"):
        client.execute(mode_collision)


def test_three_overlapping_views_have_one_durable_id_and_native_metadata(remote):
    _worker, client, _specs = remote
    base = torch.arange(30, dtype=torch.float32).reshape(5, 6)
    transpose = base.transpose(0, 1)
    narrow = transpose.narrow(0, 1, 3)
    seed = _seed(client, {"base": base, "transpose": transpose, "narrow": narrow})
    assert len(set(seed["logical_by_name"].values())) == 1
    for name, tensor in {"base": base, "transpose": transpose, "narrow": narrow}.items():
        view = seed["views"][name]
        assert tuple(view["shape"]) == tuple(tensor.shape)
        assert tuple(view["stride"]) == tensor.stride()
        assert view["storage_offset"] == tensor.storage_offset()


def test_concurrent_same_version_writers_publish_at_most_once(remote):
    _worker, client, specs = remote
    data = I.make()
    seed = _seed(client, {"base": data["p2_base"], "delta": data["p2_delta"]})
    barrier = threading.Barrier(2)

    def submit(index):
        barrier.wait()
        try:
            return client.execute(_request(seed, specs["p2"], [
                {"tensor": "base"}, {"tensor": "delta"}, I.P2_K,
            ], f"writer-{index}"))
        except StorageGraphRPCError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, range(2)))
    assert sum(isinstance(result, dict) for result in results) == 1
    assert sum(isinstance(result, StorageGraphRPCError) for result in results) == 1
    _bundle, after = client.read(graph_id=seed["graph_id"], session_id=SESSION)
    assert after["logical_versions"][seed["logical_by_name"]["base"]] == 1


def test_seed_revalidates_epoch_after_staging_and_does_not_publish(monkeypatch, remote):
    worker, _client, _specs = remote
    staged, resume = threading.Event(), threading.Event()
    original = storage_graph_module.seed_continuation

    def blocked_seed(*args, **kwargs):
        result = original(*args, **kwargs)
        staged.set()
        assert resume.wait(timeout=10)
        return result

    monkeypatch.setattr(storage_graph_module, "seed_continuation", blocked_seed)
    bundle = build_continuation(
        session_id=SESSION, continuation_id="stale-seed",
        tensors={"x": torch.ones(2)},
    )
    graph_count = len(worker._graphs)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            worker.seed, session_id=SESSION, epoch=EPOCH,
            continuation_id="stale-seed", bundle=bundle,
        )
        assert staged.wait(timeout=10)
        worker.sessions.accept_epoch(SESSION, EPOCH + 1)
        resume.set()
        with pytest.raises(Exception, match="stale"):
            future.result()
    assert len(worker._graphs) == graph_count


def test_corrupt_alias_metadata_and_payload_refuse_at_remote_boundary(remote):
    worker, client, _specs = remote
    # Equal bytes ensure byte digests cannot accidentally expose the planted
    # many-physical-to-one-logical identity collapse.
    seed = _seed(client, {"base": torch.ones(6), "other": torch.ones(6)})
    graph = worker._graph(seed["graph_id"], SESSION)
    bundle = read_continuation(worker.store, session_id=SESSION, state_ids=graph.state_ids)
    tensors, metadata = restore_continuation(bundle, device="cpu")
    base_id = seed["logical_by_name"]["base"]
    other_id = seed["logical_by_name"]["other"]
    metadata["storage_graph_m0"]["views"]["base"]["storage_id"] = other_id
    del metadata["storage_graph_m0"]["logical_versions"][base_id]
    corrupt = build_continuation(
        session_id=SESSION, continuation_id=graph.continuation_id,
        tensors=tensors, metadata=metadata,
    )
    for key, value in continuation_state_values(corrupt, device="cpu").items():
        worker.store.write(state_id=graph.state_ids[key], session_id=SESSION, tensor=value)
    with pytest.raises(StorageGraphRPCError, match="multiple restored storages"):
        client.read(graph_id=seed["graph_id"], session_id=SESSION)

    seed2 = _seed(client, {"x": torch.arange(8.0)}, continuation="payload-graph")
    graph2 = worker._graph(seed2["graph_id"], SESSION)
    payload_id = graph2.state_ids["__payload__"]
    payload = worker.store.read(state_id=payload_id, session_id=SESSION)
    payload[0] ^= 0xFF
    worker.store.write(state_id=payload_id, session_id=SESSION, tensor=payload)
    with pytest.raises(StorageGraphRPCError, match="checksum"):
        client.read(graph_id=seed2["graph_id"], session_id=SESSION)


def test_metadata_only_write_advances_version_and_commits_new_layout(remote):
    _worker, client, specs = remote
    x = torch.arange(12.0).reshape(3, 4)
    seed = _seed(client, {"x": x}, "metadata-only")
    storage_id = seed["logical_by_name"]["x"]
    receipt = client.execute(_request(
        seed, specs["transpose_metadata"], [{"tensor": "x"}], "metadata-write",
    ))
    assert receipt["writes"] == [storage_id]
    assert receipt["changed_storages"] == []
    assert receipt["logical_versions_after"][storage_id] == 1
    committed, description = client.read(graph_id=seed["graph_id"], session_id=SESSION)
    state, _ = restore_continuation(committed, device="cpu")
    expected = x.transpose(0, 1)
    assert torch.equal(state["x"], expected)
    assert state["x"].stride() == expected.stride()
    assert tuple(description["views"]["x"]["stride"]) == expected.stride()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA worker unavailable")
def test_p1_p2_p3_cross_tcp_on_cuda_worker():
    worker = StorageGraphM0Worker(device="cuda:0", worker_generation=GENERATION)
    registration_data = I.make()
    specs = {
        "p1": worker.register_program(
            name="cuda-p1", implementation=P.p1_forward_loss,
            example_args=tuple(registration_data[n].cuda() for n in ("x", "y", "w1", "w2")),
            certified_no_external_effects=True,
        ),
        "p2": worker.register_program(
            name="cuda-p2", implementation=P.p2_view_mutation,
            example_args=(registration_data["p2_base"].cuda(),
                          registration_data["p2_delta"].cuda(), I.P2_K),
            certified_no_external_effects=True,
        ),
        "p3": worker.register_program(
            name="cuda-p3", implementation=P.p3_training_step,
            example_args=(*tuple(registration_data[n].cuda()
                                 for n in ("x", "y", "w1", "w2")), I.LEARNING_RATE),
            certified_no_external_effects=True,
        ),
    }
    server = StorageGraphM0Server(worker)
    server.start()
    client = StorageGraphM0Client(*server.address, timeout=30)
    client.open_session(session_id=SESSION, epoch=EPOCH)
    try:
        data = I.make()
        names = ("x", "y", "w1", "w2")
        p1_roots = {name: data[name].clone() for name in names}
        p1_native = P.p1_forward_loss(*(p1_roots[name].cuda() for name in names)).cpu()
        p1_seed = _seed(client, p1_roots, "cuda-p1")
        p1_receipt = client.execute(_request(
            p1_seed, specs["p1"], [{"tensor": name} for name in names], "cuda-r1",
        ))
        p1_out, _ = _output(client, p1_receipt)
        assert torch.equal(p1_out["output.0"], p1_native)

        base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
        p2_native = P.p2_view_mutation(base.cuda(), delta.cuda(), I.P2_K)
        p2_seed = _seed(client, {"base": base, "delta": delta}, "cuda-p2")
        p2_receipt = client.execute(_request(p2_seed, specs["p2"], [
            {"tensor": "base"}, {"tensor": "delta"}, I.P2_K,
        ], "cuda-r2"))
        p2_out, _ = _output(client, p2_receipt)
        for index, expected in enumerate(p2_native):
            actual = p2_out[f"output.{index}"]
            assert torch.equal(actual, expected.cpu())
            assert actual.stride() == expected.stride()
            assert actual.storage_offset() == expected.storage_offset()

        p3_roots = {name: data[name].clone() for name in names}
        native_roots = {name: tensor.cuda() for name, tensor in p3_roots.items()}
        p3_native = P.p3_training_step(
            *(native_roots[name] for name in names), I.LEARNING_RATE,
        )
        p3_seed = _seed(client, p3_roots, "cuda-p3")
        p3_receipt = client.execute(_request(p3_seed, specs["p3"], [
            *({"tensor": name} for name in names), I.LEARNING_RATE,
        ], "cuda-r3"))
        p3_out, _ = _output(client, p3_receipt)
        for index, expected in enumerate(p3_native):
            assert torch.equal(p3_out[f"output.{index}"], expected.cpu())
    finally:
        server.close()
        worker.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA worker unavailable")
def test_p2_crosses_real_spawned_process_and_tcp_boundary():
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_spawned_cuda_worker, args=(child,))
    process.start()
    child.close()
    client = None
    try:
        assert parent.poll(60), "spawned CUDA worker did not report readiness"
        ready = parent.recv()
        assert ready.get("ok"), ready.get("error")
        assert ready["pid"] != os.getpid()
        assert ready["device"] == "cuda:0"
        client = StorageGraphM0Client(*ready["address"], timeout=30, persistent=True)
        client.open_session(session_id=SESSION, epoch=EPOCH)
        data = I.make()
        base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
        expected = P.p2_view_mutation(base.clone(), delta.clone(), I.P2_K)
        seed = _seed(client, {"base": base, "delta": delta}, "spawned-process-p2")
        spec = SimpleNamespace(
            digest=ready["digest"], schema_version=ready["schema_version"],
        )
        request = _request(seed, spec, [
            {"tensor": "base"}, {"tensor": "delta"}, I.P2_K,
        ], "spawned-process-request")
        request["output_mode"] = "resident"
        receipt = client.execute(request)
        assert receipt["output_payload_names"] == []
        committed, _description = client.read(
            graph_id=seed["graph_id"], session_id=SESSION,
        )
        state, _ = restore_continuation(committed, device="cpu")
        assert torch.equal(state["base"], expected[0])
        assert receipt["writes"] == [seed["logical_by_name"]["base"]]
    finally:
        if client is not None:
            client.close()
        if process.is_alive():
            parent.send("stop")
        parent.close()
        process.join(timeout=30)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        assert process.exitcode == 0
