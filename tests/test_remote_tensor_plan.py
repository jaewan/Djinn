"""Reusable region contract over real framed RPC, optionally on A40."""
import json
import os

import pytest
import torch
from tests import test_remote_tensor_rpc as rpc_tests
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2


def test_region_abi_ignores_local_cpu_cuda_build_suffix(monkeypatch):
    from djinn.core.remote_tensor_region import framework_abi_version

    monkeypatch.setattr(torch, "__version__", "2.8.0+cpu")
    assert framework_abi_version() == "2.8.0"
    monkeypatch.setattr(torch, "__version__", "2.8.0+cu128")
    assert framework_abi_version() == "2.8.0"


@pytest.fixture
def worker(monkeypatch):
    if os.environ.get("DJINN_REGION_PROBE_CUDA") == "1":
        original = rpc_tests.RemoteTensorRuntime
        monkeypatch.setattr(rpc_tests, "RemoteTensorRuntime", lambda manager, device: original(manager, "cuda:0"))
    yield from rpc_tests.worker.__wrapped__(monkeypatch)


def test_rebind_selective_roots_private_mutation_and_snapshot(worker):
    leaked = []
    captures = []
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.arange(16.))
        def program(a):
            captures.append(1)
            base = a + 1
            base.mul_(2)
            left, right = base[:4], base[4:8]
            score = (base * 3).sum()
            leaked.append(base)
            return {"views": (left, right, left), "score": score}
        plan = RemoteTensorPlan.capture(s, program, x)
        assert s.stats()["handles"] == 1
        with pytest.raises(RemoteTensorV2Error):
            _ = leaked[0].remote_view
        for value in (x, s.tensor(torch.arange(16.) + 10)):
            result = plan.run(s, value)
            left, right, duplicate = result["views"]
            assert left is duplicate
            assert left.storage_id == right.storage_id
            expected = (value.materialize() + 1) * 2
            snapshot = result["score"].materialize()
            assert snapshot.item() == (expected * 3).sum().item()
            assert torch.equal(left.materialize(), expected[:4])
            s.park()
            assert torch.equal(right.materialize(), expected[4:8])
            left.add_(100)
            assert snapshot.item() == (expected * 3).sum().item()
            s.release(left, right, result["score"])
        assert captures == [1]
        assert s.stats()["handles"] == 2


def test_real_gpt2_mlp_operator_slice_is_functional_and_rebindable(worker):
    """The first complete-model feasibility unit uses real GPT-2 MLP arithmetic.

    Shapes are deliberately small here. The A40 acquisition uses pinned model
    weights and the native hidden width; this regression pins operator/effect
    semantics without making every test allocate the model-sized tensors.
    """
    def mlp(x, w1, b1, w2, b2):
        flat = x.view(-1, x.shape[-1])
        hidden = torch.addmm(b1, flat, w1)
        gelu = 0.5 * hidden * (
            1.0 + torch.tanh(
                0.7978845608028654 * (hidden + 0.044715 * torch.pow(hidden, 3.0))
            )
        )
        projected = torch.addmm(b2, gelu, w2).view(x.shape)
        return x + projected

    torch.manual_seed(7)
    x_cpu = torch.randn(2, 3, 8)
    state = (
        torch.randn(8, 32), torch.randn(32),
        torch.randn(32, 8), torch.randn(8),
    )
    expected = mlp(x_cpu, *state)
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(x_cpu)
        remote_state = [session.tensor(value, immutable=True) for value in state]
        plan = RemoteTensorPlan.capture(session, mlp, x, *remote_state)
        actual = plan.observe(session, x, *remote_state)
        assert torch.allclose(actual, expected, rtol=1e-4, atol=1e-5)
        assert (
            session.stats()["region_plan_cache"]
            ["max_region_allocation_upper_bound_bytes"] > 0
        )
        assert torch.equal(x.materialize(), x_cpu)
        assert session.stats()["handles"] == 5

        rebound_cpu = x_cpu + 0.25
        rebound = session.tensor(rebound_cpu)
        session.park()
        actual = plan.observe(session, rebound, *remote_state)
        assert torch.allclose(
            actual, mlp(rebound_cpu, *state), rtol=1e-4, atol=1e-5
        )
        assert session.stats()["handles"] == 6


def test_plan_survives_original_owner_close_and_shared_restore(worker):
    first = RemoteTensorSession(worker.address)
    with RemoteTensorSession(worker.address) as second:
        try:
            weight, capability = first.publish_immutable(torch.ones(16))
            plan = RemoteTensorPlan.capture(first, lambda x: (x + 2).sum(), weight)
            joined = second.attach_shared(capability)
        finally:
            first.close()
        second.park()
        for _ in range(8):
            y = plan.run(second, joined)
            assert y.materialize().item() == 48
            second.release(y)
        assert second.stats()["handles"] == 1
        assert second.stats()["unique_tensor_bytes"] == 64


def test_alias_guard_rejects_same_geometry_different_topology(worker):
    with RemoteTensorSession(worker.address) as s:
        base = s.tensor(torch.arange(8.))
        a, b = base[:4], base[4:]
        plan = RemoteTensorPlan.capture(s, lambda a, b: a + b, a, b)
        other = s.tensor(torch.arange(8.))[4:]
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="alias topology"):
            plan.run(s, a, other)
        assert worker.runtime.executions == before
        out = plan.run(s, a, b)
        assert torch.equal(out.materialize(), torch.tensor([4., 6., 8., 10.]))


def test_worker_rejects_forged_alias_guards(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        plan = RemoteTensorPlan.capture(s, lambda a: a + 1, x)
        call = s._call
        def corrupt(op, **fields):
            if "region" in fields:
                fields["region"]["guards"][0]["storage_offset"] = 1
            return call(op, **fields)
        monkeypatch.setattr(s, "_call", corrupt)
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="alias topology"):
            plan.run(s, x)
        assert worker.runtime.executions == before


def test_input_alias_mutation_refused_without_live_effects(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(8))
        def illegal(a):
            temporary = a + 1
            a[:4].add_(2)
            return temporary
        plan = RemoteTensorPlan.capture(s, illegal, x)
        with pytest.raises(RemoteTensorV2Error, match="cannot mutate input"):
            plan.run(s, x)
        assert torch.equal(x.materialize(), torch.ones(8))
        assert s.stats()["handles"] == 1


def test_long_chain_retires_intermediate_backing_before_next_node(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(1024))
        def chain(a):
            for _ in range(20):
                a = a + 1
            return a[:2]
        plan = RemoteTensorPlan.capture(s, chain, x)
        # Input, current temporary and next allocation fit; all 20 retained
        # intermediates cannot. This exercises in-execution last-use retirement.
        worker.runtime.max_bytes = 3 * 4096
        worker.runtime.worker_capacity_bytes = 3 * 4096
        with pytest.raises(RemoteTensorV2Error, match="quota"):
            with s.group():
                chain(x)
        if worker.runtime.device.type == "cuda":
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        for _ in range(5):
            y = plan.run(s, x)
            assert torch.equal(y.materialize(), torch.full((2,), 21.))
            assert s.stats()["unique_tensor_bytes"] == 8192
            s.release(y)
        assert s.stats()["unique_tensor_bytes"] == 4096
        if worker.runtime.device.type == "cuda":
            torch.cuda.synchronize()
            # Physical allocator evidence, separate from the logical quota.
            # Includes outputs and incidental scalar-kernel allocations.
            assert torch.cuda.max_memory_allocated() - baseline <= 6 * 4096


def test_late_quota_failure_retires_private_work(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(1024))
        plan = RemoteTensorPlan.capture(s, lambda a: (a + 1, a + 2, a + 3), x)
        worker.runtime.max_bytes = 3 * 4096
        with pytest.raises(RemoteTensorV2Error, match="quota"):
            plan.run(s, x)
        assert s.stats()["handles"] == 1
        assert s.stats()["unique_tensor_bytes"] == 4096
        assert torch.equal(x.materialize(), torch.ones(1024))


@pytest.mark.parametrize("operation", ["group", "observe"])
def test_cancelled_region_joins_private_work_without_publication(worker, monkeypatch, operation):
    import asyncio
    import threading
    from dataclasses import replace
    from djinn.core.remote_tensor_contract import SCHEMA
    from djinn.frontend.core.remote_tensor_plan import _rewrite

    s = RemoteTensorSession(worker.address)
    x = s.tensor(torch.ones(4))
    plan = RemoteTensorPlan.capture(s, lambda a: a + 2, x)
    spec = json.loads(plan._serialized)
    entered, release = threading.Event(), threading.Event()
    original = worker.runtime._prepare
    def delayed(record, request):
        prepared = original(record, request)
        def launch():
            result = prepared.operation()
            entered.set()
            assert release.wait(5)
            return result
        return replace(prepared, operation=launch)
    monkeypatch.setattr(worker.runtime, "_prepare", delayed)
    nodes = [dict(n, args=_rewrite(n["args"], lambda h: x.handle_id if h == "input:0" else h))
             for n in spec["nodes"]]
    async def scenario():
        request = dict(schema=SCHEMA, session_id=s.session_id, epoch=s.epoch,
            sequence=s._sequence, op=operation, nodes=nodes, materialize_bytes=16,
            expected_versions=dict(s._versions), **s._credentials,
            region=dict(schema=spec["schema"], inputs=[x.handle_id], guards=spec["guards"],
                        exports=list(spec["exports"]), effect="functional", device=spec["device"]))
        task = asyncio.create_task(worker.runtime.handle(request))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert worker.runtime.stats()["handles"] == 1
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert worker.runtime.stats()["unique_tensor_bytes"] == 16
    future = asyncio.run_coroutine_threadsafe(scenario(), worker.transport._loop)
    try:
        future.result(timeout=8)
    finally:
        release.set()
        s.close()


def test_capture_rejects_hidden_inputs_and_invalidates_temporaries(worker):
    with RemoteTensorSession(worker.address) as s:
        x, hidden = s.tensor(torch.ones(4)), s.tensor(torch.ones(4))
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="undeclared"):
            RemoteTensorPlan.capture(s, lambda a: a + hidden, x)
        assert worker.runtime.executions == before
        assert s.stats()["handles"] == 2


def test_repeated_input_identity_guard_and_existing_output(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        plan = RemoteTensorPlan.capture(s, lambda a, b: (a, a + b), x, x)
        existing, result = plan.run(s, x, x)
        assert existing is x
        assert torch.equal(result.materialize(), torch.full((4,), 2.))
        alias = x.view(4)
        with pytest.raises(RemoteTensorV2Error, match="alias topology"):
            plan.run(s, x, alias)
        # Two Python wrappers can name one remote handle. Python identity is a
        # separate capture specialization from worker handle/backing identity.
        wrapper = RemoteTensorV2._from_handle(s, x.handle_id, x.storage_id)
        with pytest.raises(RemoteTensorV2Error, match="alias topology"):
            plan.run(s, x, wrapper)


def test_region_requires_negotiated_worker_support(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        s.region_schema = None
        with pytest.raises(RemoteTensorV2Error, match="does not support"):
            RemoteTensorPlan.capture(s, lambda a: a + 1, x)


def test_bad_publication_fences_session_without_replay(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        plan = RemoteTensorPlan.capture(s, lambda a: a + 1, x)
        call = s._call
        count = []
        def corrupt(op, **fields):
            result = call(op, **fields)
            if "region" in fields:
                count.append(1)
                result["bindings"] = {}
            return result
        monkeypatch.setattr(s, "_call", corrupt)
        with pytest.raises(ValueError, match="publication"):
            plan.run(s, x)
        assert s._ambiguous and count == [1]


def test_observation_snapshots_aliases_without_persistent_outputs(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.arange(8.))
        plan = RemoteTensorPlan.capture(s, lambda a: {"a": a[:4], "b": (a + 1)[2:6]}, x)
        for _ in range(8):
            result = plan.observe(s, x)
            assert torch.equal(result["a"], torch.arange(4.))
            assert torch.equal(result["b"], torch.arange(3., 7.))
            assert result["a"].untyped_storage()._cdata != result["b"].untyped_storage()._cdata
            assert s.stats()["handles"] == 1
            assert s.stats()["unique_tensor_bytes"] == 32
        x.add_(100)
        assert torch.equal(result["a"], torch.arange(4.))
        s.park()
        resumed = plan.observe(s, x)
        assert torch.equal(resumed["a"], torch.arange(4.) + 100)


def test_observation_refuses_false_size_and_host_limit_without_publication(worker, monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    import djinn.backend.runtime.host_memory as host
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(8))
        plan = RemoteTensorPlan.capture(s, lambda a: a + 1, x)
        call = s._call
        def corrupt(op, **fields):
            fields["materialize_bytes"] = 4
            return call(op, **fields)
        monkeypatch.setattr(s, "_call", corrupt)
        with pytest.raises(RemoteTensorV2Error, match="size mismatch"):
            plan.observe(s, x)
        monkeypatch.setattr(s, "_call", call)
        budget = HostMemoryBudget(limit_bytes=0)
        monkeypatch.setattr(host, "get_host_memory_budget", lambda: budget)
        with pytest.raises(RemoteTensorV2Error, match="HOST_PAYLOAD_LIMIT"):
            plan.observe(s, x)
        assert s.stats()["handles"] == 1
        assert budget.snapshot()["reserved_bytes"] == 0


def test_observation_bad_acknowledgement_fences_without_replay(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        plan = RemoteTensorPlan.capture(s, lambda a: a + 1, x)
        original = s._call
        calls = []
        def corrupt(op, **fields):
            reply = original(op, **fields)
            if op == "observe":
                calls.append(op)
                reply["data"] = b""
            return reply
        monkeypatch.setattr(s, "_call", corrupt)
        with pytest.raises(ValueError, match="acknowledgement"):
            plan.observe(s, x)
        assert s._ambiguous and calls == ["observe"]


def test_cache_rebinds_restored_backing_and_checks_current_quota(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(16))
        plan = RemoteTensorPlan.capture(s, lambda a: (a + 1).sum(), x)
        assert plan.observe(s, x).item() == 32
        cache = worker.runtime.region_plan_cache
        initial_hits = cache.stats()["hits"]
        x.add_(1)
        s.park()
        assert plan.observe(s, x).item() == 48
        assert cache.stats()["hits"] == initial_hits + 1
        y = s.tensor(torch.full((16,), 3.))
        assert plan.observe(s, y).item() == 64
        assert cache.stats()["hits"] == initial_hits + 2
        # Warm metadata does not authorize allocations under an old capacity.
        worker.runtime.max_bytes = 128
        with pytest.raises(RemoteTensorV2Error, match="quota"):
            plan.observe(s, y)
        assert s.stats()["unique_tensor_bytes"] == 128
        # Process-level cache intentionally survives owners, but owns no data.
        for entry, charge in cache.entries.values():
            assert charge > 0
            for item in entry.metadata:
                assert set(vars(item)) == {"function", "output_bytes", "output_handles"}
                assert not any(isinstance(v, torch.Tensor) for v in vars(item).values())


def test_fx_region_executor_rebinds_without_owning_state(worker):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(16.))
        plan = RemoteTensorPlan.capture(
            session, lambda value: ((value + 1) * 2).sum(), x
        )
        # Cold execution certifies every operator before installing code.
        assert plan.observe(session, x).item() == 272
        entry, charge = next(iter(worker.runtime.region_plan_cache.entries.values()))
        assert charge > 0 and entry.executable is not None
        executable = entry.executable
        assert list(executable.module.parameters()) == []
        assert list(executable.module.buffers()) == []
        assert not any(torch.is_tensor(value)
                       for value in vars(executable.module).values())

        rebound = session.tensor(torch.arange(16.) + 10)
        session.park()
        assert plan.observe(session, rebound).item() == 592
        stats = session.stats()["region_plan_cache"]
        assert stats["executable_entries"] == 1
        assert stats["hits"] == 1
        assert session.stats()["handles"] == 2


def test_fx_region_observe_many_reuses_one_certified_executable(worker):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        first = session.tensor(torch.arange(8.))
        second = session.tensor(torch.arange(8.) + 10)
        plan = RemoteTensorPlan.capture(
            session,
            lambda value: ((value + 1).sum(), (value * 2).sum()),
            first,
        )
        # Certification is explicit and never hidden inside the multi-invoke call.
        certified = plan.observe(session, first)
        assert [value.item() for value in certified] == [36, 56]
        executions = worker.runtime.executions
        results = plan.observe_many(session, [(first,), (second,), (first,)])
        assert [[value.item() for value in row] for row in results] == [
            [36, 56], [116, 216], [36, 56],
        ]
        assert worker.runtime.executions == executions + 12
        assert session.stats()["handles"] == 2


@pytest.mark.parametrize("certify", ["observe", "run"])
@pytest.mark.parametrize("layout", ["reversed", "lexicographic", "mixed"])
def test_region_output_order_preserves_tree_across_invocations(worker, certify, layout):
    worker.runtime.region_executor = "fx"

    def program(value):
        if layout == "reversed":
            first, second = value + 1, value + 10
            return second, first
        if layout == "lexicographic":
            # group:10 and group:11 sort before group:2 on the wire.
            return tuple(value + index for index in range(12))
        first = value + 1
        matrix = (value + 2).view(2, 2)
        scalar = (value + 3).sum()
        return {"z": [scalar, matrix, scalar], "a": (first, value, matrix)}

    def check_tree(actual, expected, *, retained):
        seen = {}

        def check(left, right):
            if torch.is_tensor(right):
                if id(right) in seen:
                    assert left is seen[id(right)]
                seen[id(right)] = left
                materialized = left.materialize() if retained else left
                assert torch.equal(materialized, right)
            elif type(right) is dict:
                assert type(left) is dict and list(left) == list(right)
                for key in right:
                    check(left[key], right[key])
            else:
                assert type(left) is type(right) and len(left) == len(right)
                for item, reference in zip(left, right):
                    check(item, reference)

        check(actual, expected)
        if not retained:
            # Distinct output leaves own independent CPU backing; duplicates
            # in the result tree continue to reference one snapshot object.
            assert len({value.untyped_storage()._cdata for value in seen.values()}) == len(seen)
        return tuple(seen.values())

    with RemoteTensorSession(worker.address) as session:
        first_cpu, second_cpu = torch.arange(4.), torch.arange(4.) + 100
        first, second = session.tensor(first_cpu), session.tensor(second_cpu)
        plan = RemoteTensorPlan.capture(session, program, first)
        cold = getattr(plan, certify)(session, first)
        cold_leaves = check_tree(cold, program(first_cpu), retained=certify == "run")
        if certify == "run":
            session.release(*(value for value in cold_leaves if value is not first))
        # Restore/rebind current state while retaining the certified code.
        session.park()
        rows = plan.observe_many(session, [(first,), (second,), (first,)])
        for row, reference in zip(rows, (first_cpu, second_cpu, first_cpu)):
            check_tree(row, program(reference), retained=False)
        check_tree(plan.observe(session, second), program(second_cpu), retained=False)
        retained = plan.run(session, second)
        leaves = check_tree(retained, program(second_cpu), retained=True)
        session.release(*(value for value in leaves if value is not second))
        assert session.stats()["handles"] == 2
        first.add_(1000)
        check_tree(rows[0], program(first_cpu), retained=False)
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


@pytest.mark.parametrize("method", ["run", "observe", "observe_many"])
def test_region_preserves_nested_dictionary_insertion_order(worker, method):
    from torch.utils import _pytree

    worker.runtime.region_executor = "fx"

    def program(value):
        first, second = value + 1, value + 10
        return {"z": [{"y": second, "b": first}, second],
                "a": ({"later": first, "earlier": second}, first)}

    with RemoteTensorSession(worker.address) as session:
        source = torch.arange(4.)
        value = session.tensor(source)
        plan = RemoteTensorPlan.capture(session, program, value)
        assert [name for name, _ in plan._exports] == sorted(plan._spec["exports"])
        if method == "observe_many":
            plan.observe(session, value)
            results = plan.observe_many(session, [(value,), (value,)])
        else:
            results = [getattr(plan, method)(session, value)]
        expected_leaves, expected_tree = _pytree.tree_flatten(program(source))
        for result in results:
            leaves, tree = _pytree.tree_flatten(result)
            # The tree spec includes dictionary insertion order at every depth.
            assert tree == expected_tree
            for actual, expected in zip(leaves, expected_leaves):
                actual = actual.materialize() if method == "run" else actual
                assert torch.equal(actual, expected)
            assert result["z"][0]["y"] is result["z"][1]
            assert result["a"][0]["later"] is result["a"][1]
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


def test_region_result_order_changes_local_fingerprint_but_reuses_worker_code(worker):
    worker.runtime.region_executor = "fx"

    def program(value, reverse=False):
        first, second = value + 1, value + 10
        entries = [("z", second), ("a", first)]
        return dict(reversed(entries) if reverse else entries)

    with RemoteTensorSession(worker.address) as session:
        first = session.tensor(torch.arange(4.))
        second = session.tensor(torch.arange(4.) + 100)
        plan = RemoteTensorPlan.capture(session, program, first)
        recaptured = RemoteTensorPlan.capture(session, program, second)
        reordered = RemoteTensorPlan.capture(session, lambda item: program(item, True), first)
        assert recaptured._serialized == plan._serialized
        assert recaptured._local_plan_key == plan._local_plan_key
        assert reordered._serialized != plan._serialized
        assert reordered._local_plan_key != plan._local_plan_key
        assert list(plan.observe(session, first)) == ["z", "a"]
        assert list(reordered.observe(session, second)) == ["a", "z"]
        keys = session._region_plan_keys
        assert keys[plan._local_plan_key] == keys[reordered._local_plan_key]
        assert session.stats()["region_plan_cache"]["executable_entries"] == 1


@pytest.mark.parametrize("method", ["observe", "observe_many", "run"])
@pytest.mark.parametrize("order", [["group:1:0", "group:0:0"],
                                    ["group:0:0", "group:0:0"], None])
def test_region_output_order_rejects_malformed_plan_before_rpc(worker, method, order):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.ones(4))
        original = RemoteTensorPlan.capture(session, lambda item: (item + 1, item + 2), value)
        original.observe(session, value)
        spec = json.loads(original._serialized)
        spec["export_order"] = order
        plan = RemoteTensorPlan(json.dumps(spec, sort_keys=True))
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="canonical region export order"):
            if method == "observe_many":
                plan.observe_many(session, [(value,)])
            else:
                getattr(plan, method)(session, value)
        assert worker.runtime.executions == before
        assert not session._ambiguous


@pytest.mark.parametrize("field", ["observe_schema", "region_schema", "byte_offset", "shape"])
def test_observe_many_rejects_malformed_response_without_replay(worker, monkeypatch, field):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.ones(4))
        plan = RemoteTensorPlan.capture(session, lambda item: (item + 1, item + 2), value)
        plan.observe(session, value)
        call = session._call
        calls = []

        def corrupt(op, **fields):
            reply = call(op, **fields)
            if op == "observe_many":
                calls.append(op)
                if field.endswith("schema"):
                    reply[field] = "invalid"
                else:
                    reply["invocation_observations"][0][0][field] = -1
            return reply

        monkeypatch.setattr(session, "_call", corrupt)
        with pytest.raises(ValueError, match="acknowledgement|geometry mismatch"):
            plan.observe_many(session, [(value,), (value,)])
        assert session._ambiguous and calls == ["observe_many"]


def test_observe_many_requires_certification_and_is_bounded(worker):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.ones(4))
        plan = RemoteTensorPlan.capture(session, lambda item: item + 1, value)
        with pytest.raises(RemoteTensorV2Error, match="certified invocation"):
            plan.observe_many(session, [(value,)])
        plan.observe(session, value)
        with pytest.raises(RemoteTensorV2Error, match="bounded region invocation"):
            plan.observe_many(session, [(value,)] * 9)


def test_fx_region_build_failure_is_interpreted_and_not_retried(
        worker, monkeypatch):
    import djinn.server.remote_tensor_groups as groups

    worker.runtime.region_executor = "fx"
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(1)
        raise ValueError("unsupported test graph")

    monkeypatch.setattr(groups, "build_region_executable", fail)
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        plan = RemoteTensorPlan.capture(session, lambda value: value + 3, x)
        assert torch.equal(plan.observe(session, x), torch.full((4,), 4.))
        assert torch.equal(plan.observe(session, x), torch.full((4,), 4.))
        assert attempts == [1]
        assert session.stats()["region_plan_cache"]["executable_entries"] == 0


def test_fx_region_executor_preserves_dynamic_quota_refusal(worker):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1024))
        plan = RemoteTensorPlan.capture(session, lambda value: (value + 1) * 2, x)
        assert torch.equal(plan.observe(session, x), torch.full((1024,), 4.))
        worker.runtime.max_bytes = 2 * 4096
        with pytest.raises(RemoteTensorV2Error, match="quota"):
            plan.observe(session, x)
        assert session.stats()["unique_tensor_bytes"] == 4096


def test_fx_region_cache_eviction_releases_generated_module(worker):
    import gc
    import weakref

    worker.runtime.region_executor = "fx"
    worker.runtime.region_plan_cache.max_entries = 1
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        first = RemoteTensorPlan.capture(session, lambda value: value + 1, x)
        first.observe(session, x)
        entry, _ = next(iter(worker.runtime.region_plan_cache.entries.values()))
        module_ref = weakref.ref(entry.executable.module)
        del entry
        second = RemoteTensorPlan.capture(session, lambda value: value + 2, x)
        second.observe(session, x)
        gc.collect()
        assert module_ref() is None
        assert session.stats()["region_plan_cache"]["entries"] == 1
        with pytest.raises(RemoteTensorV2Error, match="cache miss"):
            first.observe(session, x)
        # The refusal launched nothing and clears only the stale code hint.
        assert torch.equal(first.observe(session, x), torch.full((4,), 2.))


def test_cancelled_fx_region_joins_before_discarding_private_work(
        worker, monkeypatch):
    import asyncio
    import threading
    from djinn.core.remote_tensor_contract import SCHEMA
    from djinn.frontend.core.remote_tensor_plan import _rewrite

    worker.runtime.region_executor = "fx"
    session = RemoteTensorSession(worker.address)
    x = session.tensor(torch.ones(4))
    plan = RemoteTensorPlan.capture(session, lambda value: value + 2, x)
    assert torch.equal(plan.observe(session, x), torch.full((4,), 3.))
    entry, _ = next(iter(worker.runtime.region_plan_cache.entries.values()))
    entered, release = threading.Event(), threading.Event()
    original = entry.executable.module.forward

    def delayed(*args, **kwargs):
        value = original(*args, **kwargs)
        entered.set()
        assert release.wait(5)
        return value

    monkeypatch.setattr(entry.executable.module, "forward", delayed)
    spec = json.loads(plan._serialized)
    nodes = [
        dict(
            node,
            args=_rewrite(
                node["args"],
                lambda handle: x.handle_id if handle == "input:0" else handle,
            ),
        )
        for node in spec["nodes"]
    ]

    async def scenario():
        request = dict(
            schema=SCHEMA, session_id=session.session_id, epoch=session.epoch,
            sequence=session._sequence, op="observe", nodes=nodes,
            materialize_bytes=16, expected_versions=dict(session._versions),
            **session._credentials,
            region=dict(
                schema=spec["schema"], inputs=[x.handle_id],
                guards=spec["guards"], exports=list(spec["exports"]),
                effect="functional", device=spec["device"],
            ),
        )
        task = asyncio.create_task(worker.runtime.handle(request))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert worker.runtime.stats()["unique_tensor_bytes"] == 16

    future = asyncio.run_coroutine_threadsafe(scenario(), worker.transport._loop)
    try:
        future.result(timeout=8)
    finally:
        release.set()
        session.close()


def test_failed_cold_region_does_not_install_executable(worker, monkeypatch):
    from dataclasses import replace

    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        plan = RemoteTensorPlan.capture(session, lambda value: value + 1, x)
        original = worker.runtime._prepare

        def fail(record, request, **kwargs):
            prepared = original(record, request, **kwargs)

            def operation():
                raise RuntimeError("injected cold execution failure")

            return replace(prepared, operation=operation)

        monkeypatch.setattr(worker.runtime, "_prepare", fail)
        with pytest.raises(RemoteTensorV2Error, match="injected cold"):
            plan.observe(session, x)
        assert session.stats()["region_plan_cache"]["entries"] == 0
        assert session.stats()["unique_tensor_bytes"] == 16


def test_fx_observation_refusal_does_not_publish_or_leak(worker, monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    import djinn.backend.runtime.host_memory as host

    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8))
        plan = RemoteTensorPlan.capture(session, lambda value: value + 1, x)
        assert torch.equal(plan.observe(session, x), torch.full((8,), 2.))
        monkeypatch.setattr(
            host, "get_host_memory_budget", lambda: HostMemoryBudget(limit_bytes=0)
        )
        with pytest.raises(RemoteTensorV2Error, match="HOST_PAYLOAD_LIMIT"):
            plan.observe(session, x)
        assert session.stats()["handles"] == 1
        assert session.stats()["unique_tensor_bytes"] == 32


def test_fx_unknown_completion_quarantines_existing_owner(worker, monkeypatch):
    import djinn.server.completion_safe_launch as completion
    import djinn.server.remote_tensor_runtime as runtime_module

    worker.runtime.region_executor = "fx"
    session = RemoteTensorSession(worker.address)
    try:
        x = session.tensor(torch.ones(4))
        plan = RemoteTensorPlan.capture(session, lambda value: value + 1, x)
        assert torch.equal(plan.observe(session, x), torch.full((4,), 2.))

        async def unknown(*args, **kwargs):
            completion.mark_gpu_completion_unknown(
                RuntimeError("injected compiled-region fence failure")
            )

        monkeypatch.setattr(runtime_module, "run_completion_safe", unknown)
        with pytest.raises(RemoteTensorV2Error, match="synchronization"):
            plan.observe(session, x)
        record = worker.runtime.sessions[session.session_id]
        assert record.handles and record.lease.resource_borrows == 1
    finally:
        # No GPU work was launched by the injected wrapper. Release the test
        # quarantine only after proving that production ownership was retained.
        with completion._fault_lock:
            completion._completion_fault = None
            owners = list(completion._quarantine)
            completion._quarantine.clear()
        for owner in owners:
            if isinstance(owner, tuple) and len(owner) == 3 and owner[0] is worker.runtime:
                owner[1].release()
        session.close()


def test_large_functional_region_has_one_bounded_digest_specialization(worker):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))

        def chain(value):
            for _ in range(64):
                value = value + 1
            return value

        plan = RemoteTensorPlan.capture(session, chain, x)
        spec = json.loads(plan._serialized)
        assert len(spec["nodes"]) == 64
        assert torch.equal(plan.observe(session, x), torch.full((4,), 65.))
        assert torch.equal(plan.observe(session, x), torch.full((4,), 65.))
        cache = worker.runtime.region_plan_cache
        assert len(cache.entries) == 1
        key = next(iter(cache.entries))
        assert key.startswith("sha256:") and len(key) == 71
        stats = session.stats()["region_plan_cache"]
        assert stats["executable_entries"] == 1
        assert 0 < stats["max_ir_bytes"] < cache.max_bytes


def test_typed_inputs_observations_and_restore(worker):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        indices_cpu = torch.tensor([[0, 2, 1]], dtype=torch.int64)
        mask_cpu = torch.tensor([[True, False, True]], dtype=torch.bool)
        indices = session.tensor(indices_cpu)
        mask = session.tensor(mask_cpu)
        plan = RemoteTensorPlan.capture(
            session, lambda index, selected: (index.clone(), selected.clone()),
            indices, mask,
        )
        cold = plan.observe(session, indices, mask)
        session.park()
        warm = plan.observe(session, indices, mask)
        for actual in (cold, warm):
            assert torch.equal(actual[0], indices_cpu)
            assert torch.equal(actual[1], mask_cpu)
            assert actual[0].dtype == torch.int64
            assert actual[1].dtype == torch.bool
        assert torch.equal(session.materialize(indices), indices_cpu)
        assert torch.equal(session.materialize(mask), mask_cpu)
        assert session.stats()["unique_tensor_bytes"] == (
            indices_cpu.numel() * indices_cpu.element_size()
            + mask_cpu.numel() * mask_cpu.element_size()
        )


def test_attention_and_layer_norm_region_uses_explicit_typed_state(worker):
    worker.runtime.region_executor = "fx"
    torch.manual_seed(19)
    ids_cpu = torch.tensor([[1, 3, 2, 4]], dtype=torch.int64)
    embedding_cpu = torch.randn(8, 12)
    norm_weight_cpu = torch.randn(12)
    norm_bias_cpu = torch.randn(12)
    q_cpu = torch.randn(12, 12)
    k_cpu = torch.randn(12, 12)
    v_cpu = torch.randn(12, 12)

    def attention(ids, embedding, norm_weight, norm_bias, qw, kw, vw):
        value = torch.ops.aten.embedding.default(embedding, ids, -1, False, False)
        value, _mean, _rstd = torch.ops.aten.native_layer_norm.default(
            value, [12], norm_weight, norm_bias, 1e-5
        )
        query = torch.mm(value.view(-1, 12), qw).view(1, 4, 12)
        key = torch.mm(value.view(-1, 12), kw).view(1, 4, 12)
        projected = torch.mm(value.view(-1, 12), vw).view(1, 4, 12)
        scores = torch.bmm(query, key.transpose(1, 2)) / (12.0 ** 0.5)
        probabilities = torch.ops.aten._softmax.default(scores, -1, False)
        return torch.bmm(probabilities, projected)

    expected = attention(
        ids_cpu, embedding_cpu, norm_weight_cpu, norm_bias_cpu,
        q_cpu, k_cpu, v_cpu,
    )
    with RemoteTensorSession(worker.address) as session:
        values = [
            session.tensor(value, immutable=True)
            for value in (
                ids_cpu, embedding_cpu, norm_weight_cpu, norm_bias_cpu,
                q_cpu, k_cpu, v_cpu,
            )
        ]
        plan = RemoteTensorPlan.capture(session, attention, *values)
        actual = plan.observe(session, *values)
        assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)
        entry, _ = next(iter(worker.runtime.region_plan_cache.entries.values()))
        assert entry.executable is not None
        session.park()
        restored = plan.observe(session, *values)
        assert torch.allclose(restored, expected, rtol=1e-5, atol=1e-6)


def test_region_factory_capture_targets_worker_device(worker):
    worker.runtime.region_executor = "fx"

    def program(value):
        positions = torch.arange(
            0, value.shape[-1], dtype=torch.int64, device=value.device
        )
        scale = torch.full(
            [], 8.0, dtype=torch.float32, device=value.device
        )
        return positions, value + scale

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(4.))
        plan = RemoteTensorPlan.capture(session, program, x)
        spec = json.loads(plan._serialized)
        names = [node["operator"]["name"] for node in spec["nodes"]]
        assert "arange" in names and "full" in names
        assert names.index("arange") < names.index("full")
        result = plan.observe(session, x)
        assert torch.equal(result[0], torch.arange(4, dtype=torch.int64))
        assert torch.equal(result[1], torch.arange(4.) + 8)
        entry, _ = next(iter(worker.runtime.region_plan_cache.entries.values()))
        assert entry.executable is not None


def test_cache_keys_include_constants_and_are_bounded(worker):
    with RemoteTensorSession(worker.address) as s:
        cache = worker.runtime.region_plan_cache
        cache.max_entries = 2
        x = s.tensor(torch.ones(4))
        for constant in range(5):
            plan = RemoteTensorPlan.capture(s, lambda a: a + constant, x)
            assert torch.equal(plan.observe(s, x), torch.full((4,), 1. + constant))
        assert cache.stats()["misses"] == 5
        assert cache.stats()["entries"] == 2
        assert cache.stats()["metadata_charge_bytes"] <= cache.max_bytes
        cache.max_bytes = 1
        plan = RemoteTensorPlan.capture(s, lambda a: a + 99, x)
        before = cache.stats()["entries"]
        assert torch.equal(plan.observe(s, x), torch.full((4,), 100.))
        assert cache.stats()["entries"] == before


def test_cached_region_still_rejects_stale_versions(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        plan = RemoteTensorPlan.capture(s, lambda a: a + 1, x)
        plan.observe(s, x)
        original = s._call
        def stale(op, **fields):
            if op == "observe":
                fields["expected_versions"] = {}
            return original(op, **fields)
        monkeypatch.setattr(s, "_call", stale)
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="stale"):
            plan.observe(s, x)
        assert worker.runtime.executions == before
