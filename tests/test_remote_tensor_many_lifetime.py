"""Real-RPC multi-invocation custody and delivery under deterministic failures."""

import asyncio
import concurrent.futures
from dataclasses import replace
import gc
import threading
import weakref

import pytest
import torch

from djinn.core.secure_serializer import SecureSerializer
from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from tests.test_remote_tensor_output_budget import budget  # noqa: F401
from tests.test_remote_tensor_plan import worker  # noqa: F401


def _certify(worker, session, elements=16):
    worker.runtime.region_executor = "fx"
    value = session.tensor(torch.arange(float(elements)))
    plan = RemoteTensorPlan.capture(session, lambda item: (item + 1) * 2, value)
    assert torch.equal(plan.observe(session, value), (torch.arange(float(elements)) + 1) * 2)
    key = session._region_plan_keys[plan._local_plan_key]
    executable = worker.runtime.region_plan_cache.get(key).executable
    return value, plan, executable


@pytest.mark.parametrize("certify_with", ["observe", "run"])
def test_certified_geometry_skips_meta_replay_for_hot_observations(worker, monkeypatch, certify_with):
    from djinn.server import remote_tensor_groups as groups

    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.arange(8.))
        rebound = session.tensor(torch.arange(8.) + 20)
        plan = RemoteTensorPlan.capture(
            session, lambda item: ((item + 1).view(2, 4), item.to(torch.int64)), value,
        )
        getattr(plan, certify_with)(session, value)
        key = session._region_plan_keys[plan._local_plan_key]
        executable = worker.runtime.region_plan_cache.get(key).executable
        assert executable.observation_geometry == (((2, 4), "torch.float32"), ((8,), "torch.int64"))

        def unexpected_planning(*args, **kwargs):
            pytest.fail("cached observation reconstructed meta tensors, guards or a publication table")

        monkeypatch.setattr(groups._MetadataInterpreter, "run", unexpected_planning)
        monkeypatch.setattr(groups, "metadata_record", unexpected_planning)
        monkeypatch.setattr(groups, "prepare_publication", unexpected_planning)
        monkeypatch.setattr(groups, "_region_input_signature", unexpected_planning)
        left, right = plan.observe(session, rebound)
        assert torch.equal(left, torch.arange(21., 29.).view(2, 4))
        assert torch.equal(right, torch.arange(20, 28))
        rows = plan.observe_many(session, [(value,), (rebound,)])
        for expected, (left, right) in zip((torch.arange(8.), torch.arange(20., 28.)), rows, strict=True):
            assert torch.equal(left, (expected + 1).view(2, 4))
            assert torch.equal(right, expected.to(torch.int64))


def test_certified_geometry_rejects_changed_input_aliases_before_launch(worker, monkeypatch):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value, unrelated = [session.tensor(torch.arange(8.)) for _ in range(2)]
        plan = RemoteTensorPlan.capture(session, lambda left, right: left + right, value, value)
        plan.observe(session, value, value)
        call = session._call

        def rebind(op, **fields):
            if op == "observe_many":
                fields["invocations"] = [[value.handle_id, unrelated.handle_id]]
            return call(op, **fields)

        before = worker.runtime.executions
        with monkeypatch.context() as patch:
            patch.setattr(session, "_call", rebind)
            with pytest.raises(RemoteTensorV2Error, match="region invocation guards changed"):
                plan.observe_many(session, [(value, value)])
        assert worker.runtime.executions == before
        assert torch.equal(plan.observe_many(session, [(value, value)])[0], torch.arange(8.) * 2)


def test_certified_observe_checks_wire_guard_types_before_output_admission(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        value, plan, _ = _certify(worker, session)
        call = session._call
        launches = worker.runtime.executions

        def change_wire_guard(op, **fields):
            if op == "observe":
                region = fields["region"]
                guard, = region["guards"]
                region["guards"] = [dict(guard, shape=[16.0])]
            return call(op, **fields)

        async def unexpected_admission(*args, **kwargs):
            pytest.fail("uncertified wire guards reached host output admission")

        with monkeypatch.context() as patch:
            patch.setattr(session, "_call", change_wire_guard)
            patch.setattr(worker.runtime.output_admission, "reserve", unexpected_admission)
            with pytest.raises(RemoteTensorV2Error, match="region executable guards changed"):
                plan.observe(session, value)
        assert worker.runtime.executions == launches
        assert torch.equal(plan.observe(session, value), (torch.arange(16.) + 1) * 2)


def test_cached_observe_with_input_keeps_original_binding_and_versions(worker):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        original = torch.arange(8.)
        value = session.tensor(original)
        plan = RemoteTensorPlan.capture(session, lambda left, right: left + right, value, value)
        with pytest.raises(RemoteTensorV2Error, match="cached capable worker"):
            plan.observe_with_input(session, 0, original + 1, value, value)
        assert torch.equal(plan.observe(session, value, value), original * 2)
        record = worker.runtime.sessions[session.session_id]
        versions, handles = record.versions, record.handles
        for replacement in (original + 4, original - 7):
            assert torch.equal(plan.observe_with_input(session, 1, replacement, value, value), replacement * 2)
            assert record.versions is versions and record.handles is handles
        assert torch.equal(value.materialize(), original)
        assert session.stats()["handles"] == 1


def test_cached_observe_with_input_rejects_a_distinct_bound_alias(worker):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        original = torch.arange(8.)
        value = session.tensor(original)
        alias = value.view(2, 4)
        plan = RemoteTensorPlan.capture(session, lambda a, b: a.view(2, 4) + b, value, alias)
        plan.observe(session, value, alias)
        launches = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="aliases another bound handle"):
            plan.observe_with_input(session, 0, original + 1, value, alias)
        assert worker.runtime.executions == launches
        assert torch.equal(plan.observe(session, value, alias), original.view(2, 4) * 2)


def test_cached_observe_with_input_charges_staging_backing(worker):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value, plan, executable = _certify(worker, session)
        runtime = worker.runtime
        limit = runtime.worker_capacity_bytes
        runtime.worker_capacity_bytes = runtime.resident_bytes() + executable.allocation_upper_bound_bytes
        try:
            plan.observe(session, value)
            launches = runtime.executions
            with pytest.raises(RemoteTensorV2Error, match="worker quota"):
                plan.observe_with_input(session, 0, torch.ones(16), value)
            assert runtime.executions == launches
        finally:
            runtime.worker_capacity_bytes = limit
        assert torch.equal(plan.observe_with_input(session, 0, torch.ones(16), value),
                           torch.full((16,), 4.))


def test_cached_observe_with_input_leaves_unused_template_parked(worker):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value, plan, _ = _certify(worker, session)
        session.park()
        stats = session.stats()
        assert stats["parked_tensor_bytes"] == 64
        assert torch.equal(plan.observe_with_input(session, 0, torch.ones(16), value),
                           torch.full((16,), 4.))
        assert session.stats()["parked_tensor_bytes"] == 64
        assert torch.equal(value.materialize(), torch.arange(16.))


def test_cached_observe_with_input_holds_staging_through_the_fence(worker, monkeypatch):
    from djinn.server import remote_tensor_runtime
    from djinn.server.remote_region_executor import RegionExecutable

    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value, plan, _ = _certify(worker, session)
        launch = RegionExecutable.__call__
        joined = remote_tensor_runtime.run_completion_safe
        staged = []

        def watch(executable, inputs):
            staged.append(weakref.ref(inputs[0]))
            return launch(executable, inputs)

        async def check_fence(operation, synchronize, **kwargs):
            def fence():
                assert staged[0]() is not None
                synchronize()
            return await joined(operation, fence, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(RegionExecutable, "__call__", watch)
            patch.setattr(remote_tensor_runtime, "run_completion_safe", check_fence)
            assert torch.equal(plan.observe_with_input(session, 0, torch.ones(16), value),
                               torch.full((16,), 4.))
        assert len(staged) == 1 and staged[0]() is None


def test_certified_geometry_rechecks_bound_handle_after_output_wait(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        value, plan, _ = _certify(worker, session)
        runtime = worker.runtime
        record = runtime.sessions[session.session_id]
        admitted = runtime.output_admission.reserve
        storage_id, original = record.handles[value.handle_id]
        launches = runtime.executions
        reservations = []

        async def change_binding(*args, **kwargs):
            lease = await admitted(*args, **kwargs)
            reservations.append(lease)
            # Keep the version table and backing constant. The geometry of
            # this binding still changes while output custody is being acquired.
            with runtime.lock:
                record.handles[value.handle_id] = (storage_id, original.view(4, 4))
            return lease

        with monkeypatch.context() as patch:
            patch.setattr(runtime.output_admission, "reserve", change_binding)
            with pytest.raises(RemoteTensorV2Error, match="output base changed during admission"):
                plan.observe_many(session, [(value,)])
        assert runtime.executions == launches
        rejected, = reservations
        assert not rejected._finalizer.alive
        with runtime.lock:
            record.handles[value.handle_id] = (storage_id, original)
        assert torch.equal(plan.observe_many(session, [(value,)])[0], (torch.arange(16.) + 1) * 2)


def test_cached_plan_without_geometry_certificate_uses_meta_fallback(worker, monkeypatch):
    from djinn.server.remote_tensor_groups import _MetadataInterpreter

    with RemoteTensorSession(worker.address) as session:
        value, plan, executable = _certify(worker, session)
        key = session._region_plan_keys[plan._local_plan_key]
        cache = worker.runtime.region_plan_cache
        with cache.lock:
            entry, charge = cache.entries[key]
            cache.entries[key] = (replace(entry, executable=replace(executable, observation_geometry=None)),
                                  charge)
        original = _MetadataInterpreter.run
        invocations = []

        def traced(interpreter, *args, **kwargs):
            invocations.append(interpreter.module)
            return original(interpreter, *args, **kwargs)

        monkeypatch.setattr(_MetadataInterpreter, "run", traced)
        values = plan.observe_many(session, [(value,)] * 2)
        assert invocations == [executable.module] * 2
        assert all(torch.equal(actual, (torch.arange(16.) + 1) * 2) for actual in values)


def test_certified_geometry_is_rechecked_before_snapshot(worker, monkeypatch):
    from djinn.server import remote_tensor_runtime

    with RemoteTensorSession(worker.address) as session:
        value, plan, executable = _certify(worker, session)
        forward = executable.module.forward

        def different_geometry(*args):
            out, = forward(*args)
            return (out.view(4, 4),)

        def unexpected_snapshot(*args):
            pytest.fail("a response whose geometry changed reached the snapshot boundary")

        with monkeypatch.context() as patch:
            patch.setattr(executable.module, "forward", different_geometry)
            patch.setattr(remote_tensor_runtime, "_pack_cpu_snapshots", unexpected_snapshot)
            with pytest.raises(RemoteTensorV2Error, match="output metadata changed after admission"):
                plan.observe_many(session, [(value,)])
        assert worker.runtime.output_admission._outstanding_bytes == 0
        assert torch.equal(plan.observe_many(session, [(value,)])[0], (torch.arange(16.) + 1) * 2)


def test_many_cancelled_launch_joins_before_releasing_custody(
        worker, budget, monkeypatch):
    import djinn.server.remote_tensor_runtime as runtime_module

    entered, release, joined, finished = (
        threading.Event() for _ in range(4)
    )
    owners, outputs, requests = [], [], []
    with RemoteTensorSession(worker.address) as session:
        value, plan, executable = _certify(worker, session)
        forward = executable.module.forward
        handler = worker.transport.server._handle_remote_tensor
        launch = runtime_module.run_completion_safe

        def delayed(*args, **kwargs):
            result = forward(*args, **kwargs)
            outputs.extend(weakref.ref(item) for item in result)
            if len(outputs) == 2:
                entered.set()
                assert release.wait(5), "test did not release launched work"
            return result

        async def track_request(request):
            if request.get("op") == "observe_many":
                requests.append(request["sequence"])
                owner = asyncio.current_task()
                owners.append(owner)
                owner.add_done_callback(lambda _task: finished.set())
            return await handler(request)

        async def track_completion(operation, synchronize, **kwargs):
            def fence():
                synchronize()
                joined.set()

            return await launch(operation, fence, **kwargs)

        async def cancel_and_check():
            owner = owners[0]
            owner.cancel()
            # FIFO loop callbacks deliver cancellation before this checkpoint;
            # the worker thread remains blocked until the test releases it.
            checkpoint = asyncio.Event()
            asyncio.get_running_loop().call_soon(checkpoint.set)
            await checkpoint.wait()
            assert not owner.done()
            assert not joined.is_set()
            assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 1
            assert worker.runtime.request_stats()["executing"] == 1

        before = worker.runtime.executions
        with monkeypatch.context() as patch:
            patch.setattr(executable.module, "forward", delayed)
            patch.setattr(worker.transport.server, "_handle_remote_tensor", track_request)
            patch.setattr(runtime_module, "run_completion_safe", track_completion)
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                result = pool.submit(plan.observe_many, session, [(value,)] * 3)
                try:
                    assert entered.wait(5)
                    assert len(outputs) == 2 and all(ref() is not None for ref in outputs)
                    asyncio.run_coroutine_threadsafe(
                        cancel_and_check(), worker.transport._loop,
                    ).result(timeout=3)
                    assert not result.done()
                finally:
                    release.set()
                with pytest.raises((EOFError, ConnectionError)):
                    result.result(timeout=5)
            assert joined.wait(3) and finished.wait(3)
        assert len(requests) == 1
        assert worker.runtime.executions == before + 3 * executable.operation_count
        assert session._ambiguous
        assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 0
        assert worker.runtime.request_stats() == dict(admitted=0, waiting=0, executing=0)
        assert worker.runtime.stats()["handles"] == 1
        assert worker.runtime.stats()["unique_tensor_bytes"] == 64
        assert budget.snapshot()["reserved_bytes"] == 0
        # The cancelled task has completed its coroutine and the only remaining
        # candidate references are weak; no private output survives the join.
        owners.clear()
        gc.collect()
        assert all(ref() is None for ref in outputs)
        with pytest.raises(RemoteTensorV2Error, match="ambiguous"):
            plan.observe_many(session, [(value,)])
        assert worker.runtime.executions == before + 3 * executable.operation_count
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


@pytest.mark.parametrize("delivery", ["release", "cancel", "disconnect"])
@pytest.mark.parametrize("elements", [16, 1024])
def test_many_output_charge_survives_slow_delivery_and_releases_on_terminal(
        worker, budget, monkeypatch, delivery, elements):
    entered, finished = threading.Event(), threading.Event()
    release = asyncio.Event()
    owners, requests = [], []
    with RemoteTensorSession(worker.address) as session:
        value, plan, executable = _certify(worker, session, elements)
        write = worker.transport.server._write_ingress_response
        handler = worker.transport.server._handle_remote_tensor

        async def track_request(request):
            if request.get("op") == "observe_many":
                requests.append(request["sequence"])
            return await handler(request)

        async def slow_delivery(writer, kind, body):
            response = SecureSerializer.deserialize_response(body)
            if "invocation_observations" in response:
                assert "_remote_tensor_output_lease" not in response
                owner = asyncio.current_task()
                owners.append(owner)
                owner.add_done_callback(lambda _task: finished.set())
                entered.set()
                await release.wait()
                if delivery == "disconnect":
                    writer.transport.abort()
                    raise ConnectionResetError("injected observe_many delivery loss")
            return await write(writer, kind, body)

        before = worker.runtime.executions
        with monkeypatch.context() as patch:
            patch.setattr(worker.transport.server, "_handle_remote_tensor", track_request)
            patch.setattr(worker.transport.server, "_write_ingress_response", slow_delivery)
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                result = pool.submit(plan.observe_many, session, [(value,)] * 3)
                try:
                    assert entered.wait(5)
                    assert not result.done()
                    assert budget.snapshot()["categories"]["remote_tensor_output"]["pending_bytes"] >= 2 * 3 * elements * 4
                    # Execution custody has ended, but the transport still owns
                    # the admitted completed snapshots and response charge.
                    assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 0
                    assert worker.runtime.stats()["handles"] == 1
                    if delivery == "cancel":
                        worker.transport._loop.call_soon_threadsafe(owners[0].cancel)
                    else:
                        worker.transport._loop.call_soon_threadsafe(release.set)
                    if delivery == "release":
                        rows = result.result(timeout=5)
                        assert len(rows) == 3
                        expected = (torch.arange(float(elements)) + 1) * 2
                        assert all(torch.equal(row, expected) for row in rows)
                        assert not session._ambiguous
                    else:
                        with pytest.raises((EOFError, ConnectionError)):
                            result.result(timeout=5)
                        assert session._ambiguous
                finally:
                    worker.transport._loop.call_soon_threadsafe(release.set)
            assert finished.wait(3)
        assert budget.snapshot()["reserved_bytes"] == 0
        assert worker.runtime.executions == before + 3 * executable.operation_count
        assert len(requests) == 1
        if delivery != "release":
            with pytest.raises(RemoteTensorV2Error, match="ambiguous"):
                plan.observe_many(session, [(value,)])
            assert worker.runtime.executions == before + 3 * executable.operation_count
        assert worker.runtime.stats()["unique_tensor_bytes"] == elements * 4
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


def test_many_evicted_executable_refuses_without_recertification_or_replay(worker):
    worker.runtime.region_plan_cache.max_entries = 1
    with RemoteTensorSession(worker.address) as session:
        value, plan, _executable = _certify(worker, session)
        other = RemoteTensorPlan.capture(session, lambda item: item + 10, value)
        other.observe(session, value)
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="cache miss"):
            plan.observe_many(session, [(value,)] * 3)
        assert worker.runtime.executions == before
        assert not session._ambiguous
        assert plan._local_plan_key not in session._region_plan_keys
        with pytest.raises(RemoteTensorV2Error, match="certified invocation"):
            plan.observe_many(session, [(value,)])
        assert worker.runtime.executions == before
        plan.observe(session, value)
        assert torch.equal(plan.observe_many(session, [(value,)])[0], (torch.arange(16.) + 1) * 2)
        assert session.stats()["handles"] == 1
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


def test_many_stale_versions_refuse_before_any_invocation(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        value, plan, _executable = _certify(worker, session)
        call = session._call

        def stale(op, **fields):
            if op == "observe_many":
                fields["expected_versions"] = {
                    key: version - 1 for key, version in fields["expected_versions"].items()
                }
            return call(op, **fields)

        before = worker.runtime.executions
        with monkeypatch.context() as patch:
            patch.setattr(session, "_call", stale)
            with pytest.raises(RemoteTensorV2Error, match="invalid bounded region invocation"):
                plan.observe_many(session, [(value,)] * 3)
        assert worker.runtime.executions == before
        assert not session._ambiguous
        assert torch.equal(value.materialize(), torch.arange(16.))
        assert torch.equal(plan.observe_many(session, [(value,)])[0], (torch.arange(16.) + 1) * 2)
        assert session.stats()["handles"] == 1
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


@pytest.mark.parametrize("failure_phase", ["snapshot"])
def test_many_unknown_completion_quarantines_nested_results_and_blocks_close(
        worker, budget, monkeypatch, failure_phase):
    import djinn.server.completion_safe_launch as completion
    import djinn.server.remote_tensor_runtime as runtime_module

    session = RemoteTensorSession(worker.address)
    peer = RemoteTensorSession(worker.address)
    outputs, snapshots, fences = [], [], []
    close_waiting = threading.Event()
    close_future = None
    pool = concurrent.futures.ThreadPoolExecutor(1)

    def release_test_quarantine():
        # Every injected failure occurs AFTER the real synchronization callback.
        # Physical completion is known to this test; production correctly treats
        # the reported failure as unknown and has no such recovery permission.
        with completion._fault_lock:
            if completion._completion_fault is not None:
                assert failure_phase in fences, "physical completion was not proved; retain quarantine"
            completion._completion_fault = None
            retained = list(completion._quarantine)
            completion._quarantine.clear()
        for owner in retained:
            if isinstance(owner, tuple) and len(owner) == 3 and owner[0] is worker.runtime:
                if owner[2] is not None:
                    owner[2][1].release()
                owner[1].release()

    try:
        value, plan, executable = _certify(worker, session)
        forward = executable.module.forward
        launch = runtime_module.run_completion_safe
        wait_for = worker.manager._admission_condition.wait_for
        record = worker.runtime.sessions[session.session_id]

        def track_outputs(*args, **kwargs):
            row = forward(*args, **kwargs)
            outputs.extend(weakref.ref(item) for item in row)
            return row

        async def fail_completion(operation, synchronize, **kwargs):
            # Compute and snapshot now have one terminal fence. Partial launch
            # and failed packing are covered separately; the unknown terminal
            # fence must retain both private GPU results and CPU snapshots.
            phase = "snapshot"

            def observe_operation():
                result = operation()
                if phase == "snapshot":
                    snapshots.append(weakref.ref(result[1]))
                return result

            def fence():
                synchronize()
                fences.append(phase)
                if phase == failure_phase:
                    raise RuntimeError("injected observe_many terminal fence failure")

            return await launch(observe_operation, fence, **kwargs)

        def observe_close_wait(predicate, timeout=None):
            if record.lease.resource_borrows and not predicate():
                close_waiting.set()
            return wait_for(predicate, timeout)

        before = worker.runtime.executions
        with monkeypatch.context() as patch:
            patch.setattr(executable.module, "forward", track_outputs)
            patch.setattr(runtime_module, "run_completion_safe", fail_completion)
            patch.setattr(worker.manager._admission_condition, "wait_for", observe_close_wait)
            with pytest.raises(RemoteTensorV2Error, match="GPU_COMPLETION_UNKNOWN"):
                plan.observe_many(session, [(value,)] * 3)
            assert fences[-1] == failure_phase
            assert worker.runtime.executions == before + 3 * executable.operation_count
            assert session._ambiguous
            assert record.lease.resource_borrows == 1
            assert len(outputs) == 3 and all(ref() is not None for ref in outputs)
            assert len({ref().untyped_storage()._cdata for ref in outputs}) == 3
            assert sum(ref().untyped_storage().nbytes() for ref in outputs) == 3 * 64
            if failure_phase == "snapshot":
                assert len(snapshots) == 1 and snapshots[0]() is not None
                assert budget.snapshot()["reserved_bytes"] > 0
            else:
                assert not snapshots
                # Output capacity is now reserved before launching private
                # candidates; unknown completion retains that custody too.
                assert budget.snapshot()["reserved_bytes"] > 0

            # This is a different healthy client, so rejection reaches the
            # poisoned worker rather than just the first client's local fence.
            with pytest.raises(RemoteTensorV2Error, match="GPU_COMPLETION_UNKNOWN"):
                peer.stats()
            assert peer._ambiguous
            assert worker.runtime.executions == before + 3 * executable.operation_count
            with pytest.raises(RemoteTensorV2Error, match="ambiguous"):
                plan.observe_many(session, [(value,)])

            close_future = pool.submit(session.close)
            assert close_waiting.wait(5)
            assert not close_future.done()
            assert record.lease.resource_borrows == 1
            assert worker.runtime.sessions[session.session_id] is record
            gc.collect()
            assert all(ref() is not None for ref in outputs)
            assert all(ref() is not None for ref in snapshots)
            if failure_phase == "snapshot":
                assert budget.snapshot()["reserved_bytes"] > 0
    finally:
        release_test_quarantine()
        if close_future is not None:
            close_future.result(timeout=5)
        session.close()
        peer.close()
        pool.shutdown(wait=True)
    gc.collect()
    assert all(ref() is None for ref in outputs + snapshots)
    assert budget.snapshot()["reserved_bytes"] == 0
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


def test_many_restores_multiple_bindings_and_rechecks_released_authority(worker):
    worker.runtime.region_executor = "fx"
    publisher = RemoteTensorSession(worker.address)
    consumer = RemoteTensorSession(worker.address)
    try:
        native = torch.arange(16.)
        _shared, capability = publisher.publish_immutable(native)
        shared = consumer.attach_shared(capability)
        left, right = shared[:8], shared[8:]
        private = consumer.tensor(native + 100)
        private_left, private_right = private[:8], private[8:]
        unrelated = consumer.tensor(native + 200)
        plan = RemoteTensorPlan.capture(
            consumer, lambda a, b: (a + b, a * 2), left, right,
        )
        plan.observe(consumer, left, right)
        private.add_(1)
        versions = dict(consumer._versions)
        consumer.park()
        parked = publisher.park()["stats"]
        assert parked["parked_tensor_bytes"] == 3 * 64
        publisher.close()
        assert consumer.stats()["parked_tensor_bytes"] == 3 * 64

        rows = plan.observe_many(consumer, [
            (left, right), (private_left, private_right), (left, right),
        ])
        for row, reference in zip(rows, (native, native + 101, native)):
            assert torch.equal(row[0], reference[:8] + reference[8:])
            assert torch.equal(row[1], reference[:8] * 2)
        assert consumer._versions == versions
        stats = consumer.stats()
        assert stats["resident_tensor_bytes"] == 2 * 64
        assert stats["parked_tensor_bytes"] == stats["host_reserved_bytes"] == 64
        assert unrelated.storage_id in worker.runtime.residency.parked
        assert stats["handles"] == 7

        released = private_right.handle_id
        consumer.release(private_right)
        before = worker.runtime.executions
        key = consumer._region_plan_keys[plan._local_plan_key]
        with pytest.raises(RemoteTensorV2Error, match="stale|invalid region invocation inputs"):
            consumer._call(
                "observe_many", region_plan_key=key,
                invocations=[[private_left.handle_id, released]],
                expected_versions=dict(consumer._versions), materialize_bytes=64,
            )
        assert worker.runtime.executions == before
        assert not consumer._ambiguous
        assert torch.equal(plan.observe_many(consumer, [(left, right)])[0][0], native[:8] + native[8:])
    finally:
        publisher.close()
        consumer.close()
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0
    assert worker.runtime.residency.store.stats()["host_reserved_bytes"] == 0
