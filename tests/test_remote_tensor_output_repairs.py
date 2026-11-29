"""Logical output admission, dense packing and independent-client progress."""
import asyncio
import concurrent.futures
import threading
import time

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget
from djinn.core.operator_identity import identity_from_callable
from djinn.core.remote_tensor_contract import encode_tree
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from djinn.server.remote_tensor_runtime import _OutputAdmission, _materialized_cpu_snapshot, _pack_cpu_snapshots
from tests.test_remote_tensor_rpc import worker, completed_delivery  # noqa: F401


def test_logical_snapshot_does_not_retain_strided_source_storage():
    source = torch.arange(1024 * 1024, dtype=torch.float32)
    for view in (source[7:8], source[:12].reshape(3, 4).t(), source[1:100:7]):
        result = _materialized_cpu_snapshot(view)
        assert result.is_contiguous()
        assert result.untyped_storage().nbytes() == view.numel() * view.element_size()
        assert result.untyped_storage()._cdata != view.untyped_storage()._cdata
        assert torch.equal(result, view)


def assert_dense_pack(device):
    values = [torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4).t(),
              torch.tensor([True], device=device),
              torch.arange(6, dtype=torch.int64, device=device).reshape(2, 3).t()]
    flat, rows = _pack_cpu_snapshots([values])
    if device == "cuda":
        torch.cuda.synchronize()
    offset = 0
    for value, description in zip(values, rows[0]):
        count = value.numel() * value.element_size()
        assert description["byte_offset"] == offset
        assert description["byte_count"] == count
        decoded = torch.frombuffer(bytearray(flat[offset:offset + count].numpy().tobytes()),
                                   dtype=value.dtype).reshape(value.shape)
        assert torch.equal(decoded, value.cpu())
        offset += count
    assert flat.numel() == offset
    before = flat.clone()
    for value in values:
        value.fill_(0)
    assert torch.equal(flat, before)


def test_owned_snapshot_dense_mixed_dtype():
    assert_dense_pack("cpu")


@pytest.mark.gpu
def test_cuda_owned_snapshot_dense_mixed_dtype():
    if not torch.cuda.is_available():
        pytest.skip("CUDA snapshot qualification requires a GPU")
    assert_dense_pack("cuda")


@pytest.mark.asyncio
async def test_output_admission_deadline_removes_fifo_ticket():
    budget, admission = HostMemoryBudget(8), _OutputAdmission()
    first = await admission.reserve(budget, "one", "output", 8)
    with pytest.raises(TimeoutError):
        await admission.reserve(budget, "expired", "output", 8,
                                deadline=time.monotonic() + .02)
    assert not admission._waiters
    first.release()
    await asyncio.sleep(0)
    last = await admission.reserve(budget, "last", "output", 8)
    last.release()
    await asyncio.sleep(0)
    assert budget.snapshot()["reserved_bytes"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("after_finalizer", [False, True])
async def test_output_lease_constructor_failure_preserves_counter_and_fifo(monkeypatch, after_finalizer):
    import gc
    import djinn.server.remote_tensor_runtime as runtime_module
    from djinn.backend.runtime.host_memory import HostMemoryRejected

    budget, admission = HostMemoryBudget(8), _OutputAdmission()
    construct = runtime_module._QueuedOutputLease
    reserve = budget.reserve
    releases = []

    class CountedLease:
        def __init__(self, lease):
            self.lease = lease
        def release(self):
            releases.append(1)
            self.lease.release()

    def counted_reserve(*args, **kwargs):
        return CountedLease(reserve(*args, **kwargs))

    class FailedLease(construct):
        def __init__(self, *args, **kwargs):
            if after_finalizer:
                super().__init__(*args, **kwargs)
            raise MemoryError("injected queued-output wrapper allocation failure")

    with monkeypatch.context() as patch:
        patch.setattr(budget, "reserve", counted_reserve)
        patch.setattr(runtime_module, "_QueuedOutputLease", FailedLease)
        with pytest.raises(MemoryError, match="wrapper allocation failure"):
            await admission.reserve(budget, "failed", "output", 8)
        gc.collect()
        await asyncio.sleep(0)
        assert releases == [1]
        assert budget.snapshot()["reserved_bytes"] == 0
        assert admission._outstanding_bytes == 0
        assert not admission._waiters

    persistent = budget.reserve("persistent", "state", 8)
    with pytest.raises(HostMemoryRejected):
        await admission.reserve(budget, "permanently-full", "output", 1,
                                deadline=time.monotonic() + .05)
    assert not admission._waiters
    persistent.release()
    first = await admission.reserve(budget, "first", "output", 8)
    second_task = asyncio.create_task(admission.reserve(budget, "second", "output", 8))
    third_task = asyncio.create_task(admission.reserve(budget, "third", "output", 8))
    await asyncio.sleep(0)
    assert not second_task.done() and not third_task.done()
    first.release()
    second = await asyncio.wait_for(second_task, 1)
    assert not third_task.done()
    second.release()
    third = await asyncio.wait_for(third_task, 1)
    third.release()
    await asyncio.sleep(0)
    assert budget.snapshot()["reserved_bytes"] == 0
    assert admission._outstanding_bytes == 0
    assert not admission._waiters


def test_tiny_view_materializes_under_logical_host_budget(worker, monkeypatch, completed_delivery):
    import djinn.backend.runtime.host_memory as host
    budget = HostMemoryBudget()
    monkeypatch.setattr(host, "get_host_memory_budget", lambda: budget)
    with RemoteTensorSession(worker.address) as session:
        base = session.tensor(torch.arange(1024 * 1024, dtype=torch.float32))
        view = base[7:8]
        budget.limit_bytes = 64 * 1024
        assert torch.equal(view.materialize(), torch.tensor([7.]))
        completed_delivery(session.session_id, "materialize")
        assert budget.snapshot()["reserved_bytes"] == 0


def test_materialize_metadata_reads_only_target_without_meta_planning(worker, monkeypatch):
    import djinn.server.remote_tensor_groups as groups

    class TargetOnlyTable(dict):
        def __iter__(self):
            raise AssertionError("materialize traversed unrelated handles")
        def items(self):
            raise AssertionError("materialize traversed unrelated handles")
        def values(self):
            raise AssertionError("materialize traversed unrelated handles")

    def no_meta_plan(*args, **kwargs):
        raise AssertionError("materialize created a meta execution plan")

    with RemoteTensorSession(worker.address) as session:
        base = session.tensor(torch.arange(12.).reshape(3, 4))
        value = base.t()
        session.tensor(torch.ones(1024))
        record = worker.runtime.sessions[session.session_id]
        original = record.handles
        empty = torch.empty
        dispatch = asyncio.to_thread

        def reject_meta_allocation(*args, **kwargs):
            if str(kwargs.get("device")) == "meta":
                raise AssertionError("materialize allocated meta backing")
            return empty(*args, **kwargs)

        async def reject_planning_dispatch(function, *args, **kwargs):
            if function is groups.plan_output:
                raise AssertionError("materialize dispatched metadata planning to a thread")
            return await dispatch(function, *args, **kwargs)

        try:
            record.handles = TargetOnlyTable(original)
            with monkeypatch.context() as patch:
                patch.setattr(groups, "metadata_record", no_meta_plan)
                patch.setattr(groups, "plan_output", no_meta_plan)
                patch.setattr(torch, "empty", reject_meta_allocation)
                patch.setattr(asyncio, "to_thread", reject_planning_dispatch)
                assert torch.equal(value.materialize(), torch.arange(12.).reshape(3, 4).t())
        finally:
            record.handles = original


def test_output_wait_does_not_exclude_other_sessions(worker, monkeypatch):
    import djinn.backend.runtime.host_memory as host
    budget = HostMemoryBudget()
    monkeypatch.setattr(host, "get_host_memory_budget", lambda: budget)
    entered, release = threading.Event(), threading.Event()
    original = worker.runtime.output_admission.reserve

    async def delayed(*args, **kwargs):
        from djinn.server.gpu_serialization import gpu_guard_owned_by_current_task
        assert not gpu_guard_owned_by_current_task()
        assert not worker.runtime.placement_gate.locked()
        entered.set()
        assert await asyncio.to_thread(release.wait, 3)
        return await original(*args, **kwargs)

    with RemoteTensorSession(worker.address) as slow, RemoteTensorSession(worker.address) as other:
        x, y = slow.tensor(torch.ones(4)), other.tensor(torch.ones(4))
        monkeypatch.setattr(worker.runtime.output_admission, "reserve", delayed)
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            result = pool.submit(x.materialize)
            try:
                assert entered.wait(2)
                owner = worker.runtime.sessions[slow.session_id].lease
                assert {hold.state for hold in owner.request_holds.values()} == {"pending"}
                y.add_(2)
                assert other.stats()["sessions"] == 2
                assert slow._lease_endpoint.check() is None
            finally:
                release.set()
            assert torch.equal(result.result(timeout=3), torch.ones(4))


def test_metadata_phase_bound_includes_new_retained_backing(worker):
    from djinn.server.remote_tensor_groups import metadata_record, plan_output
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        record = worker.runtime.sessions[session.session_id]
        node = dict(operator=identity_from_callable(torch.ops.aten.clone.default).to_dict(),
                    args=encode_tree((x,), lambda value: value.handle_id),
                    kwargs=encode_tree({}, lambda value: value.handle_id), outputs=["group:clone"])
        request = dict(op="phase", nodes=[node], expected_versions=dict(record.versions),
                       materialize_handle=x.handle_id, materialize_bytes=16,
                       terminal_placement="park")
        result = plan_output(worker.runtime, metadata_record(record), request)
        assert result["payload_bytes"] == 16
        assert result["terminal_bytes"] == 32


def test_admission_does_not_require_diagnostic_stats(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        monkeypatch.setattr(worker.runtime, "stats", lambda: (_ for _ in ()).throw(
            AssertionError("diagnostic census unavailable")))
        x.add_(2)
        assert torch.equal(x.materialize(), torch.full((4,), 3.))


def test_modern_eager_omits_census_but_explicit_and_legacy_stats_work(worker, monkeypatch):
    from djinn.core.remote_tensor_contract import SCHEMA, OUTCOME_SCHEMA

    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.ones(4))
        stats = worker.runtime.stats
        calls = []
        def counted_stats():
            calls.append(1)
            return stats()
        monkeypatch.setattr(worker.runtime, "stats", counted_stats)
        value.add_(2)
        session.tensor(torch.ones(1))
        assert calls == []
        assert session.stats()["sessions"] == 1
        assert calls == [1]

        # A pre-opt-out wire request still receives its historical diagnostics.
        request = dict(schema=SCHEMA, outcome_schema=OUTCOME_SCHEMA,
                       session_id=session.session_id, epoch=session.epoch,
                       sequence=session._sequence, op="execute", **session._credentials,
                       operator=identity_from_callable(torch.ops.aten.add_.Scalar).to_dict(),
                       args=encode_tree((value, 0), lambda item: item.handle_id),
                       kwargs=encode_tree({}, lambda item: item.handle_id))
        session._sequence += 1
        response = asyncio.run_coroutine_threadsafe(
            worker.runtime.handle(request), worker.transport._loop).result(timeout=3)
        assert response["status"] == "success" and "stats" in response
        assert calls == [1, 1]


def test_output_descriptor_admission_scales_before_launch(worker, monkeypatch):
    import djinn.backend.runtime.host_memory as host
    budget = HostMemoryBudget()
    monkeypatch.setattr(host, "get_host_memory_budget", lambda: budget)
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(128.))
        plan = RemoteTensorPlan.capture(session, lambda value: value.split(1), x)
        executions = worker.runtime.executions
        budget.limit_bytes = 64 * 1024
        with pytest.raises(RemoteTensorV2Error, match="HOST_PAYLOAD_LIMIT"):
            plan.observe(session, x)
        assert worker.runtime.executions == executions
        assert budget.snapshot()["reserved_bytes"] == 0
        budget.limit_bytes = None
        result = plan.observe(session, x)
        assert len(result) == 128
        assert torch.equal(torch.cat(result), torch.arange(128.))


@pytest.mark.parametrize("escaped_names", [False, True])
def test_phase_high_rank_binding_metadata_is_admitted_before_launch(worker, monkeypatch, escaped_names):
    import json
    import djinn.backend.runtime.host_memory as host
    from djinn.core.secure_serializer import SecureSerializer

    # A one-element result does not bound the metadata of 32 retained views.
    # Use the same host authority as terminal parking, including exact release.
    budget = worker.runtime.residency.store._shared_host_quota.budget
    monkeypatch.setattr(host, "get_host_memory_budget", lambda: budget)
    monkeypatch.setattr(budget, "limit_bytes", None)
    charges, frames = [], []
    reserve = worker.runtime.output_admission.reserve
    serialize = SecureSerializer.serialize_response

    async def record_charge(host_budget, owner, category, charge):
        charges.append(charge)
        return await reserve(host_budget, owner, category, charge)

    def record_frame(response):
        frame = serialize(response)
        if response.get("group_committed") and "data" in response:
            frames.append(9 + len(frame))
        return frame

    monkeypatch.setattr(worker.runtime.output_admission, "reserve", record_charge)
    monkeypatch.setattr(SecureSerializer, "serialize_response", staticmethod(record_frame))
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        rank, count = 1000, 32
        record = worker.runtime.sessions[session.session_id]
        if escaped_names:
            nodes = [dict(
                operator=identity_from_callable(torch.ops.aten.view.default).to_dict(),
                args=encode_tree((x, [1] * rank), lambda value: value.handle_id),
                kwargs=encode_tree({}, lambda value: value.handle_id),
                outputs=["group:" + str(index) + '"\\\n' * 23],
            ) for index in range(count)]
            def run_phase():
                return session._call("phase", nodes=nodes,
                                     expected_versions=dict(record.versions),
                                     materialize_handle=x.handle_id, materialize_bytes=4,
                                     terminal_placement="park")
        else:
            def run_phase():
                with session.phase(x) as phase:
                    for _ in range(count):
                        x.view([1] * rank)
                assert torch.equal(phase.materialized, torch.ones(1))

        # This limit cannot contain even the shape+stride JSON arrays of the
        # successful response. Refusal must precede restoration or execution.
        lower_bound = count * 2 * len(json.dumps([1] * rank))
        budget.limit_bytes = lower_bound - 1
        executions = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="HOST_PAYLOAD_LIMIT"):
            run_phase()
        assert worker.runtime.executions == executions
        assert record.versions == session._versions
        assert len(record.handles) == 1
        assert not worker.runtime.residency.has_retained_backing()
        assert budget.snapshot()["reserved_bytes"] == 0

        # The exact worker-certified reservation is sufficient, including all
        # serialized bindings, outcome metadata and terminal backing transfer.
        budget.limit_bytes = charges[-1]
        run_phase()
        assert len(frames) == 1 and lower_bound < frames[0] <= charges[-1]
        assert worker.runtime.executions == executions + count
        assert budget.snapshot()["reserved_bytes"] == 4
    assert budget.snapshot()["reserved_bytes"] == 0


def test_phase_wire_metadata_limit_refuses_before_publication(worker, monkeypatch):
    import djinn.core.secure_serializer as serializer

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        record = worker.runtime.sessions[session.session_id]
        executions, versions = worker.runtime.executions, dict(record.versions)
        # The shape-only request fits, while the resulting shape+stride
        # descriptors would exceed the canonical serializer's metadata cap.
        monkeypatch.setattr(serializer, "MAX_METADATA_SIZE", 150000)
        with pytest.raises(RemoteTensorV2Error, match="response metadata exceeds wire limit"):
            with session.phase(x):
                for _ in range(32):
                    x.view([1] * 1000)
        assert worker.runtime.executions == executions
        assert record.versions == versions
        assert len(record.handles) == 1
        assert not worker.runtime.residency.has_retained_backing()
        assert record.lease.resource_borrows == 0
        assert torch.equal(x.materialize(), torch.ones(1))


def test_observe_wire_metadata_limit_refuses_before_execution(worker, monkeypatch):
    import djinn.core.secure_serializer as serializer

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(128.))
        plan = RemoteTensorPlan.capture(session, lambda value: value.split(1), x)
        record = worker.runtime.sessions[session.session_id]
        executions, versions = worker.runtime.executions, dict(record.versions)
        # The single split request fits (under 5 KiB); its 128 independent
        # observation descriptors exceed 12 KiB despite a 512-byte payload.
        with monkeypatch.context() as patch:
            patch.setattr(serializer, "MAX_METADATA_SIZE", 9000)
            with pytest.raises(RemoteTensorV2Error, match="output response metadata exceeds wire limit"):
                plan.observe(session, x)
        assert worker.runtime.executions == executions
        assert record.versions == versions and len(record.handles) == 1
        assert record.lease.resource_borrows == 0
        assert worker.runtime.output_admission._outstanding_bytes == 0
        assert torch.equal(torch.cat(plan.observe(session, x)), torch.arange(128.))


def test_materialize_wire_metadata_limit_refuses_before_snapshot(worker, monkeypatch):
    import djinn.core.secure_serializer as serializer
    import djinn.server.remote_tensor_runtime as runtime

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1)).view([1] * 64)
        snapshots = []
        snapshot = runtime._materialized_cpu_snapshot

        def counted_snapshot(value):
            snapshots.append(1)
            return snapshot(value)

        monkeypatch.setattr(runtime, "_materialized_cpu_snapshot", counted_snapshot)
        with monkeypatch.context() as patch:
            # The short handle request and typed refusal fit. The successful
            # response's shape plus identity needs more than 600 JSON bytes.
            patch.setattr(serializer, "MAX_METADATA_SIZE", 600)
            with pytest.raises(RemoteTensorV2Error, match="output response metadata exceeds wire limit"):
                x.materialize()
        assert snapshots == []
        assert worker.runtime.output_admission._outstanding_bytes == 0
        assert torch.equal(x.materialize(), torch.ones([1] * 64))
        assert snapshots == [1]


def test_observe_many_wire_metadata_limit_refuses_before_execution(worker, monkeypatch):
    import djinn.core.secure_serializer as serializer

    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(1))
        plan = RemoteTensorPlan.capture(session, lambda value: value.view([1] * 32), x)
        assert torch.equal(plan.observe(session, x), torch.ones([1] * 32))
        executions = worker.runtime.executions
        with monkeypatch.context() as patch:
            # Cached invocation inputs fit; eight shape descriptors do not.
            patch.setattr(serializer, "MAX_METADATA_SIZE", 1800)
            with pytest.raises(RemoteTensorV2Error, match="output response metadata exceeds wire limit"):
                plan.observe_many(session, [(x,)] * 8)
        assert worker.runtime.executions == executions
        assert worker.runtime.output_admission._outstanding_bytes == 0
        results = plan.observe_many(session, [(x,)] * 8)
        assert len(results) == 8
        assert all(torch.equal(value, torch.ones([1] * 32)) for value in results)


def test_runtime_output_wait_deadline_releases_pending_hold(worker, monkeypatch):
    import djinn.backend.runtime.host_memory as host
    budget = HostMemoryBudget(1024 * 1024)
    monkeypatch.setattr(host, "get_host_memory_budget", lambda: budget)
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        async def occupy():
            return await worker.runtime.output_admission.reserve(
                budget, "retained-delivery", "output", budget.limit_bytes)
        retained = asyncio.run_coroutine_threadsafe(occupy(), worker.transport._loop).result(timeout=2)
        admit = worker.manager.admit_request
        def short_deadline(*args, **kwargs):
            hold = admit(*args, **kwargs)
            hold.deadline_monotonic = time.monotonic() + .05
            return hold
        monkeypatch.setattr(worker.manager, "admit_request", short_deadline)
        before = worker.runtime.executions
        try:
            with pytest.raises(RemoteTensorV2Error, match="request_deadline_exceeded"):
                x.materialize()
            assert worker.runtime.executions == before
            assert not worker.runtime.output_admission._waiters
            assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 0
            assert budget.snapshot()["reserved_bytes"] == budget.limit_bytes
        finally:
            retained.release()
        assert budget.snapshot()["reserved_bytes"] == 0


@pytest.mark.parametrize("change", ["version", "revoke"])
def test_authority_change_during_output_wait_refuses_before_copy(worker, monkeypatch, change):
    entered, release = threading.Event(), threading.Event()
    original = worker.runtime.output_admission.reserve
    async def delayed(*args, **kwargs):
        entered.set()
        assert await asyncio.to_thread(release.wait, 3)
        return await original(*args, **kwargs)
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        record = worker.runtime.sessions[session.session_id]
        monkeypatch.setattr(worker.runtime.output_admission, "reserve", delayed)
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            result = pool.submit(x.materialize)
            try:
                assert entered.wait(2)
                if change == "version":
                    with worker.runtime.lock:
                        record.versions = dict(record.versions)
                else:
                    with worker.manager.lock:
                        hold = next(iter(record.lease.request_holds.values()))
                        worker.manager.revoke_request_hold(hold, reason="test-pending-cancel")
            finally:
                release.set()
            with pytest.raises(RemoteTensorV2Error, match=("base changed during admission"
                                                        if change == "version" else "revoked")):
                result.result(timeout=3)
        assert record.lease.resource_borrows == 0


def test_parked_immutable_upload_hashes_once_per_request(worker, monkeypatch):
    import djinn.core.remote_tensor_contract as contract
    with RemoteTensorSession(worker.address) as first, RemoteTensorSession(worker.address) as second:
        value = torch.arange(32.)
        first.tensor(value, immutable=True)
        first.park()
        digest = contract.hashlib.sha256
        calls = []
        def counted(*args, **kwargs):
            # Session credentials use SHA256 too, but immutable identities
            # start with the dtype+shape prefix rather than a secret token.
            if args and args[0].startswith(b"torch.float32["):
                calls.append(1)
            return digest(*args, **kwargs)
        monkeypatch.setattr(contract.hashlib, "sha256", counted)
        shared = second.tensor(value, immutable=True)
        assert calls == [1]
        assert torch.equal(shared.materialize(), value)
