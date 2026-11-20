"""Independent adversarial controls for negotiated region temporary backing.

All byte examples are deliberately tiny and use the real framed CPU worker.
They distinguish complete retained backing, invocation overlap, physical worker
admission, and owned host snapshots without exercising a GPU.
"""

from contextlib import contextmanager
from dataclasses import replace

import pytest
import torch

from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from tests.test_remote_tensor_output_budget import budget  # noqa: F401
from tests.test_remote_tensor_plan import worker  # noqa: F401


def _profile(worker, *, retained=64, temporary=128, aggregate=4096):
    worker.runtime.max_bytes = retained
    worker.runtime.region_temporary_bytes = temporary
    worker.runtime.worker_capacity_bytes = aggregate
    worker.runtime.region_executor = "fx"


def _large_view(value):
    # A four-byte observation pins a 128-byte intermediate allocation.
    return value.expand(8, 4).clone()[0, :1]


@pytest.mark.parametrize("warm", [False, True])
def test_review_temporary_view_cannot_escape_retained_entitlement(worker, warm):
    _profile(worker)
    with RemoteTensorSession(worker.address, region_temporary_bytes=128) as session:
        value = session.tensor(torch.arange(4.))
        plan = RemoteTensorPlan.capture(session, _large_view, value)
        if warm:
            assert torch.equal(plan.observe(session, value), torch.tensor([0.]))
        before = dict(session._versions)
        with pytest.raises(RemoteTensorV2Error, match="quota"):
            plan.run(session, value)
        assert session._versions == before
        assert not session._ambiguous
        assert session.stats()["handles"] == 1
        assert session.stats()["unique_tensor_bytes"] == 16
        assert torch.equal(plan.observe(session, value), torch.tensor([0.]))
        assert torch.equal(value.materialize(), torch.arange(4.))
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


def test_review_run_deduplicates_existing_backing_and_sibling_views(worker):
    _profile(worker, retained=48)
    with RemoteTensorSession(worker.address, region_temporary_bytes=128) as session:
        value = session.tensor(torch.arange(4.))

        def program(item):
            base = item.expand(2, 4).clone()
            left, right = base[0], base[1]
            return item, left, right, left

        plan = RemoteTensorPlan.capture(session, program, value)
        for _ in range(2):
            original, left, right, duplicate = plan.run(session, value)
            assert original is value and duplicate is left
            assert left.storage_id == right.storage_id
            assert session.stats()["unique_tensor_bytes"] == 48
            assert session.stats()["handles"] == 3
            session.release(left, right)
        assert session.stats()["unique_tensor_bytes"] == 16


@pytest.mark.parametrize("mode", ["default_region", "eager", "ordinary_group", "private_write"])
def test_review_opt_in_does_not_change_other_admission_routes(worker, mode):
    _profile(worker)
    requested = 0 if mode == "default_region" else 128
    with RemoteTensorSession(worker.address, region_temporary_bytes=requested) as session:
        value = session.tensor(torch.arange(4.))
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="quota"):
            if mode == "eager":
                value.clone().clone().clone().clone()
            elif mode == "ordinary_group":
                with session.group():
                    _large_view(value)
            elif mode == "private_write":
                def program(item):
                    result = item.expand(8, 4).clone()
                    result.add_(1)
                    return result[0, :1]

                RemoteTensorPlan.capture(session, program, value).observe(session, value)
            else:
                RemoteTensorPlan.capture(session, _large_view, value).observe(session, value)
        assert not session._ambiguous
        assert torch.equal(value.materialize(), torch.arange(4.))
        if mode != "eager":
            assert session.stats()["handles"] == 1
        if mode == "private_write":
            # The effect scan must happen before a large read-only prefix may
            # consume the separately negotiated allowance.
            assert worker.runtime.executions == before + 1  # expand only


@pytest.mark.parametrize("invocations", [1, 8])
@pytest.mark.parametrize("input_output", [False, True])
def test_review_many_charges_prior_unique_backing_and_current_overlap(
        worker, invocations, input_output):
    allowance = 256 + (invocations - 1) * 128
    _profile(worker, retained=96, temporary=allowance)
    with RemoteTensorSession(worker.address, region_temporary_bytes=allowance) as session:
        value = session.tensor(torch.arange(4.))

        def program(item):
            first = item.expand(8, 4).clone()
            base = first + 1
            left, right = base[0, :1], base[1, :1]
            return (item[:1] if input_output else left), right, left

        plan = RemoteTensorPlan.capture(session, program, value)
        plan.observe(session, value)
        record = worker.runtime.sessions[session.session_id]
        record.region_temporary_bytes = allowance - 1
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="quota|temporary"):
            plan.observe_many(session, [(value,)] * invocations)
        assert worker.runtime.executions == before
        record.region_temporary_bytes = allowance
        rows = plan.observe_many(session, [(value,)] * invocations)
        for first, right, left in rows:
            assert torch.equal(first, torch.tensor([0. if input_output else 1.]))
            assert torch.equal(right, torch.tensor([1.]))
            assert torch.equal(left, torch.tensor([1.]))
            if not input_output:
                assert first is left
        assert session.stats()["handles"] == 1
        assert session.stats()["unique_tensor_bytes"] == 16


@pytest.mark.parametrize("warm", [False, True])
def test_review_worker_limit_still_counts_unrelated_owner_and_temporary(worker, warm):
    _profile(worker, aggregate=192)
    with RemoteTensorSession(worker.address) as peer, RemoteTensorSession(
            worker.address, region_temporary_bytes=128) as session:
        peer.tensor(torch.ones(12))  # 48 bytes in a different owner.
        value = session.tensor(torch.arange(4.))  # 16 original + 128 temporary.
        plan = RemoteTensorPlan.capture(session, _large_view, value)
        if warm:
            plan.observe(session, value)
        worker.runtime.worker_capacity_bytes = 191
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="worker quota"):
            plan.observe(session, value)
        # A cold zero-allocation expand may execute before the allocating node.
        assert worker.runtime.executions - before == (0 if warm else 1)
        assert session.stats()["unique_tensor_bytes"] == 64
        worker.runtime.worker_capacity_bytes = 192
        assert torch.equal(plan.observe(session, value), torch.tensor([0.]))
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


def test_review_shared_restored_backing_counts_per_owner_and_once_physically(worker):
    _profile(worker, retained=64, aggregate=192)
    publisher = RemoteTensorSession(worker.address)
    with RemoteTensorSession(worker.address, region_temporary_bytes=128) as survivor:
        try:
            weight, capability = publisher.publish_immutable(torch.arange(16.))
            joined = survivor.attach_shared(capability)

            def program(item):
                return item.expand(2, 16).clone()[0, :1]

            plan = RemoteTensorPlan.capture(publisher, program, weight)
            assert torch.equal(plan.observe(survivor, joined), torch.tensor([0.]))
            assert survivor.stats()["unique_tensor_bytes"] == 64
            # Sharing does not create extra retained entitlement for this owner.
            with pytest.raises(RemoteTensorV2Error, match="quota"):
                survivor.tensor(torch.ones(1))
        finally:
            publisher.close()
        survivor.park()
        assert survivor.stats()["parked_tensor_bytes"] == 64
        assert torch.equal(plan.observe(survivor, joined), torch.tensor([0.]))
        assert survivor.stats()["parked_tensor_bytes"] == 0
        assert survivor.stats()["unique_tensor_bytes"] == 64
        assert torch.equal(joined.materialize(), torch.arange(16.))
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


@pytest.mark.parametrize("warm", [False, True])
def test_review_physical_preflight_remains_mandatory(worker, monkeypatch, warm):
    import djinn.server.remote_tensor_groups as groups
    from djinn.server.gpu_reservation import GpuReservationRejected

    _profile(worker)
    with RemoteTensorSession(worker.address, region_temporary_bytes=128) as session:
        value = session.tensor(torch.arange(4.))
        plan = RemoteTensorPlan.capture(session, _large_view, value)
        if warm:
            plan.observe(session, value)
        observed = []

        @contextmanager
        def insufficient_memory(device, size, **kwargs):
            observed.append(size)
            if size:
                raise GpuReservationRejected(
                    phase=kwargs["phase"], required_bytes=size,
                    free_bytes=size - 1, safety_margin_bytes=0,
                )
            yield

        with monkeypatch.context() as patch:
            patch.setattr(groups, "device_allocation_preflight", insufficient_memory)
            with pytest.raises(RemoteTensorV2Error, match="RESOURCE_EXHAUSTED"):
                plan.observe(session, value)
        assert observed[-1] == 128
        assert not session._ambiguous
        assert session.stats()["unique_tensor_bytes"] == 16
        assert torch.equal(plan.observe(session, value), torch.tensor([0.]))


def test_review_temporary_allowance_does_not_admit_unowned_host_snapshot(worker, monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    import djinn.backend.runtime.host_memory as host

    _profile(worker)
    with RemoteTensorSession(worker.address, region_temporary_bytes=128) as session:
        value = session.tensor(torch.arange(4.))
        plan = RemoteTensorPlan.capture(session, _large_view, value)
        plan.observe(session, value)
        zero = HostMemoryBudget(limit_bytes=0)
        with monkeypatch.context() as patch:
            patch.setattr(host, "get_host_memory_budget", lambda: zero)
            with pytest.raises(RemoteTensorV2Error, match="HOST_PAYLOAD_LIMIT"):
                plan.observe(session, value)
        assert zero.snapshot()["reserved_bytes"] == 0
        assert not session._ambiguous
        assert session.stats()["unique_tensor_bytes"] == 16
        assert torch.equal(value.materialize(), torch.arange(4.))


@pytest.mark.parametrize("reply", ["absent", "wrong_schema", "wrong_amount", "boolean"])
def test_review_opt_in_fails_closed_on_incompatible_negotiation(worker, monkeypatch, reply):
    _profile(worker)
    handle = worker.transport.server._handle_remote_tensor

    async def incompatible(request):
        response = await handle(request)
        if request.get("op") == "open":
            if reply == "absent":
                response.pop("region_budget_schema")
                response.pop("region_temporary_bytes")
            elif reply == "wrong_schema":
                response["region_budget_schema"] = "future-incompatible-schema"
            elif reply == "wrong_amount":
                response["region_temporary_bytes"] = 127
            else:
                response["region_temporary_bytes"] = True
        return response

    monkeypatch.setattr(worker.transport.server, "_handle_remote_tensor", incompatible)
    with pytest.raises(RemoteTensorV2Error, match="negotiate.*temporary"):
        RemoteTensorSession(worker.address, region_temporary_bytes=128)
    # An old/incompatible worker may already have admitted OPEN. Refusal sends
    # no tensors or execution; its empty session remains under the ordinary TTL.
    assert worker.runtime.executions == 0
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0
    assert all(not record.handles and record.lease.timeout_secs > 0
               for record in worker.runtime.sessions.values())


def test_review_default_client_accepts_worker_without_budget_extension(worker, monkeypatch):
    _profile(worker)
    handle = worker.transport.server._handle_remote_tensor

    async def old_worker(request):
        if request.get("op") == "open":
            assert "region_temporary_bytes" not in request
            assert "region_budget_schema" not in request
        response = await handle(request)
        if request.get("op") == "open":
            response.pop("region_budget_schema")
            response.pop("region_temporary_bytes")
        return response

    monkeypatch.setattr(worker.transport.server, "_handle_remote_tensor", old_worker)
    with RemoteTensorSession(worker.address) as session:
        assert session.region_temporary_bytes == 0
        value = session.tensor(torch.arange(4.))
        assert torch.equal(value.materialize(), torch.arange(4.))


def test_review_cold_certification_preserves_conservative_static_allocation(worker, monkeypatch):
    _profile(worker)
    with RemoteTensorSession(worker.address, region_temporary_bytes=128) as session:
        value = session.tensor(torch.arange(4.))
        plan = RemoteTensorPlan.capture(session, lambda item: item + 1, value)
        prepare = worker.runtime._prepare

        def conservative(record, request, **kwargs):
            prepared = prepare(record, request, **kwargs)
            # A conservative admitted tensor bound may exceed the actual output
            # observed during cold execution. Reuse must not discard that bound.
            return replace(
                prepared, allocation_bytes=128,
                static_metadata=replace(prepared.static_metadata, output_bytes=128),
            )

        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime, "_prepare", conservative)
            assert torch.equal(plan.observe(session, value), torch.arange(4.) + 1)
        key = session._region_plan_keys[plan._local_plan_key]
        executable = worker.runtime.region_plan_cache.get(key).executable
        assert executable.allocation_upper_bound_bytes >= 128
        worker.runtime.sessions[session.session_id].region_temporary_bytes = 127
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="temporary quota"):
            plan.observe(session, value)
        assert worker.runtime.executions == before
        assert torch.equal(value.materialize(), torch.arange(4.))


@pytest.mark.parametrize("failure_phase", ["snapshot"])
def test_review_opt_in_unknown_completion_keeps_outputs_and_custody(
        worker, budget, monkeypatch, failure_phase):
    from tests import test_remote_tensor_many_lifetime as lifetime

    # Three complete 64-byte snapshots fit the retained/wire ceiling. Their
    # 256-byte execution overlap plus the 64-byte input requires the opt-in.
    _profile(worker, retained=192, temporary=256)
    monkeypatch.setattr(
        lifetime, "RemoteTensorSession",
        lambda address: RemoteTensorSession(address, region_temporary_bytes=256),
    )
    lifetime.test_many_unknown_completion_quarantines_nested_results_and_blocks_close(
        worker, budget, monkeypatch, failure_phase,
    )


def test_review_opt_in_cancelled_many_joins_before_retiring_temporary_backing(
        worker, budget, monkeypatch):
    from tests import test_remote_tensor_many_lifetime as lifetime

    _profile(worker, retained=192, temporary=256)
    monkeypatch.setattr(
        lifetime, "RemoteTensorSession",
        lambda address: RemoteTensorSession(address, region_temporary_bytes=256),
    )
    lifetime.test_many_cancelled_launch_joins_before_releasing_custody(
        worker, budget, monkeypatch,
    )
