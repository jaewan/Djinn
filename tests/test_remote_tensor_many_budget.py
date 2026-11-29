"""Multi-invocation admission charges escaped backing, not snapshot geometry."""

import pytest
import torch

from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from tests.test_remote_tensor_plan import worker  # noqa: F401


@pytest.mark.parametrize("invocation_count", [1, 8])
@pytest.mark.parametrize("two_allocations", [False, True])
@pytest.mark.parametrize("limit_name", ["max_bytes", "worker_capacity_bytes"])
def test_many_tiny_views_charge_prior_backing_and_current_peak(
        worker, monkeypatch, invocation_count, two_allocations, limit_name):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.arange(1024.))

        def program(item):
            result = item + 1
            if two_allocations:
                result = result * 2
            return result[:1]

        plan = RemoteTensorPlan.capture(session, program, value)
        expected = torch.tensor([2. if two_allocations else 1.])
        assert torch.equal(plan.observe(session, value), expected)
        # Every result retains 4096 bytes despite returning only four bytes.
        # Multiplication also needs the preceding allocation during its launch.
        peak = 8192 if two_allocations else 4096
        exact_limit = 4096 + peak + (invocation_count - 1) * 4096
        executions = worker.runtime.executions
        monkeypatch.setattr(worker.runtime, limit_name, exact_limit - 1)
        with pytest.raises(RemoteTensorV2Error, match="quota"):
            plan.observe_many(session, [(value,)] * invocation_count)
        assert worker.runtime.executions == executions
        assert not session._ambiguous

        monkeypatch.setattr(worker.runtime, limit_name, exact_limit)
        results = plan.observe_many(session, [(value,)] * invocation_count)
        assert len(results) == invocation_count
        assert all(torch.equal(result, expected) for result in results)
        assert session.stats()["handles"] == 1
        assert session.stats()["unique_tensor_bytes"] == 4096
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


@pytest.mark.parametrize("hint", [1, 31, 33])
def test_many_rejects_forged_observation_size_before_execution(
        worker, hint):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.arange(1024.))
        plan = RemoteTensorPlan.capture(session, lambda item: (item + 1)[:1], value)
        assert torch.equal(plan.observe(session, value), torch.tensor([1.]))
        key = session._region_plan_keys[plan._local_plan_key]
        executions = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="output bound"):
            session._call(
                "observe_many", region_plan_key=key,
                invocations=[[value.handle_id]] * 8,
                expected_versions=dict(session._versions),
                materialize_bytes=hint,
            )
        assert worker.runtime.executions == executions
        assert not session._ambiguous
        assert torch.equal(value.materialize(), torch.arange(1024.))


def test_many_deduplicates_sibling_output_backing(worker, monkeypatch):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.arange(1024.))

        def program(item):
            base = item + 1
            left, right = base[:1], base[1:2]
            return left, right, left

        plan = RemoteTensorPlan.capture(session, program, value)
        plan.observe(session, value)
        # Two distinct escaping views and a repeated output share one allocation.
        monkeypatch.setattr(worker.runtime, "max_bytes", 9 * 4096)
        results = plan.observe_many(session, [(value,)] * 8)
        for left, right, duplicate in results:
            assert left is duplicate
            assert torch.equal(left, torch.tensor([1.]))
            assert torch.equal(right, torch.tensor([2.]))
            # Observations themselves are independent compact CPU snapshots.
            left.add_(10)
            assert torch.equal(right, torch.tensor([2.]))
        assert session.stats()["handles"] == 1


@pytest.mark.parametrize("private_output", [False, True])
def test_many_input_views_add_no_retained_backing(
        worker, monkeypatch, private_output):
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.arange(1024.))

        def program(item):
            input_view = item[:1]
            other = (item + 1)[1:2] if private_output else item[1:2]
            return input_view, other

        plan = RemoteTensorPlan.capture(session, program, value)
        plan.observe(session, value)
        # Input-backed outputs already belong to the persistent owner. Only the
        # optional private output contributes one allocation per invocation.
        monkeypatch.setattr(
            worker.runtime, "max_bytes", 9 * 4096 if private_output else 4096,
        )
        results = plan.observe_many(session, [(value,)] * 8)
        for input_view, other in results:
            assert torch.equal(input_view, torch.tensor([0.]))
            assert torch.equal(other, torch.tensor([2. if private_output else 1.]))
        assert session.stats()["handles"] == 1
        assert session.stats()["unique_tensor_bytes"] == 4096
