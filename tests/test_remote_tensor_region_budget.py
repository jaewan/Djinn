"""Negotiated read-only region execution without widening retained/wire limits."""

import pytest
import torch

from djinn.core.remote_tensor_contract import (
    MAX_BYTES, MAX_CONFIGURED_BYTES, MAX_REGION_TEMPORARY_BYTES,
    configured_max_bytes, configured_region_temporary_bytes,
    validate_region_temporary_bytes,
)
from djinn.core.remote_tensor_region import REGION_BUDGET_SCHEMA
from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from djinn.server.remote_tensor_runtime import RemoteTensorRuntime
from tests.test_remote_tensor_plan import worker  # noqa: F401


def configure(worker, *, retained=64, temporary=128, capacity=512):
    worker.runtime.max_bytes = retained
    worker.runtime.region_temporary_bytes = temporary
    worker.runtime.worker_capacity_bytes = capacity
    worker.runtime.region_executor = "fx"


def test_temporary_configuration_keeps_retained_and_wire_ceiling(monkeypatch):
    monkeypatch.delenv("DJINN_REMOTE_REGION_TEMPORARY_BYTES", raising=False)
    monkeypatch.delenv("DJINN_REMOTE_TENSOR_MAX_BYTES", raising=False)
    assert configured_region_temporary_bytes() == 0
    assert configured_max_bytes() == MAX_BYTES
    monkeypatch.setenv("DJINN_REMOTE_REGION_TEMPORARY_BYTES", str(MAX_REGION_TEMPORARY_BYTES))
    assert configured_region_temporary_bytes() == MAX_REGION_TEMPORARY_BYTES
    assert configured_max_bytes() == MAX_BYTES
    assert MAX_CONFIGURED_BYTES == 512 * 1024**2
    for value in ("bad", "-1", str(MAX_REGION_TEMPORARY_BYTES + 1)):
        monkeypatch.setenv("DJINN_REMOTE_REGION_TEMPORARY_BYTES", value)
        with pytest.raises(ValueError):
            configured_region_temporary_bytes()


@pytest.mark.parametrize("value", [True, -1, 1.5, "128", MAX_REGION_TEMPORARY_BYTES + 1])
def test_invalid_temporary_allowance_rejected_at_each_public_constructor(worker, value):
    with pytest.raises(ValueError):
        validate_region_temporary_bytes(value)
    with pytest.raises(ValueError):
        RemoteTensorRuntime(worker.manager, "cpu", region_temporary_bytes=value)
    with pytest.raises(ValueError):
        RemoteTensorSession(worker.address, region_temporary_bytes=value)
    assert worker.runtime.sessions == {}


def test_runtime_reads_environment_but_default_client_keeps_combined_quota(worker, monkeypatch):
    monkeypatch.setenv("DJINN_REMOTE_REGION_TEMPORARY_BYTES", "128")
    runtime = RemoteTensorRuntime(worker.manager, "cpu")
    assert runtime.region_temporary_bytes == 128
    configure(worker)
    with RemoteTensorSession(worker.address) as session:
        assert session.region_temporary_bytes == 0
        assert session.region_budget_schema == REGION_BUDGET_SCHEMA
        value = session.tensor(torch.arange(16.))
        plan = RemoteTensorPlan.capture(session, lambda item: item + 1, value)
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="session quota"):
            plan.observe(session, value)
        assert worker.runtime.executions == before
        assert session.stats()["unique_tensor_bytes"] == 64


def test_cold_and_warm_observe_separate_public_backing_from_temporary_peak(worker):
    configure(worker)
    with RemoteTensorSession(worker.address, region_temporary_bytes=128) as session:
        assert session.max_bytes == 64
        assert session.region_temporary_bytes == 128
        assert session.region_budget_schema == REGION_BUDGET_SCHEMA
        value = session.tensor(torch.arange(16.))
        plan = RemoteTensorPlan.capture(session, lambda item: (item + 1) * 2, value)
        expected = (torch.arange(16.) + 1) * 2
        for _ in range(2):
            assert torch.equal(plan.observe(session, value), expected)
            assert session.stats()["handles"] == 1
            assert session.stats()["unique_tensor_bytes"] == 64
        key = session._region_plan_keys[plan._local_plan_key]
        executable = worker.runtime.region_plan_cache.get(key).executable
        assert executable.allocation_upper_bound_bytes == 128
        assert executable.retained_output_backing_bytes == 64
        # A cached executable does not transfer this session's entitlement.
        with RemoteTensorSession(worker.address) as ordinary:
            other = ordinary.tensor(torch.arange(16.))
            with pytest.raises(RemoteTensorV2Error, match="session quota"):
                plan.observe(ordinary, other)
        assert torch.equal(value.materialize(), torch.arange(16.))
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


def test_temporary_limit_is_additional_backing_not_session_plus_allowance(worker):
    configure(worker, temporary=127)
    with RemoteTensorSession(worker.address, region_temporary_bytes=127) as session:
        value = session.tensor(torch.arange(16.))
        plan = RemoteTensorPlan.capture(session, lambda item: (item + 1) * 2, value)
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="region temporary quota"):
            plan.observe(session, value)
        # The first 64-byte node fits; its result plus the next allocation does
        # not. Known-completion refusal discards the private first result.
        assert worker.runtime.executions == before + 1
        assert not session._ambiguous
        assert session.stats()["handles"] == 1
        assert session.stats()["unique_tensor_bytes"] == 64
        assert torch.equal(value.materialize(), torch.arange(16.))


def test_small_run_export_can_retain_after_large_temporary_execution(worker):
    configure(worker, retained=68)
    with RemoteTensorSession(worker.address, region_temporary_bytes=128) as session:
        value = session.tensor(torch.arange(16.))
        plan = RemoteTensorPlan.capture(session, lambda item: ((item + 1) * 2).sum(), value)
        for _ in range(2):
            result = plan.run(session, value)
            assert result.materialize().item() == 272
            assert session.stats()["unique_tensor_bytes"] == 68
            session.release(result)
        assert session.stats()["unique_tensor_bytes"] == 64
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


@pytest.mark.parametrize("warm", [False, True])
def test_run_export_cannot_publish_temporary_backing_as_retained(worker, warm):
    configure(worker)
    with RemoteTensorSession(worker.address, region_temporary_bytes=128) as session:
        value = session.tensor(torch.arange(16.))
        plan = RemoteTensorPlan.capture(session, lambda item: (item + 1)[:1], value)
        if warm:
            assert torch.equal(plan.observe(session, value), torch.tensor([1.]))
        with pytest.raises(RemoteTensorV2Error, match="session quota"):
            plan.run(session, value)
        assert not session._ambiguous
        assert session.stats()["handles"] == 1
        assert session.stats()["unique_tensor_bytes"] == 64
        assert torch.equal(plan.observe(session, value), torch.tensor([1.]))


def test_negotiated_allowance_does_not_widen_eager_or_temporary_mutation(worker):
    configure(worker)
    with RemoteTensorSession(worker.address, region_temporary_bytes=128) as session:
        value = session.tensor(torch.arange(16.))
        before = worker.runtime.executions
        with pytest.raises(RemoteTensorV2Error, match="session quota"):
            value + 1

        def mutating(item):
            result = item + 1
            result.mul_(2)
            return result[:1]

        plan = RemoteTensorPlan.capture(session, mutating, value)
        with pytest.raises(RemoteTensorV2Error, match="session quota"):
            plan.observe(session, value)
        assert worker.runtime.executions == before
        assert torch.equal(value.materialize(), torch.arange(16.))
