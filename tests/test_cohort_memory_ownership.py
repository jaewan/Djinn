import pytest
import torch
from djinn.server.cohort_device_budget import CohortDeviceBudget
from djinn.server.tenant_resource_policy import TenantResourcePolicy, TenantLimits
from djinn.server.kv_retention_charge import KVRetentionCharge
from OSDI_Evaluation.resubmission_replay.dormancy.test_owned_decode_cohort import owned
from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture


@pytest.mark.asyncio
async def test_device_budget_preserves_retained_quota_without_second_request():
    policy = TenantResourcePolicy()
    policy.configure_tenant('t', TenantLimits(max_vram_gb=1, max_concurrent_requests=1))
    assert (await policy.admit_and_reserve('t', .25))[0]
    budget = await CohortDeviceBudget(policy, 't', 'cuda:0', 1024).admit()
    temporary = budget.reserve('g', 'work', 768)
    retained = budget.reserve('g', 'output', 256)
    with pytest.raises(MemoryError):
        budget.reserve('g', 'overflow', 1)
    temporary.release()
    await budget.settle()
    usage = await policy.get_current_usage('t')
    assert usage['active_requests'] == 1
    assert usage['vram_used_gb'] == .25 + 256 / 1024**3
    retained.release()
    retained.release()
    await budget.settle()
    assert (await policy.get_current_usage('t'))['vram_used_gb'] == .25


@pytest.mark.asyncio
async def test_semantic_retention_charges_unique_backing_and_releases(owned, monkeypatch):
    budget = owned[-1]
    monkeypatch.setattr('djinn.backend.runtime.host_memory.get_host_memory_budget', lambda: budget)
    tensor = torch.zeros(64)
    charge = await KVRetentionCharge.acquire({'a':tensor[:1], 'b':(tensor[1:],None)},
                                             TenantResourcePolicy(), 'default')
    assert budget.snapshot()['reserved_bytes'] == tensor.untyped_storage().nbytes()
    await charge.release()
    await charge.release()
    assert budget.snapshot()['reserved_bytes'] == 0


@pytest.mark.asyncio
async def test_device_quota_refusal_does_not_charge():
    policy=TenantResourcePolicy()
    policy.configure_tenant('t', TenantLimits(max_vram_gb=.5, max_concurrent_requests=1))
    budget=CohortDeviceBudget(policy,'t','cuda:0',1024**3)
    with pytest.raises(MemoryError):
        await budget.admit()
    await budget.settle()
    assert (await policy.get_current_usage('t'))['vram_used_gb'] == 0
