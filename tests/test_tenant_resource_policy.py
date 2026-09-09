import asyncio

import pytest

from djinn.server.tenant_resource_policy import TenantLimits, TenantResourcePolicy


@pytest.mark.asyncio
async def test_admit_and_reserve_is_atomic_under_contention():
    policy = TenantResourcePolicy()
    policy.configure_tenant(
        "tenant-a",
        TenantLimits(max_vram_gb=1.0, max_concurrent_requests=1),
    )
    contenders = 32
    ready = 0
    all_ready = asyncio.Event()
    start = asyncio.Event()

    async def contend():
        nonlocal ready
        ready += 1
        if ready == contenders:
            all_ready.set()
        await start.wait()
        return await policy.admit_and_reserve("tenant-a", 1.0)

    tasks = [asyncio.create_task(contend()) for _ in range(contenders)]
    await all_ready.wait()
    start.set()
    results = await asyncio.gather(*tasks)

    assert sum(can_admit for can_admit, _ in results) == 1
    usage = await policy.get_current_usage("tenant-a")
    assert usage["active_requests"] == 1
    assert usage["vram_used_gb"] == 1.0
    assert all(
        reason in {"Admitted", "VRAM quota exceeded: 1.0GB + 1.0GB > 1.0GB limit"}
        for _, reason in results
    )


@pytest.mark.asyncio
async def test_releasing_atomic_reservation_allows_next_request():
    policy = TenantResourcePolicy()
    policy.configure_tenant(
        "tenant-a",
        TenantLimits(max_vram_gb=2.0, max_concurrent_requests=1),
    )

    assert await policy.admit_and_reserve("tenant-a", 0.5) == (True, "Admitted")
    admitted, reason = await policy.admit_and_reserve("tenant-a", 0.5)
    assert admitted is False
    assert "Concurrency limit exceeded" in reason

    await policy.release_resources("tenant-a", 0.5)
    assert await policy.admit_and_reserve("tenant-a", 0.5) == (True, "Admitted")
