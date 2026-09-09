"""KV restore under GPU OOM must fail closed, never hand back a missing cache.

Regression cover for the incident recorded at djinn/server/server.py (2026-08-08):
a restore that OOMed returned None from HostSwapPool, was logged at [CRITICAL],
and was then IGNORED -- decode proceeded with a missing/incomplete KV cache, and
the malformed input corrupted transformers' cache state and crashed the whole
server with a device-side assert. "Fail loud" was a comment, not control flow.

The contract these tests pin down, layer by layer:

  1. HostSwapPool.restore_and_copy OOMs   -> returns None AND RETAINS the host
     mapping (so the session is still restorable later) and counts the error.
  2. KVSessionManager.restore_kv_from_host sees that None -> raises, and leaves
     the session marked swapped rather than clearing the flag against an absent
     cache.

Layer 3 (the request handlers converting that raise into a KV_RESTORE_FAILED
rejection) is exercised where those handlers are tested; what made the original
incident fatal was layers 1-2 disagreeing about whether None meant "failed".
"""
import asyncio

import pytest
import torch

from djinn.server.host_swap_pool_v2 import HostSwapPool

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.fixture
def isolated_swap_pool():
    """Keep the process-wide swap-pool singleton out of this test's way.

    `get_swap_pool()` CREATES the singleton on first call, and its default is a
    32 GB pinned host pool that also registers itself with the VMU host tier.
    A test that touches the singleton therefore changes the memory accounting
    every later test in the same pytest process sees -- which is exactly what
    happened when this file was first added: five unrelated tests
    (test_plant_11_crash_cuts, three in test_registered_transition_fencing,
    one in test_nsdi_session_epoch) began failing in the full-suite run while
    still passing in isolation. Install a small pool, then put back whatever
    was there before, so ordering stays irrelevant.
    """
    from djinn.server import host_swap_pool_v2 as hsp

    previous = hsp._global_swap_pool
    pool = HostSwapPool(pool_size_gb=0.5)
    hsp._global_swap_pool = pool
    try:
        yield pool
    finally:
        pool.clear()
        hsp._global_swap_pool = previous


def _oom(*_a, **_k):
    raise torch.cuda.OutOfMemoryError("synthetic OOM during restore")


@pytest.mark.gpu
def test_pool_restore_oom_returns_none_and_retains_mapping(monkeypatch, isolated_swap_pool):
    dev = torch.device("cuda:0")
    pool = isolated_swap_pool
    sid = "oom_sess"

    src = torch.full((1 << 20,), 7.0, dtype=torch.float32, device=dev)
    torch.cuda.synchronize(dev)
    assert pool.allocate_and_swap(sid, src, gpu_device=0) > 0
    assert pool.is_swapped(sid)
    errors_before = pool.stats.get("restore_errors", 0)

    # The destination allocation is what actually OOMs on a full device.
    monkeypatch.setattr(torch, "empty_like", _oom)
    got = pool.restore_and_copy(sid, gpu_device=0)

    assert got is None, "an OOMed restore must not return a partial cache"
    assert pool.stats["restore_errors"] == errors_before + 1
    # The critical half: the host copy is still there, so the session can be
    # restored once memory frees up. Dropping it would lose the context.
    assert pool.is_swapped(sid), "OOMed restore must retain the host mapping"

    monkeypatch.undo()
    restored = pool.restore_and_copy(sid, gpu_device=0)
    assert restored is not None, "retained mapping must still be restorable"
    torch.cuda.synchronize(dev)
    assert torch.equal(restored.view(-1).float(), src.view(-1))


@pytest.mark.gpu
def test_manager_raises_when_pool_returns_none(monkeypatch, isolated_swap_pool):
    from djinn.server.multi_tenant import kv_session_manager as kvsm

    async def scenario():
        mgr = kvsm.KVSessionManager()
        sid = "oom_mgr_sess"
        dev = torch.device("cuda:0")
        kv = ((torch.zeros(1, 4, 8, 16, device=dev),
               torch.zeros(1, 4, 8, 16, device=dev)),)
        await mgr.get_or_create(sid, gpu_id=0, initial_kv=kv)
        assert await mgr.evict_kv_to_host(sid) > 0
        assert mgr._sessions[sid].is_swapped

        pool = isolated_swap_pool
        monkeypatch.setattr(pool, "restore_and_copy", lambda *a, **k: None)

        with pytest.raises(Exception) as excinfo:
            await mgr.restore_kv_from_host(sid)
        # Must be an explicit restore failure, not an AttributeError/TypeError
        # from downstream code trying to use None as a cache.
        assert "restore failed" in str(excinfo.value).lower(), str(excinfo.value)
        # And the session stays swapped, so a later retry is still coherent.
        assert mgr._sessions[sid].is_swapped, (
            "a failed restore must not clear is_swapped -- that would strand "
            "the session with no cache and no host mapping to restore from")

    asyncio.run(scenario())
