"""A restore must host-wait on its own copy, not on the whole device.

`kv_session_manager.restore_kv_from_host` held the process-wide GPU guard across
`torch.cuda.synchronize(device)`, which blocks until *every* stream on the card
drains -- a previous forward's trailing kernels, weight-streaming copies still in
flight, none of which the restore depends on. Because the wait happened under the
guard, that surplus waiting stalled every other tenant as well.

The event already existed: `restore_and_copy` records completion on the restore
stream and orders the compute stream behind it. Only a host-side handle was
missing, so the caller reached for the device-wide hammer.

Measured on an A40 with unrelated matmul work in flight: 3.5 ms against 80.2 ms.
With an idle device the two are equivalent (3.02 vs 2.98 ms) -- this removes a
coupling, it does not make copies faster, and the tests below assert the coupling
rather than a speedup.
"""
import time

import pytest
import torch

from djinn.server.host_swap_pool_v2 import HostSwapPool

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.fixture
def pool(monkeypatch):
    from djinn.server import host_swap_pool_v2 as hsp
    previous = hsp._global_swap_pool
    p = HostSwapPool(pool_size_gb=2.0)
    hsp._global_swap_pool = p
    try:
        yield p
    finally:
        p.clear()
        hsp._global_swap_pool = previous


def _park(pool, dev, n=1 << 22, value=7.0):
    src = torch.full((n,), value, dtype=torch.float32, device=dev)
    torch.cuda.synchronize()
    assert pool.allocate_and_swap("s", src, gpu_device=0) > 0
    return src


def test_event_is_exposed_and_data_is_complete_after_waiting_on_it(pool):
    dev = torch.device("cuda:0")
    _park(pool, dev)
    events = []
    out = pool.restore_and_copy("s", gpu_device=0, event_out=events)
    assert len(events) == 1, "restore must expose exactly one completion event"

    events[0].synchronize()
    # No other synchronization between the event wait and this read: if the event
    # did not actually cover the H2D copies, this sees uninitialized memory.
    assert bool((out.cpu() == 7.0).all()), "event wait did not cover the copy"


def test_event_wait_does_not_block_on_unrelated_streams(pool):
    """The property that matters: surplus waiting under the global guard."""
    dev = torch.device("cuda:0")

    def queue_unrelated_work(stream, iters=60):
        a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
        with torch.cuda.stream(stream):
            for _ in range(iters):
                a = a @ a.T.contiguous()
        return a

    side = torch.cuda.Stream()
    timings = {}
    for waiter in ("event", "device"):
        _park(pool, dev)
        torch.cuda.synchronize(0)
        keep = queue_unrelated_work(side)          # noqa: F841 - keep alive
        events = []
        t0 = time.perf_counter()
        pool.restore_and_copy("s", gpu_device=0, event_out=events)
        if waiter == "event":
            events[0].synchronize()
        else:
            torch.cuda.synchronize(0)
        timings[waiter] = (time.perf_counter() - t0) * 1000.0
        torch.cuda.synchronize(0)

    assert timings["event"] < timings["device"] / 2, (
        "waiting on the restore event should not absorb unrelated stream work: "
        f"event={timings['event']:.2f}ms device={timings['device']:.2f}ms")


def test_manager_passes_an_event_sink_to_the_pool(pool, monkeypatch):
    """Pin that the caller actually uses the narrow primitive.

    Without this, the pool could keep offering the event while the manager went
    on calling torch.cuda.synchronize, and only a timing test would notice.
    """
    import asyncio

    from djinn.server.multi_tenant import kv_session_manager as kvsm

    seen = {"event_out_is_list": False, "event_waits": 0, "device_syncs": 0}
    real = pool.restore_and_copy

    class _CountingEvent:
        """Delegates to the real event, recording that the caller waited on it."""
        def __init__(self, inner):
            self._inner = inner
        def synchronize(self):
            seen["event_waits"] += 1
            return self._inner.synchronize()
        def __getattr__(self, name):
            return getattr(self._inner, name)

    def spy(session_id, gpu_device=0, event_out=None):
        seen["event_out_is_list"] = isinstance(event_out, list)
        result = real(session_id, gpu_device, event_out)
        if isinstance(event_out, list) and event_out:
            event_out[:] = [_CountingEvent(e) for e in event_out]
        return result

    real_sync = torch.cuda.synchronize

    def counting_sync(*args, **kwargs):
        seen["device_syncs"] += 1
        return real_sync(*args, **kwargs)

    monkeypatch.setattr(pool, "restore_and_copy", spy)
    monkeypatch.setattr(torch.cuda, "synchronize", counting_sync)

    async def scenario():
        mgr = kvsm.KVSessionManager()
        dev = torch.device("cuda:0")
        kv = ((torch.zeros(1, 4, 8, 16, device=dev),
               torch.zeros(1, 4, 8, 16, device=dev)),)
        await mgr.get_or_create("evt_sess", gpu_id=0, initial_kv=kv)
        assert await mgr.evict_kv_to_host("evt_sess") > 0
        # Count only the restore: evict legitimately synchronizes, and this test
        # is about what the RESTORE path waits on.
        seen["device_syncs"] = 0
        seen["event_waits"] = 0
        assert await mgr.restore_kv_from_host("evt_sess") > 0

    asyncio.run(scenario())
    assert seen["event_out_is_list"], (
        "restore_kv_from_host must pass an event sink so it can wait on the "
        "copy instead of the whole device")
    assert seen["event_waits"] == 1, (
        "the manager must host-wait on the restore event exactly once; "
        f"observed {seen['event_waits']}")
    assert seen["device_syncs"] == 0, (
        "no torch.cuda.synchronize() should remain on the restore path once an "
        f"event is available; observed {seen['device_syncs']} call(s)")
