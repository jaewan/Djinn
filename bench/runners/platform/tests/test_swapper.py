"""LRU swapper logic with a fake tool (SIGSTOP/SIGCONT on dummy processes; no cuda-checkpoint)."""
import subprocess
import threading
import time

import pytest

from swapper import CheckpointTool, SignalTool, SwapClient, Swapper, TOOL_SHA256, DEFAULT_TOOL

MB = 1 << 20


@pytest.fixture
def procs():
    ps = [subprocess.Popen(["sleep", "60"]) for _ in range(4)]
    yield ps
    for p in ps:
        p.kill()
        p.wait()


def mk(budget, delay=0.0, **kw):
    tool = SignalTool(delay)
    return Swapper(budget, tool, ctx_overhead=0, default_headroom=10 * MB, **kw), tool


def register(sw, tid, pid, fp):
    assert sw.call({"op": "reserve_load", "tenant": tid, "estimate": fp})["ok"]
    sw.call({"op": "register", "tenant": tid, "pid": pid, "footprint": fp})


def test_lru_eviction_resume_and_budget(procs):
    sw, tool = mk(250 * MB)
    for i, p in enumerate(procs[:3]):
        register(sw, f"t{i}", p.pid, 100 * MB)  # loading t2 must evict t0 (LRU)
    assert sw.tenants["t0"].state == "suspended" and sw.tenants["t1"].state == "idle"
    r = sw.call({"op": "acquire", "tenant": "t0"})  # resumes t0, evicts t1 (LRU idle)
    assert r["ok"] and r["resumed"]
    assert sw.tenants["t1"].state == "suspended" and sw.tenants["t2"].state == "idle"
    sw.post({"op": "release", "tenant": "t0", "footprint": 100 * MB, "peak": 130 * MB})
    sw.call({"op": "acquire", "tenant": "t2"})
    assert sw.tenants["t0"].headroom == 30 * MB  # observed growth
    assert sw.max_charged <= 250 * MB
    assert tool.max_concurrent == 1
    assert [c[0] for c in tool.calls] == ["suspend", "suspend", "resume"]  # evict before resume
    sw.stop()


def test_refuse_when_tenant_exceeds_budget(procs):
    sw, _ = mk(50 * MB)
    r = sw.call({"op": "reserve_load", "tenant": "big", "estimate": 80 * MB})
    assert not r["ok"] and r["status"] == "refused"
    sw.stop()


def test_wait_fifo_until_active_tenant_releases(procs):
    sw, _ = mk(230 * MB)
    register(sw, "a", procs[0].pid, 100 * MB)
    register(sw, "b", procs[1].pid, 100 * MB)
    assert sw.call({"op": "acquire", "tenant": "a"})["ok"]
    assert sw.call({"op": "acquire", "tenant": "b"})["ok"] is True  # a active 110 + b 110 = 220 fits
    register_done = threading.Event()
    res = {}

    def third():
        sw.call({"op": "reserve_load", "tenant": "c", "estimate": 100 * MB})
        register_done.set()
        res["c"] = True
    threading.Thread(target=third, daemon=True).start()
    time.sleep(0.2)
    assert not register_done.is_set()  # both others active: must wait, not overcommit
    sw.post({"op": "release", "tenant": "a", "footprint": 100 * MB, "peak": 100 * MB})
    assert register_done.wait(5)
    assert sw.tenants["a"].state == "suspended"
    assert sw.max_charged <= 230 * MB
    sw.stop()


def test_one_toggle_at_a_time_under_concurrency(procs):
    sw, tool = mk(120 * MB, delay=0.05)
    for i, p in enumerate(procs):
        register(sw, f"t{i}", p.pid, 100 * MB)
    sw.serve()
    errs = []

    def tenant(i):
        c = SwapClient(sw.sock_path)
        for _ in range(3):
            r = c.acquire(f"t{i}")
            if not r["ok"]:
                errs.append(r)
            time.sleep(0.01)
            c.release(f"t{i}", 100 * MB, 100 * MB)
    ts = [threading.Thread(target=tenant, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert not errs
    assert tool.max_concurrent == 1
    assert sw.max_charged <= 120 * MB
    assert sw.summary()["resumes"] >= 8
    sw.stop()


def test_resume_failure_is_error_and_tenant_dead(procs):
    tool = SignalTool(fail_resume_pids=[procs[0].pid])
    sw = Swapper(150 * MB, tool, ctx_overhead=0, default_headroom=10 * MB)
    register(sw, "a", procs[0].pid, 100 * MB)
    register(sw, "b", procs[1].pid, 100 * MB)  # evicts a
    r = sw.call({"op": "acquire", "tenant": "a"})
    assert not r["ok"] and r["status"] == "error" and "resume failed" in r["detail"]
    assert sw.tenants["a"].state == "dead"
    assert sw.summary()["toggle_failures"] == 1
    sw.stop()


def test_real_tool_binary_checksum_only():
    """Verifies the pinned binary without running it (no GPU calls)."""
    if not DEFAULT_TOOL.exists():
        pytest.skip("binary absent")
    tool = CheckpointTool(DEFAULT_TOOL, verify=True)
    assert tool.path.endswith("cuda-checkpoint") and len(TOOL_SHA256) == 64
