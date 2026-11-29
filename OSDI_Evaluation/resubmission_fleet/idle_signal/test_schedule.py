import pytest

from OSDI_Evaluation.resubmission_fleet.idle_signal.schedule import Agent, run_episode


class FakeClock:
    def __init__(self): self.t = 0.
    def now(self): return self.t
    async def sleep(self, duration): self.t += duration


class Adapter:
    def __init__(self, clock, park=.2, restore=.2):
        self.clock, self.park_s, self.restore_s = clock, park, restore
        self.calls = []
    async def execute(self, name, visit):
        self.calls.append(("execute", name, visit))
        await self.clock.sleep(.1)
    async def park(self, name):
        self.calls.append(("park", name))
        await self.clock.sleep(self.park_s)
    async def restore(self, name):
        self.calls.append(("restore", name))
        await self.clock.sleep(self.restore_s)
    async def close(self, name): self.calls.append(("close", name))


async def run(agents, policy, **cost):
    clock = FakeClock()
    adapter = Adapter(clock, **cost)
    return await run_episode(adapter, agents, policy, clock), adapter


@pytest.mark.asyncio
async def test_pure_tools_signal_and_boundary_are_identical():
    agents = [Agent("a", 0, "tool", 2), Agent("b", .3, "tool", 1)]
    a, aa = await run(agents, "signal")
    b, bb = await run(agents, "boundary")
    assert a["events"] == b["events"] and aa.calls == bb.calls
    assert a["duration_s"] == b["duration_s"]
    assert not a["performance_qualified"] and not a["physical_memory_observed"]


@pytest.mark.asyncio
async def test_tool_clock_does_not_start_after_park():
    result, _ = await run([Agent("a", 0, "tool", .1)], "signal", park=1)
    transition = next(e for e in result["events"] if e["event"] == "transition")
    park = next(e for e in result["events"] if e["event"] == "park_end")
    dispatch = [e for e in result["events"] if e["event"] == "dispatch"][1]
    assert transition["resume_ready_s"] == pytest.approx(.2)
    assert park["tool_already_ready"]
    assert dispatch["queue_s"] == pytest.approx(.9)


@pytest.mark.asyncio
async def test_ready_competitor_runs_during_tool_not_round_barrier():
    result, _ = await run([Agent("a", 0, "tool", 2), Agent("b", .4, "compute", 0)], "signal")
    order = [(e["agent"], e["visit"]) for e in result["events"] if e["event"] == "execute_begin"]
    assert order == [("a", 0), ("b", 0), ("b", 1), ("a", 1)]


@pytest.mark.asyncio
async def test_no_forced_competitor_when_resume_ready_first():
    result, _ = await run([Agent("a", 0, "tool", .01), Agent("b", 1, "compute", 0)], "signal")
    order = [(e["agent"], e["visit"]) for e in result["events"] if e["event"] == "execute_begin"]
    assert order == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]


@pytest.mark.asyncio
async def test_immediate_compute_exposes_extra_boundary_moves_not_proven_application():
    agents = [Agent("a", 0, "compute", 0)]
    signal, a = await run(agents, "signal")
    boundary, b = await run(agents, "boundary")
    assert not any(c[0] == "park" for c in a.calls)
    assert ("park", "a") in b.calls and ("restore", "a") in b.calls
    assert boundary["duration_s"] - signal["duration_s"] == pytest.approx(.4)


@pytest.mark.asyncio
async def test_resident_is_only_ablation_no_fabricated_eviction():
    _, a = await run([Agent("a", 0, "tool", 2)], "resident")
    assert not any(c[0] in ("park", "restore") for c in a.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), True, "1"])
async def test_invalid_interval_refused_before_execution(value):
    with pytest.raises(ValueError):
        await run([Agent("a", 0, "tool", value)], "signal")


@pytest.mark.asyncio
async def test_unknown_pressure_policy_is_not_resident_alias():
    with pytest.raises(ValueError):
        await run([Agent("a", 0, "tool", 1)], "pressure")


@pytest.mark.asyncio
async def test_failure_propagates_without_retry_or_fake_close():
    clock = FakeClock()
    adapter = Adapter(clock)
    async def fail(name):
        raise RuntimeError("placement failed")
    adapter.park = fail
    with pytest.raises(RuntimeError, match="placement failed"):
        await run_episode(adapter, [Agent("a", 0, "tool", 1)], "signal", clock)
    assert adapter.calls == [("execute", "a", 0)]
