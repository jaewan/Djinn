"""Synthetic event schedule, not a performance model or GPU launch authority.

An adapter owns real execution, numeric evidence, placement and cleanup. This
module owns only release times and serial dispatch. It never predicts tool
completion from a park ACK, deletes state on pressure, or fabricates GPU bytes.
"""
from dataclasses import dataclass
import asyncio
import heapq
import math
import time


@dataclass(frozen=True)
class Agent:
    name: str
    arrival_s: float
    transition: str  # tool or immediate additional model computation
    tool_s: float


class Clock:
    now = staticmethod(time.monotonic)
    sleep = staticmethod(asyncio.sleep)


def validate(agents, policy):
    if policy not in ("signal", "boundary", "resident"):
        raise ValueError("unknown policy; resident is not demand eviction")
    if not agents or len({a.name for a in agents}) != len(agents):
        raise ValueError("nonempty unique agent inventory required")
    for a in agents:
        if not isinstance(a.name, str) or not a.name or a.transition not in ("tool", "compute"):
            raise ValueError("invalid identity or transition")
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
               for x in (a.arrival_s, a.tool_s)):
            raise ValueError("finite nonnegative release intervals required")
        if a.transition == "compute" and a.tool_s != 0:
            raise ValueError("immediate compute cannot carry a hidden tool delay")


async def run_episode(adapter, agents, policy, clock=None):
    """Two visits per agent; FCFS releases, stable ties, no ready-work batching.

Adapter methods: execute(name, visit), park(name), restore(name), close(name).
They must return only after their operation completes or raise. This schedule
does not qualify those guarantees. Errors propagate; the owning launcher must
clean up even when the final close is never reached. No automatic retry.
"""
    agents = list(agents)
    validate(agents, policy)
    clock = clock or Clock()
    origin = clock.now()
    queue = [(origin + a.arrival_s, i, 0, a) for i, a in enumerate(agents)]
    heapq.heapify(queue)
    events, parked = [], set()

    def emit(event, **values):
        events.append(dict(event=event, at_s=clock.now() - origin, **values))

    while queue:
        ready, order, visit, agent = heapq.heappop(queue)
        if clock.now() < ready:
            await clock.sleep(ready - clock.now())
        emit("dispatch", agent=agent.name, visit=visit, ready_s=ready - origin,
             queue_s=clock.now() - ready)
        if agent.name in parked:
            emit("restore_begin", agent=agent.name)
            await adapter.restore(agent.name)
            emit("restore_end", agent=agent.name)
            parked.remove(agent.name)
        emit("execute_begin", agent=agent.name, visit=visit)
        await adapter.execute(agent.name, visit)
        completed = clock.now()
        emit("execute_end", agent=agent.name, visit=visit)
        if visit == 1:
            await adapter.close(agent.name)
            emit("closed", agent=agent.name)
            continue
        # External work begins when the complete output is available, BEFORE
        # the blocking placement ACK. Its deadline does not move with parking.
        resume = completed + agent.tool_s
        emit("transition", agent=agent.name, kind=agent.transition,
             resume_ready_s=resume - origin, synthetic=True)
        heapq.heappush(queue, (resume, order, 1, agent))
        if policy == "boundary" or (policy == "signal" and agent.transition == "tool"):
            emit("park_begin", agent=agent.name)
            await adapter.park(agent.name)
            parked.add(agent.name)
            emit("park_end", agent=agent.name, tool_already_ready=clock.now() >= resume)
    return dict(schema="idle-signal-schedule/1", policy=policy, events=events,
        duration_s=clock.now() - origin, synthetic_tools=True,
        scheduler="serial FCFS, stable offered-order ties; not a baseline batching restriction",
        performance_qualified=False, physical_memory_observed=False)
