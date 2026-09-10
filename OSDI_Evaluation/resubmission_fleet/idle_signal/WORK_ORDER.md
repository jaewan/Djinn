# Framework-informed idle management: causal benchmark work order

2026-09-10. This supplements, rather than erases, the two-round fleet benchmark.
Hard-coded framework phase notifications are permitted for the research PoC.
They support an explicit integration claim, not automatic arbitrary-program
analysis. No additional application discovery requirement is imposed on replay.

## Inspected implementation and question

`djinn/handlers/agent_handler.py::_handle_io_wait` awaits real KV eviction and
persistent-state parking before acknowledging. Thus the current serial client
may delay another ready request while parking completes. Do not assume DMA
overlap. An optional resume estimate schedules prefetch; it is excluded from
the first test because exact future tool completion must not become an oracle.

`djinn/server/gpu_reservation.py::reservation` reclaims unused allocator blocks
with `empty_cache()` and then refuses insufficient capacity. It does not select
live KV victims. Therefore "signals off" is a resident ablation, NOT a competent
demand-eviction policy. A pressure-driven comparator needs an explicit eviction
adapter or an independently capable serving system.

`small_matched/public_arm.py::acquire_cohort` uses two fully ready rounds with an
80-image barrier. It establishes retained-state behavior and throughput costs,
but does not isolate independently timed tool intervals or advance knowledge.
Keep its results and the capable LMCache baseline, including unfavorable results.

Hypothesis: early framework knowledge can release otherwise occupied state soon
enough for useful ready work, with savings greater than placement and resume
costs. Distinguish information value, resource-policy value and implementation
cost. A request-completion policy may already possess sufficient information.

## Minimal schedule and controls

`schedule.py` implements two dependent visits per agent, staggered first arrivals,
and synthetic tool completion anchored to the first complete output—not park
completion. Releases are served FCFS with stable offered-order ties. Parking and
restoration are awaited, not assumed free. The scheduler serves the earliest
ready job, including an early returning agent; it does not force a competitor
between visits. Failed operations propagate without retry. The owning runner
must guarantee cleanup on exceptions.

CPU tests use declared fake costs solely to test orchestration. They are not a
hardware performance simulation. The first run exposed an event argument-name
collision (7 failures); after repair, all 13 tests pass. Controls establish:

- Pure tool transitions give identical signal and request-boundary decisions.
- Short tools can finish before parking; their readiness is not delayed to hide it.
- A competitor can run inside a longer tool interval without a cohort barrier.
- Mixed immediate-compute/tool transitions can distinguish the two policies,
  but that synthetic distinction does not establish application relevance.
- Resident mode never pretends to be demand eviction; no physical bytes or
  admission successes are invented.

Policy arms:

1. Signal: explicit tool-start parks state; ready-to-compute restores it.
2. Boundary: park after every completed nonterminal model request. On a pure-tool
   workload this should match signal mode; equality is an expected control.
3. Resident: mechanism ablation only, not the incumbent.
4. Capable LMCache: preserve batching/graphs and legal retention/recomputation.
5. Phase-informed capable alternative where its actual interface permits it;
   otherwise disclose the integration needed, not an impossibility claim.

The serial scheduler is for the Djinn ablation. Baselines receive the same
arrival/dependency process through a separate asynchronous submitter and may
batch ready work. Never apply this serial dispatcher to restrict vLLM. Tool
durations and first arrivals are shared exogenous parameters; continuation
release is each arm's own completed-first-output time plus that tool duration.
Do not import Djinn's observed completion timestamps into the baseline schedule.

## Next implementation and hardware order

1. Bind this schedule to the existing public client, owning receive observer,
   exact token-boundary helpers, pinned fixture and native/FP32 witnesses. Test
   input mapping, error cleanup and actual scheduled-versus-observed readiness.
   Record output correctness, not just event order. No broad runtime optimization.
2. Qualify one small no-pressure public episode and the boundary control. This
   establishes execution, not a capacity advantage. Both should match when all
   transitions are tools.
3. Add worker-observed pressure and useful competing computation. Prefer the
   existing controlled-pressure observer for a labeled mechanism sensitivity
   test; ballast is not application demand. Do not silently turn a 20-GiB sampled
   envelope into an enforced cap on a 44-GiB A40. Require exact placement and
   competing completion, plus complete cleanup. Inspect time-varying residency
   and transfer completion, not ACKs or nvidia-smi alone.
4. Integrate capable baseline event submission and independent accounting before
   comparative timing. Freeze source, workload, intervals, resource budget and
   endpoints before acquisition. One bounded observation initially, no favorable
   rerolls. Separate synthetic sensitivity from representative tool trace replay.

Report full completed work, queue delay from eligibility, resume response delay,
GPU/host usage, byte movement, idle-state byte-seconds and setup/teardown. Keep
the instrumented endpoint explicit. Useful capacity requires work benefiting
from reclaimed memory; idle images alone do not prove it. Earlier release can
help latency even if boundary parking provides the same information, but that
is a policy/result attribution—not unique knowledge.

Hardware launch remains unqualified until the adapter, independent numeric and
physical readers, baseline submitter and source binding exist. No GPU run was
performed in this schedule-preparation step. The prior small-session GPU pass
does not automatically qualify this changed workload or comparative claims.
