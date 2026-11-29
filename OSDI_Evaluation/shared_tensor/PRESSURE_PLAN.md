# Physical GPU pressure contract — 2026-09-17

Freeze before acquisition. This qualifies a bounded synthetic operator profile,
not arbitrary programs or whole-card production density.

An owned, otherwise idle A40 receives a fixed ballast allocation in a separate
process BEFORE any arm starts. GPU contexts, Djinn's retained VMU slab, allocator
reservations, tensors and temporary allocations must all fit the remaining
driver-visible free memory. Ballast is never adjusted in response to an arm.
Its own constant context cost is outside the cohort envelope, in every arm.

`--gpu-budget-mib B --gpu-reserve-mib 64` leaves B-64 MiB free before startup,
within 2 MiB allocator granularity. The common 64 MiB reserve is physically
withheld from every arm. Djinn's process-only preflight margin is explicitly set
to zero for these acquisitions to avoid double charging a separate 2.5 GiB
reserve to Djinn alone. Production defaults remain unchanged. Native allocation
may naturally refuse/OOM; Djinn retains its existing completion and admission
guards. This is a qualified benchmark configuration, not a production tuning
recommendation or general proof that zero software margin is safe.

**Calibration correction:** the first acquisition exposed that the default VMU
minimum of 6 GiB lets this tensor route run with no VMU when initialization cannot
fit. Those acquisitions are exploratory, not the retained-VMU comparison. The
qualified pressure profile explicitly uses `GENIE_VMU_MIN_VIABLE_GB=.25` and
`GENIE_VMU_SAFETY_MARGIN_GB=0` alongside the fixed `.25` GiB Text cap. Actual
registered VMU resident backing must equal 256 MiB before timing; otherwise the
cell is refused. These settings and the external common reserve are frozen in
each worker config. Production defaults and runtime code are unchanged.

Independent native processes may empty their unused allocator caches when
parking, allowing other processes to use returned pages. Centralized native and
Djinn can reuse their own caches; Djinn already retries preflight after cache
reclamation. Native reports allocated/reserved and allocator high-water bytes.
The fixture samples driver free memory every 20 ms without CUDA synchronization:
samples are not exact transient peaks, but the fixed physical limit applies
between samples too. Its process must remain alive through arm cleanup.

Initial matrix: budget 1024 MiB with 1, 2, 4 and 8 independent clients, 512-square
float32 matrix program, six turns, one-second SLO. Resident and all-idle policies
are separate cells; idle period .25 s, initial idle 3 s, two-second Djinn leases.
One mixed four-client cell and a private-weight control separate duty cycle and
immutable sharing. If a capacity boundary appears, repeat the bracketing cells
with rotated arm order. A 2048 MiB control tests whether a physical refusal is
relieved by a larger envelope. A 256 MiB negative control must not silently
produce credited work under an impossible startup envelope. Freeze each cell's
full plan/configuration/source at launch. Refusals remain in the denominator.

Native centralized sharing/offload is mandatory. A victory over duplicated
contexts alone is a centralization result, not a Djinn-specific density result.
The 16 MiB/session wire profile keeps state tiny compared with contexts and the
VMU slab; this experiment may establish that context consolidation dominates.
It cannot establish a realistic payload-density advantage or parking advantage
where the payload never determines the physical boundary. Native programs are
fixed-program IPC references, not generic tensor/lease services.

Gate outputs: exact results, per-client progress, SLO completions/offered,
phase inventories, driver free samples, raw failures, source identity and owned
process cleanup. Do not label a driver timeout a memory capacity result without
its causal error. No monotonic N-max extrapolation from a sparse sweep.
