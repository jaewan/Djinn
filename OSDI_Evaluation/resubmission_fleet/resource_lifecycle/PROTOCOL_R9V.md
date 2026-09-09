# R9-V: bounded teardown and pressure-memory decision packet

Selected 2026-09-09 after the owner authorized the next priorities with parallel
agents, local execution first and `na1` only for actual resource overflow.
Local preflight finds the A40 empty and ample CPU/host RAM; no remote work is
selected. Pre-edit source is sealed at
`artifacts/resubmission/20260909_r9v/prework_v1`.

## Scope and ownership

Main owns GPU scheduling, orchestration, this protocol, the master plan and
evidence custody. Three agents own disjoint new host-release, pressure and
independent-audit helpers/tests in this directory. Initially all runtime stays
unchanged. A concrete runtime repair, if warranted by diagnosis, must be named
and tested before its separate acquisition; no blanket allocator rewrite.
Preserve unrelated dirty work and every old capture. No installs, commits,
cloud, manuscript, full test suite, repeated timing matrix or new application
hunt. CPU tests hide CUDA and use one compute thread. All GPU work is sequential
under the existing shared resource locks and R9-T monitor.

The unchanged monitor uses a five-second census deadline, independent host/arm
safety observations, 96 GiB owned-RSS ceiling and 8 GiB host-available floor.
No relaxation, suppression, automatic reroll, GPU reset or `os._exit` escape.
Missing observation remains unknown and invalidates its acquisition. A failed
body/timeout and its final cleanup are separate facts.

## V1: pinned-host lifetime, without a model

Installed Torch 2.8.0+cu128 exposes the private `_host_emptyCache` binding;
source/binding inspection distinguishes it from device `torch.cuda.empty_cache`.
Using it here is an explicitly pinned diagnostic, not portable API support or
permission to drain caches on every serving request. Both arms initialize the
same one-MiB device tensor and pinned payload, and record actual host allocator
stats, pinned/content checks, allocation geometry, device observations and
monotonic markers before/after reference release and explicit drain. No model,
checkpoint or generation is needed for this failure question.

Select once each, in order:

1. `flat_cached_exit`: 80 flat tensors of 469,819,392 payload bytes each; no
   host drain. The allocator rounds each to 512 MiB: 40 GiB reserved, not the
   35.004-GiB logical payload. This is a fresh instrumented baseline, not a
   retry intended to make the old failed monitor pass.
2. `flat_explicit_release`: same flat geometry, explicit host-cache drain after
   synchronized reference release. Select only if the first body's allocation/
   reference observations are valid and final GPU/owned processes are empty;
   baseline monitoring may fail as the failure being investigated. All safety
   fuses stay active. No result is predicted to pass by changing a deadline.
3. `leaf_explicit_release`: only if explicit flat release and its monitor pass.
   Use the actual fleet allocation geometry: 80 sessions, 56 leaves per session,
   each `[1,4,8193,128]` FP16. Each 8,389,632-byte leaf rounds to 16 MiB, giving
   70 GiB reserved for the same logical payload. Record actual stats, not just
   this arithmetic. This is an allocation/teardown geometry check, not actual
   service copies, fleet generation or sustained-service qualification.

The baseline should discriminate logical release from host-cache retention;
the changed arm tests whether draining cached pinned blocks before interpreter
exit prevents the observed terminal census stall. If it fails, retain it and
stop expanding this branch. A clean result establishes the scoped workaround
and its measured cost, not the exact internal NVIDIA lock/root cause. No
stronger causal claim from old flat versus new leaf runs or changed sources.

## V2: actual KV copies and exact-allocation admission under pressure

Use the real HostSwapPool and GpuReservationController in one no-model child.
The pool's best-effort VMU accounting registration may use a declared
no-allocation facade to avoid initializing an unrelated Text slab. Do not stub
actual host/device copies, completion events, memory observations or admission.
Use realistic 56-leaf Qwen KV at length 8,193, initialized to checkable data.

Separate two questions:

- One image's 56 same-shape allocations after completed release can reuse
  identified device storage ranges without new driver allocation. The four
  blocker images remain the pressure fixture; allocating all four again would
  not meet the conservative fresh-allocation fallback reserve. Observe pointers/ranges and
  live/reserved/free changes; reserved-minus-allocated alone does not prove it.
- With controlled held ballast, the same exact-copy demand plus the unchanged
  2.5-GiB margin must be refused before release and admitted after release and
  the controller's existing pressure reclaim. Perform the admitted allocation/
  write/read, not just a green check. If the allocator returns blocks to the
  driver, new virtual addresses do not refute this capacity-release path.

The selected exact-copy fixture holds four batch-one blocker images and one
batch-eight restore image. Each uses the same 56-leaf geometry; batch eight here
is synthetic KV-copy demand, not supported batch-eight model generation.
Demand is 3,758,555,136 B; blocker payload totals 1,879,277,568 B. Derive ballast
from observed headroom to put driver free 128 MiB below demand plus the unchanged
margin (32 MiB observation tolerance). Preflight both admission states and the
actual allocation peak against a 40-GiB live-device cap and 40-GiB ballast cap.
Limit predicted rounded pinned-host reservation to 16 GiB, not logical bytes;
actual host stats and the independent monitor remain required. Refuse an
impossible geometry rather than tune it after a desired outcome. This layout
provides a bounded pressure crossing while keeping a safety margin after actual
restore; it is not a model capacity workload or prediction of real batching.
Do not deliberately execute an allocation expected to OOM. Logical
copy demand is not arbitrary model workspace; retain monotone phase high-waters,
known logits floors and safety margins. CPU tests explicitly retain the old
large high-water after smaller observations and reject unsafe/missing evidence.
Record exact geometry, payload equality after restore, all references/mappings
released, monitor/exit results and source identity. A pass is a component-level
allocation/admission witness, not a public serving or maximum-capacity result.

V2 uses a small pinned pool and need not wait for a driver-wide root-cause
theory. It starts only after a clean final GPU observation from prior work and
the relevant CPU gate; an unresolved large-pool failure still bars a new fleet
timing comparison. Large host/GPU allocations never overlap across agents.

## Evidence and next decision

CPU gates precede GPU acquisition and bind the executed Python sources. The
independent reducer reopens raw allocator/device observations, content checks,
phase events and monitor records; helper exit zero cannot establish the result.
Mutation controls cover missing/incorrect footprint, claimed release without
observed stats, no-op parking/reclaim, wrong data, no refusal, false successful
allocation, missing exit and failed census. Save failed captures unchanged.
Copy-verify all captures outside worktrees at closure; same disk is not
independent-storage replication.

After V1/V2, record which boundary is actually closed and whether a narrow
worker-shutdown integration or public pressure qualification is still needed.
Do not jump from a model-free pass to a fresh 36-cell matrix or import old
baseline times. A later small matched comparison requires its own prospective
selection, source freeze and qualified complete-work endpoints. Overall NARROW;
this packet removes measurement/implementation confounders, not the missing
comparative C2/C3 contribution.
