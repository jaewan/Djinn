# Shared tensor experiment contract

2026-09-17. Prospective plan; no density or speedup claim.

Question: can independent GPU-free Python clients retain private mutable state
and share immutable GPU backing while completing useful ordinary tensor programs?
Distinguish context consolidation, immutable sharing, and residency management.

## Sequence and gates

1. Resident contention pilot (`python -m OSDI_Evaluation.shared_tensor.run`).
   Compare Djinn grouped operations, real independent native processes, and one
   centralized native executor with shared weights. Sweep 1/2/4/8 active clients,
   small elementwise versus dense matrix programs, burst versus staggered starts.
   Use equal float32 programs, initial state, updates and full CPU-returned outputs.
   Private state persists across turns. Exact integer-valued inputs and identity
   matrix weights deliberately avoid numerical ambiguity; this is a synthetic
   mechanism workload, not representative model inference. No sparsity API used.
   Two warmups per client precede a common measured start. No automatic replay.
2. Mixed active/idle clients: add explicit park/restore to all capable arms,
   shared backing parked only when all owners idle, dependency-only restore,
   repeated lifetimes, aliases and a surviving owner after another closes.
   Gate on exact output/state, bounded backing and cleanup before capacity sweeps.
3. Fixed-pressure experiment: declare separate session, worker backing, host,
   device and response limits; account for transients, contexts and retained VMU.
   Compare resident and parking policies at identical budgets and hints. Current
   16 MiB/session profile supports only constrained mechanism claims. Increasing
   worker limits alone does not qualify whole-card density. Include low/no-sharing
   and all-active negative regimes. Measure logical versus physical state.
4. Failure and fairness qualification: cancellations, slow consumers, overload,
   repeated close and worker failure, with no ambiguous mutation replay. Measure
   request-level queue and delivery durations separately from GPU work. Add a
   cross-host CPU client once a peer is available; loopback is not network proof.

## Pilot semantics and limitations

The centralized native reference uses trusted local multiprocessing pipes and a
fixed-program dispatcher. It has shared immutable weights and private state but
no generic operators, transactional rollback, authentication, lease or failure
isolation. The phase extension supplies bounded pinned-host parking and automatic
restore before the fixed program. It is not an equal-feature service. No claim
of equal protocol overhead or equal transient admission guarantees.
Independent native clients own real CUDA contexts. Remote/central clients must
remain CUDA-uninitialized. All arms execute the same eager PyTorch kernels,
copy the new value into private state and return full output bytes to their client.
Djinn additionally retires temporary handles; cleanup is separately timed and
delays subsequent requests if needed. The native references release temporaries.

Cross-host campaigns replace the local-pipe control with `central_tcp`, the same
fixed native GPU owner over TCP with identical full outputs and placement
commands. This is the centralization and data-movement control. Its reduced
semantics must be reported; it is not an implementation of transparent remote
tensors or Djinn's lifetime and failure contracts.

Schedule: fixed intended arrivals (common start + client stagger + turn*period).
Each client has at most one outstanding operation because updates depend on prior
state. Late starts remain late in latency accounting, not shifted forward. Record
intended arrival, actual dispatch, output receipt and cleanup completion per turn.
This is not an independent open-loop request stream. Zero period means a burst
of dependent work; completion times are measured from the common release.

Primary endpoints: exact full output received, and cleanup plus terminal
placement completed, each measured from intended arrival against the predeclared
SLO. The first is application response latency; the second is the comparable
lifecycle boundary across arms. Freeze SLO and period before acquisition. Record all
expected turns, including never-dispatched turns after failure, in the denominator.
Report per-client progress, queue and service time, both endpoint p50/p99s, both
SLO successes/offered, and completion rates through last output and last terminal
placement. Report small-sample
p99 as descriptive, not a stable tail estimate. Separate setup and cleanup.

Preserve source hashes, workload hash, environment, raw outcomes and failures.
Do not pool arms with different contracts. Run repeated cells with rotated arm
order before comparative claims; a smoke run only qualifies the harness.

Reuse production remote qualification conventions and exact resource snapshots;
retain old correctness gates. Reuse dormancy scheduling lessons, not synchronous
batch-return timestamps. Legacy density's duplicated buffers do not substitute
for actual process contexts. Never compare cached Djinn with mandatory reload on
every native request as the sole incumbent.

## Stage 2 phase extension

The first K clients park after warmup and after every measured turn. A barrier
holds every owner while the parent verifies exact resident/parked inventories.
All owners idle must park the shared weight; a remaining active owner must keep
it resident. Pinned host capacity is 64 MiB by default across centralized arms;
the independent arm divides that capacity equally between its processes.
The native reference joins each D2H/H2D copy before changing authoritative state;
it frees host backing on restore, matching the Djinn adapter's retention policy.
No storage compression or recomputation is allowed. Physical GPU admission and
temporary-memory ceilings are not yet matched; this is not the pressure gate.

Idle-client arrivals use `start + client*stagger + (turn+1)*idle_period`; active
clients retain `start + client*stagger + turn*period`. The first idle return is
delayed so active clients can run while it remains parked. `initial_idle` holds
the placement barrier before the common start; this can exceed a short lease
to exercise renewal. Restore remains inside the response endpoint; parking
follows response/temporary retirement and has its own completion timestamp.
Do not infer actual idle dwell solely from configured period: delayed work can
shorten it. Logs preserve dispatch and park-completion times.

At completion, another barrier verifies placement again. Optional survivor
qualification closes client zero, then runs an extra exact update in every
remaining client. These updates are outside the measured workload denominator.
Every native owner must release all backing; Djinn's existing remote cleanup
gate remains. Transfer counters in the native reference count joined placement
copies only, not output materialization or initial upload. Djinn park ACKs expose
moved bytes; no inferred H2D total is presented as a measured transfer counter.

Before advancing to pressure: CPU state-machine controls, actual-CUDA pinned
copy controls, mixed and all-idle cohorts, private-weight control, shortened
lease dwell, and an intentional host-quota refusal. Repeat with a fresh worker
to exercise lifetimes across acquisitions. Existing Djinn alias/dependency
qualification remains required; the native reference only models this program.
