# ASPLOS A40 continuation prompt

Status: current continuation handoff, prepared 2026-08-13 UTC.

## 2026-08-13 bounded automatic-lifecycle study -- outcome C

This section supersedes the automatic-lifecycle work item elsewhere in this
handoff.  The prospective protocol and falsification study are complete.
Implementation/evidence HEAD is `a2ce67d` on `paper/asplos-runtime`; the result
and handoff commit is its documentation-only descendant.

Read next:

1. `ASPLOS_A40_AUTOMATIC_LIFECYCLE_RESULTS.md`;
2. `experiments/asplos_a40_automatic_lifecycle_protocol_v1.md`;
3. `djinn/optimizations/graph_local_lifecycle.py` and
   `tests/test_graph_local_lifecycle.py`.

Decision: **C -- proof and coverage failure**.  Strict `torch.export` can
capture the selected graphs, but it cannot prove that arbitrary module Python
does not retain a tensor or perform another opaque side effect; export itself
can execute such an effect.  The final public boundary therefore rejects
before export with `python_effects_unprovable`, direct construction with an
externally built plan raises `LifecycleSafetyError`, and ordinary PyTorch
fallback is exact.  Static planning remains observation-only Inspector code.
No public or production path automatically reclaims storage.

The controlled prototype did prove allocation control before it was rejected:
the sealed `5b6dedc` diagnostic reclaimed 536,936,448 bytes and reused
268,435,456 bytes in 5/5 exact runs with last-consumer/event evidence.  Do not
use that as affirmative evidence because the program-boundary proof was not
sound.  At final HEAD, the authoritative mechanism gate is intentionally
failed (`rc=2`): exact fallback, but zero managed, proven, reclaimed, or reused
bytes.

The pinned DistilGPT-2 block-3 MLP exports strictly, but four views and a hidden
evaluation-dropout alias place all 452,984,832 bytes (432 MiB) of graph-local
candidate storage in Unknown: zero bytes proven, 0% coverage, zero unsafe
decisions.  The static Inspector rejects at
`operation_not_allowlisted:aten.view.default`; the public executor rejects at
`python_effects_unprovable`.  Comparative evaluation stopped under the frozen
protocol, so there is no latency/material-benefit claim.

Authoritative final artifacts:

```text
artifacts/asplos/a40_auto_lifecycle_cpu_acceptance_20260813_a2ce67d/
artifacts/asplos/a40_auto_lifecycle_cpu_properties_20260813_a2ce67d/
artifacts/asplos/a40_auto_lifecycle_gpu_unit_20260813_a2ce67d/
artifacts/asplos/a40_auto_lifecycle_cuda_properties_20260813_a2ce67d/
artifacts/asplos/a40_auto_lifecycle_mechanism_gate_20260813_a2ce67d/
artifacts/asplos/a40_auto_lifecycle_mlp_coverage_20260813_a2ce67d/
```

All six directories are sealed and pass exact SHA-256/file-set verification.
Exact acceptance is 651 non-GPU tests passed (22 deselected), CPU properties
600/600, targeted A40 1 passed (7 deselected), and CUDA properties 200/200,
with zero unsafe decisions and clean GPU/port/allocation cleanup.  The MLP audit
passes as a negative audit; the mechanism gate is correctly sealed failed.

Study commits, in order:

- `7f6fce3` protocol freeze;
- `d466fc5` prototype executor/harness/tests;
- `8ef2adb` and `f055bca` realistic coverage reporter and repair;
- `5b6dedc` graph/input/root firewall repairs;
- `24820aa` captured scalar/code binding;
- `31cb1f0` pre-export fail-closed boundary;
- `a2ce67d` direct-construction seal and final denominator reporting.

Paper disposition: do not restore automatic-lifecycle, Stack, reactive-paging,
weight-streaming, or general-transparency claims from historical prose.  The
production path still uses explicit content-addressed Text ownership,
explicit Data/state handles and phase-directed parking, and ordinary PyTorch
forward allocation.  Stack is a real allocator but ordinary model activations
do not use it; census/MetaSimulator/SRG classification is observation-only;
the old ring path bound zero parameters; Discard is not an InferCept baseline;
and the CLIP boundary plus arbitrary Python effects falsify general
transparency.

An A100 campaign may be revived only as a new prospectively frozen platform
study with fresh artifacts, thresholds, mechanisms-on-path, and exact oracles.
Do not resume or relabel the old campaign.  More A100 capacity cannot make an
inactive Stack/ring/lifecycle mechanism active or prove arbitrary Python
effects absent.  Revive each claim only after its own execution-path gate:

1. finish the narrowed ASPLOS paper and citations first;
2. for Stack, bind declared production activation classes and prove nonzero
   allocation/reuse before any performance comparison;
3. for reactive paging/streaming, repair complete model binding and prove every
   expected resident/streamed parameter is actually controlled;
4. for automatic lifecycle, define an audited functional/DSL boundary outside
   arbitrary module Python, then freeze a new protocol and alias-aware gate;
5. retain the broader application, lazy-output/Text-reuse, and repeated
   supervisor/orphan-cleanup studies as separate prospective jobs.

The protected tracked files `ASPLOS_NEXT_SESSION.md` and
`artifacts/asplos/kv_park_probe_positive.json` remained modified, preserved,
and unstaged; never include them in a commit.  All earlier dirty and untracked
paper/artifact files also remain preserved.

Use this file instead of treating `../ASPLOS_A40_NEXT_SESSION.md` as the current
work queue.  The older file remains the historical controlling plan and must be
read for intent, but Jobs 0--6 have now been executed far beyond its starting
state.

## Prompt for the next agent

You are taking over the Djinn ASPLOS A40 worktree at:

```text
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos
```

Your primary mission is to finish the defensible, narrowed ASPLOS submission:

> A GPU-free client preserves a declared, consequential subset of PyTorch
> model- and tensor-level behavior through a remote runtime below
> model-specific serving APIs.

The evidence supports CPU-only clients, two below-serving-API applications,
explicit-state parking, typed overload, and a conservative A40 fleet envelope.
It does **not** currently support weight-streaming, resident-fraction,
reactive-paging, InferCept, automatic-lifecycle, Stack, general PyTorch
transparency, or maximum-density claims.

Proceed from the current evidence.  Do not restart Jobs 0 or 1, resume the old
A100/high-concurrency sweep, or reuse any A100 threshold.

## Required reading, in order

Read these files completely before editing or running an experiment:

1. `ASPLOS_A40_CONTINUATION_20260813.md` (this file);
2. `../ASPLOS_A40_NEXT_SESSION.md` (historical plan and operating rules);
3. `../DJINN_DESIGN_AND_RESEARCH_PLAN.md`;
4. `RUNTIME_INTERFACE.md`;
5. `DIRECTION_MEMO.md`;
6. `ASPLOS_HERO_RESULTS.md` (historical A100 evidence only);
7. `ASPLOS_A40_JOB2_RESULTS.md`;
8. `ASPLOS_A40_JOB5_RESULTS.md`;
9. `ASPLOS_A40_JOB6_RESULTS.md`;
10. `experiments/asplos_a40_job2_protocol_v7.md`;
11. `experiments/asplos_a40_job5_protocol_v1.md`;
12. `experiments/asplos_a40_job6_protocol_v1.md`.

The three `ASPLOS_A40_JOB*_RESULTS.md` files are the authoritative scientific
summary.  When an old memo conflicts with them, the corrected A40 result wins.

## Repository and preservation state

- Branch: `paper/asplos-runtime`.
- Validated evidence base: `39adc529d6124a6d3c948a9ed77b5921d9904e75`.
- This handoff may be committed as a descendant containing documentation only.
- The worktree deliberately contains a large restored dirty/untracked artifact
  forest.  Never clean, reset, bulk-add, relocate, chmod, or rewrite it.
- Two tracked files were dirty before the A40 session and belong to the user:
  - `ASPLOS_NEXT_SESSION.md`;
  - `artifacts/asplos/kv_park_probe_positive.json`.
- Do not stage or modify those files.
- Preserve `.claude/`, `NSDI_UNBLOCK_NEXT_SESSION.md`, all old A100 artifacts,
  every failed diagnostic, and all sealed A40 artifacts.
- Before committing, stage only explicit source/document paths and inspect
  `git diff --cached --stat` plus `git diff --cached`.

One invalid nested-recorder invocation is intentionally retained:

```text
artifacts/asplos/a40_job2v7_refine_n038_seed2026081099_081ef1a/
artifacts/asplos/.a40_job2v7_refine_n038_inner_invalid_DO_NOT_USE.inprogress.*
artifacts/asplos/.a40_job2v7_refine_n038_inner_invalid_DO_NOT_USE.reserved
```

Never use, complete, delete, rename, or present it as evidence.

## Completed work and current results

### Jobs 0--1: restoration, provenance, and M0

- Git bundle/history and restored overlay were verified.
- New A40 CUDA and CPU-only Python 3.11 environments were created.
- Frozen-source deviations were reviewed and authorized separately at
  `bf7c5ad`.
- Experiment artifacts were upgraded to exclusive creation, complete
  provenance, lock and cleanup records, SHA-256 file-set manifests, and
  read-only sealing (`156ec68`).
- Model revisions and files are pinned and runs are offline-cache-only.
- The final non-GPU suite is 642 passed with 21 GPU tests deselected.
- The full M0 gate passes all ten arms, including the unshortened approximately
  626-second parking arm.
- An initial checkpoint-identity failure was an fp16 oracle artifact: a same-
  device resident fp16 reference matched the remote outputs exactly.  The
  failed artifact remains retained.
- The supplementary `~/Djinn_additional_worktrees_20260810.tar.gz` and sidecar
  verified; its bundle is complete; the census and pillar2 recoveries exactly
  match their recorded branches and dirty manifests.
- Provenance caveat: the original main transfer archive/sidecar was unavailable
  during the first audit.  Git history and overlay equality were verified, but
  do not claim that original tarball's checksum was independently repeated.

### Jobs 3--4: overload, supervision, and cleanup

Implemented and tested:

- atomic admission plus reservation instead of check/reserve TOCTOU;
- request-owned activation/KV accounting separate from shared model residency;
- a finite serialized GPU queue with deadline and typed
  `RESOURCE_EXHAUSTED`;
- one finally-guarded reservation-release path;
- a supervised private CUDA worker with generation ID and fencing;
- injected worker-death detection and clean generation restart;
- one idempotent close path for resident/swapped KV, host-swap counters,
  explicit state handles, leases, phases, and releasable execution references;
- an explicit model-registration barrier instead of execution-based
  preregistration;
- cleanup census while resource locks remain held.

Key commits are `6d963ce`, `4a88324`, `6d472ff`, and `03d2f61`.
Do not claim that sessions survive worker restart: authoritative session state
still resides in the failed generation and no recovery oracle proves survival.

### Job 2: supported A40 operating point

The first Job 2 campaign is invalid publication evidence because it checked
only `c00` initial prefill and created approximately 2N KV sessions.  Red-team
review caused the harness and runtime to be repaired.

The runtime correctness defect was in `HybridExecutor`: cached multi-token
continuations and attention masks were silently trimmed to one token.  Commit
`c69033d` preserves the caller's continuation verbatim.

Authoritative result under the frozen v7 workload:

- A40 UUID `GPU-889f95d1-3f7d-a668-d9a9-8642015a3d22`;
- 47,729,344,512 torch-visible bytes;
- GPT-2-XL revision `15ea56dee5df4983c59b2538573817e1667135e2`;
- supported point N=34 agents per A40, not a maximum;
- 20/20 independent fresh-worker cohorts passed;
- 680/680 clients and 7,480/7,480 exact output checkpoints passed;
- zero silent divergence, cleanup failure, worker loss, or resource leak;
- trial-success exact 95% Clopper--Pearson interval `[0.8315665, 1.0]`;
- trial-level median turn p95 3,578.7 ms;
- median resume p95 971.0 ms;
- median queue p95 23.6 ms;
- median minimum free HBM 5,865,603,072 bytes;
- median maximum parked bytes 6,688,972,800;
- median maximum swapped sessions 28.

N=38 is schedule-sensitive and is neither a supported boundary nor a reliable
rejection point.  N=55 reproduced a bounded overload: all 55 clients received
typed `RESOURCE_EXHAUSTED` with reason `physical_hbm_reservation`, the worker
survived, and cleanup returned to zero.

### Job 5: application matrix

Job 5 froze three applications before running them and changed no runtime API:

1. DistilGPT-2 activation capture/cross-run patching: supported.  Identity and
   capture errors were 0.0; cross-prompt max fp16/fp32 error was 0.071358 with
   identical top-5; the patch had a real effect and the handle closed.
2. A 64 MiB explicit-state streaming transform: supported.  All 15 remote-arm
   results were correct; Djinn reduced idle state HBM from 64 MiB to zero and
   restored in 13.687 ms median in the Job 5 run.
3. CLIP image/text retrieval: local fp32 reference is reproducible, but generic
   intercepted `AutoModel` is unsupported.  Djinn failed closed before model
   registration.  This is not a Djinn value demonstration.

The matrix proves two below-serving-API applications plus an honest fail-closed
boundary.  It does not prove general framework transparency.

### Job 6: rebuilt evidence and decisive negative result

- Actual installed site-packages footprint: CPU client 0.975 GiB, CUDA/server
  6.582 GiB, ratio 6.748x.  Do not reuse the old 21x claim.
- GPT-2-XL warm-fleet cold start: 20/20 fresh CPU-only processes passed;
  median 1,220.454 ms, interpolated p95 1,236.559 ms, range
  1,201.437--1,257.106 ms.
- Five fresh-worker 64 MiB state-baseline trials all passed exact correctness:
  - resident restore median-of-trial-medians 0.003 ms, idle state 64 MiB;
  - Djinn park 12.739 ms, idle state 0 MiB;
  - explicit client offload/re-upload 684.536 ms, idle state 0 MiB.
- Djinn crosses the client boundary with 64 MiB once; client offload accounted
  for 704 MiB over the application.

The ring-buffer path audit is the most important negative result.  A nominal
27.6%-resident GPT-2-XL run expected 104 resident and 477 streamed parameters,
but bound zero to the ring and installed zero streamed placeholders.  It still
matched resident output because the ordinary full model executed.  The sealed
failed artifact is:

```text
artifacts/asplos/a40_job6_ring_path_audit_gpt2xl_20260811_c3a651e/
```

Therefore there is no valid A40 resident-fraction phase diagram, weight-
streaming result, or reactive-paging result.  The old Discard simulation is not
InferCept.  Do not generate a figure from any of those old numbers.

## Authoritative evidence directories

Use the result documents for the complete lists.  The primary roots are:

```text
artifacts/asplos/a40_job2v7_sustained_n034_t{00..19}_seed*_83d844b/
artifacts/asplos/a40_job2v7_overload_n055_seed2026081099_83d844b/
artifacts/asplos/a40_job5_activation_intervention_20260811_b9509b0/
artifacts/asplos/a40_job5_streaming_state_64mib_20260811_b9509b0/
artifacts/asplos/a40_job5_clip_failclosed_retry1_20260811_b9509b0/
artifacts/asplos/a40_job6_client_footprint_20260811_31ba3f0/
artifacts/asplos/a40_job6_coldstart_gpt2xl_t20_20260811_31ba3f0/
artifacts/asplos/a40_job6_state_baselines_t{00..04}_20260811_c3a651e/
artifacts/asplos/a40_job6_cpu_acceptance_20260811_c3a651e/
```

Every valid final artifact must pass both manifest hashes and exact file-set
verification.  Never modify a sealed artifact to improve presentation; derive
new tables/figures into a new exclusive output directory.

## Immediate work: finish the narrow paper first

Unless the user explicitly prioritizes speculative weight-streaming
engineering, start with this paper-assembly sequence:

1. Inspect the current ASPLOS paper skeleton, figures, tables, captions, and
   claim ledger.  Find every A100, 21x footprint, high-N density, ring-buffer,
   resident-fraction, reactive-paging, InferCept, automatic-lifecycle, Stack,
   and general-transparency claim.
2. Produce a concrete claim/evidence map: each proposed claim must identify its
   supported program class, exact A40 artifact, trial unit, repetitions,
   confidence procedure, failure treatment, and mechanism-on-path proof.
3. Rewrite the paper around four validated pillars:
   - GPU-free CPU-only client boundary and cold start;
   - activation intervention below serving APIs;
   - explicit-state parking versus client-managed offload;
   - conservative, crash-inclusive N=34 operation with typed N=55 overload.
4. Remove unsupported performance bars rather than relabeling historical
   artifacts.  Preserve historical discussion only when explicitly marked as
   non-submission evidence.
5. Generate paper-ready tables/figures only from sealed A40 artifacts.  Add a
   reproducible derivation script and tests for every plotted aggregate.
6. Re-run the CPU suite after source/script changes.  Run GPU acceptance only
   when the change can affect runtime or a GPU-derived figure.
7. Write an updated stop/go memo stating whether the narrowed evidence is
   enough for submission and which reviewer objection each figure answers.

Do not spend GPU time merely to repeat already accepted Jobs 2, 5, or 6.

## Gated expansion: weight streaming and resident fraction

Only enter this path if the user explicitly wants to invest in earning back the
broader mechanism claim.  Treat it as new engineering, not figure generation.

1. Diagnose and fix complete model binding, including GPT-2
   `transformer.h.N` naming and tied `lm_head`/embedding parameters.
2. Add unit tests requiring every expected resident parameter to point into the
   ring and every streamed parameter to use the intended placeholder/slot.
3. Make missing prefetch, missing binding, fallback to the ordinary resident
   path, or missing byte telemetry a hard failure.
4. Run a one-token correctness diagnostic, then all declared output
   checkpoints.  Compare against a same-device resident fp16 oracle.
5. Re-run the full CPU suite and M0 gate before any comparative campaign.
6. Freeze a new protocol/commit only after the mechanism-on-path gate passes.
7. Then run the predeclared 100/75/50/25/0% diagram: five fresh workers per
   fraction, 30 measured forwards, exact outputs, measured bytes moved,
   crash-inclusive statistics, and bootstrap 95% intervals.

Do not treat the intentionally failed `c3a651e` audit as a performance sample.

## Remaining plan items

- A genuine reactive paging baseline must execute the same application and
  oracle.  The inactive ring/LRU subsystem and Discard simulation are invalid
  substitutes.
- Application RPC is a baseline only when it can express the same tensor-level
  operation.  Otherwise report it as inapplicable, not with synthetic latency.
- Phase-directed parking has a valid causal ablation: 64 MiB idle residency to
  zero at a 12.739 ms restore cost.
- Lazy-output materialization and worker-resident Text reuse still need
  prospective paired on/off trials with execution-path proof.
- Stack and automatic lifecycle are inactive; give them no performance bar.
- A supported encoder/decoder or multimodal application would strengthen the
  matrix.  CLIP currently proves only the fail-closed boundary.
- Explicit state cannot yet persist an arbitrary worker-computed result as the
  next state, blocking a genuine worker-side discard/recompute arm.
- Longer repeated supervisor failure campaigns remain useful.  Do not claim
  session survival until state is external to the failed worker and an oracle
  proves recovery.
- Long-lived orphan reconciliation under repeated client death and close replay
  can be stressed further if made a paper claim.
- The original main-transfer tarball checksum caveat should be disclosed or
  closed if that exact archive and sidecar are recovered.

## Experimental operating rules

Use these environments:

```text
CUDA/server: ../.venv-a40-py311/bin/python
CPU client:  ../.venv-a40-cpu-client-py311/bin/python
```

Before every GPU experiment inspect:

```bash
git status --short --untracked-files=all
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
ss -ltnp
df -h .
```

Use ASPLOS ports 15000--15999.  Never kill a process you did not start and
identify.  Use the canonical artifact recorder, which holds an exclusive host
lock and GPU lock, records cleanup while locked, and seals the artifact:

```bash
../.venv-a40-py311/bin/python scripts/asplos_record_command.py \
  --report artifacts/asplos/<new-exclusive-name> \
  --gpu-index 0 \
  --model-id <pinned-model-id> \
  --model-revision <full-revision> \
  --rng-seeds <complete-seed-list> \
  --rng-note '<truthful RNG description>' \
  -- <exact command>
```

Never nest `asplos_record_command.py`.  Harnesses called by the recorder must
write under `DJINN_RECORDED_ARTIFACT_DIR`.  Never reuse an artifact path.

Every paper-quality GPU trial requires:

- a fresh supervised worker generation;
- a prospectively frozen protocol;
- exact model revision and model-file hashes;
- complete seeds/schedules;
- an oracle for every declared output/state checkpoint;
- typed rejection classification;
- worker-generation and cleanup checks;
- sealed exact file-set and SHA-256 verification;
- inclusion of all failures in the primary result.

## Scientific claim firewall

Allowed now:

- CPU-only client with zero CUDA devices and no server imports;
- 6.748x measured installed-environment ratio on this A40 host;
- 20/20 warm-fleet client cold starts at the reported distribution;
- two supported below-serving-API applications and one fail-closed application;
- exact explicit-state parking behavior and the measured offload comparison;
- supported N=34 workload point and typed bounded N=55 overload.

Forbidden until new evidence exists:

- N=34 is maximum capacity;
- N=38 is a deterministic boundary;
- A40 numbers can be spliced into A100 figures;
- 21x is the current client footprint;
- ring-buffer/resident-fraction/weight-streaming performance;
- reactive LRU or InferCept superiority;
- Discard simulation is an InferCept system result;
- general PyTorch, `generate()`, training, arbitrary Python/native effects, or
  generic `AutoModel` transparency;
- automatic lifecycle or Stack controls the measured path;
- sessions survive a CUDA worker restart;
- fleet parking has a demonstrated GPU-hours or economic advantage.

If new evidence falsifies a desired claim, retain the failure, narrow the claim,
and update the result ledger.  Never tune a supported envelope after observing
comparative baseline outcomes.

## Initial takeover commands

After completing the required reading, run these read-only checks:

```bash
git branch --show-current
git rev-parse HEAD
git status --short --untracked-files=all
git log --oneline -30
nvidia-smi -L
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version,pci.bus_id \
  --format=csv
```

Then report, before making broad changes:

1. whether HEAD is the validated evidence base or a documentation-only
   descendant;
2. whether the two protected tracked files remain unstaged and preserved;
3. which immediate paper file/claim ledger will be updated;
4. whether the task stays on the narrow paper path or requests the separately
   gated weight-streaming expansion.

Continue autonomously on the narrow paper path unless the user gives a
different priority.  Ask before undertaking a materially broader engineering
campaign, changing the thesis, or advancing a protected integration branch.
