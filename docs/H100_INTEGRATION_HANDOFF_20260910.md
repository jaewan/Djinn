# H100 integration handoff

Date: September 10, 2026. Read this before merging or running experiments.
The owner will supply the H100 branch name with this handoff. This document
does not assert that the remote work is complete, published, or qualified.

## Objective and required input

Integrate the completed H100 result-delivery work with the current A40/runtime
line, preserving both sets of correctness contracts and evidence provenance.
Qualify the resulting source before selecting comparative measurements.
Do not reproduce work that the H100 agent has already completed.

Required owner input: **H100 branch name**, and its remote if not `origin`.
Resolve it to an immutable commit before inspection. If it is still remote-local,
request a committed branch/bundle plus evidence handoff; do not equate a report
or design proposal with available implementation. Never guess the branch name.

Repository: `https://github.com/jaewan/Djinn`.
Current clean runtime checkout on this A40 machine:

```text
/home/anna_yoon/Djinn_asplos_submission
```

At handoff, before adding this documentation, it was clean at `49b1172` on
`work/retirement-a40-20260910`. The normal submission integration branch is
`asplos-resubmission`. These are observations, not instructions to reset newer
work. Verify local and remote state; neither local commits nor tracking refs
alone establish what has been pushed.

Do not use or clean the older evidence-bearing research checkout:

```text
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos
```

The separate nested `OSDI_Paper` repository contains uncommitted paper work and
untracked reviews. It is outside this task and outside the runtime clone. Do not
stage it, merge its files, expose its reviews, or modify manuscript claims here.

## Read before selecting a merge

1. `DJINN_RESUBMISSION_MASTER_PLAN.md`: current opening authority, §14.41, latest
   status, and §14.58 (R9-AK). Prefer current decisions to old stop/go summaries.
2. `REPRODUCING.md`, `docs/H100_ENVIRONMENT.md`, and the publication handoff for
   source-import provenance, environment, and clean-checkout constraints.
3. `OSDI_Evaluation/resubmission_replay/RESULTS_R9AK_20260910.md`, its
   `R9AK_CUSTODY_20260910.json`, and the retirement work order and service/reader
   handoffs under `campaign_readiness/retirement/`.
4. The supplied H100 branch's own final handoff, change log, tests, qualification,
   profile, results, limitations, and evidence locations. Search its tree rather
   than assuming these names exist locally. Previously reported documents were
   `OSDI_Evaluation/resubmission_replay/REVIEW_H100_DESIGN_PANEL_20260910.md`
   and `RESULTS_H100_PROFILE_20260910.md`; the final implementation may supersede
   their proposal. Read changed source and tests, not only the agent summary.

The accepted architectural direction remains shared-model, private-state, and
execution lifetimes separated from client residency. This merge supports the
original evaluation families; it does not require a new application search or
claim that prefix reuse is unique to Djinn. Eligibility was owner-confirmed.
Research-prototype scope is acceptable when explicit and exercised faithfully.

## Known local work to preserve

| Commit | Role |
|---|---|
| `0502763` | Recorded actual switching/retained-forward pilots and evidence custody. |
| `744fcf1` | Bounded immutable-weight retirement contrast, runtime guards, image ownership, acquisition and reader. |
| `49b1172` | Completed R9-AK results and custody record. |

R9-AK changes include `djinn/backend/runtime/weight_hooks.py`,
`djinn/server/model_cache_v23.py`, `djinn/server/ring_buffer_model_cache.py`,
and `OSDI_Evaluation/resubmission_replay/campaign_readiness/retirement/`.

Both modes retain the same authoritative pinned host parameter images. The
candidate omits only unnecessary immutable-weight D2H copy-back. Preserve
auxiliary-state copying, alias/layout checks, quiescence, completion fences,
detachment, failure poisoning, and cleanup. No production-default or arbitrary
wire-selectable policy change was selected. Host-image ownership release alone
is not proof that all host storage was physically freed.

The six-role A40 pilot passed the recorded correctness/lifecycle gates. Paired
response sums improved by about 14.9–15.8% against equal-allocation copy-back,
but full measured episodes improved only about 5.1–5.3%. This is not a native
baseline victory, universal memory saving, H100 result, or publication statistic.
The result record is authoritative for exact endpoints and source identity.

## H100 work: verify delivered scope, do not assume it

The shared review identified large post-execution result-delivery costs and
proposed, in order: disabled-accounting digest guards, bounded outer framing,
an intermediate decoder view retaining final owning storage, and potentially
owned segmented delivery/direct reception. It also called for efficient pinned
output materialization in both retained and recompute baselines.

Determine which steps actually landed. Label each completed, tested only,
proposed, superseded, or blocked. A review commit such as reported `b1a4088`
does not identify a final implementation. Reported profile spans are affected
intervals, not additive predicted savings. Old H100 source/profile observations
must not be relabeled as measurements of the merged tree.

## Integration sequence

### 1. Establish source and evidence custody

- Inspect status, current HEAD, remotes, branch tips, and merge bases. Resolve the
  supplied H100 branch and the latest submission branch after fetching only the
  required refs from the verified repository. Record exact parent SHAs.
- Inventory uncommitted work separately. Preserve it; do not stash, reset, clean,
  force-push, or overwrite the active worktree to make a merge convenient.
- Obtain H100 executed-source identity, qualification configuration, model/input
  identity, independent references, test commands, failed captures, and final
  reductions. Raw evidence is generally outside Git. Verify supplied manifests
  and artifact availability separately from source availability.
- Absolute paths in old custody records remain historical. Map them to available
  storage without silently editing the original receipts. Missing artifacts are
  a specific evidence gap, not permission to invent acceptance.

### 2. Review the combined change before applying it

Compare each branch with the actual merge base. List semantic overlaps, including
changes in callers or observer assumptions even when Git reports no conflict.
Pay particular attention to execution/result boundaries, backing ownership,
CUDA streams, close/error paths, resource accounting, baseline endpoints, and
master-plan status. Do not resolve a whole-file conflict with “ours” or “theirs.”

Use an isolated integration branch/worktree from the appropriate current
submission ancestry, retaining the A40 commits above and any newer legitimate
work. Select merge versus targeted cherry-picks from the inspected history;
do not duplicate equivalent patches. Preserve completed historical records and
append a new integration status rather than rewriting old accepted sources.

Parallelize bounded read-only reviews if helpful: transport/protocol contracts,
GPU/lifetime integration, and experimental reader/baseline fairness. One main
agent owns merge decisions and overlapping edits. Review roles are agent analyses,
not consultation with external experts. Do not run overlapping GPU jobs.

### 3. CPU correctness gates before GPU use

Select focused tests from actual changed modules and both branches. Avoid a full
repository suite as the first step. Preserve complete logs and compare any new
failures by identity and failure signature, not total failure counts. Isolation
passes do not prove an order-dependent regression is pre-existing.

Where the delivered implementation touches these behaviors, require:

- Exact protocol compatibility, or an explicit version/negotiation contract.
  Fragmented reads, short writes, EOF, malformed lengths/geometry, unsupported
  dtypes, allocation refusal, and partial-frame failures must be covered.
- Disabled accounting does no digest construction. Enabled accounting preserves
  logical identity and counts. Hashing separately length-prefixed segments must
  not silently replace the prior single-logical-frame digest.
- A partial send advances a byte cursor; it never resends an accepted prefix.
  The old scatter/gather helper was reported unsafe under short writes. Verify
  whether it was repaired, bypassed, or remains unused; do not adopt it blindly.
- Completed CPU data and stable backing survive transmission. `drain()` is
  backpressure progress, not universal storage-release or client-receipt proof.
  Preserve tensor slices/offsets, BF16 bits, noncontiguous normalization, and
  independent mutable outputs across repeated responses.
- One transport owner per socket. Do not mix raw reads with a StreamReader that
  may already have prefetched data. On partial-response failure, abort rather
  than append an error frame or automatically replay a state mutation.
- Cancellation/disconnect quiesces outstanding work before freeing/reusing
  backing. Resource reservations release exactly once. Slow readers retain
  bounded output resources, not unnecessarily the GPU execution lock.
- R9-AK image authority, auxiliary updates, tied-weight bindings, incomplete
  guard installation, poisoning, and quiescent retirement remain correct.

Use large-body CPU/loopback tests where needed; tiny mocks cannot establish
250-MiB response allocation/backpressure behavior. Keep them within declared
host-memory/time limits. Do not broaden this into an unrelated transport rewrite.

### 4. Freeze the combined candidate and qualify it

Freeze exact combined runtime, harness, reader, and configuration identities
after CPU acceptance. Follow the repository's commit/source-freeze workflow;
do not attach an old branch's admission receipt to new code. Any later relevant
edit requires renewed source acceptance and proportionate requalification.

First run the smallest real-path qualification that exercises the combined
behavior. Then obtain the required full five-cut actual-13B acceptance before
claiming that endpoint is qualified; a two-cut diagnostic is not a substitute.
Use fresh same-hardware independent references and complete client outputs,
retained originals/identity-after, ownership, lifecycle, and cleanup gates.
For switching, explicitly select the retirement mode and allocation policy;
do not silently enable the candidate globally.

Observers must recognize each implementation's actual event sequence. A reader
that assumed one combined write or a disabled digest needs an explicit versioned
replacement, not optional gates that accept missing evidence. Preserve old
captures and readers. Mutation-test rejection of wrong/omitted outputs, missing
events, early completion, and source mismatch in the affected gates.

Before any GPU run, inspect current users, free memory, processes, ports, locks,
environment, and ownership. An old assertion that a machine is idle is not a
reservation. Never terminate unrelated work. Use local A40 for uncontended A40
timings; na1 may help with bounded correctness work only if resources are safely
available and other users remain unaffected. Apparently inactive memory owners
still consume capacity and can resume. H100 performance requires an appropriately
controlled H100 run, not extrapolation from either A40.

### 5. Select a bounded comparative measurement, not a sweep

Only after qualification, freeze repetitions, warmup, order, endpoints, resource
rules, timeout/abort criteria, and source identities. Start with a small paired,
counterbalanced comparison if the scientific question needs timing; full
publication repetitions remain a separate planned stage. Keep heavy profiling
separate and account for observer overhead where it can affect the conclusion.

Give retained and recompute baselines equally competent output materialization.
Compare allocation, pinning, pooling, pre-touch, and transfer completion under
the same inclusion rules. A win against an old pageable baseline does not
establish the optimized frontier. Retain complete-output and output-independence
requirements; do not replace a tensor endpoint with a lazy handle to improve time.

Report client completion, executor completion, setup and teardown separately,
with CPU/RSS/device/output-buffer accounting as applicable. Do not combine the
A40 retirement percentage with an H100 delivery percentage to predict a total
win. A merged correctness PASS does not establish comparative performance.

## Deliverables and stopping boundaries

Create a dated integration report under `OSDI_Evaluation/resubmission_replay/`
and update the current master-plan status with:

1. Exact parents, merge base, resulting source identity, files changed, conflict
   resolutions, and which remote-agent proposals actually landed.
2. Focused tests and negative controls, failures, qualification coverage, and
   source-bound evidence/custody locations. Mark unevaluated items explicitly.
3. Baseline/source/configuration pairing and bounded performance results, if run;
   otherwise identify the precise next measurement without implying a result.
4. Remaining cloud/original-model cells, publication repetitions, and paper
   reconciliation needed. Do not reopen the thesis or claim submission readiness
   merely because integration passes.
5. Commit and remote status separately, plus a fresh-checkout import/test check
   for any proposed release. Do not claim pushed until the exact remote ref is
   verified. Follow the owner's publication authority; never force-push or
   overwrite the H100 agent's branch. A local integration branch is the safe
   intermediate, not permission to publish unreviewed code.

Stop and report a concrete blocker if branch/evidence is unavailable, ownership
conflicts cannot be resolved, required semantics diverge, or safe hardware
resources are unavailable. Continue useful CPU/source review where possible.
Do not keep rerunning to obtain green checks or favorable timing. Preserve failed
captures and do not spend on a cloud campaign to discover basic contract defects.

## Opening prompt

> Read `docs/H100_INTEGRATION_HANDOFF_20260910.md` and follow it. The H100 branch
> is **[OWNER SUPPLIES BRANCH]** on **[REMOTE, normally origin]**. First verify
> source/evidence status and review both lines. Integrate in an isolated branch,
> preserving local R9-AK work and H100 ownership/result contracts. Run focused CPU
> checks before fresh combined-source qualification. Do not touch the paper repo
> or reuse old acceptance receipts for changed sources. Report exact merged,
> qualified, and published status separately.
