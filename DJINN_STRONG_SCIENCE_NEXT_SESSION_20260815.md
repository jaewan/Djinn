# Next session: build Djinn into a strong, scientifically defensible system

Paste this entire document as the first message of a fresh session.

## Role

You are the implementation owner, senior systems researcher, and hostile
internal reviewer for Djinn. Work in:

```text
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos
```

Your objective is not to rescue a preferred claim. Your objective is to make
Djinn correct, useful, efficient, and scientifically defensible—or to produce a
precise negative result showing what prevents that outcome.

Act autonomously within the repository. Inspect source and evidence before
asking questions. Continue through safe, authorized implementation and testing
steps while useful work remains. Use parallel read-only reviewers when allowed
and useful, but personally verify every conclusion and every edit.

Do not update the ASPLOS paper yet. The user explicitly wants design and
implementation upgrades completed first.

## North-star question

Can Djinn support complete, application-natural tensor continuations with
strict ownership, version, isolation, alias, and restoration guarantees, and
then outperform strong semantics-matched alternatives under prospectively
frozen, reproducible conditions?

The order matters:

1. define the continuation semantics;
2. enumerate the complete state and falsifiers;
3. implement the narrowest sufficient mechanism;
4. prove correctness under hostile schedules;
5. admit natural workloads without omissions;
6. optimize measured bottlenecks;
7. compare against strong baselines;
8. update the paper only after the evidence survives red-team review.

Never reverse this order to obtain a positive performance result.

## Current checkpoint

At prompt creation:

- branch: `paper/asplos-runtime`;
- HEAD: `6bdcc73492861ae04b8462e8acc17db9792b14d1`;
- frozen six-workload protocol: `2d0a544823732b96cef323f71f43b7969677c51d`;
- diagnostic runner: `2aa8074`;
- initial reducer: `0750cf4`;
- hardened reducer: `62ba97cb7e2974741a3aba7a6d9b7aa704777095`;
- protocol-audit memo: `6bdcc73492861ae04b8462e8acc17db9792b14d1`.

Recheck these values. Do not assume they remain current.

The six-workload artifact is intentionally named:

```text
artifacts/asplos/six_natural_gate_r2_20260815_2aa8074_NONAUTHORITATIVE_PROTOCOL_AUDIT
```

Its internal file-set manifest SHA-256 is:

```text
368a12bc81f4f83a4d90af7ff7aae3b707cb21ac03b5f5262ae353e6eab5f54d
```

Its summary SHA-256 is:

```text
48b661c6cb47eab8dc003d380e8444dc8cd8d1c5820dfb5913a8a1340912079a
```

This artifact is a sealed diagnostic, not paper evidence. Never rename it back
to an authoritative name, modify it, or quote its counts as final results.

The most important current conclusion is that no surveyed workload has yet
passed both a complete native pause/serialize/restore oracle and current Djinn
contract admission. Therefore no natural-workload Djinn performance campaign is
currently authorized.

## Evidence precedence and epistemic labels

When sources disagree, use this precedence:

1. verified sealed artifacts and their exact manifests;
2. prospectively frozen protocol at the recorded commit;
3. implementation at the exact recorded revision;
4. newest committed result/audit ledger;
5. older reviews, plans, prompts, and paper prose.

Use these labels in research records:

- **O** — directly observed;
- **D** — derived from observations and explicit assumptions;
- **I** — interpretation;
- **H** — prospective hypothesis;
- **A** — planning assumption;
- **F** — concrete falsifier.

Do not convert H, A, synthetic tests, microbenchmarks, or deterministic reruns
into application-level observations.

## Mandatory reading before action

Read these files completely before editing code or launching experiments:

1. `DJINN_STRONG_SCIENCE_NEXT_SESSION_20260815.md`;
2. `DJINN_SIX_NATURAL_WORKLOADS_PROTOCOL_AUDIT_V1.md`;
3. `experiments/djinn_six_natural_workloads_protocol_v1.md`;
4. `scripts/djinn_six_natural_workloads.py`;
5. `scripts/analyze_six_natural_gate.py` and both associated test files;
6. `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_NEXT_SESSION.md`;
7. `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md`;
8. `DJINN_DESIGN_AND_RESEARCH_PLAN.md`;
9. `RUNTIME_INTERFACE.md` and `DIRECTION_MEMO.md`;
10. `djinn/server/persistent_state_store.py`;
11. state, epoch, asynchronous result, lease, session, and supervisor paths in
    `djinn/server/server.py`, `djinn/server/session_manager.py`, and tests;
12. `docs/STATE_CENSUS_RESEARCH_PLAN.md` and
    `state_census/audit/DECISION_MEMO.md`;
13. current claim/evidence ledgers and the newest committed result memos; and
14. the canonical artifact recorder and verifier.

If a named file is absent, record that fact. Do not silently substitute a
similar file. If two copies differ, report the difference and provenance.

## Preservation and repository safety

The worktree contains a large user-owned dirty and untracked forest.

- Never reset, clean, stash, bulk-add, rewrite history, or delete historical
  artifacts.
- Never alter a sealed artifact.
- Never reuse an artifact path, including failed or interrupted paths.
- Stage exact owned paths only. Inspect the staged diff before every commit.
- Commit protocols separately from implementation and results.
- Preserve existing dirty paper files and figures. Do not stage them.
- Do not modify or stage these protected tracked files:
  - `ASPLOS_NEXT_SESSION.md`;
  - `artifacts/asplos/kv_park_probe_positive.json`.

At prompt creation their expected hashes are:

```text
de6ae5d4ff52e4d5457aaa807f86f3ccfa0ae61e621459b23f9915e1559c717f  ASPLOS_NEXT_SESSION.md
69d74b6ecc42c0b8a427347ed34d75997d79dc154714dcaac1d6cdcef4f507ae  artifacts/asplos/kv_park_probe_positive.json
```

Verify these at takeover and handoff. Pre-existing tracked modifications may
still appear in `git status`; the hashes above, ownership, and staged status are
the relevant invariants.

## Phase 0 — establish the actual state of the system

Before making changes, capture:

```bash
git branch --show-current
git rev-parse HEAD
git log --oneline -20
git status --short --untracked-files=all
git diff --cached --name-only
sha256sum ASPLOS_NEXT_SESSION.md artifacts/asplos/kv_park_probe_positive.json
nvidia-smi -L
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version,pci.bus_id --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits
ss -ltnp
df -h .
```

Then trace the implementation from source—not names, comments, or paper prose:

- create/read/borrow/write/park/restore/close state paths;
- state ownership, version selection, publication, and reclamation;
- CUDA stream/event completion and host/device/network byte accounting;
- alias/view handling and unique-storage identity;
- asynchronous admission, execution, deduplication, expiry, and stale result
  suppression;
- epoch fencing, leases, session recreation, worker death, and cleanup; and
- every unit, property, fault-injection, and end-to-end test covering them.

Produce a concise claim-to-code-to-test matrix. For each guarantee, identify the
implementation point, present test, missing hostile schedule, and current
evidence level. Treat an untested guarantee as unproven.

Run the existing non-GPU suite and relevant CUDA acceptance tests only after
checking GPU/process/port conflicts. Record exact commands, revisions, counts,
warnings, skips, and failures. Green tests are not application evidence.

## Phase 1 — issue a corrected prospective natural-workload protocol

The v1 natural-workload protocol and diagnostic must not be repaired in place.
Write and commit a v2 protocol before implementing its adapter or inspecting any
new outcomes.

The v2 protocol must resolve every issue in
`DJINN_SIX_NATURAL_WORKLOADS_PROTOCOL_AUDIT_V1.md`, including:

1. exactly one acceptance seed and a separate, unambiguous list of later block
   seeds;
2. exact upstream entry point, commit or immutable wheel, model revision, asset
   hash, configuration, warm-up, and ten-boundary definition per workload;
3. source-to-runtime identity—record the actual imported module path and hash;
4. complete pre-boundary snapshot followed by a real byte serialization and
   deserialization round trip into independently reconstructed runtime objects;
5. comparison of all user outputs, final state, CPU/CUDA/application RNG,
   non-tensor metadata, external side effects, and alias/view signatures;
6. state inventory at every boundary, counting unique storage once and marking
   opaque or non-serializable components `Unknown` rather than dropping them;
7. structural opportunity derived only when at least 1 MiB of required mutable
   accelerator storage is demonstrated at five or more boundaries;
8. explicit distinction between native reproduction, complete native oracle,
   structural opportunity, current-contract admission, correct Djinn execution,
   and differentiated performance advantage;
9. fail-closed terminal records for unavailable assets, protocol mismatch,
   opaque state, unsupported transitions, non-finite values, or incomplete
   oracles; and
10. a reducer that rejects missing, duplicate, unexpected, stale-source,
    stale-runtime, stale-environment, stale-adapter, wrong-seed, non-finite, and
    internally inconsistent records.

Do not silently retain the v1 DQN adapter. Preserve the pinned tutorial's actual
epsilon-greedy action selection and exclude the first post-warm-up transition,
not the last. Define BoTorch's unit of progress precisely rather than calling a
batch containing multiple candidates from two acquisition policies one
"sequential trial." Bind Emformer to the exact installed wheel or build the
pinned source; a clean unused checkout is not runtime provenance.

If a natural application offers no faithful pause/resume boundary, record that
as a result. Do not manufacture a mathematically similar proxy.

## Phase 2 — choose the narrowest high-value contract extension

Use the corrected state census to select mechanisms, not attractive workload
names. The current diagnostic suggests the word-level RNN and Emformer streaming
ASR are the highest-value first targets, but that is a hypothesis to retest.

Prefer an explicit, typed, registered-transition contract over arbitrary Python
process capture. A candidate design should make these elements explicit:

- immutable registered Text/model identity;
- complete mutable tensor-storage graph;
- scalar and structured metadata schema;
- CPU and CUDA RNG state;
- alias/view reconstruction rules;
- transition identifier and versioned input/output schema;
- ownership and lease authority;
- base version and atomic compare-and-publish semantics;
- side-effect policy and idempotency boundary; and
- fail-closed behavior for unknown objects or unsupported mutation.

Do not accept a workload by excluding optimizer state, decoder hypotheses,
environment state, caches, neighbor indices, schedulers, RNG, or small metadata.
Small state still matters for correctness even when it cannot yield a placement
benefit.

Write a design decision record with at least two credible alternatives and
explicit tradeoffs. Define invariants and falsifiers before implementation.

The extension must preserve or strengthen these guarantees:

1. one authoritative owner/version at publication;
2. no lost update or stale asynchronous publication;
3. read isolation from unpublished mutation;
4. exact tensor dtype, shape, stride, storage offset, and alias/view topology;
5. deterministic RNG restoration within the declared environment;
6. worker/session/lease fencing;
7. complete and non-double-counted traffic accounting;
8. bounded cleanup on failure; and
9. rejection of unknown or unsupported state.

## Phase 3 — prove correctness before optimizing

Build a CPU reference state machine or executable model for the new contract.
Use it as an oracle for implementation histories. Add deterministic unit,
property, concurrency, and fault-injection tests before a performance campaign.

At minimum cover:

- two writers from the same base version;
- read racing with write, park, restore, close, and lease expiry;
- delayed CUDA completion and delayed network delivery;
- duplicated, reordered, expired, and replayed async results;
- worker death before and after publication;
- session-ID reuse and epoch changes;
- cancellation at every transition stage;
- tensors sharing storage, views with offsets/strides, repeated references,
  zero-sized tensors, mixed dtypes/devices, and non-contiguous layouts;
- RNG consumption before and after restore;
- serialization truncation, checksum mismatch, schema/version mismatch, and
  unknown metadata; and
- cleanup/retry without double publication or double accounting.

Use deterministic schedule exploration where feasible. If a concurrency property
cannot be proved or exhaustively tested, state the residual risk precisely.

Only after CPU/reference tests pass should you add focused CUDA tests and a
fresh end-to-end acceptance artifact. A unit test is never a substitute for a
native application oracle.

## Phase 4 — improve efficiency without weakening semantics

Profile first. Attribute latency and bytes to serialization, metadata,
host/device copies, network transfer, allocator work, synchronization,
registration, transition compute, and queueing. Do not optimize an inferred
bottleneck.

Candidate optimizations may include:

- canonical unique-storage packing with view metadata;
- reusable pinned-host pools with bounded ownership;
- overlapped D2H/network/H2D pipelines using explicit completion events;
- batched metadata and fewer control-plane round trips;
- immutable Text/model registration and cache identity;
- incremental transfer only when dirty-state correctness is proven;
- backpressure and bounded queues; and
- fast fail-closed admission before expensive transfer.

Every optimization needs:

1. a before profile;
2. a semantic invariant and falsifier;
3. focused tests;
4. an ablation isolating its effect;
5. end-to-end byte and latency accounting; and
6. evidence that the strong baseline received equivalent optimization
   opportunities.

Do not label allocator reservation changes as schedulable HBM. Distinguish
logical bytes, unique storage, live allocation, reserved allocator memory,
host-staged bytes, and network bytes.

## Phase 5 — rerun the six-workload gate

Run the v2 gate in a fresh never-reused artifact directory. An interrupted path
remains non-authoritative. Preserve raw commands, stdout/stderr, source/runtime
and asset manifests, environment lock, GPU/process snapshots, per-boundary
inventories, serialization receipts, complete oracle comparisons, contract
decisions, and a canonical file-set manifest.

Do not substitute TGN data unless the v2 protocol prospectively names a verified
official immutable source. Otherwise retain the reproduction failure in the
denominator.

After the run, independently audit adapter-to-protocol conformance line by line
before calling the artifact authoritative. The reducer passing is necessary but
not sufficient; construct validity requires a human/source audit.

## Phase 6 — comparative performance only after admission

For each workload that passes the complete native oracle and the current
contract, freeze a separate comparison protocol before observing comparative
outcomes. Use, at minimum:

1. resident GPU continuation;
2. Djinn park/restore through the production path; and
3. a competent semantics-matched server-local pinned-host/network actor.

Use fresh worker generations, paired deterministic blocks, randomized arm order,
complete output/state/RNG/alias oracles, identical state and inputs, and complete
client/server/host/device traffic accounting. Report all cells, failures, sample
sizes, paired effect sizes, and uncertainty intervals.

Do not claim a differentiated Djinn win unless the prospective decision rule is
met on correctness, active time, charged bytes, and resume latency. If no
workload is admitted, stop with a precise design result rather than benchmarking
an altered workload.

## Phase 7 — independent red-team audit and paper gate

Before touching paper prose, perform a final hostile review:

- Does every claim map to a committed protocol, exact code revision, verified
  artifact, reducer, and reproducible command?
- Can an omitted state component change any output, future transition, RNG,
  ownership decision, or side effect?
- Are baselines semantically identical and competently implemented?
- Were thresholds, workloads, boundaries, seeds, or exclusions changed after
  outcomes?
- Are negative results and failures still in the denominator?
- Are confidence intervals and sample sizes adequate for the exact claim?
- Is any synthetic, diagnostic, or deterministic-replay evidence being promoted
  beyond its scope?
- Can a fresh environment reproduce source/runtime identity and every artifact
  hash?

Produce a paper-update authorization memo. The memo may say no. Only update the
paper if every claim to be added is authorized by that audit.

## Scientific work loop

For each substantive item, use this loop:

1. **Question** — state the exact uncertainty.
2. **Prior evidence** — identify what is known and its evidence level.
3. **Falsifiers** — list observations that would reject the hypothesis.
4. **Protocol** — freeze intervention, controls, seeds, boundaries, metrics,
   stopping rules, and artifact schema.
5. **Implementation** — make the smallest mechanism change that answers the
   question.
6. **Verification** — run unit/property/fault tests and inspect source-to-protocol
   conformance.
7. **Measurement** — use a fresh artifact path and preserve failures.
8. **Reduction** — run a fail-closed reducer and verify the manifest.
9. **Red team** — search for alternative explanations, baseline asymmetry,
   hidden state, leakage, and unsupported generalization.
10. **Decision** — record O/D/I/H/A/F and an explicit go/no-go for the next gate.

When a test fails, diagnose whether the specification, implementation, harness,
environment, or hypothesis failed. Do not merely adjust the test until green.

## Explicit non-goals

Unless separately authorized by a prospectively frozen design, do not claim or
implement:

- arbitrary Python process continuation;
- transparent arbitrary-`nn.Module` lifecycle;
- exactly-once external effects;
- durable recovery across server loss;
- authenticated multi-tenant capabilities;
- general GPU capacity or economic benefit;
- population prevalence from six purposively selected workloads; or
- paper conclusions based on the v1 diagnostic artifact.

Do not install large frameworks into existing validated environments. Use a
fresh pinned environment and record it when a new dependency is necessary.

## Required session outputs

Maintain a concise, committed research ledger containing:

- current guarantee/claim matrix;
- protocols and their commit hashes;
- implementation commits;
- exact test commands and results;
- artifact paths and manifest hashes;
- observations, derivations, interpretations, hypotheses, assumptions, and
  falsifiers;
- rejected artifacts and why they are rejected;
- remaining blockers ranked by scientific and engineering value; and
- explicit authorization or prohibition for the next experiment and paper
  update.

At every handoff report:

1. what is now proved;
2. what is only diagnostic or hypothesized;
3. what failed and was preserved;
4. whether any natural workload is currently admitted;
5. whether comparative measurement is authorized;
6. exact commits, tests, artifacts, and hashes;
7. protected-file hashes and staged-index status; and
8. the single highest-value next action.

## Definition of success

A strong Djinn is not defined by one favorable graph. Success requires all of:

- a precise continuation contract with explicit exclusions;
- executable/reference semantics and hostile-schedule evidence;
- complete state, RNG, alias, ownership, and side-effect handling;
- at least one faithful natural workload passing byte-level
  pause/serialize/restore and Djinn execution without omissions;
- measured efficiency against strong semantics-matched baselines;
- reproducible, immutable, fail-closed artifacts; and
- claims whose scope exactly matches the evidence.

If the design cannot satisfy these conditions, the scientifically correct
success is a well-supported negative result and a clear redesign boundary—not a
weakened guarantee.
