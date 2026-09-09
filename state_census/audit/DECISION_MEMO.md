# Djinn Classifier Mini-Audit: Claim Decision

Status: pre-workload decision, 2026-07-31

Frozen Djinn commit: `940acbcc0a9262f2adca8991c12f599fb8dbc563`

Study frame: mechanism-diversity screen, not prevalence estimation

## Decision

### General automatic lifecycle claim: REMOVE OR NARROW

At the frozen commit, no production decision point automatically maps arbitrary
rooted application storage to Text, Data, or Stack. The operation classifier is
wired for execution/materialization decisions, not storage lifecycle. The SRG
lifecycle helper is dormant, and the MetaSimulator lifecycle summary is
observability-only. Explicit encoder Data placement is a specialized API, not a
general classifier.

Therefore, a claim that Djinn currently provides transparent, general-purpose
automatic lifecycle classification is not an unmeasured success. It is not
implemented on the production path. No current-runtime Fdrop rate is reported.

### Wired Text registration: STOP AND FIX

A deterministic synthetic CPU probe exercises the real `ModelCacheV23` and
`TextSegment` registration path. Registering unequal state dictionaries under
distinct fingerprints but the same `model_id` makes the second model reuse the
first Text image. Its parameter and registered buffer are both overwritten by
the first model's values. The server has production callers that pass a
fingerprint and `model_id` separately, so the inconsistent cache keys are on a
wired path.

This is a registration-level counterexample, not a workload frequency estimate,
GPU experiment, cross-tenant experiment, or end-to-end wrong-output trial. It is
nevertheless sufficient to stop the current unconditional Text-sharing
correctness claim. The runtime must either key Text by content-authoritative
identity or reject a mismatched registration, and it must enforce the stated
read-only contract rather than relying on comments and writable `.data` aliases.

### Dormant lifecycle helper: PROSPECTIVE DEFECT ONLY

The optional enrichment/allocator helper is not enabled by a production caller.
Direct probing shows two distinct problems:

- `kv_cache_update` reports `persistent` when the lifecycle method is called,
  but the allocator compares the bound method object to a string and chooses
  Stack.
- `aten::cat` and an unknown custom operation take the heuristic's ephemeral
  default and also choose Stack.

These results justify fixing or deleting the dormant path before enabling it.
They are not pooled into current-runtime Fdrop and do not establish that a real
application transition was dropped.

### Fingerprint policy: RISK INPUT, NOT DIRECT Ftext

Two probes expose identity risks. Public-model-ID trust mode is value-blind when
weight verification is disabled and revision resolution yields `main`; the
probe uses a custom model labeled `gpt2`, not an authentic public checkpoint.
The same-object fingerprint cache also remains unchanged after parameter
mutation. These are wired identity-policy risks, but neither probe by itself
performs Text registration plus resumed execution. They are not counted as
direct Ftext observations.

## Implemented Contracts and Remaining Firewall Work

The reducer and evidence contracts now require the following before they can
emit a bounded green result from supplied records:

- Actual allocator/share actions are kept separate from dormant heuristics,
  explicit placement, and unrelated operation labels.
- Every derived case retains its source decision IDs. The final reducer rejects
  duplicate decisions and requires exact decision-to-storage, action, evidence,
  target-status, and frozen-commit agreement.
- A frozen boundary inventory reconciles the declared collector-rooted storages
  and raw runtime actions, including unmatched and opaque targets.
- Acquired-run manifests bind the selection manifest, application commit and
  tree, environment lock, asset manifest, adapter, classifier commit, oracle
  policy content, and suffix matrix by immutable revision or SHA-256 digest.
  Every reducer-consumed raw audit record and each derived `StorageAuditCase`
  carries the canonical digest of that complete audit manifest; persisted
  confusion summaries retain the canonical supplied-manifest digest set, while
  standalone coverage retains record-declared digests for downstream checking.
  Stale evidence cannot produce a complete boundary universe or bounded green
  result after rebinding any input.
- Liveness requires every frozen individual-drop matrix cell. Missing or invalid
  cells yield `Unknown`.
- Joint replay covers the complete wired predicted-drop set. It is derived from
  raw replay records, not a hand-authored aggregate verdict.
- Checkpoint-control replay must first match an uninterrupted native execution.
- Deep replay compares outputs, exported final state, RNG, side effects, and a
  replica-independent alias/view signature.
- Positive shareability requires unchanged full-storage observation across every
  consecutive frozen run interval, a frozen scope/key contract, and paired
  owner/peer replay of the complete runtime share group under a declared
  interleaving schedule.
- Infrastructure and measurement failures cannot establish required or
  nonshareable state.
- Fkeep is opportunity loss, not a correctness stop.

This is not yet an end-to-end experimental firewall. No workload runner exists.
`ReplayTrialRecord` validity, intervention completion, scope evidence, and the
past-only timing of classifier context are still supplied by adapters rather
than minted by one orchestrator from raw observations. `BoundaryInventory` is
not yet derived inside the reducer from serialized `TelemetryBatch` records, so
collector closure remains an input contract. The frozen probe guard covers the
listed decision-surface files but not a transitive environment or import graph.
The audit package is repository-local and is not part of the Djinn wheel.
Therefore, no future workload-level green result is publication-eligible until
one runner closes these three gaps and is tested on a clean exact checkout.

## Workload Status

The draft selection contains 15 applications across 13 declared source lineage
IDs, with seven primary deep attempts. All remain `unattempted` until
the source checkout, environment lock, assets, data order, native oracle, and at
least five natural boundaries are reproducible. The selection is not a random
sample and cannot support population prevalence or confidence-interval claims.

The strict selection loader rejects duplicate or unknown fields, recomputes
counts and deep/reserve membership, requires exact frozen scientific policies,
checks the exact GitHub tree/blob commit path, and freezes every selection entry
at `unattempted`. Acquisition outcomes require a separate append-only ledger.
The selection still lacks executable entrypoints, adapters, commands, roots,
and acquisition records; it is not an executable preregistration yet.

The primary deep-attempt set is recurrent language-model training, streaming
Emformer ASR, DDIM diffusion, CIFAR-10 training, DQN CartPole, TGN temporal
memory, and closed-loop BoTorch. Neural style transfer and TENT are substitutions
only for documented reproduction failures, never for unfavorable state results.

## Claim Freeze

1. Remove or explicitly scope any statement that Djinn already implements a
   general automatic Text/Data/Stack classifier.
2. Fix and regression-test Text identity consistency and write protection before
   retaining an unconditional transparent sharing claim.
3. Describe serverless GPU support as client packaging/deployment convenience,
   not as proof of transparent state correctness or general disaggregation.
4. Run deep adapters before claiming demonstrated correctness on the named
   non-KV mechanisms. This purposive screen cannot establish generality.
5. Report breadth results by declared lineage ID with an explicit ancestry
   caveat, and retain unknown/unsupported denominators. Do not turn the 15
   selected applications into `n=15` independent prevalence evidence.

## Reproduction

The source-digest tests compare both selected live imported files and `git show`
bytes from the attributed commit. Probe functions now refuse to run when those
live files differ. Because transitive imports and the environment are not yet
frozen, the following is a diagnostic guard, not hermetic reproduction:

```bash
.venv/bin/python -m pytest -q \
  tests/state_census/test_audit_decisions.py \
  tests/state_census/test_frozen_djinn_probes.py
```

The reducer contracts and strict workload-selection invariants are exercised by:

```bash
.venv/bin/python -m pytest -q tests/state_census
```

Publication artifacts must instead run from a clean detached checkout with a
frozen environment and archive raw probe/replay receipts plus all bound digests.
