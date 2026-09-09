# Prospective A40 Job 6 evidence protocol v1

Status: frozen before new Job 6 comparative measurements on 2026-08-11 UTC.
Old A100 trials, crash-filtered campaigns, and their thresholds are excluded.

## Fixed platform and correctness rule

All GPU runs use the one A40 under the canonical locks, a fresh supervised
worker, offline model snapshots, sealed exclusive artifacts, and the current
runtime commit.  A crash, missing oracle, non-finite value, cleanup failure, or
untyped overload fails its complete trial.  Output checks cover every declared
checkpoint.  Report both individual trials and all failures; never select only
successful runs.

## 1. CPU-only client footprint and cold start

- Model: `openai-community/gpt2-xl` revision
  `15ea56dee5df4983c59b2538573817e1667135e2`.
- Footprint primary outcome: unique-inode logical bytes under site-packages in
  the restored CPU-client environment, divided into the corresponding bytes in
  the CUDA server environment.  This is an offline installed-footprint result,
  not a wheel-download estimate.
- Isolation: CPU torch build, zero visible CUDA devices, and zero imported
  `djinn.server` modules are mandatory.
- Cold-start trial unit: one new CPU-only process joining one idle warm resident
  session and completing one real finalized forward.
- Repetitions: 20 sequential fresh processes in one fresh-worker experiment.
- Primary outcome: process-entry-to-first-completed-forward latency; report all
  20 values plus median and interpolated p95.
- Absolute SLO: every trial completes in 120 seconds; all 20 must pass.
- The one-time anchor registration is context, not a matched baseline or a
  claimed GPU-worker cold-start comparison.

## 2, 3, and 5. Existing corrected evidence

Application equivalence/integration burden is the frozen Job 5 matrix.
Explicit-state parking/restoration and cleanup are the corrected Job 1/4 gates
and Job 5 state application.  The sustained trace trial is the frozen Job 2 v7
campaign at the conservative supported envelope N=34.  These artifacts are not
rerun merely to generate more favorable samples.

## 4. Resident-fraction phase diagram

- Same model and revision as section 1.
- Fixed input shape, batch, continuation schedule, and exact resident-reference
  output hashes.
- Prospective resident fractions: 100%, 75%, 50%, 25%, and 0% of model bytes,
  implemented only through a verified mechanism on the execution path.
- Trial unit: fresh worker, warm-up excluded, then 30 measured forwards.
- Repetitions: five fresh workers per fraction with seed block beginning
  2026083000.
- Primary outcome: successful forwards per second subject to exact output and a
  120-second per-forward SLO; report median and bootstrap 95% CI over worker
  trials.  Secondary outcomes are p50/p95 latency and measured bytes moved.
- If the runtime cannot enforce or measure a requested fraction, mark the cell
  unsupported.  Do not substitute a memory estimate or relabel another policy.

## 6. Strong baselines

Compare only paths that can execute the same declared application and oracle:
fully resident local PyTorch, explicit application-managed CPU offload/re-upload,
Djinn explicit parking, and a reactive policy if its code is verified to control
the measured path.  Application RPC is reported as unsupported when it cannot
address the tensor-level operation; it is not assigned synthetic latency.
Use five fresh-worker repetitions, identical inputs and seeds, exact outputs,
and the same SLO.  Djinn's Discard simulation must not be called InferCept.

## 7. Causal ablation

An ablation is admissible only when tracing proves the toggled mechanism changes
the measured execution.  Fixed candidates are explicit phase-directed parking,
lazy output materialization, and worker-resident Text reuse.  Each uses five
fresh-worker paired trials with identical seed/input blocks.  Inactive Stack or
automatic-lifecycle machinery is labeled inactive and receives no performance
bar.  Primary outcome and confidence procedure match the parent experiment.
