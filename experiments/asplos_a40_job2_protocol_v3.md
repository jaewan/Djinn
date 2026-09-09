# Prospective A40 Job 2 protocol v3

Status: implementation gate only; no operating envelope is declared.

This protocol supersedes v2 after its retained N=1 pre-execution artifact at
commit `6870746`. That artifact never started a worker or client: generated
supervisor source contained an unescaped newline and failed parsing. It is not a
capacity or correctness observation. V3 changes only launcher construction,
adds a compile oracle for the generated source, and retains every v2 scientific
mechanic below. No v1 or v2 concurrency point is promoted or reused.

## Frozen mechanics

- Generate a fresh resident fp16 reference on the A40 for every prospectively
  declared client seed. Record initial prefill, every tool-prefill, every decode,
  and finalization signature plus the measured A40 workspace high-water.
- Every client uses explicit `model.register()` before the start barrier. The
  barrier fails if registration creates any KV session above the anchor baseline.
- Every observed output from every client is compared exactly to its seed/step
  reference. Missing expected signatures, missing reports, and mismatches are
  failures. A typed boundary may have partial coverage, but every output produced
  before rejection must still match.
- One physical-HBM controller, inside the process-wide GPU guard, reserves the
  A40-reference phase workspace or exact restore bytes plus its recorded margin.
  There is no polling/retry safety path. Only a pre-launch
  `RESOURCE_EXHAUSTED` is a bounded capacity rejection; missing/corrupt state,
  timeout, telemetry loss, or generic exceptions invalidate the trial.
- Headline peak allocated/reserved and minimum-free HBM come from intrinsic
  allocation boundaries, not the 50 ms observational monitor. The monitor remains
  descriptive for state evolution.
- Client seed, RNG implementation, realized arrival delay, and every realized
  think time are retained. Model revision and every cached input file are hashed.
- Every session closes through acknowledged non-executing `CLOSE_SESSION`; close
  replay must be effect-free. Cohort success requires session, host-swap,
  persistent-state, activity, pending-execution, GPU-process, and port counts to
  return to their declared baselines.
- Each RPC has a deadline below the cohort deadline. Worker exit is detected by
  the CPU parent, all clients are reaped, the trial is crash-inclusive, and the
  arm hard-stops. Session survival across worker restart is not claimed.
- Artifacts are exclusive-created, complete-file-set SHA-256 verified, sealed
  read-only, and include exact source/environment/model/RNG/lock/performance facts.
  The host-performance and GPU locks are exclusive; cleanup census is captured
  while both are still held.
- The private child may report `worker_ready`, but the experiment barrier is
  published only after the stable public supervisor listener is bound. Generated
  launcher source must pass the checked-in compile oracle.

## Prospective sequence

1. Resident reference and one-client full-path output/cleanup equivalence.
2. A fresh low-concurrency mechanics point chosen before viewing its result.
3. An adaptive monotone Fibonacci calibration ladder, one fresh worker per point,
   stopping at the first non-clean result: N=1, 2, 3, 5, 8, 13, 21, 34, 55.
4. After a bounded typed rejection, choose a candidate supported point strictly
   inside the last clean interval and freeze it before sustained evaluation.
5. Run at least 20 independent sustained trials at that point with zero silent
   divergence, leaked resource, untyped failure, telemetry gap, or worker loss.
6. Run exactly one prospectively specified point beyond the frozen envelope to
   verify typed overload rather than process death, then stop.

Any invalid trial blocks publication claims until its cause is fixed and the
protocol is versioned again. Failed artifacts are retained and never replaced.
