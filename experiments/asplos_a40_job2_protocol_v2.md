# Prospective A40 Job 2 protocol v2

Status: implementation gate only; no operating envelope is declared.

This protocol supersedes v1 after its retained hard stop and red-team audit. It
does not reuse an A100 threshold or promote any v1 N value. A new campaign may
start only from a reviewed remediation commit that passes the full CPU suite and
fresh M0 CPU/GPU gates on this same A40.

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

## Prospective sequence

1. Resident reference and one-client full-path output/cleanup equivalence.
2. A fresh low-concurrency mechanics point chosen before viewing its result.
3. An adaptive monotone calibration ladder, one fresh worker per point, stopping
   at the first non-clean result. The next N is chosen by the frozen ladder rule,
   never by comparative baseline outcomes.
4. After a bounded typed rejection, choose a candidate supported point strictly
   inside the last clean interval and freeze it before sustained evaluation.
5. Run at least 20 independent sustained trials at that point with zero silent
   divergence, leaked resource, untyped failure, telemetry gap, or worker loss.
6. Run exactly one prospectively specified point beyond the frozen envelope to
   verify typed overload rather than process death, then stop.

Any invalid trial blocks publication claims until its cause is fixed and the
protocol is versioned again. Failed artifacts are retained and never replaced.
