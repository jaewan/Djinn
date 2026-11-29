# Public capacity readiness — 2026-09-10

## Established

The source-bound public adapter preserves actual returned final-step logits,
not a second forward. TinyLlama P48/G4 passes all 28 v2 reader checks against
the preserved independent native decode: IDs `[29889, 13, 1576, 21118]` and
all 32,000 final logits agree exactly. Worker parameters are FP16; returned
logits are FP32. Both pre-repair and repaired-runtime captures pass. These
are route qualifications, not performance repetitions.

The worker observed three resident and 22 streamed blocks, with 1,980,932,096
bytes of pinned streamed backing and an actual 536,870,912-byte ring. Ghost
client identity, checkpoint full rehash, pending boundary, successful close,
and process/GPU cleanup pass. The oracle rejects an actual-capture mutation
of a non-winning logit while IDs and argmax stay unchanged.

## First actual70B attempt: deadline defect, not capacity failure

`actual70b_g2_v1` ended after 926.34 seconds overall, without generation.
Registration timed out after 300.10 seconds despite a 2410-second configured
budget. The inherited owning-transport wrapper applied its 300-second default
inside the longer registration wait. The old error printed the configured
budget as if it were elapsed time.

No resource guard fired. Across 827 guard samples, owned RSS peaked at
90,743,324,672 bytes, available RAM stayed at or above 129,166,934,016 bytes,
and maximum global swap growth was zero. The external observer's worker peak
was 90,378,579,968 RSS bytes: 89,857,212,416 file-backed, 473,190,400 anonymous
and 48,177,152 shared. These samples are not exactly aligned with guard peaks.
An earlier `/proc` rollup snapshot shows predominantly private-clean pages;
it is preserved and labeled as a snapshot, not a peak. Do not infer an
anonymous leak, a host-capacity failure, or successful streaming from this run.

The loader completed; the subsequent synchronous cache-publication path calls
the full tensor-content digest before ring registration. Its code and the
stopped asyncio sampler place the growth in this stage; there is no sampled
Python stack trace. The external sampler continues independently and does not
change thresholds or signal processes. Cleanup left zero owned GPU contexts.

## Repair and qualification

Commit `a31a758` propagates an explicit finite positive registration deadline
through the transport wrapper, only for REGISTER_MODEL. Unspecified deadlines
and other operations retain the default. Invalid budgets fail before sending;
timeouts still cancel; the error reports elapsed and configured time separately.
No identity check or full digest was removed.

129 focused registration/owning-response CPU tests pass, including reproduction
of the lost override. The preceding capacity adapter/checkpoint/guard/layout
set has 40 passing CPU tests. This is not a full-repository test result.
The repaired TinyLlama capture passes the same 28 public/native checks.

## Second attempt: RSS guard refusal before generation

`actual70b_g2_v2` used the repaired source and unchanged work-order resource
and numerical conditions. The guard stopped it after 762.11 seconds overall:
owned RSS reached 120,426,921,984 bytes, exceeding 112 GiB. Available RAM was
129,380,982,784 bytes at that sample, and global swap growth was 46,612,480
bytes (below the 256 MiB limit; not attributable solely to this process).

The external observer's worker peak was 119,196,073,984 RSS bytes:
118,674,812,928 file-backed, 473,083,904 anonymous, and 48,177,152 shared.
The earlier rollup snapshot records 101,981,968 KiB private-clean pages and
512,492 KiB private-dirty pages, with zero reported swap or locked pages.
The snapshot is not exactly aligned to the abort. No ring-registration
completion, generation result, or actual streamed-backing measurement exists.

This demonstrates the configured RSS limit being reached while reading mapped
checkpoint state. It does **not** demonstrate physical host-memory exhaustion,
a pinned-backing allocation failure, or a 70B model correctness failure.
Anonymous/pinned requirements later in registration remain unmeasured. The
repaired 70B run stopped before 300 registration seconds elapsed, so propagation
of the longer deadline is established by CPU controls, not a completed long GPU
registration.

The original guard recorded one owned GPU context during teardown and remains
FAILED. Subsequent `ps` and `nvidia-smi` checks found no remaining acquisition
processes or GPU contexts, without another kill. The separate post-guard
observation does not convert the original cleanup gate to PASS.

No third attempt, limit widening or G50 run was made. Actual70B public
correctness and performance remain unqualified.

## Next decision

The immediate obstacle is the host-budget definition for setup, not a measured
decode bottleneck. Before another launch, specify whether the budget charges
all resident mapped pages or measures non-reclaimable demand/host pressure.
If retaining a strict total-RSS budget, setup must meet it or the resource
configuration must change explicitly. If revising the guard, keep raw RSS
visible, distinguish clean from dirty/pinned backing, refuse unknown accounting,
and retain available-memory/swap safeguards. Apply the definition consistently
to both arms; do not simply disable a limit or relabel this capture PASS.

Also qualify bounded process-tree/GPU teardown observation before another
guarded public launch. Before G50, freeze an end-to-end execution deadline:
ordinary EXECUTE_MODEL still has the 300-second wrapper/owning-receiver defaults.
The registration-only repair intentionally does not change those limits.

## Evidence and scope

Local evidence root: `artifacts/djinn70b_readiness_20260910/`.
Tiny captures: `tiny_public_v1`, `tiny_public_v2`, their `_guard` directories
and v2 comparison JSONs. Failed first 70B capture: `actual70b_g2_v1` plus its
`_guard` directory, including external `host_details.jsonl` and the labeled
`smaps_snapshot.txt`. Runtime/adapter source copies and manifests are inside
the captures. Native reference custody is recorded in `CUSTODY.json`.
All 1,235 copied-source digest entries across the four public captures were
verified; the repaired tiny and second70B captures have identical `djinn/`
runtime source hashes. This source check is not a successful70B execution gate.

These artifacts are local, not an independent backup; checkpoint weights are
not included. A40 qualification is not L4 evidence. The unchanged native G50
capture can supply a G2 prefix oracle, but a passing prefix would not qualify
the full G50 workload. The next milestone remains actual70B readiness, not a
new application hunt or restoration of historical speedup claims.
