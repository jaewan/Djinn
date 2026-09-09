# R9-AB — qualified short switching comparison and execution-cost diagnosis

Authority: master plan §14.43. Date: 2026-09-09 UTC. HEAD remains `3d4e6b7`;
the dirty/untracked executed source is preserved per acquisition. No commits,
installs, original-manuscript edits, runtime changes or remote GPU runs.

## Outcome

The short three-model comparison now actually runs through the public service
and a capable pinned-host LRU worker. All 12 requests per arm deliver exactly
the independent native 50-token vector and complete final vocabulary logits
under the declared lossless FP16-value-to-FP32 storage normalization. The
independent saved-data reduction passes 31 grouped checks. Its sealed mutation
audit rejects all 42 specified corruptions and verifies unchanged original
captures. These are bounded observations and discrimination tests, not a proof
of all runtime behavior.

The acquired timings expose a roughly twofold resident-hit execution gap.
Zero observed model/buffer copies on those hits rules out the recorded
eviction/activation traffic as its explanation. Disabling the Python copy observer explains only a small
part; the subsequent execution-mode control is confounded by order variation.
Therefore the next work targets execution attribution before either
transfer optimization or a 200-request performance campaign. This is a step
toward the retained original evaluations, not a new C2/C3 contribution or a
publication-ready verdict.

## Work and resource contract

- A: `gpt2@607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- B: `gpt2-medium@6dcaa7a952f72f9298047fd5137cd6e4f05f41da`.
- C: `distilgpt2@2290a62682d06624634c1f46a6ad5be0f47f38aa`.
- Exact trace: A, C, A, B, B, C, A, A, C, B, C, C. This is a short diagnostic,
  not the original 200-request Zipf sample or original 7B-family roster.
- One unpadded 23-token input, eager FP16, batch 1, greedy G50, EOS observed
  without stopping. Independent HF `generate` reference repeats exactly twice
  for each model. All `[1,1,50257]` final-logit values are checked, not samples.
- Same 1-GiB **logical weight** ceiling, not equal total HBM. Existing Text
  cap is prospectively set to 1 GiB before allocation; actual Text/ring backing
  verifies. The baseline packs unique tied storage and keeps pinned immutable
  host backing. It may evict a device copy without D2H.
- All host models are prepared before timing; both device caches start empty.
  First forward/kernel use remains part of the trace: this is not an entirely
  warmed decode measurement. Setup and terminal retirement are separate.
- Observed 8-GiB per-worker process VmHWM acceptance gate, not an OS limit or
  worker-plus-client aggregate budget. Client memory is separately reported.
- Local A40 only. `na1` remained shared with nine foreign GPU processes at
  preflight and was not used. Local GPU arms ran sequentially with ongoing
  foreign-process checks and empty final GPU censuses. CPU exclusivity and
  fixed clocks were not established; guard records say `exclusive_host: false`.

## What was implemented and independently checked

Three agents divided the pinned-host baseline/native oracle, public acquisition
and systems/GPU/PyTorch review; main selected the prospective protocol, ran
the acquisitions and implemented the independent reduction. Reviews crossed
ownership boundaries and operated on saved raw data, not producer pass counts.

The new public driver uses actual GPU-free ghost clients, ordinary generation
and explicit quiescent retire/reactivate controls. No worker restart, disk
reload inside the trace, legacy switch coordinator, live-state discard or
streaming-exclusivity bypass supplies a hit. All three retained host model
objects keep their identities. Every active parameter lies inside its **own**
registration, neighboring intervals remain disjoint, auxiliary buffers are
on CUDA when active, and retired parameters/buffers are on the host.

The baseline owns real pinned unique storage, preserves tied/strided bindings,
executes the same G50 work, and actually closes its cache/output objects.
Weak-reference observations show no retained generation tensors after close.
Its immutable-host check executes before/after digests; those full host tensors
are not preserved, so that digest assertion is not independently recomputable
from the capture. Output reuse and full storage inventories are independently
checkable. This limitation is not relabeled as a stronger integrity proof.

The reducer independently reconstructs per-arm packed/contiguous byte-LRU,
checks all outputs, raw decoded wire responses, owners, close bytes and
timeline boundaries, derives physical storage accounting, verifies tensor-view
bounds and legal aliases, and checks source seals and guard identity.
Review found and closed acceptance holes for unrelated parameter overlap,
claimed versus observed first-fit offsets, repeated physical storage IDs,
missing inventories and wrong owners. These were reducer defects; no acquired
runtime output was found incorrect. The 42 mutations cover enumerated classes,
not every possible defect.

## Observed costs and the changed priority

One instrumented acquisition per arm. Baseline native-worker endpoint and
public wire endpoint are explicitly different; no statistical speedup or
universal cost-of-generality estimate is claimed.

| Twelve-request quantity | Pinned LRU | Djinn public |
|---|---:|---:|
| Hits / misses / evictions | 6 / 6 / 4 | 6 / 6 / 4 |
| Sum of response intervals | 3,760.672 ms | 7,595.706 ms |
| Sum of service-cycle intervals | 3,761.394 ms | 7,625.248 ms |
| Enclosing generation spans | 3,648.330 ms | 7,048.201 ms |
| Enclosing activation spans | 107.913 ms | 291.568 ms |
| Enclosing victim-retirement spans | 4.039 ms | 252.606 ms |
| Weight H2D | 2,244,702,208 B | 2,759,333,888 B |
| Victim weight D2H | 0 B | 1,371,230,720 B |
| Peak observed worker VmHWM | 3,289,411,584 B | 3,455,942,656 B |
| Peak CUDA allocated through trace | 1,026,497,536 B | 1,128,990,208 B |

Nested copy-issuance timers are not added to enclosing spans. Copy counts are
API payload observations, not hardware DMA counters. Full episode cost also
contains observers, source/artifact work and setup outside request intervals.
The detailed independent review records auxiliary bytes, reservation and
terminal retirement separately. The public client's VmHWM is 586,186,752 B.
The final Text slab remains allocated until process shutdown; retirement means
range reuse, not release of that slab to another process.

The transfer disadvantage predicted from the frozen geometry is observed, but
it is not the largest latency term. A's resident hits are 538–549 ms public
versus 271 ms baseline, B is 1,053 versus 527 ms, and C is 288–290 versus
141 ms. All have zero observed model/buffer copies. Most of the difference is
inside the worker executor, not the wire or lifecycle controls.

Code review also establishes that fully resident registrations install no
streaming forward hooks; empty activation directives install no intervention
hooks; full projection delegates to the production loop; both arms perform the
same first prefill and 49 decode forwards; and EOS observation is after G50.
Generic streaming-hook, padding, poor pointer-alignment or per-token-EOS-sync
explanations are not supported by this exercised path.

## Isolated controls

`20260909_r9ab_observer_v1`: one retained A model, an untimed warmup followed by
ON/OFF/OFF/ON copy-observer settings. The worker recomputes actual method
identities at control, boundary and execution points; an ACK alone is not the
intervention. All five native output comparisons pass; 53/53 checks qualify.

| Worker execution | First observation | Reverse-order observation |
|---|---:|---:|
| Observer ON | 515.925 ms | 511.183 ms |
| Observer OFF | 496.063 ms | 495.782 ms |

Removing tracing reduces these observed times slightly, not by a factor of
two. OFF copy measurements are explicitly **UNEVALUATED**, not zero. This
diagnostic does not change production code or establish a production speedup.

`20260909_r9ab_execution_mode_v1`: the same resident A model with the copy
observer OFF throughout, a no-grad warmup followed by no-grad / inference /
inference / no-grad. Actual thread-local flags are observed inside the
synchronous production generation function; the context does not surround an
`await`. All 148 parameter `requires_grad` flags remain true and unchanged.
All five outputs match the independent native IDs and complete final logits;
48/48 checks qualify. Actual resident bindings, close cleanup and guarded
process exit qualify too.

| Worker execution | First observation | Reverse-order observation |
|---|---:|---:|
| No-grad | 458.244 ms | 357.480 ms |
| Inference mode | 444.460 ms | 444.439 ms |

The approximately 22% no-grad change across the short sequence prevents a
causal mode conclusion. Do not select the faster last request as a fix, or
claim that inference mode has no effect in general. The fresh-session close
path works with inference tensors here; later cache mutation/restoration is
not qualified. Neither diagnostic changes production behavior. Independent
review re-derived both diagnostic verdicts and compared every output tensor.

## Final qualification and custody

The formal independent reduction is sealed in `20260909_r9ab_reduction_v1`:
31/31 grouped checks pass. Its copied guard logs, status and censuses preserve
the acquisition-monitoring evidence alongside input/source identities.
The separate `20260909_r9ab_mutations_v1` capture records all 42 specified
corruptions rejected, an accepted unchanged positive control, and unchanged
input seals. Mutation discrimination is not exhaustive correctness proof.

The first combined CPU qualification (`20260909_r9ab_cpu_final_v1`) stopped
at collection with two duplicate-test-module-name errors. The next attempt
(`20260909_r9ab_cpu_final_v2`) exposed a second launch-path defect: Python's
script directory shadowed an inherited bare `contract` import despite the
declared `PYTHONPATH`. A standalone `python -m pytest` control had not exercised
that script-entrypoint difference. Both failed captures stay sealed; neither
is a complete-suite PASS or an observed runtime test failure. The replacement
regression must execute the actual qualifier child, not just a similar pytest
command. The final gate below does so. This packet does not run the full
repository suite.

`20260909_r9ab_cpu_final_v3` qualifies **382 primary tests + 26 separately
reported subtests**, across 18 files, with no failures, skips, incomplete nodes
or collection errors. The actual-child regression additionally executes 113
nested nodes and 2 subtests; these are recorded separately and not added to the
primary totals. Its prepend-mode negative control reproduces the import
failure. Historical tests and GPU captures were not edited to get a PASS.
All 487 executable sources stay unchanged across this CPU gate; CUDA remains
hidden and uninitialized. JUnit has 382 testcase elements and 408 reported
tests, which includes subtest reports rather than 408 distinct primary nodes.

Final CPU manifest SHA256:
`bc3ae34d0e5c01882aa3c07a2044de9ee71fc2d283c5aff87c9ddcbe9a7bfd2a`.

All 287 runtime sources captured by the public acquisition still match current
files. The copy-only preservation operation uses the existing audited
`capacity_rebase/preserve_closure_packet.py`; its two focused preservation
tests pass separately and are not added to the qualification counts. All 11
R9-AB captures, including failed v1/v2, their guard sidecars, current packet
sources and final records belong to the closure set. The
[custody receipt](R9AB_CUSTODY_20260909.json) points to the authoritative manifest
under `/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/`, outside every
worktree. Check that manifest's status and file hashes; a receipt alone is not
a storage or scientific PASS. This protects against worktree cleanup, not
same-device failure. Originals remain in place; nothing is committed.

Reproduce the focused gate from the repository root with a **new** output
directory, using the pinned interpreter:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B \
  OSDI_Evaluation/resubmission_replay/switching_compare/qualify.py run \
  --out artifacts/resubmission/NEW-r9ab-cpu --timeout 600
```

This command is CPU-only and does not reacquire the GPU measurements. Each
acquisition's own invocation, source and guard records identify its actual
command; do not rerun against an existing output directory.

## Next bounded work, before the longer switching pilot

1. Compare the **plain independent decode body and production loop inside the
   same warmed worker**, on the same model bindings, inputs, stream and
   execution context. Preserve all outputs, actual forward counts, parameter
   flags and cleanup. For a no-grad baseline, use the undecorated
   `ordinary_greedy.__wrapped__` body; its decorated entry point otherwise
   re-enables inference mode and invalidates that control.
2. Profile one bounded qualified request in each loop: Python dispatch/factory
   calls, CPU launch gaps, actual CUDA kernels and synchronization. Worker
   imports wrap Torch factories; stream choice and residual service work are
   additional hypotheses, not established causes. CUDA-event elapsed time
   includes launch gaps and is not a sum of kernel durations. Record warmup,
   GPU clocks/utilization and available CPU-load observations; do not assume
   host exclusivity from an empty GPU-process list.
3. Optimize only an identified, correctness-preserving cost and requalify the
   public endpoint. Retaining immutable host backing and packing tied storage
   remain later transfer candidates, with their memory costs charged. Do not
   remove ownership guards or required lifecycle work to improve a timer.
4. Then run the declared bounded 200-request switching pilot. Keep the
   original capacity, common-endpoint white-box and forward-only overhead
   readiness tasks parallel where independent. Cloud model/hardware gates
   still require their actual checkpoint and resource qualification.

This is execution diagnosis, not an open-ended engineering prerequisite for
every original evaluation. If the next bounded control leaves an irreducible
cost, report it and proceed with a scoped comparison; do not demand a favorable
ratio before preserving or accepting an otherwise valid experiment.

## Scope for resubmission

Keep original switching, physical capacity, white-box and overhead evaluation
families, with current-build or historical-reproduction labels as appropriate.
Do not require another application hunt or restore withdrawn numbers. This
packet closes short public switching/comparator readiness; it does not replay
the original H100/L4 cells or establish a strong comparative C2/C3 benefit.
The scientifically appropriate improvement is a faithful, better-controlled
evaluation with a capable alternative, including unfavorable results.
