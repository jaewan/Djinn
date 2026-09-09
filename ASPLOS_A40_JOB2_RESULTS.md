# ASPLOS A40 Job 2 operating-envelope result

Date: 2026-08-11 UTC

Campaign commit: `83d844b40dd5db2c2e7c4773f49e54a98f577954`

Runtime correctness commit: `c69033d`

Fleet classification commit: `081ef1a`

Prospective protocol: `experiments/asplos_a40_job2_protocol_v7.md`

Platform: one NVIDIA A40, UUID
`GPU-889f95d1-3f7d-a668-d9a9-8642015a3d22`, with 47,729,344,512
torch-visible bytes.

Model: `openai-community/gpt2-xl` revision
`15ea56dee5df4983c59b2538573817e1667135e2`, offline fp16.

## Verdict

Job 2 **passes for a deliberately narrowed supported envelope of 34 agents per
A40** under the frozen v7 workload and 120-second p95 turn SLO.

The prospective sustained campaign produced 20/20 clean trial units.  Each
trial used a fresh supervised worker generation, 34 CPU-only clients, and a
non-overlapping seed block.  Across all trials, 680 clients completed and all
7,480 output checkpoints matched the resident fp16 reference exactly.  There
were zero typed or untyped errors inside the supported envelope, output
divergences, topology failures, cleanup failures, crash signatures, generation
fences, or worker losses.  Every final session and parked-host count was zero.

The exact two-sided 95% Clopper--Pearson interval for the per-trial success
probability is `[0.8315665, 1.0]`.  This interval describes 20 independent
cohort trials, not pooled client requests.

N=34 is a supported operating point, not a claim that 34 is the physical
maximum.  The earlier single-trial 37-clean/38-reject edge did not reproduce:
two exact-commit N=38 runs were clean, including a replay of the formerly
rejecting seed block.  The capacity edge is schedule-sensitive and is therefore
not published as a deterministic boundary.  N=55 reproduced as a bounded
overload: all 55 clients received typed `RESOURCE_EXHAUSTED` with reason
`physical_hbm_reservation`, the worker survived, and cleanup returned to zero.

## Fixed workload

- 768-token initial prompt;
- three turns, each with four tool-result tokens and two one-token decodes;
- deterministic 2--4 second think time and five-second arrival window;
- 64 GiB host KV pool and 4,096 swapped-session cap;
- 678,509,056-byte resident-reference workspace reservation;
- all eleven output checkpoints checked for every client;
- one real KV session per client, plus the separately excluded anchor.

## Sustained trial distribution

| trial-level metric | minimum | median | maximum |
|---|---:|---:|---:|
| turn p95 (ms) | 3,070.3 | 3,578.7 | 4,301.7 |
| resume p95 (ms) | 684.7 | 971.0 | 1,280.1 |
| queue p95 (ms) | 3.0 | 23.6 | 25.0 |
| minimum free HBM (bytes) | 4,911,398,912 | 5,865,603,072 | 6,882,721,792 |
| peak CUDA allocated (bytes) | 35,236,347,392 | 35,236,347,392 | 35,236,347,392 |
| maximum parked host bytes | 6,419,865,600 | 6,688,972,800 | 7,394,918,400 |
| maximum concurrent swapped sessions | 26 | 28 | 30 |
| cohort wall time (s) | 41.2 | 42.7 | 44.9 |

All 20 top-level manifests were checked both for file-set equality and SHA-256
content equality.  The trials contain 680 unique seeds and 20 unique worker
generation UUIDs.

## Why the earlier Job 2 result was invalid

The retained v1 campaign at commit `4e14a18` remains negative evidence, not
publication evidence.  Its harness checked only client `c00`'s initial prefill,
created approximately 2N KV sessions through execution-based preregistration,
discarded typed overload metadata, and allowed restore OOMs before admission.
The v1 N=144 hard stop remains preserved.

The repaired sequence found and retained several additional failures:

1. v2's generated supervised launcher had a syntax error;
2. v3/v4 proved that all post-prefill continuations diverged;
3. a pinned N=1 diagnostic ruled out host parking as the cause;
4. a direct CPU KV round-trip was exact;
5. the v5 in-process HybridExecutor diagnostic localized the divergence;
6. HybridExecutor was silently trimming every cached multi-token suffix and its
   attention mask to one token; `c69033d` removed that semantic mutation;
7. one N=38 command mistakenly nested the recorder and deadlocked on its own
   lock; the interrupted outer artifact and inner `.inprogress` directory are
   retained and excluded.

The corrected N=1 run matched all eleven reference signatures.  The exact full
CPU suite at the campaign commit passed 642 tests with 21 skips; the semantic
runtime commit's full M0 gate passed all ten arms, including the unshortened
626.1-second parking oracle.

## Evidence

- Frozen protocol:
  `experiments/asplos_a40_job2_protocol_v7.md`
- Campaign CPU gate:
  `artifacts/asplos/a40_job2v7_campaign_cpu_acceptance_20260811_83d844b/`
- 680-seed resident reference:
  `artifacts/asplos/a40_job2v7_campaign_reference_n680_20260811_83d844b/`
- Sustained trials:
  `artifacts/asplos/a40_job2v7_sustained_n034_t{00..19}_seed*_83d844b/`
- Exact-commit clean N=38 observations:
  `artifacts/asplos/a40_job2v7_postbound_n038_seed2026082000_83d844b/` and
  `artifacts/asplos/a40_job2v7_postbound_n038_calibrationseed2026081099_83d844b/`
- Exact-commit N=55 bounded overload:
  `artifacts/asplos/a40_job2v7_overload_n055_seed2026081099_83d844b/`
- Runtime M0 gate:
  `artifacts/asplos/a40_job2v6_m0_gate_20260811_c69033d/`
- Corrected N=1 diagnostic:
  `artifacts/asplos/a40_job2v6_impldiag_pinned_n001_seed2026081099_c69033d/`
- Retained mistaken N=38 invocation:
  `artifacts/asplos/a40_job2v7_refine_n038_seed2026081099_081ef1a/` and
  `artifacts/asplos/.a40_job2v7_refine_n038_inner_invalid_DO_NOT_USE.inprogress.*`

Every valid top-level evidence directory is exclusive-created, sealed
read-only, and contains command logs, exact repository/model/environment/RNG
provenance, lock and host/GPU census, cleanup state, and `manifest.sha256`.
