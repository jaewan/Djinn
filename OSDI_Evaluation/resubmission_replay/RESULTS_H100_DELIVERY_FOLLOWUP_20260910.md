# Bounded CPU delivery follow-up: retain the qualified runtime

The prospectively specified CPU screen completed and its independent audit
accepted all 60 full outputs. **No candidate passed the two-pair >=5% complete
episode threshold.** Retain the qualified production runtime. No new H100
measurement, production optimization, baseline change or publication campaign
was launched by this follow-up.

This result explains part of the earlier optimistic response-cost model:
reducing internal sender copying was insufficient. In P, a roughly 52 ms receive
interval followed timed preparation of fresh destination pages. That preparation
cost remained inside the complete endpoint.

## Source, plan and implementation

- Topic branch: `h100-delivery-followup`, starting at
  `f1834ad5b56c7774e6d61b71a261fd327f3e39b4`.
- Initial prospective plan commit:
  `bbef9e4` ([plan](h100_delivery_followup/PLAN.md)). The final source also fixes
  exact tie priority and the external capture location before acquisition.
- Frozen experiment source: **`7939c2e298c8043dbda8db85eb82a27d3ea1c40d`**, clean
  detached worktree `/mnt/djinn-replay/worktrees/delivery-followup-candidate`.
- `djinn/` is byte-for-byte unchanged from the qualified runtime
  `c217de38e784db48319b715028b5bb059e4aa956`. The new package adds a diagnostic
  adapter and independent reader; the existing CPU harness has narrow context,
  source-identity and ownership-observation extension hooks. Its original A/B
  policy remains the default. Worker-local diagnostic patches restore between
  episodes and do not modify production source files.
- Three subagents worked in parallel on acquisition/testing, independent
  reduction, and systems/PyTorch mechanism review. All local jobs stopped before
  full-size measurement. The root reviewed integration, froze source, acquired
  the screen, ran the independent reader and checked the final analysis.

The [protocol](h100_delivery_followup/CPU_PROBE.md) fixes warmups B/S/M/P followed
by measured **B/S/M/P/P/M/S/B**, with two measured episodes per variant. Each
episode returns five complete independent FP32 CPU `[1,2048,32000]` tensors and
retains all five through a separate close acknowledgement. All final allocation
and page touching are timed. Persistence, exhaustive comparison and hashing
are outside timed endpoints; no next episode overlaps persistence/validation.

B uses the current 1 MiB chunk/high and 256 KiB low watermark. S uses
64/64/16 KiB; M uses 256/256/64 KiB. P uses B's sender plus sparse writable
touches at 4096-byte offsets and the last byte of each fresh destination.
The maximum sender queue remains high watermark plus one chunk plus nine bytes.
All variants use the existing segmented serializer, bounded sender and direct
owning receiver. The same persistent separate sender/client pair serves them.

## Complete delivery result

These are **CPU completed-result delivery episodes**, not Llama execution times.

| Variant | First episode ms | Second episode ms | Mean ms | Mean change from B |
|---|---:|---:|---:|---:|
| B: current | 617.804 | 616.508 | **617.156** | reference |
| S: 64 KiB queue policy | 626.104 | 628.503 | 627.304 | +1.64% |
| M: 256 KiB queue policy | 618.243 | 628.340 | 623.292 | +0.99% |
| P: timed page touch | 767.845 | 763.957 | 765.901 | +24.10% |

Every candidate failed both prospective paired improvement comparisons. S's
improvements were -1.344% / -1.946%, M's -0.071% / -1.919%, and P's
-24.286% / -23.917%. Positive improvement had to be at least 5% in each pair.
These two observations per variant are a bounded engineering screen, not
confidence intervals or evidence of statistically significant small differences.

## Where the time and copies went

Means across ten measured requests per variant, each delivering 250 MiB:

| Client interval, ms | B | S | M | P |
|---|---:|---:|---:|---:|
| Allocation, including page touch where selected | 0.154 | 0.176 | 0.159 | 99.750 |
| Receive into final storage | 121.954 | 123.943 | 123.114 | 52.156 |
| Request/header/close remainder | 0.783 | 0.830 | 0.869 | 0.769 |
| Body parser remainder | 0.086 | 0.089 | 0.090 | 0.088 |
| **Complete request** | **122.977** | **125.039** | **124.232** | **152.763** |

The body parser remainder is the existing body receive/parse timer minus
allocation and tensor receive, not an isolated publication span. These client
partitions sum; sender intervals overlap them and must not be added.

| Sender/receiver observation per request | B | S | M | P |
|---|---:|---:|---:|---:|
| Logical bytes staged by asyncio, MiB | 173.374 | 5.482 | 46.490 | 1.500 |
| Sender process CPU, ms | 61.345 | 72.471 | 56.862 | 53.309 |
| Client process CPU, ms | 122.533 | 124.593 | 123.749 | 151.835 |
| Client minor faults | 64,001 | 64,001 | 64,001 | 64,001 |
| Payload receive minor faults | 64,000 | 64,000 | 64,000 | 0 |
| Writes / drains | 258 / 260 | 4008 / 4010 | 1008 / 1010 | 258 / 260 |

The concrete local CPython 3.11 selector transport copies unsent suffixes into
its bytearray. S reduced those logical appended bytes **96.84%**, while its
complete episode did not improve. M reduced them 73.19% and reduced sender CPU,
also without an endpoint improvement. Remaining transport staging is therefore
not a demonstrated dominant serial bottleneck removable by these queue changes.
This does not show that copies are free or that a different transport cannot help.

P's separately instrumented touch phase took **99.576 ms**, nested inside the
99.750 ms production allocation interval. It moved 64,000 minor faults from
receipt into page touching; total request faults stayed at 64,001. Its nested
receive observation fell from B's 121.940 ms to 52.143 ms, but complete request
latency increased by **29.786 ms**. Touching changes extra stores, scheduling
and overlap with sending, so 99.576 ms is not an isolated demand-zero fault cost.
Minor faults count events, not time spent handling them.

B's client used 121.935 ms system CPU and 0.598 ms user CPU within a 122.977 ms
request; payload receipt averaged 0.4 voluntary and 0.1 involuntary context
switches. This supports substantial on-CPU kernel receive/page work, rather
than a large obvious scheduling delay. P's receipt averaged 60.1 voluntary
switches: moving page work also changed transport overlap. OS context switches
are not event-loop callback counts or exact socket wakeups.

The earlier thought experiment treated roughly 50 ms complete response handling
as an optimistic sensitivity case. This control demonstrates a roughly 52 ms
**receive subinterval**, but only after roughly 100 ms of timed memory work.
It does not demonstrate 50 ms complete handling. The prior H100 broad residual
of 146.754 ms per output remains a separate measurement; replacing it with this
CPU result is not a new H100 measurement. See the earlier
[projection reconciliation](ANALYSIS_H100_PROJECTION_RECONCILIATION_20260910.md).

[Standalone breakdown figure](/mnt/djinn-replay/runs/h100_delivery_followup_analysis_v1/breakdown.png)
is also available as SVG and PDF beside its exact analysis script and JSON.

## Validation, environment and limits

The independent reader checked the sealed source against explicit Git objects,
the recorded CPython implementation hashes, prospective variant/order/policy
restoration, pointer/lifetime records, phase/byte counters, resource admission,
sampled CPU quietness and owned-child cleanup. It independently reconstructed
and compared **all 3,932,160,000 FP32 values bitwise** across 60 full tensor files.
It also checked the entire 147-file capture seal. Acceptance does not permit
production adoption: `accepted=true`, `screen_qualified=false`, winner null.

Focused checks: 121 existing transport tests, 20 new/inherited CPU probe tests,
and 12 independent-reader tests passed. Reader cases include an exact 5% boundary,
a failing second pair despite a favorable mean, deterministic tie selection,
and complete tiny-tensor checks rejecting signed-zero and final-element bit
corruption. Clean-checkout smoke verified 15 entrypoints and 169 source imports
without initializing CUDA. The full suite was not run.
Exact test commands and log locations are recorded in
`verification_commands.json` in the preparation directory. The reader's 12-test
result was returned through the agent tool and preserved as an explicit receipt;
its raw console output was not saved as a separate filesystem log.

Environment: Python 3.11.16, torch 2.8.0+cu128, torchvision 0.23.0+cu128,
Transformers 4.44.2, NumPy 2.4.6, tokenizers 0.19.1, safetensors 0.8.0 and
psutil 7.2.2. Actual resolved package inventory is in `environment.json` in the
capture. Workers hide CUDA and use one math/inter-op thread. No installation
or dependency change was needed. Plotting uses the separate analysis environment.

Host: Xeon Platinum 8481C, 26 logical CPUs / 13 presented cores, one NUMA node,
approximately 230 GiB RAM, no swap, 4096-byte base pages; THP policy `madvise`.
Read-only preflight found idle H100 80GB HBM3, UUID
`GPU-5bc75ea5-1684-b170-75cc-24e62f75f293`, driver 580.178.04, MIG disabled.
GPU state was not changed and no GPU experiment was acquired. Full host and
disk observations are saved in the preparation receipt.

Sender/client sampled peak RSS were 807,825,408 / 1,873,559,552 bytes, below the
4 GiB per-worker limit. Both exited zero and were reaped without termination or
kill. No sampled competing CPU job crossed the refusal threshold. This is
sampled evidence, not scheduler or memory-bandwidth exclusivity. Acquisition
retains the 900-second controller sequence deadline and per-operation limits;
finite-output sealing occurs afterward, outside the timed episodes.

All final CPU storage stays fresh and independent. The deterministic synthetic
fixture hash is
`eb2df14bfe22eda8c5d5d662f6810774e9aa9c5a6b6c51703cc50350c4357d2c`.
No checkpoint was loaded for this screen. The previously qualified H100 Llama
revision `5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1` and input identity
`5eac3dc92a466fda2db16b59fe6c568ca7eaef6f9125b2b5b55c7ffac5282f56`
remain the identities of the earlier actual-model experiment, not this CPU fixture.

Instrumentation costs grow with write count, so S/M's failure can conservatively
mask a small uninstrumented gain. Chunk and watermarks change together. The
immutable synthetic source does not reproduce every cache/placement property of
fresh H100-produced logits. These limits prevent a universal transport-optimality
claim; they do not justify adopting an unproven production change.

## Commands and evidence

From the frozen worktree, acquisition used:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 /mnt/djinn-replay/venv/bin/python -B -m \
 OSDI_Evaluation.resubmission_replay.h100_delivery_followup.cpu_probe run --full-size \
 --out /home/jaewan/djinn-delivery-evidence/h100_delivery_followup_cpu_v1
```

Independent reduction followed completion, with a 600-second external timeout:

```sh
timeout --signal=TERM --kill-after=5s 600s env \
 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 /mnt/djinn-replay/venv/bin/python -B -m \
 OSDI_Evaluation.resubmission_replay.h100_delivery_followup.audit \
 --capture /home/jaewan/djinn-delivery-evidence/h100_delivery_followup_cpu_v1 \
 --out /mnt/djinn-replay/runs/h100_delivery_followup_cpu_audit_v1 \
 --expected-head 7939c2e298c8043dbda8db85eb82a27d3ea1c40d
```

These occupied paths are records, not rerun destinations.

| Evidence | Location / manifest SHA256 |
|---|---|
| Full capture | `/home/jaewan/djinn-delivery-evidence/h100_delivery_followup_cpu_v1` |
| Capture manifest | `878b5b24abcef34da647eb5757ea06f140a366473666ccd6d7d2aaa2c75318ee` |
| Independent audit | `/mnt/djinn-replay/runs/h100_delivery_followup_cpu_audit_v1` |
| Audit manifest | `9606de02f04ced753817476f3552220937fcbba4e3e0c375426c35092b3cbca5` |
| Preflight, smoke and test/acquisition logs | `/mnt/djinn-replay/runs/h100_delivery_followup_preparation_v1` |
| Derived data, script and figure | `/mnt/djinn-replay/runs/h100_delivery_followup_analysis_v1` |
| Independent systems interpretation | `/mnt/djinn-replay/runs/h100_delivery_followup_review_v1` |

The earlier clean exploratory H100 cut-39 result remains Djinn **1.221 s**,
retained worker **1.101 s**, full recomputation **1.663 s**. This CPU follow-up
does not replace those timings. Its advance gate failed, so no further H100
optimization command or campaign command follows from this screen. Preserve
the qualified runtime and existing evidence; further allocator/transport
redesign remains an untested separate hypothesis.
