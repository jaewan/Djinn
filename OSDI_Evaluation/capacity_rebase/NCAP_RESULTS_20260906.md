# N-CAP: qualified cost point, not a performance or application win

## Outcome

On this A40, the tested Djinn public-path configuration took **13.0–13.9% more
warm request time** than the selected FlexGen configuration across three
fresh-process pairs. The geometric-mean Djinn/FlexGen ratio is **1.133944**.
Both passed the independent output oracle and the declared resource checks.
This closes the bounded capacity-cost question; it does not establish C2,
useful C3 differentiation, or submission readiness.

The authoritative assembled capture is
`artifacts/resubmission/20260906_closure/capacity_campaign_final_r2/`.
Its seven prefix captures were verified and copied from the stopped earlier
campaign; only the last pair was run in that continuation. Recorded original
invocations, source copies, raw data and provenance remain intact. This was
not one uninterrupted campaign; the interruptions are disclosed below.

Reduction: `artifacts/resubmission/20260906_closure/capacity_campaign_reduction.json`.
The reducer checked capture inventories, identical arm source identities across
repeats, output IDs, sample counts, raw resource observations and the declared
selection rule. Twenty reducer tests discriminate the listed corruption and
missing-evidence cases; that is not a completeness proof.

## Matched work and declared controls

- `facebook/opt-30b`, revision
  `ceea0a90ac0f6fae7c2c34bcb40477438c152546`; fp16; batch one.
- The same 48 supplied, unpadded prompt IDs and eight greedy output tokens.
  No early stop, compression, CPU attention, or throughput/batching claim.
- Same A40; ceilings of 40 GiB whole-process GPU use and 112 GiB aggregate
  process host RSS. Cooperative machine locks, preflight and approximately
  one-second ownership/resource observations; CUDA allocator peaks also kept.
- Djinn: real worker and GPU-free ghost client over loopback; 34-GiB requested
  ring, 33.16 GiB actual, two exact-sized slots, VMU Text backing. This is a
  tested configuration, not a proof of the best possible Djinn policy.
- FlexGen 0.1.8: canonical `OptLM.generate`, overlapping separate attention/MLP
  layers, pinned CPU weights, GPU KV/activations. No library algorithm edits.
- Each fresh process passes a separate untimed oracle first: all eight IDs and
  the complete first-step logit vector match the independent offloaded HF
  reference exactly. Every timed call also checks all eight IDs. Converted
  baseline weights are checked against eight complete pinned source tensors,
  not every tensor in the checkpoint.
- Screen 50/60/66 nominal GPU percentages with three warm calls each. Select
  minimum median; freeze it before three five-warm-call process pairs ordered
  D/F, F/D, D/F. Screen observations are not reused as paired observations.

Screen medians: **10.666436 / 10.400792 / 8.697825 seconds**, selecting 66.

## Paired results

| Pair / order | Djinn public request median | FlexGen native API median | Djinn / FlexGen |
|---|---:|---:|---:|
| 1 / D then F | 9.819283 s | 8.689269 s | 1.130047 |
| 2 / F then D | 9.901180 s | 8.691733 s | 1.139149 |
| 3 / D then F | 9.851632 s | 8.697818 s | 1.132656 |

There are three process pairs, not fifteen independent experiments per arm.
Within-process variation remains in the data, including the second FlexGen
capture's initial 8.967/8.906-second calls. No significance claim is made by
dividing the effect by replicate spread; no service acceptability threshold
was invented after observing these results.

The intervals have distinct meanings:

| Observed interval (range of process medians) | Djinn | FlexGen |
|---|---:|---:|
| Public/native API request | 9.819–9.901 s | 8.689–8.698 s |
| Worker generation / sum of canonical step timers | 9.809–9.872 s | 8.684–8.694 s |
| First forward / first canonical step | 1.236–1.241 s | 1.085–1.092 s |
| Mean of seven decode steps, then median across calls | 1.225–1.233 s | 1.085–1.087 s |

Djinn's forward spans are CUDA events; FlexGen's are its canonical step timers.
Neither is client-visible TTFT. Djinn returns the complete generated response,
not a per-token response stream. Do not label request time divided by eight as
steady-state decode latency or subtract unrelated medians as an isolated RPC
measurement.

Djinn's explicit session close is after its timed execution response; FlexGen's
native API includes its own cleanup as implemented. Djinn also materializes its
existing result/metadata interface. These are matched numerical requests, not
identical APIs or an equal-semantics stateful service comparison. Setup and
oracle calls are outside warm timing and remain in the records.

## Placement and latency: measured correspondence, not causal isolation

| Measured quantity | Djinn | FlexGen 66/34 |
|---|---:|---:|
| Resident named weight bytes | 32,816,222,208 B (54.09%) | 36,006,555,648 B (59.35%) |
| Weight H2D bytes per pass | 27,853,557,760 B / 25.94065 GiB | 24,663,224,320 B / 22.96942 GiB |
| Largest sampled whole-process GPU use | 34.52734 GiB | 34.46875 GiB |
| Setup-inclusive peak sampled aggregate host RSS across pairs | 73.80–87.84 GiB | 37.80–39.10 GiB |
| Largest reported CUDA allocator reservation peak | 36,716,937,216 B | 36,654,022,656 B |

Percentages use the same named-weight ledger, including duplicated tied names;
they are not a unique-storage parameter census. The ghost client's parameter
count is explicitly a config estimate and is not used as this byte ledger.
Host RSS includes file/shared mappings and is not a unique physical-RAM census.
The setup-inclusive host peak must not be presented as warm live-state memory.
Sampling can miss sub-second peaks; neither acceptance ceiling is a proof of
resource boundedness on all workloads.

Djinn transfers **1.129356x** as many weight bytes per pass. Its ring reserves
2,466,623,488 bytes for staging and leaves 323,649,536 bytes unused in this
layout. FlexGen's percentage selector places whole tensors by cumulative
midpoints; its nominal 66% does **not** mean 66% of weight bytes are resident.
The earlier approximately 19.2-GiB baseline transfer estimate was incorrect.

Effective weight volume divided by complete request time is 20.96–21.13 GiB/s
for Djinn and 21.13–21.15 GiB/s for FlexGen. These are derived request-level
rates, not direct link-utilization measurements. The similar rates and measured
byte ratio are consistent with placement accounting for most of this latency
gap. They do not identify a universal fixed compute floor, prove physical peak
bandwidth, or demonstrate a faster Djinn DMA path. In particular, retain no
"80% link / 2.07-second asymptote" claim from a two-point fit.

## All interrupted attempts remain

- First OPT-30B qualification: exact oracle agreement but excluded for a foreign
  GPU PID during loading. A clean locked retry qualified before the screen.
- `capacity_campaign/`: port preflight failed before launching an arm.
- `capacity_campaign_r2/`: seven accepted captures, then port preflight failed
  before the last pair. The transient socket cause was not captured; do not
  assert an observed TIME_WAIT state.
- `capacity_campaign_final/`: preserved prefix, then a child `/proc/.../io`
  permission error stopped the controller during setup. Its owned processes
  were stopped; no warm third-pair call was collected.
- `capacity_campaign_final_r2/`: optional disk-counter availability was
  separated from required RSS/GPU checks; source-identical measured arms then
  completed the last pair. The controller records its changed source and the
  original declaration/source. There was no latency-based exclusion or reroll.

## Decision and reproduction

This replaces the old unpaired A40 ratios with a qualified descriptive result.
It is neither a comparison with historical A100 experiments nor validation of
withdrawn speedup claims. No "competitive" verdict follows without a stated
useful operation and acceptable cost. The bounded N-CAP engineering question is
closed; **do not fund another ring optimization merely to improve this ratio**.
The next research decision remains the justified C2 operation and useful C3
reuse comparison described in `C3_APPLICATION_VALUE_ASSESSMENT_20260906.md`.

Read-only reduction on this checkout:

```bash
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python \
  OSDI_Evaluation/capacity_rebase/capacity_campaign_reduce.py \
  artifacts/resubmission/20260906_closure/capacity_campaign_final_r2
```

Each capture retains its full invocation, source copies, model/reference pins,
oracle and raw observations. The closure backup receipt points to the
authoritative copy-only manifest under the owner's existing backup directory;
same-disk preservation is not independent replication.
