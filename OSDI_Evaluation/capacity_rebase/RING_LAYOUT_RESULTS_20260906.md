# Ring-layout optimization — 2026-09-06

Status: complete — two qualified fresh-process replicates per layout, with
reversed pair order. Candidate latency is 4.4–5.0% lower in this fixture.
This is a bounded implementation pilot, not a FlexGen comparison or paper claim.

## What changed

The executing path was traced from ModelCacheV23 through VMU tail reservation,
ring registration, block hooks, streamer events and the production decode loop.
The public GPU-free client and wire contract are unchanged. No V4 integration,
quantization, concurrent execution, new kernels, or larger memory budget.

1. `WeightRingBuffer` accepts `streaming_slots` (1..3) and `slot_sizing`
   (`legacy` / `exact`), also selectable with `DJINN_RING_STREAMING_SLOTS` and
   `DJINN_RING_SLOT_SIZING`. Defaults remain **three / legacy**. The experiment
   selects **two / exact**; exact means aligned maximum block payload.
   Alignment is budgeted before admitting resident blocks. A byte ledger
   distinguishes weights, staging and unused space; CPU registration no longer
   requires pinning through a CUDA runtime.
2. Pass bookkeeping starts at the actual model-forward boundary. A late OPT
   final norm used to look like a new pass because registration order differs
   from execution order. Prefetch now skips blocks already executed this pass.
3. Registry traversal retains duplicate parameter names. Resident weights with
   a streamed alias are rebound to cached resident views before execution.
   This preserves the shared Parameter object, adds no weight copy, and leaves
   untied resident parameters on their previous fast path.

Both performance arms include repairs 2 and 3. Their comparison isolates the
layout policy; it does not measure the speedup of either repair independently.

## Evidence that motivated the repairs

**Observed, pass boundary:** the first OPT capture copied 246662348800 weight
bytes for eight forwards, versus 236795854848 implied by its streamed payload.
The difference is one 1233311744-byte layer per forward. A CPU fixture reproduces
the late-norm reset; restoring the old reset rule makes its regression fail.

**Observed, aliases:** the first two/exact candidate passed the standalone
full-logit oracle but failed the next generation. Its output began with token
15 instead of reference token 21. Smaller staging admitted two more transformer
layers but displaced the output head, whose weight is tied to the resident
embedding. Streaming the head changed their shared Parameter binding. A later
prefetch could overwrite that slot before the embedding executed again.
A fixture with that slot-reuse geometry fails before the repair on CPU with
one, two and three slots. Disabling the resident-alias rebind reproduces it.
This was not accepted as numerical noise or as a faster result.

## Qualified comparison

A40; `facebook/opt-30b` at
`ceea0a90ac0f6fae7c2c34bcb40477438c152546`; worker-observed fp16;
48 nonperiodic prompt tokens, 8 generated tokens, batch one. Independent saved
Accelerate reference: `oracle_runs/opt30b/ref_20.json`, copied into every capture.
Exact full last-position logits checked before measurement; generated ids
checked on every call. Each process performs one excluded initial generation
and five warm calls. Registration happens in the earlier oracle call; the
excluded generation is **not** a cold-start/load measurement.

| Quantity | Three / legacy | Two / exact |
|---|---:|---:|
| Actual ring bytes | 35606495232 | 35606495232 |
| Resident weight bytes | 31070298112 | 32816222208 |
| Staging bytes | 4069928784 | 2466623488 |
| Actual copied bytes per eight-token request | 236795854848 | 222828462080 |
| Streamed payload per forward, GiB | 27.566666 | 25.940647 |
| First qualified replicate: median client request, ms | 10349.911 | 9891.238 |
| Second qualified replicate: median client request, ms | 10338.688 | 9820.425 |

Pairwise latency reductions: **4.4317%** and **5.0129%**. Copy-byte reduction:
**5.8985%**. Every worker-observed copy delta equals eight times its declared
streamed payload. Both arms have identical per-call peak-allocated and
peak-reserved byte sequences in all four captures. All four have identical
captured source-file hashes. No capacity advantage is inferred
from a ring-size label alone.

Every warm client observation, in milliseconds (none discarded):

- Candidate first: 9901.981, 9891.238, 9899.851, 9888.153, 9815.087.
- Control first: 10351.327, 10358.282, 10345.520, 10347.467, 10349.911.
- Control second: 10400.268, 10352.342, 10329.503, 10338.688, 10332.432.
- Candidate second: 9825.300, 9820.425, 9819.850, 9819.034, 9830.910.

Peak allocated bytes increase identically by 8519680 bytes per warm call in
both layouts; reserved peaks also grow identically. This short comparison does
not qualify long-running memory boundedness or establish the cause of that
growth. It does establish that the layout comparison did not buy the gain by
increasing those observed peaks.

CUDA forward spans and overall generation times are recorded separately from
client request time. The latter includes prefill, decode, response handling and
the common diagnostic wrapper. Bytes divided by request time are an effective
application rate, **not** an isolated DMA-bandwidth measurement.

## Captures and exclusions

All paths below are under `artifacts/resubmission/ring_layout_20260906/`.

| Capture | Standing |
|---|---|
| `legacy3_r1` | Excluded timing: another session launched FlexGen after preflight. Original data retained with qualification correction. |
| `legacy3_r2` | Interrupted during registration; no timing result. |
| `legacy3_r3` | Exact outputs and stable calls, but strict monitor flagged a timeout during teardown, after measurement. Retained with explanation; excluded from the qualified table. |
| `exact2_r1` | Failed generated-sequence oracle; retained as alias-bug evidence. |
| `exact2_r2` | Qualified candidate, first pair. |
| `legacy3_r4` | Qualified control, first pair. |
| `legacy3_r5` | Qualified control, reverse-order pair. |
| `exact2_r3` | Qualified candidate, reverse-order pair. |

A reverse-pair launch was refused before execution because recently closed
ports could not be rebound. Fresh ports were selected; no existing listener or
process was stopped. GPU monitoring samples process ownership approximately
once per second through the experiment and stops before context destruction.
Missing observations and unexpected PIDs invalidate a run; startup preflight
alone is not sufficient. Samples cannot exclude arbitrarily short unsampled jobs.

Each completed capture includes actual source files, tracked patch, Git status,
worker/client programs, reference, settings, logs, raw calls, byte counters,
device-memory observations and a SHA256 manifest. Starting HEAD is 3d4e6b7,
but the dirty/untracked source capture—not HEAD alone—identifies the build.
The reducer verifies hashes and rejects missing/incorrect outputs, failed close
calls, mismatched copies, invalid timings, source drift and GPU overlap.

## Verification and limits

- Final combined suite on the final runtime: **136 passed, 2 gated skips**.
  Includes CUDA slot reuse, late norm, tied mixed residency, backing,
  alignment, existing ring regressions, generation, EOS, KV residency and the
  reducer. This is the focused suite, not the full repository test suite.
- Thirteen mutated-capture cases are rejected by the reducer tests.
  Seven mutations were additionally applied in memory to the actual saved
  `exact2_r2` capture: wrong/empty generated ids, failed close, wrong copy count,
  wrong logits, missing worker call and a competing GPU PID. All were rejected.
- Runtime mutations tested: ignored slot count, ignored sizing, removed
  alignment, restored index-based reset, disabled resident-alias rebind.
  These establish discrimination for those cases, not completeness.
- New files pass the configured lint checks. Existing runtime lint findings
  (unused variables/imports) were not repaired as unrelated changes.

Inference: some observed cost is a placement-policy cost rather than a required
cost of the client interface. Hypothesis: finer placement or alias-aware packing
could save additional transfers; neither was implemented or measured here.

No claim of FlexGen parity, novel offloading, application capacity benefit,
performance on another model/GPU, mixed-dtype streamed packing, multi-model
oversubscribed residency, or concurrency follows. Two/exact remains opt-in.
The pre-existing edits and frozen evidence are preserved; nothing committed.

## Reproduce / use

Runtime opt-in, on the worker with ring streaming already enabled:

```bash
export DJINN_RING_STREAMING_SLOTS=2
export DJINN_RING_SLOT_SIZING=exact
```

The public pilot defaults to the same 34 GiB request and .8/.15/.05 VMU ratios
used above; its observed ring is 33.16 GiB because of the existing budget cap.
Use an unused output directory and free ports. It refuses a busy GPU.

```bash
../.venv-a40-py311/bin/python OSDI_Evaluation/capacity_rebase/ring_layout_pilot.py \
  --slots 2 --sizing exact --control-port 15998 --data-port 15999 \
  --reference OSDI_Evaluation/capacity_rebase/oracle_runs/opt30b/ref_20.json \
  --out artifacts/resubmission/ring_layout_followup_YYYYMMDDTHHMMSSZ
```

Strict read-only reduction (also verifies each capture's artifact hashes):

```bash
../.venv-a40-py311/bin/python OSDI_Evaluation/capacity_rebase/ring_layout_reduce.py \
  artifacts/resubmission/ring_layout_20260906/legacy3_r4 \
  artifacts/resubmission/ring_layout_20260906/exact2_r2 \
  artifacts/resubmission/ring_layout_20260906/legacy3_r5 \
  artifacts/resubmission/ring_layout_20260906/exact2_r3
```

The outcome is a qualified modest optimization and two repaired latent defects.
Keep the default policy unchanged pending review and broader workloads. Do not
turn this four-process pilot into a statistical generality claim or a new
FlexGen result. No further optimization branch was started.
