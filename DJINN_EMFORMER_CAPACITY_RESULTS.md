# Emformer capacity — results

Date: 2026-08-16. Protocol: `experiments/djinn_emformer_capacity_v1.md`, frozen
before the measurement. Artifact:
`artifacts/asplos/emformer_capacity_20260816_737d9f8`.

## Verdict: VALUE CASE DEAD

**Capacity `N* = 6` streams. Memory in use at capacity: 356 MiB = 0.78% of the
device.** The frozen rule declares the value case dead below 5%. This is **six
times below** that line.

| N | median round (ms) | SLO | reserved MiB | % device |
|---|---|---|---|---|
| 1 | 34.5 | OK | 328 | 0.72% |
| 4 | 97.9 | OK | 344 | 0.76% |
| **6** | **148.9** | **OK** | **356** | **0.78%** |
| 8 | 213.0 | MISS | 366 | 0.80% |
| 16 | 393.7 | MISS | 412 | 0.91% |
| 32 | 791.4 | MISS | 500 | 1.10% |

Memory scales at **~5.3 MiB per stream** — exactly the continuation size — while
round time scales at ~25 ms per stream. **Compute exhausts the SLO at 6 streams;
memory would not exhaust the card until roughly 8 400.** A factor of ~1 400.

Even at 32 streams, five times past the SLO ceiling, the GPU holds 500 MiB: 1.1%
of the card. There is no operating point on this device where reclaiming Emformer
continuation state admits additional SLO-qualified work, because memory is never
the constraint that binds.

**This kills the memory-reclamation argument for this workload** — the argument
every transport experiment in this project has implicitly served. No transport
speed changes it, including zero.

## The prediction, and where it was wrong

Predicted `N* = 4` and ~314 MiB. Measured `N* = 6` and 356 MiB.

The memory prediction was close and the per-stream scaling matched exactly. `N*`
was low because I derived it from a 36.4 ms compute figure measured **with
autograd enabled**; under `inference_mode` a boundary is 34.5 ms and 11% more
streams fit.

## The finding that came out of the discrepancy

The first sweep, run the way every prior measurement in this project has run,
reported 1410 MiB at capacity — 4.5× the prediction, and per-stream memory of
~206 MiB against a continuation of 5.21 MiB. A 40× gap between what a stream
holds and what the contract carries would have been alarming, so I chased it.

**It is a retained autograd graph. The workload is being run without
`no_grad`.**

| rounds | grad enabled | `no_grad` / `inference_mode` |
|---|---|---|
| 10 | 79.5 MiB | — |
| 30 | 205.9 MiB | **5.2 MiB** |
| 60 | 401.7 MiB | **5.3 MiB** |

Per-stream memory grows **~6.6 MiB per boundary, without bound**, purely as
autograd graph, on a decoder that is in `.eval()` and whose outputs do not
require grad. Under `no_grad` it is **flat at 5.2 MiB at any session length**.

Three consequences:

1. **`charged_bytes` was right all along.** The continuation's 5.21 MiB is
   exactly the true persistent state. The 40× gap was in the workload, not the
   contract, and F10 passing was the clue — a continuation that omitted 200 MiB
   of live state could not have restored byte-identically for 16 boundaries.
2. **This *is* the unbounded growth I retracted, in a different place.** I was
   right to retract the claim that the *continuation* grows without bound. There
   is genuine unbounded growth per session — 6.6 MiB/boundary, 40× larger than
   the figure I retracted — and it is an artifact of how the workload is invoked,
   not a property of the contract.
3. **Every prior measurement in this project ran this way**, including F10 and
   all five transport endpoint generations. Memory grew monotonically during each
   run. That is a plausible contributor to the endpoint noise and to the drift
   that v4's rejection rule was built to catch, and it should be checked before
   the next endpoint qualification.

Both sweeps are sealed. The grad-enabled one is retained deliberately, because it
is what the rest of this project measured.

## Recommendation

**Run the decoder under `torch.inference_mode()` in the gate and the endpoint.**
It is 11% faster, removes an unbounded memory leak, and makes per-stream state
match what the contract says it is. It changes F10 timings, so it needs its own
frozen protocol and a re-run rather than an edit in place — the sealed v3 gate
digest is unaffected, since republishing re-reduces a sealed artifact.

## What this does not kill

Scope, unchanged from the protocol: single GPU, single process, one workload, no
network. Still open, each needing its own protocol and none testable here:

1. **Placement and migration** rather than reclamation — needs more than one GPU.
2. **A workload whose state genuinely is large**, i.e. LLM KV cache. Note the
   protected `kv_park_probe_positive.json` records `kv_max_session_bytes_mb =
   1.2`, so even that probe's "positive" is the mechanism firing, not a magnitude.
3. **Thousands of low-duty-cycle sessions** rather than six busy ones — a
   different deployment model that would need justifying as realistic first.

The contract work itself — alias-preserving, content-addressed, transactional
continuations, 0/6 admitted by the original StateProgram contract — is untouched
by this result. What is dead is the performance motivation for it on Emformer.
