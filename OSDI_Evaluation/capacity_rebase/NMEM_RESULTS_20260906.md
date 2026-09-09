# N-MEM: observed growth attributed and bounded in tested runs

## Outcome

Production stream reuse passed independent output qualification and showed a
stable pre-request allocation level on forced-streamed OPT-125m (64 warm calls)
and OPT-30B (8 warm calls), in fresh workers on the A40. The counterfactual
fresh-stream OPT-125m run used 32 native CUDA streams and plateaued after their
first uses. The observed extra live allocation was exactly 31 cuBLAS workspaces.

This closes the specific short-run growth concern on these configurations.
It does not prove a universal leak-free service, or qualify concurrent execution,
changing shapes/models, training, or other devices. No speedup is claimed.

## Captures and observations

All paths below are under `artifacts/resubmission/20260906_closure/`.
Each accepted capture has source copies, a pinned independent reference,
worker/client programs, raw lifecycle events, GPU ownership samples, replies,
manifest and SHA256 inventory. All three manifests report PASS without source
drift. The observer synchronizes at lifecycle boundaries: **diagnostic timings
must not be used as production latency measurements**.

| Capture | Real executor calls | Native compute streams | Pre-request live allocation after initial warmup | Largest observed reserved allocation |
|---|---:|---:|---:|---:|
| `mem125_reuse_r2` | 66 (forward oracle + cold + 64 warm) | 1 | 36,482,528,256 B, stable | 36,517,707,776 B |
| `mem125_fresh` | 66 | 32 | rises, then stable at 36,746,638,336 B | 37,362,860,032 B |
| `mem30b_reuse` | 10 (forward oracle + cold + 8 warm) | 1 | 36,482,528,256 B, stable | 36,716,937,216 B |

Large absolute allocations include the preallocated VMU arena, not just the
small model or its active state. Ring windows are 0.18 GiB for OPT-125m and
35,606,495,232 B (33.16 GiB actual) for OPT-30B, with two exact-sized slots.
Small-model selection explicitly uses `GENIE_VMU_RING_THRESHOLD=0.001`.

The actual ring observer recorded positive copy counts, fp16 allocations and
the requested layout. Every generated sequence and the forward's full
last-position logits matched the independent cached Accelerate reference
exactly. The OPT-30B run copied 27,853,557,760 weight bytes per pass, eight passes
per generation, on the real GPU-free-client public path.

All observed allocator retry and OOM counters remained zero. Each requested
session was absent from the worker KV-session map after close. There were two
idempotent close observations per executor call; they occur at different local
result lifetimes. Raw post-close allocation levels therefore alternate (e.g.,
the last generation result can still be referenced by a completing handler).
The stable comparison above uses the same **before-execute** phase across
requests, not a minimum cherry-picked from those alternating levels.

## Attribution

Fresh minus reused final live allocation:

    36,746,638,336 - 36,482,528,256 = 264,110,080 B
    31 * 8,519,680 = 264,110,080 B

The native stream IDs actually repeat; 32 are observed both in the first 32
executions and in the last 32. With one worker execution thread, the tail after
pool reuse is stable. These observations support the cuBLAS workspace attribution
for the measured increments, rather than merely matching a familiar byte size.

Pinned PyTorch 2.8 source explains why: ordinary stream construction draws from
a round-robin pool, and cuBLAS caches a workspace for each handle/native-stream
pair. It does **not** create an unbounded sequence of native streams from these
calls. [Stream implementation](https://raw.githubusercontent.com/pytorch/pytorch/v2.8.0/c10/cuda/CUDAStream.cpp),
[workspace implementation](https://raw.githubusercontent.com/pytorch/pytorch/v2.8.0/aten/src/ATen/cuda/CublasHandlePool.cpp).

The larger reserved-memory growth also plateaued in the small-model control.
Reserved bytes are not all live tensors; their prior linear prefix did not
justify an extrapolated OOM date. With reuse, the large model's reserved bytes
were stable after generation warmup. A different allocator, thread pattern or
shape distribution remains a separate qualification question.

The stream-reuse implementation was already supplied by the other coding agent.
This packet preserved it, corrected its overbroad explanatory comment, and
performed these independent lifecycle measurements. The counterfactual replaces
the executor's stream with a pool stream before each call while retaining the
current ordering rules; it is not a replay of historical HEAD.

## Failed attempt retained

`mem125_reuse` failed before streamed generation: the ring size had been set,
but the small model took the ordinary resident path. The streaming observer then
raised on the absent marker. The harness's generic generated-sequence assertion
reported the downstream error; this was not a demonstrated numerical mismatch.
The capture is preserved. `mem125_reuse_r2` explicitly forced the intended route
using an existing configuration knob, without changing runtime selection code.

## Decision

Permit bounded N-CAP on the corrected source. Do not claim the 8.5 MB/call issue
was an unbounded leak, project an OOM from peak reservations, claim a performance
benefit for stream reuse without timing it, or count this validity repair as the
paper's novel contribution.
