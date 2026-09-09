# Independent R9-AC capture review — 2026-09-09

Capture: `artifacts/resubmission/20260909_r9ac_attribution_v1/`.
This review reads the saved evidence only; it changes neither the capture nor
the executed sources. No new GPU execution or runtime optimization is reported.

## Outcome

The independent ordinary decode body reproduces the approximately 500-ms cost
inside the same Djinn worker. Rewriting the production generation loop is not
supported as the remedy for the earlier approximately twofold native-worker gap.
The common forward path is the remaining location, not a proven specific cause.

Independent re-reduction passes **102/102** checks. All eight actual G50 token
vectors and complete `[1,1,50257]` logits equal the sealed native reference after
lossless FP16-value normalization. The 787-file capture and 231-file native seals
verify. The 33 sampled GPU censuses contain no foreign process; the guard exits
zero after 34.682 s, with an empty final census. GPU exclusivity does not establish
host exclusivity. This inspection kept CUDA hidden and uninitialized.

## Unprofiled observations only

| Endpoint (ms) | Production P | Independent ordinary B |
|---|---:|---:|
| Client complete response | 504.278 / 499.947 | 508.044 / 502.219 |
| Worker execution | 498.500 / 494.887 | 501.749 / 496.497 |
| Loop including return contract | 495.239 / 492.028 | 498.257 / 493.138 |
| Body | 495.132 / 491.934 | 497.942 / 492.841 |
| Separate return adapter | Included in body | 0.202 / 0.187 |

This is P/B/B/P after warming each once, not a statistical equivalence claim.
The bodies execute exactly 50 observed forwards on unchanged model bindings,
the same stream and no-grad context; parameter flags remain unchanged. Forward
calls account for 486.1–492.1 ms per measured request. Median individual decode
forward spans are 9.65–9.73 ms in both bodies. The surrounding worker and response
increments are small in this packet; subtracting independently measured older
native arms would not yield a causal RPC tax.

## Profiles: useful localization, not extra performance samples

The two profiled requests follow every timing request. Their cProfile elapsed
self totals are 851.3 ms (P) and 608.0 ms (B), despite nearly identical unprofiled
timings. Do not use that profiled difference as a loop-performance result.

Both profiles contain 2,400 `torch.addmm`, 1,200 `torch.matmul`, 1,250 layer-norm,
600 attention and 600 activation calls. The production loop's own Python self
time is 3.01 ms, versus 2.36 ms for the ordinary loop. Large cumulative times
under these functions include their nested forwards and are not loop overhead.
Factory wrappers are genuinely present (1,252 / 1,251 calls); their own self
times are 6.16 / 4.77 ms, while interception-predicate self times are 9.06 / 6.21
ms. Wrapper cumulative time includes actual Torch work and cannot be called
removable dispatch cost. These profiles do not explain a factor of two by the
factory wrapper alone.

### Device-event labeling defect found during this review

`device_events.json` includes a CUDA-tagged **`gpu_user_annotation`** named
`r9ac_selected_generation_body`. It spans the whole profiled GPU timeline;
it is not a kernel or DMA operation. The collector's kernels/DMA-only wording
is therefore too broad. Summing or unioning that file unfiltered would falsely
erase all launch gaps. The original artifact is preserved, not rewritten.

Filtering the authoritative Chrome traces by `kernel`, `gpu_memcpy` and
`gpu_memset` gives:

| Profiled trace quantity | P | B |
|---|---:|---:|
| Actual kernel events | 15,946 | 15,944 |
| Summed kernel durations | 59.343 ms | 59.353 ms |
| Memcpy/memset events | 589 | 589 |
| Union of kernel/DMA intervals | 59.626 ms | 59.635 ms |
| First activity to last completion | 844.768 ms | 606.733 ms |
| Uncovered time inside that span | 785.142 ms | 547.098 ms |

These are profiled timelines on stream 21. They strongly localize this observed
execution to CPU submission/dispatch gaps rather than sustained GPU kernel work,
but profiling changes those gaps. Neither busy fractions nor the profiled gap
can be transplanted quantitatively onto the unprofiled requests. No inclusive
operator CUDA times were summed to produce this table.

## Decision

Keep the production loop and runtime unchanged. The bounded experiment rejects
a large loop-body-specific explanation under this resident GPT-2 profile. It
does not establish whether the earlier difference arises from common worker
interception, other process/context differences, host scheduling, or another
shared forward-path cost. A targeted future optimization needs a discriminating
comparison; these profiles alone do not authorize one. Per the plan, preserve
that uncertainty and proceed with the scoped original-evaluation pilot rather
than add an indefinite sequence of tuning gates.
