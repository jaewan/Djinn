# ASPLOS A40 Job 5 application compatibility matrix

Date: 2026-08-11 UTC

Final application commit: `b9509b0dd015e92d8fe434baaae5e54ee75a494d`

Prospective protocol: `experiments/asplos_a40_job5_protocol_v1.md`

## Verdict

Job 5 **passes as a narrow, fail-closed matrix**.  Two applications from
different classes run through supported Djinn surfaces and satisfy their local
PyTorch/state oracles.  The third application, CLIP retrieval, is reproducible
locally and is refused at the declared compatibility boundary.  It is not
counted as a Djinn value demonstration.

No runtime API was added for Job 5.  Generic `AutoModel` and CLIP's multi-field
structured output appeared in only one selected application, so they did not
meet the frozen protocol's common-blocker rule.

## Matrix

| application | local PyTorch behavior | Djinn behavior | practical alternative | equivalence / SLO | status |
|---|---|---|---|---|---|
| DistilGPT-2 activation intervention | resident fp32 forward hooks capture and patch block 3 | CPU-only client captures a worker-owned activation and patches a later pass; no activation egress | local PyTorch hooks; no completion endpoint is equivalent | identity and capture errors 0.0; cross-prompt max error 0.071358 with identical top-5; command completed in under 120 s | supported |
| 64 MiB streaming explicit state | CPU retains a fixed float32 state and computes `state * 2` | five persist/idle/restore/transform rounds; worker-side lazy consumption | GPU-resident state or explicit client read/release/re-upload | all 15 remote results correct; median Djinn restore 13.687 ms; complete run 51.023 s | supported |
| CLIP image/text retrieval | fp32 `CLIPModel` returns finite 1x2 logits, text/image embeddings, and ranking `[0,1]` | intercepted `AutoModel.from_pretrained` is refused before registration on a CPU-only client | local PyTorch or a dedicated embedding service | no Djinn numerical claim; local hash `367cbc18...`; declared fail-closed check completed in 3.961 s | unsupported, fail-closed |

## Application A: activation intervention

- Model revision: DistilGPT-2
  `2290a62682d06624634c1f46a6ad5be0f47f38aa`.
- Captured activation: shape `(1, 5, 768)`, fp16, 7,680 bytes.
- Capture pass and identity substitution both changed logits by exactly 0.0.
- Cross-prompt patched logits agreed with the resident fp32 oracle within the
  predeclared fp16 tolerance; remote and local top-5 were
  `[13, 11, 329, 290, 286]`.
- The patch had a real effect (`patched_vs_corrupt_max_abs_err=19.875`), a
  foreign session was refused, the handle was closed, and the CPU-only client
  imported no `djinn.server` module.
- Application integration is the two public context managers plus reading and
  closing the returned handle.  The measured client/reference harnesses contain
  105/44 nonblank lines, respectively; these include process isolation,
  negative tests, serialization, and reporting rather than only adapter code.
- Unsupported: input hooks, multiple arbitrary module tensors, silent casts,
  and capture+patch of one module in the same pass.

## Application B: streaming explicit state

- Local full-result SHA-256:
  `18aff41dfd20aa3334d457ccf3b3ff5356e65aeb1bccd2756dff69e2b84928d7`.
- All five rounds in each of `resident`, `djinn_park`, and `client_offload`
  returned the correct 16,777,216-element result.
- During Djinn idle, worker state residency reached 0.0 MiB versus 64.0 MiB in
  the resident arm.  Peak allocated memory was 136.1 MiB in both.
- Median restore latency was 0.003 ms resident, 13.687 ms Djinn park/restore,
  and 655.133 ms client offload.
- Djinn transferred 64 MiB through the client boundary only at initial persist;
  client offload transferred 704 MiB across the five-round application
  (738,197,504 bytes total including initial persist).
- The application uses `persist`, phase barriers, `as_lazy`, and `close`; the
  measured client harness is 93 nonblank lines including all three alternatives
  and instrumentation.
- Unsupported: persisting an arbitrary worker-computed result as the next state;
  that missing primitive prevents a true worker-side discard/recompute arm.

## Application C: CLIP retrieval

- Model revision:
  `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.
- Local fp32 logits were finite with shape `(1, 2)`; text/image embeddings had
  shapes `(2, 512)` and `(1, 512)`.
- The CPU-only client reported zero CUDA devices and no CUDA runtime, then
  received `ModelInterceptionError` stating that `transformers.AutoModel` remote
  semantics are not supported.
- Unsupported: generic auto-model class selection and CLIP's multi-field
  `CLIPOutput`.  No weights were silently loaded into the client.
- The compatibility client/local-reference probes are 29/41 nonblank lines.
- The first retained fp16 local-reference artifact produced non-finite logits
  and correctly failed.  The retry changed only the ordinary local oracle to
  fp32, which the prospective protocol allowed.

## Integration burden and engineering record

The selected runtime mechanisms predated Job 5, so assigning their historical
engineering cost to this study would be misleading.  Job 5 changed zero runtime
files.  From the result-ledger parent through the final harness commit, the
protocol and experiment code changed 336 insertions and 5 deletions across four
files.  The source-change interval from protocol/harness commit `c1e8ac2` to the
final fp32-oracle correction `b9509b0` was 4 minutes 50 seconds; this is a
forensic commit interval, not a claim about human productivity or the cost of
the pre-existing runtime.

## Evidence

- Exact-commit CPU suite (642 passed, 21 skipped):
  `artifacts/asplos/a40_job5_cpu_acceptance_20260811_b9509b0/`
- Activation intervention:
  `artifacts/asplos/a40_job5_activation_intervention_20260811_b9509b0/`
- Streaming explicit state:
  `artifacts/asplos/a40_job5_streaming_state_64mib_20260811_b9509b0/`
- CLIP fail-closed matrix cell:
  `artifacts/asplos/a40_job5_clip_failclosed_retry1_20260811_b9509b0/`
- Retained failed fp16 CLIP reference:
  `artifacts/asplos/a40_job5_clip_failclosed_20260811_74a0faf/`

All four final-commit artifacts passed strict file-set and SHA-256 manifest
verification and record the exact repository, model files where applicable,
environment, locks, preflight, and cleanup state.
