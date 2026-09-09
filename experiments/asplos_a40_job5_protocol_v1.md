# Prospective A40 Job 5 application-compatibility protocol v1

Status: frozen before Job 5 application runs on 2026-08-11 UTC.

The matrix contains three reproducible applications from three vertical slices
and two broad classes.  A missing feature is recorded as an unsupported cell,
not silently implemented after seeing performance results.

## A. Causal-model activation intervention

- Class: interpretability / tensor-level model analysis.
- Application: capture DistilGPT-2 block 3 on one prompt and patch position 3
  into a second prompt.
- Model: `distilgpt2` revision
  `2290a62682d06624634c1f46a6ad5be0f47f38aa`.
- Local behavior: ordinary PyTorch forward hooks on a resident fp32 model.
- Djinn behavior: worker-side capture and patch through public context managers;
  the activation must not cross the client boundary.
- Practical alternative: local PyTorch hooks.  A completion endpoint is not an
  equivalent alternative because it cannot address an internal module tensor.
- Equivalence: identity patch exact; cross-prompt patch agrees with the local
  resident reference within the predeclared fp16 tolerance and identical top-5.
- Absolute SLO: complete the application in 120 seconds after worker readiness.

## B. Streaming explicit-state transform

- Class: recurrent / streaming state management.
- Application: carry a fixed 64 MiB float32 state through five idle/resume/
  transform rounds; verify `state * 2` on every round.
- Local behavior: CPU tensor retained and transformed by ordinary PyTorch.
- Djinn behavior: persist once, park on `IO_WAIT`, restore on `COMPUTE`, and
  consume through `as_lazy()` without state egress.
- Practical alternatives: keep the state GPU-resident, or explicitly read,
  release, and re-upload it from the client.
- Equivalence: all five transformed results exact within `torch.allclose` for
  every remote arm; local reference hash/shape/dtype recorded.
- Absolute SLO: each restore below 30 seconds and the complete three-arm run
  below 300 seconds.

## C. CLIP image/text retrieval

- Class: multimodal dual-encoder pipeline.
- Application: score one deterministic synthetic image against two fixed text
  sequences using `openai/clip-vit-base-patch32` revision
  `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.
- Local behavior: `CLIPModel`/ordinary PyTorch produces image-to-text logits,
  embeddings, and a deterministic ranking.
- Djinn behavior expected at freeze time: fail closed at intercepted
  `AutoModel.from_pretrained`; generic auto-model class selection and CLIP's
  multi-field structured output are outside the negotiated surface.
- Practical alternative: local PyTorch or a dedicated embedding service.
- Equivalence: unsupported, so no Djinn/local numerical-equivalence claim is
  permitted.  Passing means the local reference is reproducible and Djinn fails
  before registration or execution without loading weights into the client.
- Absolute SLO: local probe plus fail-closed check below 120 seconds.

## Fixed reporting

For every row record source revision, model-file hashes, command/environment,
local and Djinn outcome, alternative, unsupported operations, application and
adapter line counts, wall-clock engineering status, numerical/state oracle,
absolute SLO, cleanup, and sealed artifact hashes.  Job 5 passes as a truthful
matrix if A and B are supported and exact within their declared oracle, while C
fails closed exactly as declared.  C does not count as a Djinn value
demonstration.

No new general API is authorized by this protocol: only C exposes generic
`AutoModel`/multi-field output as a blocker, so it is not a common blocker across
the selected applications.
