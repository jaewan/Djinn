# R9-AK independent reader

This is an independently implemented CPU reader, not a GPU result. It imports
pure protocols, policy/evidence helpers and earlier readers. It does not import
the retirement image/provider implementation, service producer or Djinn runtime
to decide whether an acquisition is correct. Its focused tests may import the
actual serializer to validate format compatibility on CPU.

## Incremental and complete gates

Use the same pinned Python environment with CUDA hidden, Python `-B`, one thread,
and fresh output directories. The prospective experiment freezes all six
acquisitions before the first launch. The following command reads only the
prefix ending in the selected role, preserving both original mode scopes:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -m OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement.reduce \
  --experiment artifacts/resubmission/r9ak_20260910/experiment.json \
  --through reference \
  --out artifacts/resubmission/r9ak_20260910/reductions/reference
```

Gate order is `reference`, `baseline`, `copy_back_0`, `reuse_image_0`,
`reuse_image_1`, `copy_back_1`. Omit `--through` for the complete six-role
reduction. A failed or missing check cannot qualify. The result distinguishes
selected roles from qualified roles and marks the experiment complete only
after all six roles and the reader's final source/input boundary pass.

## What is independently checked

- Full repeated actual native G50 logits and all 50 token IDs; all public and
  baseline requests are compared with those complete outputs.
- The new service saves the original small G50 response body after the close
  endpoint. The reader parses the frozen v2 single-tensor wire format itself,
  including length/EOF/dtype/shape/metadata, and compares every raw value. The
  original public decoder's owning `.pt` result is checked separately. Neither
  a duplicated decoder nor a digest alone is the numerical oracle.
- Exact packed/contiguous LRU histories, request/model/revision/owner chains,
  actual model cache and ring placement, no checkpoint reload, native image
  lifecycle, complete close and owned process cleanup.
- Every copy event, exact prefixes/counters, devices, enclosing phase and
  operation. Expected per-tensor event size/count multisets come from the
  actual model configurations; both `copy_back` and `reuse_image` are checked
  against their distinct expected operations. In particular, treatment zero
  weight copies requires complete telemetry, not a missing log or a producer
  `copied=False` flag. Auxiliary movement is required in both modes.
- Every authoritative image remains pinned CPU state, distinct from the GPU
  ring. Model/fingerprint/revision/generation, Parameter identity, dense layout,
  alias groups, exact source selection and physical storage lifetime are
  checked through setup, active/retired transitions and terminal release.
  Actual selected configurations are untied; unexpected aliasing fails closed.
- The CPU storage union is reconstructed independently from image owners and
  current model/buffer bindings; aliases are counted once. The complete image
  payload is 33,519,663,104 bytes in both modes. Host RSS, sampled process-group
  RSS and GPU counters remain separate from this logical storage ledger.
- Initial and terminal full-image digest coverage and identity agree. The
  ordered provider event ledger must match every selected retirement and every
  reactivation, including the runtime's epoch-relevant reactivation records.
- Experiment-owned detached Tensor views must be released with zero surviving
  weakrefs. Retired Parameters may still retain the underlying host storage
  until worker exit: view release is not evidence of freed physical host RAM.
- Source manifests, unchanged acquisition boundaries, scope/guard bindings,
  interpreter, sampled device/resource constraints, exact six-role acquisition
  order and nonoverlapping ownership windows are checked. Only retirement mode
  may differ between compatible scopes; reference/baseline scopes are never
  rewritten as treatment scopes.

## Timing and interpretation

Keep complete response, close, service cycle, generation, activation, victim
retirement, setup, inter-request observation, terminal lifecycle, complete
terminal image integrity/release, service acquisition and outer guard intervals
separate. The final image integrity work occurs after the inherited snapshot
timestamp; the new reader reports its complete endpoint explicitly rather than
silently treating the earlier timestamp as the end of all work.

Both chronological pairs are emitted: copy-back then reuse, and reuse then
copy-back. Every ordinal and first-use call remains represented. These are two
observations per mode in a bounded diagnostic, not publication repetitions or
a significance estimate. API copy issuance is not hardware DMA duration; nested
spans cannot be summed or subtracted into a causal bandwidth decomposition.

The native baseline is an unchanged contextual anchor, not a matched third
allocation-policy arm. This contrast measures the copy decision while both
Djinn modes retain the same host allocation. It does not measure the full
benefit or host cost of changing the existing allocate-and-copy default.

## Focused validation

The test file includes positive full invented histories for both modes before
mutation assertions, complete last-logit/ID and owner/close controls, missing or
rewritten copy prefixes, equal-total wrong event shapes, omitted auxiliary
copies, source-selection/counter disagreement, missing resident image authority,
wrong layout/generation/storage, incomplete or changed digests, retained view
weakrefs, incomplete provider event sequences, raw-wire truncation/trailing data,
actual serializer compatibility and strict launch/resource binding.

These are CPU discrimination tests, not evidence that any CUDA copy occurred or
that the selected diagnostic improves latency. Reader source is captured
separately from acquisition source; no accepted historical capture is modified.
