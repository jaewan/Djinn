# R2 immutable-residency population result v1

Status: **FORMAL `INDETERMINATE_P`; R2 remains conservatively `DEFER`**

Date: 2026-08-19

Protocol freeze: commit `566b41ac7fe9925a242a4a68a7635c3aab299be1`

Implementation/amendment freeze: commits `13ee45ef0d8c80ab3245094873f7a86ba29941cc`
and `c34ec08f7e97c813ddfb4628009dc97d5c7c7be4`; every subsequent harness
correction is preserved in repository history and every superseded output is
excluded explicitly by the finalizer.

Sealed artifact:
`artifacts/asplos/r2_residency_population_sealed_20260819_4c4ddf7`
(manifest digest `501293609276201e46ad945fd4961de5e36df194f2c2bb5f6f84c5fe75f895e8`).

## 0. Correction record, 2026-08-19

The original write-up promoted the reducer's output to a confirmatory `DEFER_P`
verdict. That verdict is withdrawn. The sealed raw files and observed v1 outputs are
not altered.

Two load-bearing defects make the formal v1 population verdict indeterminate:

1. Q2 was asymmetric by construction. Diffusion received multiple public component
   roots, while every Transformers and Torchvision model received one root;
   `run_cases()` then required `len(roots) > 1` for Q2. Whisper encoder/decoder,
   CLIP towers, DETR stages, Mask R-CNN stages, RAFT components and other public
   non-diffusion phases were never given the same opportunity to qualify.
2. `asplos_r2_residency_finalize.py` hard-coded `DEFER_P` and the four failure
   reasons instead of deriving the verdict. It had no planted PASS, DEFER and
   INDETERMINATE cases, so verdict non-vacuity was absent.

The seal also lacks per-entry compile/capture results, named incumbents and the
protocol-required architecture-neutral manual-component record. Consequently v1
does not validly establish population-gate failure or absence of non-diffusion
phase locality. It supplies no positive authorization to implement. The management
decision remains `DEFER` because neither v1 nor prior evidence establishes P, S or
O.

## 1. Observed v1 outputs — not a confirmatory verdict

The frozen public-reference pilot measured all 18 entries, spanning 11 task domains
and 10 maintainers. Zero entries met Q1, two met Q2, and zero met Q3:

| condition | result |
|---|---:|
| individual fp16 immutable artifact at least 25% of A40 (Q1) | 0/18 |
| stable natural phases improve conservative packing (Q2) | 2/18 |
| input-dependent active immutable bytes vary by the frozen absolute and relative bounds (Q3) | 0/18 |
| any qualifying condition | 2/18 |
| qualifying domains | 1 (diffusion) |
| qualifying maintainers | 2 |
| non-diffusion qualifiers | 0 |
| unavailable final measurements | 0 |

The harness marked SD1.5 and SDXL as Q2 qualifiers. Their public pipelines expose text
encoder, UNet and VAE/safety components as stable phases. On the protocol's simple
immutable-byte packing floor, SD1.5 changes 17 to 28 and SDXL changes 6 to 9. This
is an analytical capacity opportunity, not measured multi-tenant goodput.

Population gate P required at least 6 qualifiers, three task domains, three
maintainers and four non-diffusion qualifiers. The v1 reducer reports those
conditions as failed, but the asymmetric Q2 construction can change the numerator,
domain count and non-diffusion count. Therefore the formal verdict is
**`INDETERMINATE_P`**, not `DEFER_P`. Semantic gate S, operator gate O, the ring
rewrite and R3 remain unauthorized because no positive gate passed.

## 2. Interpretation

This result does not say immutable residency is useless and does not decide the
general-PyTorch population gate. Its defensible observations are narrower:

- the monolithic vision, audio, encoder-NLP, protein, detection, segmentation,
  optical-flow, video and time-series models were dense under the tested natural
  modes;
- neither input length, image size nor batch mode produced Q3-scale active-weight
  variation;
- diffusion had consequential phase-locality under its explicit decomposition; and
- those phase boundaries are already explicit in the public pipeline object, so
  this run provides no semantic differential over a competent manual component
  offload/profile policy.

Because non-diffusion phase locality was not tested symmetrically, a corrected v2
could change P. That would still not establish Djinn's value: public component
boundaries also strengthen a manual/offload baseline. The correct research
consequence is to keep the Tensor Process contract and
disaggregation destination, but not rebuild the current transformer-oriented ring
for ASPLOS on the strength of these models. A diffusion-specific study would be a
narrow new thesis and would first need gate S against explicit component offload.
It cannot be presented as the general-PyTorch mechanism frozen in R2.

## 3. Corrections and adverse findings

The study retains the failures that could otherwise have biased the result:

1. The first metadata run failed to resolve three Torchvision task namespaces. It
   is development data; the corrected run has 0/18 unavailable.
2. `AutoModel` initially dropped task heads. The final validator instantiates the
   exact architecture declared by each pinned config.
3. Whisper rejects unpadded mel lengths; the corrected run uses its canonical
   3000-frame input and varies batch mode.
4. Torchvision RAFT does not accept the forced fp16 policy used by the first run;
   all Torchvision models were rerun at their declared/default fp32 dtype.
5. Runtime-created buffers initially made SDXL's active fraction exceed 100%. The
   final trace is restricted to the post-load immutable-storage allowset.
6. DETR required `timm`; version 1.0.20 was installed into an isolated artifact
   directory and supplied by `PYTHONPATH`, without mutating the study environment.
7. Hub-level safetensors metadata undercounted multi-component diffusion
   repositories. Final Q1 uses physical unique loaded storages: approximately
   2.74 GB for SD1.5 and 6.94 GB for SDXL. Both remain below Q1.

No discarded output enters `result.json`; the exact excluded filenames are listed
in sealed `provenance.json`.

## 4. What was and was not confirmed

Confirmed within this frozen frame:

- dense full-request immutable use is the dominant pattern;
- natural component phase-locality exists for both tested diffusion pipelines;
- Q1 and Q3 do not qualify any entry; and
- v1's observed reducer counts are insufficient for a formal population verdict.

Not confirmed:

- prevalence in deployed ML services;
- architecture-neutral non-diffusion phase locality;
- operator demand or an arrival/state distribution;
- an advantage over Accelerate or explicit component offload;
- multi-tenant capacity, goodput or latency;
- ring correctness or performance; or
- an ASPLOS contribution.

Under the frozen decision tree, the absence of a valid positive P result forbids S
and mechanism implementation. V2 must be prospectively frozen; it may not amend the
v1 seal or reuse v1's hard-coded verdict.
