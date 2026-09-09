# R2 immutable-residency population results v2

Status: **`PASS_P` for the public-reference opportunity premise; no Djinn
implementation authorized**

Date: 2026-08-19

Protocol: `experiments/asplos_r2_residency_population_protocol_v2.md` plus the
prospective v2.1 environment amendment. Protocol, implementation, reducer, tests,
and study environment were committed before any v2 workload outcome.

Sealed artifact:
`artifacts/asplos/r2_residency_population_v2_sealed_20260819_65c2851`

## 1. Mechanical result

All 18 frozen entries produced final rows; none was unavailable. The planted
`PASS_P`, `DEFER_P`, and `INDETERMINATE_P` tables all produced their expected
outcomes. Every frozen population predicate passed:

- 12/18 entries qualify, against a threshold of 6;
- all 12 qualify through Q2; Q1 and Q3 are 0/18;
- the qualifiers span nine domains and six maintainers;
- all 12 are non-diffusion, against a threshold of four; and
- 18 are actively measured, with zero unavailable.

The formal v2 verdict is therefore `PASS_P`.

The qualifying lineages are AST, ESM-2, Wav2Vec2, BERT, ViT, the time-series
transformer, CLIP, Whisper, ConvNeXt, Mask R-CNN, RAFT, and Swin3D. Their measured
public frontiers include encoder/decoder components, vision/text towers, detection
subsystems, stage sequences, and repeated transformer layers. Compile/capture was
measured for 16 module roots; the two Diffusers pipelines are typed inapplicable at
the whole-pipeline root.

## 2. What changed from v1

V1 gave only Diffusers pipelines multiple roots and forced every Transformer and
Torchvision entry to Q2=false through `len(roots) > 1`. V2 applies one public-module
frontier algorithm to every entry. The result reverses the load-bearing v1
conclusion: non-diffusion phase locality was present but the v1 harness could not
observe it.

Accordingly, v1 remains formally `INDETERMINATE_P`; it is not corroborating
evidence for v2 and its sealed bytes remain unedited.

## 3. Correct interpretation

`PASS_P` says only that this public-reference frame contains broad, sequential,
public-module structure with an optimistic immutable-residency opportunity. It is
not a deployment-prevalence estimate, safe-packing result, performance result, or
Djinn comparison.

The result cuts both ways. It supports investigating phase-aware residency, but
the observed frontier is already visible to explicit public-module offload,
Accelerate/device maps, Diffusers offload, and whole-model caches. V2 therefore
does not establish the semantic differential needed by Djinn. It authorizes only:

1. operator gate O: establish that real operators have a material problem under
   natural traces; and
2. semantic gate S: prospectively compare PyTorch-derived control against the
   strongest explicit/manual and profile-based controllers while holding policy
   fixed.

It does not authorize ring implementation, cluster scheduling, or R3.

## 4. Limits that remain load-bearing

- Q2 is optimistic and immutable-only. Activations, workspaces, allocator
  reservation, fragmentation, transfer/prefetch cost, and co-residency are absent.
- “Packing floor increases by one” is easy to satisfy for small models at high
  replication; operator gate O must establish a practical capacity or SLO effect.
- Public transformer layers being sequential does not imply moving their weights
  is profitable. Transfer can dominate compute, and existing offload systems are
  the direct baseline.
- The study runtime uses transformers 5.15.0 outside Djinn's declared `<4.45`
  application range. This is workload-structure evidence only, not Djinn
  compatibility evidence.
- SDXL created or replaced registered storages during execution and was correctly
  refused Q2 under the frozen runtime-storage rule.
- A finite three-input screen establishes behavior only on those measured inputs.

The research action is thus: retain R2 as a live, gated hypothesis, but do not
implement it until O and S establish a user population and a PyTorch-semantic
advantage over incumbents.
