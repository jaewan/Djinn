# Guarded capsule fast-path result v1

Status: **H-GSC2 ENGINEERING GATE PASSED; PAPER CLAIM NOT YET AUTHORIZED**

Protocol was frozen at `311aabe`. The final implementation was committed at
`dd8046e` before the confirmatory run. The sealed result is under
`artifacts/asplos/guarded_capsule_fastpath_20260820_dd8046e/`.

## Confirmatory result

Twenty paired A40 boundaries followed two excluded warm-ups. Arm order
alternated by sample. CUDA was synchronized around every boundary and intervals
were obtained by 10,000 bootstrap resamples of the paired ratios.

| application | native median | Djinn fast median | ratio of medians | paired-ratio median [95%] | frozen threshold | result |
|---|---:|---:|---:|---:|---:|---|
| DistilGPT2 read-only | 3.449 ms | 3.873 ms | 1.123x | 1.123 [1.119, 1.126] | <=1.25x | pass |
| word-LM training | 6.350 ms | 8.400 ms | 1.323x | 1.301 [1.273, 1.325] | <=1.50x | pass |

DistilGPT2 used one full Dynamo graph, staged zero warm module bytes, retained
FlashAttention in its exact cold audit, spent 0.188 ms median in validation and
0.084 ms in output isolation, and labelled warm receipts `STATIC_GRAPH`.

Word-LM retained native cuDNN forward/backward, staged 56,014,712 bytes per
boundary, and labelled measured warm receipts `CACHED_WRITE_CLOSURE`. Its cold
source audit—not the warm receipt—contains the exact nested ATen trace and write
closure.

All tested outputs and committed application state matched native exactly. The
write-escape plant changed a private slot outside the cached closure and was
discarded without publication or logical-version advance.

## Development sequence and correction record

Four implementation-development runs occurred after the protocol freeze but
before code freeze. They are not pooled with or substituted for the
confirmatory run:

1. Python runtime observation: DistilGPT2 2.131x; word-LM 1.381x.
2. Device-local output snapshots: 1.258x; 1.322x.
3. An attempted alias check traversed module state per request and regressed
   DistilGPT2 to 1.320x; word-LM was 1.352x.
4. Caching the immutable module logical map produced 1.125x and 1.318x.

Only after step 4 were implementation and benchmark committed at `dd8046e`; the
table above is the subsequent untouched run.

## What passed—and what did not

H-GSC2 passes its bounded engineering gate. The result establishes that Djinn
can use PyTorch information in two useful ways without losing the native
optimized kernels:

- a full Dynamo graph plus a cold exact-effect audit can certify a read-only
  PyTorch region and remove per-operator Python monitoring; and
- a cold observed write closure plus private execution and native version/layout
  validation can make a bounded mutable transaction substantially cheaper.

This is still local and in-process. It does not establish GPU disaggregation,
network transparency, crash durability, multi-tenant capacity, scheduling
benefit, or superiority to a Ray actor with equal information. The mutable path
also retains a second 56 MB state slot. Per the protocol, passing authorizes the
next engineering step: a real separate-process TCP boundary, followed by a
prospectively frozen equal-information baseline and causal resource-action
experiment.
