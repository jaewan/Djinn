# EvoProtGrad native opportunity gate

Frozen before native acquisition, 2026-09-22. CPU only, CUDA hidden, affinity
cores 0–15, four PyTorch threads. No Djinn code changes or managed port.

Hypothesis: independent Python protein-design searches could share immutable
expert weights while retaining private sequence/sampler state. Reusable generic
execution is valuable only if actual supported client compositions need more
than a capable shared score-and-input-gradient service, or measured state and
real return/arrival intervals establish an additional placement responsibility.
Neither benefit is assumed from model size or the existence of input gradients.

Source: EvoProtGrad `18706911a21fbfa5b65f95462e1c1479012d87e3`.
Use the ESM expert's actual default checkpoint, `facebook/esm2_t6_8M_UR50D`,
revision `c731040fcd8d73dceaa04b0a8e6329b345b0f5df`, and the supplied GFP FASTA.
Use the README's 20 iterations, one chain, maximum ten mutations, best output;
the README instantiates BERT, while this bounded CPU study uses the package's
documented ESM expert with its smaller default. This is not a published-quality
protein-design reproduction, a production workload trace, or a GPU benchmark.

Execute unchanged upstream `DirectedEvolution.__call__` twice with seed 17:
(1) native and (2) the same native sampler after detaching its immutable wildtype
score and one-hot caches. Count backing reachable through tensor attributes and
autograd-saved tensors at initialization and after return, deduplicating storage
and separating shared model parameters/buffers. This census is CPU live storage,
not peak memory, allocator reservation, native CUDA residency, or process RSS.
Graph traversal reads PyTorch `_saved_*` fields; unavailable fields are reported.
Trace wrappers record the actual score and gradient calls without inserting waits.
All timings are instrumented diagnostics, not comparative performance results.

Require both arms' full sequence histories, score histories, returned sequences,
returned scores and every input-gradient digest to agree exactly. Require no model
parameter mutation. Preserve failures; do not alter sampler mathematics to get a
pass. A small explicit saved-tensor control must validate that the census sees
hidden graph backing and removes it when its only root is detached.

An ordinary scoring-service counterfactual may keep expert scores and gradients
on the worker, return canonical gradients and scalar scores, and leave MCMC,
constraints, expert temperatures and experiment decisions in client Python.
Allow shared weights, chain/request batching, private WT-cache isolation,
detached constants, host history and coarse full-search jobs. Do not force it to
replicate whole models, retain all history on GPU, or expose full model logits.

Advance to no GPU or remote port merely because this CPU check passes. Stop a
parking claim if no natural return/arrival trace exists or useful state is small
after native cleanup. Defer a generic-interface advantage if the existing
expert interface expresses the demonstrated compositions. Autograd is a current
coverage blocker, not evidence that expanding coverage pays for itself.
