# R9-Z: one competent smaller-GPU-budget baseline screen

Prospectively selected on 2026-09-09 under master §14.38 and the owner's C2/C3
execution instruction. This packet tests C2's remaining configured GPU-footprint
proposition. It does not establish C3, application quality or publication novelty.

One complete capable vLLM + LMCache observation on the local idle A40. Preserve
R9-Y's pinned Qwen2.5-7B-Instruct model, 80 distinct 8192-token histories, two G2
visits, explicit dependent transcripts, compiled/graph execution, batching up to
80/8192, prefix caching, 48-GiB host backing, client immutable-byte buffering and
normal managed shutdown. Change exactly two engine memory policies:

- `kv_cache_memory_bytes = 2147483648` (2 GiB).
- `gpu_memory_utilization = 0.45` (startup free-memory check, about 20 GiB here).

The observation envelope is **20 GiB total simultaneous GPU process use**.
Neither knob enforces a total hardware cap. Independently reduce the maximum
sum within each successful full GPU-process census, including the LMCache
backing process. Require valid whole-run monitoring and compare allocator
high-water marks too; sampled process use is not a continuous maximum. Report
RSS over the entire run, with the timing of its maximum. Unknown physical
pinning remains unknown. Startup, warmup, service-complete, evidence-durable and
process exit keep their separate meanings. No timing is imported from Y to
produce a new ratio.

Main freezes/copies source before CPU qualification and acquisition. CPU tests
must detect discarded/incorrect memory knobs, wrong resolved configuration,
disabled competent features, omitted process memory, malformed/empty queries,
over-budget observations, drifted sources and unqualified prerequisites. Use
the unchanged safety monitor: exclusive local GPU locks, no foreign GPU jobs,
96-GiB owned RSS ceiling, 8-GiB minimum host availability, 1500-s timeout.
No remote GPU, cloud spend, installs or Djinn runtime changes are selected.

All 160 actual responses and 320 generated positions must pass the existing
independent full-FP32, actual-prefix scorer at the unchanged 0.05-nat bound.
Reuse a previous witness only for an exact prefix/token/source lineage key.
Uncovered keys are UNEVALUATED; a separately frozen full-history score extension
may qualify them, never an increased tolerance, changed prompt or deleted row.
All raw evidence and failures remain; do not rerun to select a favorable value.

Decisions:

- Qualified complete work inside the observed envelope falsifies using the
  old 0.9-reservation baseline as proof of an intrinsic Djinn footprint edge.
- Overflow/failure closes this one point only, not all competent alternatives.
- Missing numerical witnesses require explicit qualification before a decision.
- A baseline-only screen supplies no fresh paired performance result. A smaller
  configured footprint alone supplies no application benefit or C3 claim.

C3 is assessed separately against the real, required application histories and
a factored competent composition. Internal reuse must not be promoted to measured
developer effort, integration advantage or machinery made necessary by fiat.
