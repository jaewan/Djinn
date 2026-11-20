# Native second-application screen

2026-09-22. Source-based candidate selection plus one CPU-only native SigPy
SENSE reconstruction. This is a constructed numerical phantom using the real
upstream application, not patient data, a deployment trace, a Djinn port, or a
GPU performance qualification. No GPU acquisition is part of this protocol.

Question: does a different application expose a coherent retained-state boundary,
and what would Djinn add over an ordinary native checkpoint? Candidate selection
also inspects incremental adapter training and SAM2 using preserved repository
evidence. Past negative results remain negative.

Freeze before acquisition:

- SigPy 0.1.27 from PyPI, CPU NumPy backend; record dependency versions and hashes
  of all executed SigPy Python sources and this harness.
- One 128 x 128 complex64 Shepp-Logan phantom, eight native birdcage sensitivity
  maps, Cartesian sampling every fourth row plus 16 central rows. No dense
  operator: use native SENSE and its FFT-based normal operator.
- Native regularized SENSE objective with lambda=0.01; at most 120 CG steps;
  native stopping tolerance is 1e-6 times the initial normal-equation RHS norm.
  Independently recompute final relative normal residual and require <=2e-6.
  Report phantom error as a numerical diagnostic, not clinical image quality.
- Save one checkpoint after five complete native updates. Restore x, residual,
  search direction, scalar recurrence state and stopping metadata into a fresh
  native application bound to identical immutable input. Require bitwise final
  equality and identical residual continuation versus uninterrupted native CG.
- Compare competent alternatives: image-only warm restart, full native state
  checkpoint, and restart from zero. All use the same convergence target and
  operator. Full checkpoint is an ordinary evaluation serializer, not a claim
  of an upstream built-in checkpoint API.
- Check an independent SciPy CG solver on the same native implicit normal
  operator; agreement tests solver state correctness, not independent physics.
- Record reachable unique NumPy backing after five updates, distinguishing
  x/r/p continuation, immutable RHS/operator/input, scalars and transient work.
  Reachability is not peak process memory or GPU allocator memory.
- Seven CPU serialization/readback samples are diagnostic cost observations,
  not service latency, PCIe transfer or cross-worker migration estimates.
- Include a metadata omission counterexample: a checkpoint whose iteration
  counter incorrectly says max_iter is complete must fail the quality target.
- Keep all inputs and final images in the artifact; record command, platform,
  output checks and a source manifest. Source seal precedes the first measured
  solver execution. Do not change geometry/tolerance to obtain a favorable result.

Decision rules:

1. Exact native continuation establishes a small coherent state contract only.
2. Cheap native checkpointing and small state refute a proposed need for a large
   runtime port at this cell; do not scale dimensions/clients after observing it.
3. SigPy's NumPy/CuPy backend and complex FFT semantics cannot count as passing
   today's PyTorch/ATen managed-region interface. An explicit backend decision
   must precede any port; silently rewriting the application would change scope.
4. No arrivals, preemptions, GPU pressure, cross-worker drain or useful-capacity
   gain is claimed from this CPU run. Reopen GPU work only for a named remaining
   economic question with a native capable baseline and predeclared geometry.
