# Prospective LazyTensor causal-advantage protocol v1

Status: **FROZEN** 2026-08-18, before the Ray baseline was written, before any
ablation was run, and before any comparative number existed.

Context: `experiments/asplos_diffusion_native_characterization_results_v1.md` §7
stopped the workload search and returned the paper to the original transparent-
PyTorch GPU-disaggregation thesis. This protocol governs the first question that
thesis raises: **what does LazyTensor causally contribute?**

## 0. The question, and what would falsify it

LazyTensor is retained. It is not redesigned. But it may not be the architectural
centrepiece merely because it works. The claim under test:

> **H-LT1.** For ordinary PyTorch application code, LazyTensor capture materially
> reduces the number of remote requests and the amount of application
> restructuring, relative to both eager per-operation remote execution and a
> competent programmable Ray/PyTorch actor, at an overhead smaller than the value
> created by sharing and remote execution.

**Falsifiers, fixed now.** H-LT1 fails if any holds:

- **F1** lazy capture does not reduce remote requests per operation relative to
  eager per-operation execution;
- **F2** a programmable Ray actor requires no more application restructuring than
  Djinn, measured by the frozen AST rule;
- **F3** LazyTensor's own overhead exceeds the value created by sharing and remote
  execution;
- **F4** aliasing, mutation, or fail-closed behaviour is not preserved under
  capture.

F1 and F2 are the decisive ones. F1 is Djinn-internal and needs no baseline, so it
is measured first: if capture does not batch, the centrepiece claim dies without
anyone building a baseline.

## 1. The strongest Ray baseline, specified before implementation

Not a fixed-method actor. The comparison is Djinn versus **the system a competent
engineer would build with Ray and PyTorch**, which must provide:

- shared resident model/artifact cache across sessions;
- GPU-free clients;
- generic serialized-callable or tensor-program execution, where Djinn's own trust
  model permits it (trust parity, as in the diffusion screen §1);
- persistent remote handles;
- batching where practical;
- identity, ownership, retry, fencing and cleanup;
- the same numerical backend, dtype regime and model revision;
- equivalent failure semantics, including propagation of operation errors.

Denial of any mechanism to the Ray arm is recorded with justification in the
guarantee matrix, and counts against the comparison rather than for it.

## 2. Required ablations, frozen

| # | arm | what it isolates |
|---|---|---|
| A1 | eager per-operation remote execution | the value of capture itself |
| A2 | lazy capture and batching | the proposed mechanism |
| A3 | fixed actor methods | the straw baseline, included only as a reference point |
| A4 | programmable Ray actor | the real baseline |
| A5 | shared vs unshared model residency | how much of any gain is just the cache |
| A6 | local vs genuinely remote client | how much is transport rather than abstraction |

A5 and A6 exist because a cache advantage is not a semantic advantage and a
loopback advantage is not a deployment advantage. Both were named as standing
hazards earlier in this project.

## 3. Metrics

**Requests.** Counted at the transport boundary, not from application counters,
using the worker-authored capability receipts already implemented
(`djinn/server/capability_receipts.py`): one receipt per executed subgraph, each
carrying its operation count. The reported quantity is
`operations_executed / remote_requests` — the batching factor.

**Restructuring.** The AST rule imported unchanged from
`scripts/djinn_adapter_cost_measure.py`, with the counted/not-counted boundary
from the diffusion screen §2.2: the tensor-program body is excluded from both
arms as identical by construction; the wrapping is counted.

**Overhead.** Capture and submission cost attributable to LazyTensor, separated
from model execution.

**Semantics.** Alias topology, in-place mutation visibility, exception type and
diagnostic, fail-closed behaviour on unsupported operations.

## 4. Decision rule, frozen

- If A2's batching factor is not materially above A1's, **F1 fires** and
  LazyTensor is not the architectural centrepiece. It may remain an ergonomic
  frontend.
- If A4 requires no more restructuring than Djinn under the frozen AST rule,
  **F2 fires** and transparency is not carrying the paper either.
- If a gain survives A1 and A4 but disappears under A5 or A6, it is attributed to
  the cache or to transport, not to LazyTensor.
- Indeterminate when a load-bearing guarantee row is unequal, when spans were
  altered after numbers were read, or when the Ray arm was denied a mechanism
  Djinn's trust model permits.

Spans for both arms are frozen and sealed before either arm's numbers are read.

## 5. Order of work

1. **A1 vs A2 first** — Djinn-internal, no baseline required. Can kill H-LT1
   cheaply, in the manner of T4.
2. Only if F1 does not fire: build the §1 Ray baseline, freeze its interface and
   accounting.
3. A3, A4, A5, A6.
4. Semantics checks (F4) throughout, not at the end.

## 6. Out of scope

`__torch_dispatch__` capture redesign; broad operator certification; Dynamo
integration; SRG reconstruction; multi-GPU scheduling; paper-performance prose.
LazyTensor is measured as it exists.
