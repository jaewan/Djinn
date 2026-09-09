# Table 1 — Interface-category positioning

Status: submission-scoped structural table, 2026-08-13.

The earlier 19-system reconstruction contained unverified cells and attributed
general PyTorch behavior to Djinn. It is retired from the submission evidence.
Named-system related-work claims require a separate primary-source verification
pass. This table compares interface categories using only the architectural
properties needed for the boundary argument.

## Axes

- **CPU-only client possible:** the client need not install the CUDA runtime
  used for remote execution.
- **Model/tensor operations below an application API:** the remote request can
  identify behavior such as a module activation or persistent tensor rather
  than only a completion/embedding/application call.
- **Declared fail-closed surface:** unsupported semantics are rejected rather
  than silently substituted.
- **State intent visible at the seam:** the protocol can carry an explicit state
  owner and phase transition.

## Table

| remote seam | CPU-only client possible | model/tensor operations below application API | declared fail-closed surface | state intent visible at seam | consequence |
|---|---:|---:|---:|---:|---|
| CUDA/runtime remoting | not the property evaluated here; client remains CUDA-shaped | no framework semantics intrinsic to the seam | implementation-specific | not intrinsic | broad CUDA-call compatibility, weak framework intent |
| application/serving RPC | yes | no; new behavior requires a request/endpoint | yes, for the declared API | application-specific | thin client and optimized fixed workload surface |
| Djinn framework-operation seam | yes, measured | yes, for the declared subset | yes, measured | yes, explicit contract | activation intervention and explicit tensor state without a model-specific serving endpoint |

The table makes no claim that Djinn supports every model/tensor operation or is
the only possible implementation of this combination. The empirical Djinn
cells are backed by the CPU-only footprint/cold-start artifacts, the Job 5
application matrix, and the typed overload/cleanup artifacts listed in
`ASPLOS_A40_CLAIM_EVIDENCE_LEDGER.md`.

## Related-work rule

The final paper may map named systems onto these categories only after checking
their primary publications or official documentation. No old A100 Discard run
may be labeled InferCept, and no absent reactive-paging baseline receives a
synthetic performance value.
