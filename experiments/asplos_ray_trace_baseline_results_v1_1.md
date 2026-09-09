# Ray/PyTorch trace-baseline results v1.1

Status: **LOCAL ACCEPTANCE PASSED; OVERALL `INDETERMINATE_PHYSICAL_TRACE`**

Date: 2026-08-20

Protocol: `experiments/lt/ray_trace_baseline_acceptance_protocol_v1_1.md`

Frozen implementation commit: `d7ff63d`

## Post-commit results

The protocol, core, Ray actor, CPU-only facade, policies, plants, and tests were
committed before this run.  No comparative SLOC or performance result was read.

- CPU core and symmetry tests: **27 passed**.
- Defect catalogue: **22/22 named plant records true** and
  `all_cpu_plants_fired=true`.
- Real local Ray/A40 boundary: `all_local_ray_gpu_checks_passed=true` under the
  repository host-performance and GPU locks.
- Environment: Ray 2.57.0, PyTorch 2.8.0+cu128, actor device `cuda:0`.
- The actor ran in a distinct PID with a Ray-assigned GPU and returned the correct
  GPU result.  A fresh CUDA-hidden facade process remained GPU-free and returned
  the correct scalar result.
- Nested GPU results were recursively normalized to CPU.  HBM and both logical
  traffic directions were observed.  Transport-wire bytes remained `null`, not
  a fabricated zero.

The only diagnostic was the environment's existing `pynvml` deprecation warning.

## Scope of acceptance

The local result validates the actor-memory, trusted-bounded-synchronous baseline
contract: exact request/program/input-alias identity, storage-group handle
versions, staged failure-atomic publication, adoption-token fencing, replay and
expiry, bounded component caching, configuration equality, and local real-Ray/GPU
separation.  Component source digests and declared capacity remain independently
pinned mapping facts; loaded tensor bytes and state digest are separate observed
fields.  The hot path does not deep-copy multi-gigabyte components.

It does **not** validate untrusted or capability-escaping Python, crash durability,
a physical two-host boundary, transport-wire accounting, the frozen GenTD26 trace
replayer, a real pinned Hugging Face cache/eviction campaign, or any comparative
performance claim.  Protocol rows B12's local-process portion passes; physical
Path 3 and B13 remain `NOT_RUN`.  Therefore the overall strongest-baseline gate is
`INDETERMINATE_PHYSICAL_TRACE`, exactly as frozen.

## Scientific interpretation

This closes the earlier weak-baseline objection for local correctness: a competent
Ray/PyTorch composition can implement the same actor-memory lifecycle and storage
transaction guarantees, but doing so requires explicit identity, storage-group,
staging, fencing, receipt, and cache machinery.  It does not establish that Djinn
is faster, easier, or deployment-useful.  Those claims require the still-missing
physical trace/application comparison and semantic-versus-explicit causal result.
