# Guarded-capsule alias-selective slots protocol v2

Date frozen: 2026-08-21. Status: **PROSPECTIVE MECHANISM GATE**.

This protocol follows the sealed v1.1 observations: the dense word-LM wrote all
56,014,712 authoritative bytes (`D_obs/S = 1`); clearing the newly inactive
gradient set saved 55,950,848 allocated bytes; the frozen-backbone ResNet-18
audit observed a stable 42,664-byte alias-group closure
(`D_obs/S = 0.0009534129161080659`), including training-mode BatchNorm writes
missed by ATen schema annotations; and the existing capsule refused that
BatchNorm transaction. These observations select the candidate but are not v2
results.

## 1. Narrow claim and state layout

For one prospectively certified PyTorch transaction body, exact input guard,
runtime and authoritative tensor topology, Djinn may retain one physical copy
of certified read-only alias groups `R` and two private versions of writable
alias groups `D`. The steady authoritative layout is `R + 2D`, not two full
copies. An alias group is indivisible and its complete backing storage extent is
charged once.

This is bounded application certification, not a general Python may-write
proof. Dense word-LM remains the negative control and receives no selective
implementation because its observed lower bound is already `D/S = 1`.

## 2. Certification state machine

Registration binds the transaction source, module class, exact runtime,
initial parameter/buffer/persistent topology, and example input guard. The body
must be certified to contain no Python or tensor-data-dependent control flow.

The first execution always uses two physically private full slots. It records
the exact native ATen trace and forms `D` as the alias-group closure of the union
of:

1. schema-declared authoritative writes; and
2. exact before/after byte changes to authoritative state.

Thus BatchNorm running-statistic writes remain in `D` even when their ATen
schema omits a write annotation. Certification and publication are atomic: a
failure, topology change, output-snapshot failure or incomplete trace publishes
neither state nor certificate.

After successful copy-all publication, Djinn content-binds the certificate,
synchronizes the inactive full slot, replaces its `R` tensors with the active
slot's exact physical tensors, and retains private active/inactive copies only
for `D`.

## 3. Selective execution and fallback

For the certified guard, Djinn copies complete `D` backing storages from the
active to inactive version before execution. Shared `R` is never copied.
Execution is admitted only through an operation-by-operation trace guard. Each
operator identity, schema digest, authoritative read/write set and seeded-effect
bit must match the certified trace before that operator executes. Any
schema-visible attempt to write shared `R` refuses before invocation. The full
trace must be consumed.

A program, runtime, topology, certificate, guard or pre-execution trace
disagreement never executes speculatively against shared state. Program,
runtime, topology or certificate disagreement refuses. An uncertified input
guard takes a copy-all fallback selected before body execution; after successful
fallback publication the system holds two full private slots until it can
reconstruct the certified compact layout. It does not enlarge `D` post hoc.

The guarantee is conditional on the frozen static-control certification for
backend effects that the public schema does not expose. Unknown/custom kernels
are not admitted as selective executions.

## 4. Required correctness and non-vacuity plants

Before any performance campaign:

1. a training-mode BatchNorm transaction must place running mean, running
   variance and batch counter in `D` through the byte oracle;
2. classifier weight and bias writes must be in `D`;
3. deleting one learned writable alias group must make a later shared-storage
   write refuse before the physical bytes change;
4. an input guard variant must run copy-all, never selective;
5. an exception after a private `D` mutation must leave committed values,
   versions and certificate unchanged;
6. tied/views in both `R` and `D` must preserve alias partition, stride, offset
   and backing extent;
7. every successful selective boundary must prove all `R` storage tokens are
   shared and unchanged while all `D` tokens remain private; and
8. physical accounting must equal `R + 2D`, with equal-valued distinct storage
   not collapsed.

Every request retains content-bound retry identity and detached replay output;
replay and capacity refusal remain pre-publication operations.

## 5. Confirmatory gate (not authorized yet)

No confirmatory campaign may run until protocol, implementation, application
body, plants, raw schema and finalizer are reviewed and committed. The frozen
ResNet-18 pattern remains random-init mechanism evidence only.

The later equal-information comparison must use five paired fresh processes,
two excluded warm-ups and twenty measured boundaries. Full-copy and selective
arms use identical code except the prospectively bound layout policy. Selective
passes only if:

- exact native values, state and topology hold at every boundary;
- all rollback and shared-write plants pass;
- every process has the identical certified closure;
- incremental allocated bytes fall by at least 40% versus full copy, with all
  five paired process medians favoring selective;
- boundary latency is at most 1.25 times full copy; and
- the measured authoritative storage union agrees with `R + 2D`.

Allocator/NVML residual and cleanup rules remain those of mutable-memory v1.1.
Selective-slot results cannot establish application prevalence, arbitrary
Python safety, custom-kernel coverage, or crash durability.
