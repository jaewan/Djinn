# Paired-representation compiler-authorized selective slots protocol v2.3

Date frozen: 2026-08-21. Status: **PROSPECTIVE CORRECTIVE MECHANISM GATE**.

This protocol supersedes v2.2 before any confirmatory campaign. V2.2 remains
unchanged and auditable. Its CUDA development registration check stopped at its
frozen tolerance: native ResNet-18 loss was `0.7086799145`, while the
decomposed functional executor produced `0.708622098` (absolute difference
`5.78e-5`); its maximum logit difference was `2.4217e-4`. The paired raw
strict-export graph reproduced native logits/state in that probe. These are
development observations and a v2.2 stop, not confirmatory results. V2.2's
tolerance is not widened.

## 1. One lineage, two representations, separate authority

Certification creates one strict raw `ExportedProgram` and derives its ATen
dialect with `raw.run_decompositions({})`. Both representations and their exact
lineage are retained and content-bound before execution:

- the **decomposed graph and signature authorize effects only**;
- the **raw strict-export graph executes the model forward**.

The decomposed representation may not supply application outputs or numerical
results. The raw representation may not infer or expand the writable set. A
graph independently exported, substituted, re-exported, or decomposed from a
different raw program is a lineage mismatch and refuses certification.

The certificate binds raw and decomposed graph code/IR, exact input/output
signatures and pytree specifications, their parent/derivation digest, guards,
module and initial-state identity, runtime, train/eval flags, state topology,
registered loss/optimizer policies, replay bounds and trusted premises from
v2.2. Every live execution recomputes the bindable portions. Replacement or
drift refuses before the raw graph runs.

## 2. Writable-set certificate

`D` is exactly the alias-group closure of:

1. every `BUFFER_MUTATION` target in the decomposed graph signature; and
2. every trainable parameter and optimizer-state tensor named by the exact
   registered functional optimizer.

All other authoritative groups are `R`. Raw graph state placeholders whose
names are in the decomposed mutation certificate must resolve to private `D`
storage. Every other lifted state placeholder resolves to shared `R`.
Missing, duplicate or unknown decomposed mutation targets, a mutation-output
deletion, an output-kind change, or a raw/decomposed state-name disagreement
refuses before raw execution. Runtime observation, raw-export mutation
metadata, schemas and handwritten names cannot authorize sharing or add `D`.

Alias restrictions from v2.2 remain: an alias group spanning a direct writable
and apparently read-only name is wholly `D`; multiple independently declared
updates to one storage refuse until an alias-aware composition rule exists.

## 3. Raw execution without resident-module authority

The raw graph module executes unbound with explicit state tensors. During the
first private transaction it receives full private state; after compaction it
receives one shared `R` plus the inactive private `D` version. No resident
`nn.Module` participates in a live request.

A pre-operation `TorchDispatchMode` observes the exact ATen overload before it
runs. If the operator schema declares a write to any argument whose physical
storage aliases `R`, execution refuses at that point. Schema-declared writes
are permitted only when every written authoritative alias group is in `D`.
Schema-visible writes do not establish authority; this recorder is an
additional safety check.

Schema-invisible backend writes are authorized only when their implicated raw
state placeholder belongs to a decomposed `BUFFER_MUTATION` target in `D`.
The paired compiler lineage is the pre-write authority for those hidden writes.
Post-execution hashing, observed closure or repair may not authorize them.

Every tensor model output must be storage-disjoint from all authoritative
state before entering the exact registered loss and is then differentiably
cloned. Functional optimizer outputs remain explicit `D'`. Publication remains
a version/root flip after output snapshot, replay quota and topology checks;
failure leaves committed state and certificate unchanged.

## 4. Registration oracle and fixed acceptance rule

Registration runs the raw unbound graph and the owned native module shadow from
the same initial state, worker-owned example/target and restored RNG state. It
compares:

- loss and all user outputs at `rtol=1e-7, atol=1e-8`;
- every post-forward buffer and every post-optimizer parameter at
  `rtol=1e-7, atol=1e-8`; and
- keys, dtype, shape, stride, offset, backing extent and alias topology exactly.

The tolerances are frozen before implementing v2.3 and are not derived from a
v2.3 CUDA comparison. Integer state is exact. Registration failure records
`STOP_PAIRED_EXECUTOR_ORACLE`; it does not widen tolerance or fall back to the
decomposed executor. RNG is restored and the shadow is deleted after the check.

The decomposed graph is checked separately for complete mutation authority; it
is never compared or selected for numerical closeness.

## 5. Mandatory plants and development checks

Before any campaign, all of the following must pass:

1. Delete one decomposed BatchNorm mutation target while the paired raw graph
   retains its hidden write. Certification must refuse before raw execution;
   no shared BatchNorm storage may change.
2. Replace or edit the live raw graph, decomposed graph, either signature or
   output specification. Execution must refuse before an operator runs.
3. Pair a raw graph with a decomposition from another export, even when module
   structure and state shapes match. Lineage validation must refuse.
4. Plant a schema-visible raw `add_`/`copy_` to `R`. The pre-operation recorder
   must refuse before physical mutation and publication.
5. Verify every raw lifted buffer implicated by the decomposed mutation set is
   private `D`, and deleting or renaming that binding refuses.
6. Preserve v2.2 plants for output/state aliasing, exact registered policy
   types, input ownership, external-effect attestation, request/replay identity,
   quota/failure rollback, topology, physical storage identity and `R + 2D`.
7. On pinned ResNet-18 CUDA, the raw unbound executor and native shadow must
   pass the frozen registration oracle, including every BatchNorm buffer and
   classifier update. This is a development mechanism check, not a benchmark.

## 6. Stop rule and claim boundary

If strict raw export cannot execute unbound with explicit paired state, if the
decomposed signature does not enumerate every mutable buffer, if paired lineage
cannot be bound, or if raw/native registration misses the frozen tolerance,
record the applicable STOP and do not implement or measure selective sharing.

No confirmatory campaign is authorized until this protocol, implementation,
plants, raw schema and finalizer are independently reviewed and committed.
A pass supports only a narrow paired-compiler mechanism under the frozen model,
loss, optimizer, runtime and trust scope. It is not evidence for arbitrary
PyTorch, custom kernels, external-effect exactly-once semantics or workload
prevalence.
