# Guarded-capsule compiler-authorized selective slots protocol v2.1

Date frozen: 2026-08-21. Status: **PROSPECTIVE CORRECTIVE MECHANISM GATE**.

This document supersedes v2 (`e9abb1f`) before implementation or measurement.
V2 was unsound: an observed byte/schema closure and post-execution validation
cannot authorize physical sharing because a schema-invisible backend write can
corrupt shared authority before the validator runs. V2 remains unchanged as an
auditable rejected design. No selective result existed at this correction.

## 1. Feasibility evidence and exact PyTorch seam

A development probe on the pinned torch 2.8.0+cu128 / torchvision
0.23.0+cu128 ResNet-18 found:

- raw `torch.export.export` and `export_for_training` are **not** authority
  certificates: both reported `buffers_to_mutate={}` while their modules
  changed training-mode BatchNorm state;
- `ExportedProgram.run_decompositions({})` produced an ATen-dialect graph
  signature with 60 `BUFFER_MUTATION` outputs, covering every running mean,
  running variance and batch counter;
- unbound execution of that decomposed `graph_module`, with parameters and
  buffers supplied from its `InputSpec`s, returned those mutations explicitly;
  cross-entropy plus `torch.autograd.grad` over only the registered classifier
  parameters and a functional SGD update reproduced native loss and state (the
  observed classifier maximum difference was 3.7e-9 for weight and zero for
  bias); and
- exporting a monolithic transaction containing `grad_and_value` failed on a
  FakeTensor `data_ptr`, so v2.1 does not claim whole-transaction export.

These are development feasibility observations, not confirmatory outcomes.

## 2. Pre-write authority certificate

Selective sharing is authorized only by a content-bound certificate created
**before compact execution** from:

1. a strict exported module forward followed by `run_decompositions({})`;
2. the decomposed graph's exact `InputSpec` and `OutputSpec` sequence;
3. every `BUFFER_MUTATION` target in the decomposed graph signature;
4. every parameter and optimizer-state tensor named by a registered pure
   functional optimizer (for the frozen candidate, all and only
   `requires_grad=True` parameters under functional SGD with no optimizer
   state); and
5. the alias-group closure of items 3–4.

The resulting groups are `D`; all remaining authoritative alias groups are
`R`. A group spanning an apparently read-only and writable name is entirely
`D`. Raw-export mutation metadata, runtime observation and hand-authored tensor
names cannot add authority.

The certificate binds torch/CUDA/cuDNN configuration, device identity,
train/eval flags of every submodule, module structure, parameter/buffer names,
dtype/shape/stride/offset/backing extent/device/requires-grad/alias topology,
export guards, decomposed graph and signature digests, loss identity,
functional optimizer identity and hyperparameters, and output/replay bounds.

Unknown output kinds, missing/duplicate mutation outputs, a mutation target not
present in authoritative buffers, a trainable parameter absent from the
optimizer declaration, graph breaks, custom operators, sparse/quantized/lazy
state, parametrizations, unsupported tensor subclasses, seeded/nondeterministic
effects without explicit functional RNG, or state accessed outside the bound
module make certification fail closed.

## 3. Execution and publication

The capsule owns an internal module copy; callers receive no live tensor
capability into certified state. Its first transaction uses fully private state.
It constructs the compiler certificate before execution, invokes the
decomposed graph module unbound with explicit state, computes gradients only for
registered optimizer parameters, applies the pure functional optimizer, and
receives every `D'` tensor as an explicit return. No graph call may mutate `R`.

Only after native-oracle, topology, output-snapshot and certificate checks pass
does the first transaction publish and compact to one physical `R` plus active
and inactive private `D`. Subsequent certified transactions stage only complete
`D` alias-group storages and invoke the same unbound graph. Publication is a
version/root flip after all returned `D'`, output and replay snapshots satisfy
bounds. Exceptions, RNG/output failures and quota refusal leave committed state
and certificate unchanged.

Input guard, runtime, train/eval, topology, graph/signature or certificate
disagreement routes to legacy full-copy before execution or refuses. It never
executes an unknown graph against shared `R`, never repairs after mutation and
never expands `D` from a post-execution observation. Returning to a certified
guard requires reconstructing compact state from a fully private committed
copy.

## 4. Required plants before measurement

1. Raw export's empty mutation map must be rejected as authority.
2. Decomposed export must enumerate every BatchNorm running mean, running
   variance and batch counter as mutation outputs.
3. Classifier weight and bias must enter `D` through the registered optimizer,
   not string matching.
4. Deleting one mutation output, changing its target, adding an unknown output
   kind or omitting one trainable parameter must refuse certification.
5. A tied alias group spanning `R` and `D` must become wholly `D`; tied/view
   topology, strides, offsets and backing extents must survive both versions.
6. Train/eval change, input guard variant, runtime drift, graph/signature drift,
   parametrization, lazy/sparse/custom state and external module mutation/access
   must refuse or select full copy before compact execution.
7. An exception after computing private `D'`, output clone failure, RNG-policy
   violation, replay quota overflow and request-identity conflict must publish
   no state, version or certificate change.
8. After every compact boundary, all `R` physical tokens must be unchanged and
   singly resident; all `D` tokens must have two private versions; accounting
   must equal `R + 2D` without collapsing equal-valued distinct storages.

## 5. Stop rule and later confirmatory gate

If the pinned public/decomposed export interface cannot provide and execute the
complete explicit mutation signature above, record **STOP_UNSAFE_AUTHORITY**.
Do not substitute observed writes, schema heuristics, handwritten BatchNorm
names, post-write hashing, or an unprotected shared-module execution.

No confirmatory campaign may run until v2.1, implementation, application/loss/
optimizer definitions, plants, raw schema and finalizer are reviewed and
committed. The v2 performance thresholds remain applicable only after all v2.1
authority plants pass. A positive result is a narrow compiler-authorized
functional-state mechanism for one frozen training pattern, not general Python,
custom-kernel or application-prevalence evidence.
