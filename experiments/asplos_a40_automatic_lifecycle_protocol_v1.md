# Prospective A40 bounded automatic-lifecycle protocol v1

Status: frozen before implementation and before any comparative measurement on
2026-08-13 UTC.  This is a falsification study.  It does not revive old A100
campaigns, thresholds, or artifact paths.

## Question and allowed conclusion

Can Djinn automatically identify and manage graph-local tensor storage for the
fully captured subset below, fail closed outside it, and materially improve a
declared resource or end-to-end outcome over explicit management and ordinary
PyTorch?

The strongest allowed positive wording is: **Djinn automatically manages
graph-local storage for the declared fully captured subset.**  No result may be
generalized to arbitrary eager PyTorch, native allocations, graph breaks,
distributed state, or arbitrary Tensor Process lifecycle inference.

This protocol inherits the State Census Gate 0A rule of zero unsafe identity,
alias, view, mutation, or Unknown decisions.  It does not satisfy or bypass the
still-prospective State Census population, capsule, or Gate 1--3 requirements.

## Supported subset and fail-closed firewall

One invocation is supported only when all of these conditions hold:

1. `torch.export.export(..., strict=True)` returns one complete ATen graph for
   the exact program and example-input signature; there are no graph breaks.
2. Shapes, strides, dtypes, devices, requires-grad state, PyTorch version,
   exported graph text, graph signature, constants, and allowed operation
   schemas are bound into a program-version digest and rechecked at execution.
3. Inputs and parameters are explicit roots.  Graph outputs are escape roots.
   No intermediate is returned, saved by a hook, retained by Python, or passed
   to an opaque callback or custom/native operator.
4. Execution is inference-only and functional: no input, parameter, buffer, or
   intermediate mutation; no autograd; no RNG; no data-dependent control flow.
5. Every executed operation belongs to a frozen pure-ATen allowlist needed by
   the two workloads.  The implementation records the exact overload/schema.
   Any mutable schema, unrecognized alias annotation, custom operator, Python
   call, higher-order operator, or opaque effect makes the complete invocation
   Unknown before managed execution.
6. Only dense strided tensors on one CUDA device are eligible.  Sparse,
   quantized, nested, distributed, non-CUDA, cross-device, and externally owned
   storage are retained by ordinary PyTorch fallback.
7. Producer and consumer sets are complete.  A storage becomes eligible only
   after the exact last consumer of every live tensor view of that storage.
   Runtime storage identity uses the storage implementation identity plus its
   device and allocation epoch; tensor object count or data pointer alone is
   never an identity proof.  Each view records storage offset, shape, stride,
   dtype, and layout.
8. A newly observed alias or view is accounted at storage level.  Version 1
   conservatively classifies its whole storage Unknown unless it is a
   predeclared, proven workload view case and no alias is an escape root.  It
   never counts overlapping views as separate bytes.
9. Reclamation occurs on the execution CUDA stream after the proven last
   consumer.  The storage is recorded on that stream, a CUDA event is recorded
   after last use, and ownership is released only through PyTorch's
   stream-aware allocator.  Cross-stream use or an unavailable event proof is
   Unknown.  No raw pointer is freed or rebound.
10. Any failed condition rejects managed execution before it makes a lifetime
    decision and executes the original module with ordinary PyTorch.  A receipt
    identifies the condition and reports all candidate bytes as Unknown.  A
    partial managed execution followed by fallback is forbidden.

The implementation is an isolated research executor, not an implicit change to
the production server.  Its receipt must distinguish observation-only
classification, predicted reclaimability, reference release, allocator-visible
reclamation, and demonstrated reuse.  Only the last two are management
evidence.

## Correctness and safety gates

The primary correctness oracle is exact `torch.equal` for every tensor output,
plus identical output tree, shape, stride, dtype, device, and declared input/
parameter/buffer state against a fresh ordinary-PyTorch execution from identical
initial bytes.  NaNs, missing leaves, changed roots, or tolerated numerical
differences fail the trial.

Before any performance comparison, seeded property/adversarial tests run at
least 100 cases in each family: independent tensors; aliases/views; returned or
escaped tensors; mutation; graph breaks; opaque/custom operations; allocator
address reuse; guard/program-version changes; and attempted incorrect
classification.  CUDA asynchronous and cross-stream cases run on the A40 with
the same 100-case minimum.  Every planted unsafe case must be Unknown/fallback;
every receipt and normalized record must be deterministic.  One unsafe drop,
reuse, root mutation, stale-guard acceptance, output mismatch, or cleanup
failure is a hard stop.

## Mechanism-on-path gate

The gate uses a controlled CUDA graph with two sequential 256 MiB float32
graph-local intermediates whose lifetimes do not overlap semantically, input
shape `(8192, 8192)`, and seed `2026084000`.  One fresh process performs one
warm-up and five measured invocations.  It must record:

- unique bytes by evidence category, proven graph-local bytes, and Unknown
  bytes, deduplicated by storage;
- each producer, complete consumer set, exact last consumer, stream, CUDA-event
  evidence, storage identity/epoch, view metadata, and escape-root result;
- bytes predicted reclaimable, references actually released, decrease in
  `torch.cuda.memory_allocated`, and allocator-address or equivalent ownership
  evidence for subsequent reuse;
- fallback counts and stable reason codes;
- exact output and root-state equality;
- baseline, peak, and cleanup `memory_allocated` and `memory_reserved`; and
- worker exit, GPU process/port census, and cleanup while locks remain held.

The gate passes only if exact correctness holds, Unknown is zero for the
eligible controlled intermediates, at least 256 MiB is actually reclaimed after
a proven last use, and at least 256 MiB is demonstrably reused for the later
allocation without overlapping a live storage.  Identical output with zero
allocator-visible reclaimed or reused bytes is an inactive-mechanism failure.
Comparative work stops if this gate fails.

## Frozen comparative experiment

Comparisons run only after the mechanism-on-path gate passes.

### Workloads

1. **Controlled-local.**  The mechanism-on-path graph above, with fixed shape
   `(8192, 8192)` and float32 tensors.
2. **Realistic MLP.**  The feed-forward subgraph of DistilGPT-2 transformer
   block 3 from `distilgpt2` revision
   `2290a62682d06624634c1f46a6ad5be0f47f38aa`, batch 8, sequence length 512,
   hidden width 768, float32, offline cached model files.  Export must be strict
   and the executed ATen operations must all be accepted by the frozen
   firewall; otherwise this workload is Unknown and outcome C follows.

### Arms

- ordinary PyTorch eager execution and default allocator behavior;
- explicit/manual execution with application-authored last-use `del` points;
- bounded automatic lifecycle with no application lifetime annotations; and
- an offline exact-liveness lower-bound simulation, reported only as an oracle
  rather than executable performance, if it can be computed soundly.

Each arm runs in a fresh process from identical initial tensors.  Arm order is
rotated deterministically across repetitions.  Warm-up is excluded.

### Trial unit, repetitions, and seeds

One trial is one fresh worker, one arm, one workload, one warm-up, then 30
measured invocations.  There are 10 worker trials per workload/arm.  Trial seed
is `2026084100 + 100 * workload_index + 10 * trial_index + arm_index`, where
workload indices are 0/1 and arm indices are eager=0, manual=1, automatic=2,
oracle=3.  Python, NumPy, CPU torch, and all CUDA generators receive the seed;
deterministic algorithms and TF32-off are required.  Any nondeterministic
operation is Unknown.

### Outcomes and decision thresholds

The primary resource outcome is fresh-worker peak **unique allocated CUDA
storage bytes above the post-warm-up baseline**, not summed tensor bytes and not
reserved capacity.  Secondary outcomes are peak reserved HBM, automatically
reclaimed/reused bytes, median latency, p95 latency, throughput, application
lifetime-annotation lines, supported/proven bytes, Unknown bytes and denominator,
fallbacks, failures, and cleanup.

The paired automatic-versus-eager peak-HBM reduction is summarized over the 10
worker trials with a deterministic percentile bootstrap (10,000 resamples,
seed `2026084999`) and a two-sided 95% interval.  Latency uses worker-level
medians and p95s and the same paired bootstrap.  Crashes, timeouts, missing
oracles, OOMs, and cleanup failures remain in the denominator and fail their
trial; they are never discarded or retried into success.

The absolute SLO is 120 seconds per invocation and 1,800 seconds per worker.
The prospective minimum material benefit is all of:

- exact correctness and every safety gate;
- mechanism-on-path gate passed;
- automatic peak allocated HBM at least 25% below eager for both workloads,
  with the bootstrap lower confidence bound above zero;
- automatic latency p95 no more than 20% worse than eager and within the SLO;
- automatic lifetime annotations zero, and Unknown no more than 10% of unique
  candidate bytes in each workload.

No classification-accuracy result can satisfy the benefit threshold.

## Platform, recording, and decisions

All GPU work uses the repository's NVIDIA A40 as its own platform, ASPLOS ports
15000--15999, the shared host-performance lock plus exclusive `gpu0.lock`, and
one outer `scripts/asplos_record_command.py` invocation.  The recorder is never
nested.  Before each run, record Git status/HEAD, GPU identity/processes/free
memory, ASPLOS listeners, disk, environment, worker generation, timestamps, and
seeds.  Use a new exclusive immutable artifact directory for every command;
never overwrite, resume, or reuse an old path.  Record the complete offline
model manifest and SHA-256 file-set manifest.  Preserve every failed artifact.

After source changes, the complete non-GPU suite and relevant M0 GPU gate must
pass before runtime changes are accepted.  Protocol, implementation, and result
ledger are separate commits; only intentional files are staged.

The terminal ledger is exactly one of:

- **A -- positive scoped:** sound proof, active mechanism, exact correctness,
  and every prospective material threshold passes;
- **B -- sound but economically inactive:** safety and on-path proof pass but a
  material threshold fails; retain as Inspector/engineering evidence only; or
- **C -- coverage or soundness failure:** fail-closed coverage is insufficient
  or any safety requirement fails; retain explicit/known lifecycle as the
  ASPLOS design and automatic lifecycle as future work.

