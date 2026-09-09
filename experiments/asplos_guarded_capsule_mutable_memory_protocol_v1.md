# Guarded-capsule mutable-memory accounting protocol v1

Date frozen: 2026-08-21. Status: **PROSPECTIVE ACCOUNTING GATE**.

Development inspection observed that the dense word-LM capsule retained two
gradient sets and that its incremental CUDA allocation was larger than the
receipt's staged-byte field. Those observations motivate this protocol but are
excluded from its confirmatory summaries and thresholds.

## 1. Questions

1. What is the complete device footprint of native and transactional execution,
   including committed/standby parameters, buffers, gradients, persistent state,
   optimizer state, cuDNN-derived packs, activations/workspace, outputs, replay
   retention, allocator reserve and unexplained device-total bytes?
2. Does releasing inactive gradients remove one parameter-sized avoidable term
   without changing the application oracle?
3. What fraction `d = D/S` of unique authoritative storage is potentially
   writable in each transaction?
4. Does `d` justify alias-group-selective slots on a natural frozen-backbone
   application, while correctly predicting no gain on dense word-LM?

## 2. Applications fixed before measurement

### Dense control

The existing pinned PyTorch word-LM/cuDNN transaction and native reference.
Every parameter receives the upstream manual-SGD update. Hidden/cell state is
persistent; parameter `.grad` is ephemeral; optimizer state is empty. This is
the expected `d ~= 1` control, not a workload selected for a COW win.

### Sparse/frozen candidate

The official torchvision transfer-learning pattern with a ResNet-18 backbone:
freeze backbone parameters, replace and train the final classifier, and execute
the model in training mode. BatchNorm buffers remain load-bearing because
`requires_grad=False` does not imply immutability. Use a pinned locally available
torchvision/model revision and record whether pretrained weights are available;
randomly initialized weights are permitted only for mechanism/correctness, not
an application-quality claim.

The candidate is admitted only if an exact native effect audit establishes that
the unique writable storage fraction is at most 10% and contains at least one
write not captured by the rule `parameter.requires_grad`. Otherwise selective
slot implementation is not authorized by this protocol.

## 3. Accounting definitions

`S` is unique authoritative parameter, buffer, persistent and optimizer storage
bytes, with aliases counted once. `D` is the alias-group closure of every
storage an admitted transaction may write under its complete guard/effect
identity. Views make their complete backing alias group writable.

For each arm record:

- unique committed and standby bytes by category;
- active and inactive gradient bytes;
- optimizer and persistent-state bytes;
- derived cuDNN/compiled pack bytes where observable;
- replay-output bytes and entry count;
- `torch.cuda.memory_allocated`, `max_memory_allocated`, `memory_reserved`, and
  `max_memory_reserved`;
- NVML process/device-total used bytes before construction, after construction,
  after warm-up, after each boundary, after replay acknowledgement/cleanup, and
  after destruction;
- `S`, `D`, `D/S`, staged bytes, output bytes, and unexplained residual.

The statistical unit is an independent process. Run at least five processes per
arm/application, with two excluded warm-ups and twenty measured boundaries.
Alternate arm order. Preserve raw samples; do not pool requests as independent
replicates.

## 4. Correctness and non-vacuity

The existing native six-axis/value/state oracle remains mandatory. Additional
plants must prove the accounting distinguishes:

1. aliases from equal-valued distinct storage;
2. parameters from `.grad` storage;
3. BatchNorm buffer writes from frozen parameters;
4. active from inactive-slot gradients;
5. replay output storage from returned output storage;
6. persistent alias groups; and
7. derived layout/cache bytes from logical Data when observable.

Any unexplained residual above 5% of peak allocated bytes makes the detailed
breakdown indeterminate, while raw allocator/NVML totals remain descriptive.

## 5. Decision rules

### Dense word-LM

- If `D/S >= 0.95`, record `DENSE_LOWER_BOUND`: alias-selective staging is not
  pursued as a word-LM footprint optimization.
- Inactive gradient release passes only if inactive gradient bytes are zero
  after every successful commit and median steady allocated bytes fall by at
  least 0.8 times one parameter-set byte count relative to the excluded
  pre-repair development observation, without changing outputs/state.
- Terminal-write deferred commit is a separate weaker-contract hypothesis. It
  may be proposed but cannot be called equivalent failure atomicity.

### Frozen-backbone candidate

Selective-slot implementation is authorized only if `D/S <= 0.10`, at least
one consequential writable buffer is missed by `requires_grad`, and the exact
effect closure is stable under the frozen training guard. The target layout is
`R + 2D` rather than `2(R + D)`.

After implementation, pass requires:

- exact native values/state/topology and all rollback plants;
- no write to physically shared storage;
- at least 40% reduction in incremental capsule allocated bytes relative to
  full double buffering, with all five process medians favoring selective;
- no more than 1.25x boundary latency relative to full double buffering; and
- an equal-information explicit baseline allowed to share every correctly
  declared immutable storage.

If a static `requires_grad + named buffers` rule makes the same safe decision,
the PyTorch-effect novelty is narrowed. If unknown or guard-varying effects force
full staging, report the coverage loss rather than hand-authoring a write set.

## 6. Deferred mechanisms

Undo logging, range/page dirty tracking and CUDA VMM are not authorized here.
They require a natural workload with a consequential byte/page-local dirty
fraction. Crash durability requires external authority regardless of one or two
GPU slots.
