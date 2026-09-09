# Storage-native transaction causal ablation protocol v1

Status: prospective confirmatory protocol. This file is frozen before adding
the legacy transaction control or computing any legacy-versus-optimized result.

## Question

Which part of the storage-native result is caused by the v2 transaction
optimization, rather than by the corrected v2 experimental design?

The experiment compares two storage-native engines inside the same current
runtime and harness:

- **L (legacy transaction):** validate the authority twice and construct a full
  `ContinuationBundle` to hash every written backing storage, then discard the
  bundle. This reconstructs the two transaction costs removed by v2 without
  importing v1's flawed one-process measurement procedure.
- **O (optimized transaction):** validate one authority snapshot and use the
  canonical digest-only backing-storage primitive.

All other code, semantics, inputs, output mode, worker process, TCP transport,
PyTorch build, CUDA synchronization, request identity, write-set derivation,
cloning, execution, output construction, CAS, receipts, and publication are
identical. The engine selection is worker-side research configuration and is
recorded in every receipt. It is not client-controlled transaction semantics.

## Correctness and non-vacuity

Both engines must pass the complete storage-native v2 correctness suite. In
addition:

1. L must report two authority validations and full-bundle hashing; O must
   report one authority validation and digest-only hashing.
2. For byte-identical inputs, both arms must produce identical values, alias
   topology, logical-version changes, continuation commit identity, write set,
   staged bytes, hashed bytes, and zero state-payload egress.
3. Plants that silently route L through digest-only hashing or O through full
   bundle construction must fail.
4. Lost-ack replay must execute once in both arms.

Any failure makes the performance result `INDETERMINATE_CORRECTNESS`.

## Performance design

Use frozen P2 at approximately 1 MiB (512x512 float32) and 4 MiB (1024x1024
float32) on the A40. Each fresh process repetition owns one worker/server and two
independent graphs, L and O, seeded from byte-identical tensors. After three
arm-specific warmups, run 30 paired boundaries. Pair order is randomized by the
repetition seed. Use five fresh process repetitions with seeds 20260830 through
20260834. Preserve raw boundaries, pair order, phase telemetry, framed bytes,
environment identity, and per-run summaries. The process run is the replication
unit; request samples are not independent replicates.

CPU repeats the same design as a mechanism control and cannot rescue A40.
Explicit materialization, seed, registration, and first use are outside the
endpoint.

## Frozen interpretation

For each size, compute the five paired run-level median reductions
`(median_L - median_O) / median_L`.

- `CAUSAL_TRANSACTION_IMPROVEMENT` requires a median reduction of at least 5%
  at both sizes, at least four of five positive repetitions at each size, and no
  correctness or tail regression above 10% at either size.
- `MEASURABLE_BUT_NARROW` applies when both size medians are positive but the
  first rule is not met.
- `NO_CAUSAL_TRANSACTION_IMPROVEMENT` applies when either size median is
  non-positive.

The 5% threshold is a predeclared engineering-significance threshold, not an
ASPLOS contribution threshold. Even the strongest pass establishes only that
the two authorized transaction changes causally reduce the frozen local P2
boundary. It does not establish application benefit or advantage over an
equal-information Ray actor. Conversely, a failure does not retract v2's
observed canonical-versus-storage-native result; it shows that result came from
the broader engine architecture or experimental correction rather than these
two optimizations.
