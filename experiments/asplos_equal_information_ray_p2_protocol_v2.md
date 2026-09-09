# Equal-information Ray resident-state comparison protocol v2

Status: prospective stronger-baseline protocol. Frozen after v1 produced
`DJINN_FASTER`, but before implementing or measuring the direct-storage Ray
clone. V1 remains a valid safe-codec baseline result and is not rewritten.

## Motivation and sole mechanism change

V1 granted Ray the writable handle set but cloned that set through a
`torch.save`/`torch.load(weights_only=True)` round trip. That is correct and
alias-preserving, but it needlessly serializes a graph already resident in one
actor. An equal-information baseline can inspect storage extent, dtype, shape,
stride and offset just as ordinary PyTorch code can.

V2 changes only Ray staging: clone each declared writable untyped storage once
with a device-local byte copy and rebuild every sibling view with `set_`. Keep
the independent implementation, declared-write dispatch fence, topology check,
versions, failure atomicity, request identity, registered program, Ray mailbox
publication, process layout, workload, seeds, warmups, trials, pairing, and all
v1 decision thresholds unchanged.

## Additional plants

- two views over one writable storage produce one clone and retain aliasing,
  stride and offset;
- equal-valued distinct storages remain distinct;
- a writable view's unsubmitted sibling is included in the storage closure;
- mutation followed by failure never reaches authoritative storage; and
- changing the direct clone back to the safe codec is detected by the staging
  primitive receipt/telemetry.

Every v1 acceptance condition remains mandatory. The result is
`INDETERMINATE_BASELINE` if any plant or correctness condition fails.

## Interpretation

Use v1's `RAY_MATCHES`, `DJINN_FASTER`, `RAY_FASTER`, and
`PRACTICALLY_INCONCLUSIVE` rule unchanged. V2 is the baseline of record for the
performance-exclusivity claim. The delta between v1 and v2 attributes safe-codec
serialization cost; it is not attributed to Ray itself. A surviving Djinn win
must come from automatic effect/storage integration or remaining transaction
path differences, not from denying Ray direct storage access.
