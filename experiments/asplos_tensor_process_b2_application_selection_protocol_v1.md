# Tensor Process B2 — application selection freeze v1

**Date:** 2026-08-21  
**Program:** `ASPLOS_SUBMISSION_PROGRAM_20260821.md` Phase B2  
**Status:** prospective freeze. **Do not screen until this file is committed.**  
**Not a paper result. Not an authorization to add a second application.**

This freeze exists so Phase B3 probes cannot retcon the selection rule after
seeing export graphs.

## Criteria (immutable once committed)

A candidate is eligible only if all of the following hold. Write the probe
record before changing any criterion.

1. **Natural structure.** Shared trunk plus per-session mutable state. Not a
   fixture invented to exercise BatchNorm.
2. **Pinned construction.** Named architecture, `weights=None` or a pinned
   revision, deterministic seed, declared input shape.
3. **Effect class.** Either:
   - (a) the certified train-mode program has at least one decomposed
     `BUFFER_MUTATION` target, or
   - (b) `mutation_witness=absent` and the candidate is recorded as a
     **coverage** datum, not a residue-capacity candidate.
4. **Binding size.** Estimated `R` such that `N · R > 40 GiB` at an `N` the
   A40 harness can drive with two Data versions still fitting. Current
   ResNet-18 (`R ≈ 45 MB`) is **ineligible** for the capacity claim
   (`SLOPE_HOLDS_UNSHARED_DID_NOT_BIND` at N=768).
5. **Two candidates, if a second is authorized, must differ in effect class**
   (normalization statistics vs quantization observers vs in-graph EMA), not
   merely in architecture family.

## Disqualifiers (also frozen)

- Honest engineering for the app is `eval()` on the trunk (`DEFER_POLICY_SAFE`).
- Mutation is outside the traced forward (typical EMA loop).
- Requires a second server, Jupyter, or dropping CAS/barrier.

## Allowed first probes after commit (B3)

Cheap export-only probes, `LOCAL_LOOPBACK` or CPU, `weights=None`:

- torchvision ResNet-50 / Wide-ResNet-101-2 / EfficientNet-B3 or B7
- count decomposed `BUFFER_MUTATION` names; estimate `R` from unique storage
- do **not** run N-sweeps or paper campaigns in B3

Quantization observers and in-graph EMA wait for an explicit second
authorization.

## Stop

- `STOP_RETCON` — changing these criteria after a probe result.
- Do not treat Tiny or ResNet-18 as Phase B applications.
