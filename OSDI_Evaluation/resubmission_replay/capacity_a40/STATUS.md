# A40 70B baseline pilot status

Opened September 10, 2026, following the owner's request to run the L4 capacity
experiment family on the local A40 while Djinn waits for the H100 merge.

This is an A40 baseline-only qualification pilot. P48/G50 is a new bounded
fixture, not reconstruction of the legacy measurement protocol's P512 input or
the historical L4 run. Original-input/full publication repetitions remain later.

## Completed preflight and small qualification

- Actual70B repository access and config verified at revision
  `3aba440b59558f995867ba6e1f58f21d0336b5bb`; all 15 safetensors downloaded
  (137,953,408,928 file bytes). Each actual run fully rehashes the checkpoint.
- No GPU was occupied at preflight. Resource checks are repeated under locks
  at launch and while running; neither this observation nor a prior idle claim
  reserves future resources.
- Eighteen CPU unit tests pass: five resource predicates, seven reader fixtures,
  two EOS contract tests and four checkpoint verification tests,
  including altered outputs, unchanged argmax with altered logits, changed
  checkpoint, failed cleanup/guard status, absent offload, and identical placement.
- Two actual TinyLlama CPU/GPU-split G4 runs complete. Both guards report no
  violation and no owned GPU context after exit. All twenty cross-placement
  checks pass: IDs and all raw logits are exact, maximum difference zero.
  This is consistency within the HF implementation, not an independent oracle.
- The first tiny run preceded adding content-address checking and source capture
  to the runner/guard; the second uses those additions. Their own source hashes
  and available records identify each, not an assertion of identical acquisition
  source. Both are preserved; actual70B runs will use a frozen common runner.
- Meta-only actual70B placement calculation: GPU36GiB allows 36,461,772,800B of
  parameter backing on GPU and 101,491,523,584B on CPU; GPU32GiB allows
  31,327,846,400B GPU and 106,625,449,984B CPU. All inspected parameters remain
  meta in this calculation. These are predicted placement bytes, not measured
  RSS or a loader-peak guarantee.

Artifacts: `artifacts/resubmission/capacity_a40_20260910/` (outside Git).
`tiny_comparison.json` is the completed small consistency reduction. Source is
in this package; no runtime, H100-owned, or paper files are changed by this work.

## Actual70B

The corrected 36GiB primary completed (`primary36_v2`, `primary36_v2_guard`).
Accelerate produced all 50 requested tokens; all saved raw logits are finite
and their argmax matches the generated IDs. The guard passed, returned code 0,
and observed no owned GPU context after exit.

- Model loading: 48.972 s (checkpoint verification is separate setup).
- Synchronized generation endpoint: 758.223 s, including prefill and CPU
  delivery of generated IDs and final-step last-position FP32 logits.
- Separate all-step raw-logit CPU capture: 0.069 s. Raw logits are retained
  during generation; this is an instrumented qualification, not a lean timer.
- CUDA peak allocated/reserved: 37,032,767,488 / 37,052,481,536 bytes.
- Whole guarded process: 1,612.232 s, including checksum, load and G2 warmup.

The fresh-process 32GiB placement check was resource-aborted, not completed
(`cross32`, `cross32_guard`). At 737.716 s the guard sampled 294,248,448 bytes
of host swap growth (280.617 MiB), exceeding its frozen 256 MiB threshold.
It terminated its own process group (return code -15); final guard elapsed time
was 740.585 s, with no owned GPU context remaining. No measured-generation
result was emitted. This is not a measured OOM, nor evidence of a backend's
intrinsic capacity limit. Global swap growth does not attribute all swapping
to this process. Limits were not relaxed and no rerun was selected.

**Cross-placement consistency is NOT ESTABLISHED.** Both attempts used exactly
the same captured package-source hashes, but the second has no output to compare.
The comparison reducer was therefore not run on these incomplete actual70B
inputs. Even success would be consistency within the same HF backend, not an
independent implementation oracle. Neither elapsed/request token division nor
the warmup-inclusive process duration is a decode-only latency.

| Sampled resource | Primary 36GiB | Cross-check 32GiB |
|---|---:|---:|
| Samples | 1,431 | 657 |
| Maximum owned RSS, bytes | 103,796,322,304 | 102,501,425,152 |
| Minimum host available, bytes | 129,120,182,272 | 129,428,791,296 |
| Maximum global swap growth, bytes | 253,448,192 | 294,248,448 |
| Maximum device used, MiB | 35,665 | 30,745 |
| Maximum sampling gap, seconds | 2.940 | 2.234 |

These are sampled observations, not hard bounds. File-backed mapped weights
contribute to RSS and reclaimable host memory; a CPU device map does not prove
that every weight stayed resident in RAM throughout execution. This pilot does
not isolate paging or transfer costs and is not an optimized-frontier comparison.
The 18 focused CPU tests passed again after GPU cleanup. No compute process was
reported by the final GPU check. No Djinn, H100, or na1 GPU execution occurred.

Preparation corrections are preserved. The first actual checkpoint-hashing
attempt (`primary36`) was intentionally terminated after hashing and before
loading: `eos_token_id=None` falls back to the model EOS in Transformers 4.44.2;
the corrected runner uses an empty list and regression tests enforce G50.
A metadata-only hash-reuse shortcut failed a same-size mutation test and was
replaced with full rehashing before either actual inference run. The aborted
attempt is not an OOM or an inference failure.

Actual loading failure, deadline, resource refusal, OOM, and numerical mismatch
remain distinct outcomes. Do not replace any failure with a manufactured OOM.

The executable arm is Accelerate. GPU-only is statically infeasible, DeepSpeed
is absent and its old script is not configured for actual ZeRO offload, and the
local FlexGen adapter is OPT-specific. None of these facts is a measured failure
of a competent offloading baseline. No Djinn run or comparative ratio is selected.

## Next boundary

The actual70B checkpoint and one executable native path are now available.
Before publication timing: resolve the resource-aborted check without silently
weakening its guard, qualify the original P512 inputs, establish a suitable
correctness reference, and select any additional genuinely supported offloader.
Before Djinn: merge the remote work and separately qualify its actual70B loading
and placement policy; this native loader's success does not validate Djinn's.
Do not reuse the single successful call as an L4 result or a speedup claim.
