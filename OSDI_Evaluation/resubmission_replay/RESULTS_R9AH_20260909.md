# R9-AH — response-copy reduction and original-roster functional preparation

Status: **bounded packet complete**. One protocol-preserving runtime optimization
is retained; both local actual13B diagnostic captures pass29/29 independent
checks. The parallel named-family synthetic switching packet passes34/34
independent checks on na1. These are focused qualifications and one diagnostic
pair, not publication repetitions, a new baseline win, or cloud readiness.

## Local result: locate delivery cost before changing code

R9-AG established a large normal-service cost but did not identify its cause.
The first R9-AH probe reuses its sealed complete cut39 identity response:
`[1,2048,32000]` FP32,262,144,000B. One CPU-only warmup and one observation call
the original serializer, original length-prefixed response hash, and original
decoder. Full frames and decoded tensors are saved outside timing.

The independent reader accepts14/14 checks: exact full frame/output bits,
metadata, ordinary/frame digests, nested timing, owning output, source custody,
and exact restoration of the original callables. Observed process high-water
is1,856,106,496B, below4GiB; CUDA was never initialized.

| CPU component | Warmup, ms | Observed, ms |
|---|---:|---:|
| Serialization, inclusive | 1115.961 | 780.493 |
| Tensor encoding, already included above | 353.187 | 222.192 |
| Client-style response hash | 193.595 | 239.525 |
| Decoding, inclusive | 472.954 | 851.714 |
| Owning tensor reconstruction, already included above | 263.012 | 601.182 |
| Complete component roundtrip | 1782.685 | 1871.932 |

This exposed material host-side costs but was not an additive decomposition of
the older model request. It excluded sockets, server outer-frame construction
and model execution. The warmup/observed variation is not an uncertainty bound.

Next, thin wrappers around original service calls recorded actual completed CPU
output, serialization, write/drain, full receive, hash/decode and public return.
Observers retain only bounded scalar events, not payloads; they introduce no
extra copies/hashes/CUDA synchronization. Worker/client clocks share the same
host, and correlation uses owner/order plus reversed socket four-tuples.
Nested codec spans and overlapping receive/write spans are never added twice.

Legacy cut39 identity took2146.429ms at the application. The original executor
returned completed CPU output in57.655ms; serialization took498.990ms; its end
preceded the first write by239.767ms; complete body read waited721.821ms;
response hashing took229.994ms; decoding took383.874ms. This is direct
localization of substantial delivery work, not proof that every gap is copying
or that asyncio has an intrinsic large-message stall.

## The one selected optimization

Only the single-Tensor branch of
`djinn/core/model_execution_serializer.py` changed: it now joins the unchanged
header/metadata/shape/dtype/length/payload pieces once, eliminating intermediate
bytearray-to-bytes/final-concatenation payload copies. The tensor codec, response
hash, owning decoder, server framing, connection policy, all container branches,
output shape and precision are unchanged.

Focused post-change qualification:21 primary tests plus31 subtests pass across
the new serializer contract tests and existing dtype registry tests. Independent
manual framing covers FP32/FP16/BF16, signed zero, noncontiguous/gradient-bearing
input, scalar/empty/integer/bool tensors, metadata/status/message, and output
ownership. The tests also pass on legacy serialization; they establish wire
compatibility, not performance. No full-repository suite was run.

The actual13B legacy and candidate captures use the same pinned resident
FP16/eager Llama-2-13B,2048-token input, cut39, no KV, normal GPU-free client and
all five complete FP32 outputs. Each has one cut39 warmup followed by one case,
with outputs retained through owner close and written afterward. They are
explicitly instrumented diagnostics, not R9-AG's uninstrumented five-cut pilot.
The full source comparison finds exactly one changed file: the serializer.

| Observed case | Legacy | Single join |
|---|---:|---:|
| Complete episode | 14.190402s | 12.901911s |
| Five serialization spans, summed | 3.057784s | 1.634537s |
| Five completed-executor spans, summed | 2.137817s | 2.133542s |
| Identity request | 2.146429s | 2.385871s |
| Client peak RSS | 2,405,036,032B | 2,405,167,104B |
| Worker reported/reset-dependent CUDA reserved peak | 30,205,280,256B | 30,205,280,256B |

Episode latency is9.080% lower and serialization-span total46.545% lower in this
one ordered pair. **This is not a statistically established speedup.** Identity
got slower despite faster serialization; outer-frame gaps and write-enqueue
totals also increased. Stage sums overlap/nest and cannot be added into a causal
budget. No memory-capacity gain was demonstrated: output inventory and observed
reported GPU peaks are unchanged; host setup dominates the process high-water.
Final current reserved bytes also equal the table values in both captures.
These worker observations are not a new continuous campaign-peak measurement.

All20 full tensors match the complete independent AF references; native repeats
agree and the donor intervention remains nonzero. Each capture passes29/29
full-output/trace/ownership/source/guard checks. Both exclusive local guards
exit0 with no foreign CUDA processes and empty final GPU censuses. The selected
copy reduction is retained on this evidence. No new retained-baseline ratio,
full cut-matrix result, or C2/C3 application advantage follows.

## Parallel result: three original architecture families, not three original models

See `original_roster/HANDOFF_20260909.md` for exact source/checkpoint identities.
The new adapter covers Llama MHA, Mistral GQA/sliding-window configuration, and
Phi partial rotary/bias/cached-buffer geometry. Tiny P128 full forwards and G50
production/native-loop checks pass on CPU. The final acquisition-source CPU
suite passes29 tests on na1.

On na1, independent repeated HF references, a capable pinned-host retained LRU,
and the normal public service execute the prospectively frozen P23/G50 history.
The three fixtures are content-addressed, explicitly synthetic checkpoints,
not fabricated upstream revisions. All50 IDs and complete FP32 final logits are
compared; there is no rounding or fitted epsilon.

The independent reader passes34/34, with9 CPU tests plus69 subtests. Six repeated
native outputs,12 baseline outputs,12 public outputs and their12 actual wire
copies match. Both measured arms have6 hits,6 misses,4 evictions and914,432B of
weight activation on this tiny history. Physical interval/ownership, kept model,
GQA KV/auxiliary bytes, closes and final cleanup qualify. Scaling changed model
size ordering and which pairs fit; these counts do not predict original25-GiB
cache behavior.

All three GPU roles ran sequentially under the shared guard, with prospective
4-GiB owned-memory and4-GiB remaining-headroom limits sampled throughout.
The largest sampled owned GPU memory was515,899,392B; all owned groups ended
empty with no cleanup signals. Peer activity changed; peers were never signaled
or modified. Shared-host performance is not reported. na1 ran the explicitly
captured **pre-single-join runtime**; the current codec has separate CPU/actual13B
qualification, not an unreported rerun of the three families.

Two preparation exceptions remain visible:

- CPU preparation v1 exceeded its120s deadline after tiny/LRU checks, before
  optional large meta inventory. The exact cause remains unestablished. Fresh
  pre-Djinn-import meta construction completes; that ordering is now explicit.
- CPU preparation v2's original331-member seal became invalid after HF added
  one1-byte cache-version marker. All original members still hash correctly,
  but that does not restore whole-capture validity. Neither marker nor original
  manifest was deleted/resealed. Separate GPU captures/checkpoint identities
  remain valid. Future mutable HF caches must live outside immutable evidence.

No public GPU P128 acquisition or actual original-roster checkpoint run occurred.
Exact Llama-2-7B/Mistral-v0.1/Phi-2 snapshots were absent from the two explicitly
inspected standard cache roots. This is not machine-global absence or permission
to infer a revision. Actual scopes remain NOT_LAUNCHABLE.

## Evidence and next work

Local roots under `artifacts/resubmission/`:

- `20260909_r9ah_components_scope_v1`, `20260909_r9ah_components_v1`,
  `20260909_r9ah_components_audit_v1`.
- `20260909_r9ah_service_scope_v1`, `20260909_r9ah_service_legacy_v1`,
  `20260909_r9ah_service_single_join_v1`,
  `20260909_r9ah_service_legacy_audit_v1`,
  `20260909_r9ah_service_single_join_audit_v1`,
  guard sidecars, and `20260909_r9ah_service_comparison_v1`.
- The na1 custody package is indexed by the original-roster handoff and the
  R9-AH copy-only preservation receipt; prior AF/AG reference evidence stays
  separately preserved. No original capture is rewritten.

The plan advances to actual-checkpoint/input materialization and bounded G50/
public-P128 qualification for the original roster, followed by the declared
200-request/overhead evaluations. Original70B still needs an adequate host/setup
path and actual-output oracle before L4 acquisition; H100/L4 resource profiles
and publication repetitions remain subsequent. The old small-model approximately
500ms inside-worker observation is **not explained by this delivery diagnosis**.
Do not replace original-evaluation replay with more unbounded codec tuning,
application hunting, or transparency engineering. Manuscript work remains last.
