# R9-AC — original-evaluation readiness and bounded execution attribution

2026-09-09 UTC. Authority: master plan §§14.41/14.44. HEAD remains
`3d4e6b7` plus the captured dirty/untracked sources. Three agents prepared
disjoint lanes and cross-reviewed; main reviewed the actual seams, scheduled
the local A40 acquisitions, inspected raw evidence and accepted the results.
No runtime changes, original-manuscript edits, installs, downloads or commits.

## Outcome

Two new executable evaluation gates qualify, without establishing a favorable
performance result. The original-model audit makes the remaining replay work
concrete. This advances the retained original evaluation families; it neither
requires a new C2/C3 application nor restores withdrawn numerical claims.

- Same-worker production/independent decode comparison: **102/102 checks**;
  every one of eight G50 outputs and full final logits matches the independent
  native reference. Both bodies inherit approximately 500 ms worker execution.
- Configured 128-token full-forward comparison: **17/17 acceptance checks**,
  including the reduction's source boundary. Seven native and five public
  complete FP16 outputs agree exactly. Its response-delivery cost is substantial.
- Final focused CPU gate: **115 primary tests + 24 subtest reports pass**,
  with no failures, skips or collection errors. This is not the old 382-test
  gate or full repository suite. All 471 captured executable sources and all
  captured JSON/TOML execution inputs remain unchanged during qualification.
- Original 13B/70B checkpoints are absent from the scoped inspected caches.
  Declared meta-only geometry construction is not checkpoint qualification.

All 287 runtime files still match the pre-work capture. The three new GPU
acquisitions ran sequentially under the existing foreign-process guard and
ended with empty GPU censuses. Host exclusivity/fixed clocks were not claimed.
`na1` and `ut` were used only for scoped read-only CPU/metadata inspection;
no remote GPU job or other user's process was disturbed.

## 1. Same worker, different decode bodies

Pinned GPT-2 A, P23/G50, FP16/eager, batch1, no-grad, unchanged parameter
gradient flags, same resident model bindings and CUDA stream. Warm P and B
once, observe P/B/B/P, then separately profile one request per body. B calls
the independent baseline's undecorated `ordinary_greedy.__wrapped__`, not a
copied production loop. All actual forward counts, contexts, boundaries,
full outputs, owner/close state and restored diagnostic seams are checked.
The copy observer is OFF, so copy evidence here is UNEVALUATED, not zero.

| Unprofiled endpoint, ms | Production P | Independent ordinary B |
|---|---:|---:|
| Client complete response | 504.278 / 499.947 | 508.044 / 502.219 |
| Worker execution | 498.500 / 494.887 | 501.749 / 496.497 |
| Loop including return contract | 495.239 / 492.028 | 498.257 / 493.138 |

This does not establish statistical equivalence. It does reject a large
production-loop-specific explanation in this bounded profile: substituting
the ordinary body did not remove the prior standalone-worker gap. Do not
rewrite the decode algorithm or enable inference-mode state globally from
these results. Shared worker/model/context, dispatch and host scheduling remain
possible causes. The ordinary body's separate return adapter costs about
0.19–0.20 ms here; body submission times are not pure GPU execution times.

**Profiler labeling correction:** the original `device_events.json` includes
a CUDA-tagged user annotation spanning the request. It is not kernel/DMA-only,
despite the original collector's interpretation string. Preserve that capture.
The two reviewers independently filter the raw Chrome categories `kernel`,
`gpu_memcpy` and `gpu_memset`, obtaining physical-activity interval unions of
59.626/59.635 ms within profiled spans of 844.768/606.733 ms. Do not sum the
annotation or inclusive operator times as GPU busy time. Profiling inflates
submission gaps; these fractions are not estimates for unprofiled requests.
The current collector's label and its CPU assertion are corrected after
acquisition; event selection and runtime behavior are unchanged. The sealed
executed source retains the original wording and the review records the error.

Factory wrappers are actually present, but their profiled exclusive Python
costs do not explain 250 ms. No specific shared-path optimization is selected.
See [independent attribution review](execution_attribution/REVIEW_R9AC_ATTRIBUTION_20260909.md).

## 2. Full-forward overhead: correct output, unfavorable cost

This is the original forward-overhead evaluation family on a new, explicitly
configured A40 point, not an H100 replay or a causal contrast with P23/G50.
Pinned GPT-2, 128 recorded IDs, FP16/eager, batch1, `use_generate=False`,
`use_cache=True` in both arms. Turnover is disabled, ring threshold is the
default 0.8, and Text is prospectively capped at 1 GiB. This is not an
unconfigured-default memory measurement or equal-total-HBM comparison.

Both endpoints deliver all `[1,128,50257]` logits to CPU: 12,865,792 bytes.
Each actual request makes one observed root forward. All 24 KV leaves,
4,718,592 bytes, remain on the GPU until cleanup; neither arm is charged
with copying unrequested KV to CPU. Native GPU request tensor weakrefs die;
public sessions become cleaned empty tombstones with no KV/persistent entries.
Both independent native oracle repetitions and every acquired full output
agree exactly; checking only argmax/final position would be insufficient.

Two warmups and three observations per arm; native also runs two later oracle
repeats. Keep the slow native materialization observation—no post-hoc exclusion.

| Observed interval, ms | Native | Public Djinn |
|---|---:|---:|
| CPU-complete response | 13.195 / 7.922 / 7.700 | 104.712 / 90.357 / 91.490 |
| Root-forward CUDA-event interval | 6.857 / 6.841 / 6.776 | 12.092 / 10.983 / 11.451 |
| Materialization CUDA-event interval | 6.236 / 0.977 / 0.826 | 0.820 / 0.738 / 0.728 |
| Enclosing worker execution | Not a wire worker | 15.767 / 14.563 / 16.311 |

CUDA-event intervals include launch gaps, not just kernel busy time. The
remaining client-visible time is outside this executor boundary; it includes
other server/client work and serialization/delivery, not just network time.
No component profile isolates its cause yet. The full CPU-output contract is
payload-sensitive and this point does **not** reproduce the draft's approximately
2.5 ms fixed tax. Different hardware and uncertain historical output boundaries
prevent treating this as a controlled refutation of an unrecovered cloud run.
Do not generalize a median ratio from these three instrumented observations.

Before acquisition, review replaced a literal forward-count assertion and a
vacuous local-variable cleanup check with actual call observation and weakrefs.
Further mutations closed empty/missing-source, exact KV geometry, close-owner
and wrong-driver guard gaps. The 69 forward CPU tests discriminate the named
failure classes; they do not prove complete coverage. `forward_scope_v1` is a
preserved pre-review preparation capture; both GPU arms use strengthened v2.

## 3. What the original-model audit resolves

The user-owned default caches inspected on local/`ut`/`na1` do not contain the
original 13B/70B checkpoints or complete original switching roster. This is
not a claim of absence on every disk/branch or another user's account. The UT
NousResearch Llama-2-7B mirror is materialized at its recorded revision, but
is not recovery of the submitted Meta checkpoint identity. Metadata/header
checks do not hash or numerically qualify full weight payloads.

The legacy white-box prompt with `max_length=2048` and `padding=True` produces
**1,031 actual tokens** with that pinned mirror tokenizer. At a declared13B
hidden width5120, its fp16 activation would occupy10,557,440 bytes, consistent
with the paper's10.5MB text. This is an explanation candidate, not recovered
proof of the original13B invocation. A true2048-token activation is20MiB.
Freeze actual token IDs and completed-layer counts1/10/20/30/39 (capture
indices0/9/19/29/38) for the new common-output replay.

The current independent offloaded continuation oracle is OPT-specific; a
model-name substitution does not supply Llama support. Existing Llama
continuation/reference components are reusable through a bounded adapter.
Declared70B fp16 parameters occupy128.479GiB, exceeding this host's125.488GiB
physical RAM before the current CPU-load-plus-staging route's additional
copies. This does not rule out other loading strategies; it requires an
explicit host/setup policy before a70B/L4 launch. Meta construction of the
declared shapes only establishes constructibility, not actual fit or correctness.

See [model readiness and runner map](model_readiness/READINESS_R9AC_20260909.md).

## Decision and next work

Proceed with the already selected **single200-request declared Zipf switching
pilot**, retaining these costs and capable-baseline advantages. No favorable
ratio is required to run or retain it. This is a scaled A40 evaluation, not
the original model roster or a publication-statistics campaign. Lossless
observer evidence may be factored to avoid quadratic metadata duplication;
it must not remove transfers, hide costs or change runtime/policy semantics.

In parallel, prepare the named13B common-output adapter and original checkpoint
acquisition/resource choices. Optimize only an attributed cost under a fresh
correctness gate. Neither another application hunt nor unrestricted transparency
engineering is selected. Accurate original prose/families remain reusable;
numbers and demonstrated support must follow qualified evidence.

## Evidence and custody

All paths below are repository-relative beneath `artifacts/resubmission/`,
except the model-readiness capture in its own packet directory. Each manifest
lists reconstructible executed source and raw evidence. Main reverified all
seals. Guard logs/status/censuses are sibling sidecars, not implied by a PASS.

| Capture | Manifest files | Manifest SHA256 |
|---|---:|---|
| `20260909_r9ac_prework_v1` |505| `7a4d7a71bbb9310d16297b4e6c5a5cbbfc58c3ef4d10895f9b25a62b9454736a` |
| `20260909_r9ac_attribution_v1` |787| `4a08ca612585c1d968a4832a8c5e58d7d07dc5a516fcda9f9a7da795325b2481` |
| `20260909_r9ac_forward_scope_v1` |496| `a5383ddf9354d11c76b6820908554179128ce3941152df2b012e44bc0d96a0a1` |
| `20260909_r9ac_forward_scope_v2` |497| `ce2aea657a59d7c66b8fee6c1d1baaf29c5d821bb30f94ed74d90c9e65020107` |
| `20260909_r9ac_forward_native_v1` |507| `50c864b806c8a05a795558183cfc619e5e211b2a6b3297d951aa7881e02d1a02` |
| `20260909_r9ac_forward_public_v1` |514| `15a3eb4f9e5363217f4ac8b6036c09cdd0a3f10822c92d6383cb4fc9c177449d` |
| `20260909_r9ac_forward_reduction_v1` |226| `06ff1b73450cef6a9cf2ff12d6dc14c7dcfb1f43b1b96357d4f6ec9fb16a75ff` |
| `20260909_r9ac_cpu_final_v1` |534| `097e29a9aecd83129d9a93385243173290a7238081774ba84b0a896e1094fb82` |
| `model_readiness/capture_20260909_v1` |242| `17765e334685f8635a93a136980a704a24dc327845b429d2bf25f2f2e71f7b1f` |

The final copy-only custody receipt is
[R9AC_R9AD_CUSTODY_20260909.json](R9AC_R9AD_CUSTODY_20260909.json).
Its linked manifest is authoritative for completed preservation, not scientific
acceptance. Backup uses the existing owner-approved root outside all worktrees;
same-disk copies do not constitute independent-storage replication.
