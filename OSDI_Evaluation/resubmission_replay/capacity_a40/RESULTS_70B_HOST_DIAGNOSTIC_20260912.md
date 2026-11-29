# Actual70B host-accounting diagnostic — 2026-09-12

One guarded A40 attempt under the **unchanged** 112 GiB owned-RSS limit, run to
obtain the page-category split the preserved captures never recorded. This is a
**resource diagnostic**: not a comparison, not a capacity result, not a
correctness gate, and not a qualification of anything. The run was refused, as
expected, and the refusal is the measurement.

Evidence: `artifacts/djinn70b_readiness_20260912/actual70b_diag_v3{,_guard}/`
and `actual70b_diag_v3_host_accounting.json`.

## Outcome

```
status FAILED   failure "owned RSS above 112 GiB"   rc -15   elapsed 587.6 s
```

Llama-2-70b-hf @ `3aba440b…`, ring 34 GiB, 2 tokens, same command as the
preserved `actual70b_g2_v2` attempt. Checkpoint rehashed and verified before
loading. Host observer `capacity-host-observation/2`, 485 samples, **no
unreadable probes**.

## What the peak actually consists of

At the peak-RSS sample (the sample that tripped the guard), all categories
measured, nothing inferred:

| Category | Bytes | GiB |
|---|---:|---:|
| raw owned RSS | 120,222,253,056 | 111.97 |
| **private clean** | **118,376,284,160** | **110.25** |
| shared clean | 690,262,016 | 0.64 |
| private dirty | 1,170,636,800 | 1.09 |
| shared dirty | 0 | 0.00 |
| anonymous | 1,118,867,456 | 1.04 |
| shmem | 48,177,152 | 0.04 |
| `VmLck` | 0 | 0.00 |
| swap | 0 | 0.00 |

Candidate accounting rules at that sample:

| Rule | Bytes | GiB |
|---|---:|---:|
| raw owned RSS (what the limit measures) | 120,222,253,056 | 111.97 |
| proportional PSS | 119,777,835,008 | 111.55 |
| irreclaimable lower bound (anon + dirty) | 2,289,504,256 | **2.13** |
| RSS less clean file pages | 1,156,399,104 | **1.08** |

**Minimum host available across the whole run: 129,014,976,512 (120.15 GiB).**
It never fell.

## What this establishes, and what it does not

**Established.** The refusal is dominated by *clean, file-backed* pages —
110.89 GiB of the 111.97 GiB peak — which are page-cache mappings of the
checkpoint being read. Anonymous plus dirty memory at that moment is 2.13 GiB,
and the host had 120.15 GiB available throughout. The 2026-09-10 conclusion
that this guard condition "did not demonstrate host exhaustion" is now measured
rather than argued: on this rule, the limit counts mapped clean checkpoint pages
as if they were host commitments.

**Not established — and this is the important half.** The run was refused
**during loading**, before the ring and its pinned staging existed. The capture
contains `checkpoint.json`, `checkpoint_inventory.json`, `inputs.json`,
`scope.json` and the source manifest, and **no `result.json` and no
`worker_observations.json`**. So:

- Nothing here shows that actual70B fits, or that relaxing the rule would let it
  run. It shows only what the *loading* phase's RSS is made of.
- `VmLck` is 0, but `VmLck` does not account for CUDA-pinned memory, and the
  pinned streamed backing was never allocated. Pinning at the phase that matters
  remains **unmeasured**, not zero.
- The independently parsed checkpoint geometry recorded by this run is **803
  tensors, 68,976,653,312 elements, 137,953,306,624 bytes (128.48 GiB) at fp16**.
  Against a 34 GiB ring, the streamed remainder is the pinned-host payload the
  earlier readiness screen estimated at 127,161,139,200 bytes, with explicit
  34/36 GiB exact-two-slot candidates reducing it to 104,914,124,800 /
  103,202,816,000. On a 125 GiB host that, not the mapped checkpoint, is the
  likely binding constraint — and it is still the open question.

No PASS is claimed or implied for any earlier attempt, and the guard's limit was
neither changed nor reinterpreted by this run.

## Bounded teardown, first exercise on a real failure

```
initial_processes    [2060646]      initial_gpu_contexts [2060646]
final_processes      []             final_gpu_contexts   []
cleared True   waited_s 3.78   escalated False   monitor_error None
```

At the guard's first post-exit observation a surviving owned process still held
a CUDA context. That is exactly the condition under which the 2026-09-10 attempt
recorded `owned_gpu_remaining: [1948559]` and a failed cleanup check. The
bounded fence waited **3.78 s** and the owned tree and its context were gone; no
escalation was needed, and no foreign or reused PID was signalled. `nvidia-smi`
afterwards: 1 MiB used, no compute apps.

So the earlier cleanup failure is explained as a **premature observation, not a
GPU leak**. The initial observation is retained in the report rather than
overwritten, because a capture that started dirty must stay visibly dirty.

## Consequence for the envelope decision

The decision now has data where it previously had none. The measured split says
the current rule charges ~110.9 GiB of reclaimable page cache against a limit
meant to bound host commitment, while real commitment at that moment was
~2.1 GiB. It does **not** say that a relaxed rule makes 70B feasible, because
the pinned staging phase was never reached.

The next question is therefore narrower than "which envelope": it is whether the
pinned streamed payload fits an honestly charged host budget at all, for either
arm. That needs one further diagnostic that gets *past* loading — which requires
either bounding loading-phase RSS or explicitly and prospectively replacing the
rule for both arms. That choice remains the owner's.
