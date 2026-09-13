# Actual70B under bounded host backing — 2026-09-13

Labelled **resource diagnostic**, not a comparison and not a capacity result.
Llama-2-70b-hf @ `3aba440b…`, 34 GiB ring, 2 exact slots, `bounded` host
backing, 2 tokens, execution budget 1800 s. Guard in `committed` limit mode at
20 GiB; the host-availability floor, swap and foreign-GPU refusals unchanged.

Evidence: `artifacts/djinn70b_readiness_20260913/actual70b_bounded_v1{,_guard}/`.

## Outcome: still not qualified, and the blocker moved again

```
status FAILED   failure "host swap growth above 256 MiB"   rc -15   elapsed 869.5 s
```

No `result.json` and no worker observations: the run was refused before
generation. **Actual70B correctness remains unestablished**, for the third
attempt in a row — but for a third distinct reason, and the two earlier ones are
now closed.

| Attempt | Refused by | Peak RSS | Committed at peak |
|---|---|---:|---:|
| `actual70b_g2_v2` (09-10) | owned RSS > 112 GiB | 112.01 GiB | unmeasured |
| `actual70b_diag_v3` (09-12) | owned RSS > 112 GiB | 111.97 GiB | ~2.1 GiB |
| `actual70b_bounded_v1` (09-13) | **host swap growth > 256 MiB** | 120.61 GiB | **5.31 GiB** |

## What the run establishes

**Bounded host backing behaves as designed, at 70B scale.**

| | |
|---:|---|
| Peak owned RSS | **120.61 GiB** |
| **Peak committed (RSS − clean pages)** | **5.31 GiB** |
| Minimum host available, whole run | **116.01 GiB** (floor is 10 GiB) |
| Swap growth | 256.2 MiB over 869 s |

Committed memory sat at 1.09 GiB through the entire load, then rose to 5.31 GiB
at t≈779 s when the ring registered and the pinned staging pool was reserved.
That step is **4.2 GiB**, which is *consistent with* 3.19 GiB of staging plus
CUDA context and runtime. It is **not confirmation**: the run died before any
worker observation was emitted, so the pool's actual size was never recorded.
The 3.19 GiB figure remains arithmetic from recorded geometry. Under the
previous `pinned` policy the same configuration would have required **97.71 GiB**
of pinned host memory.

**The raw-RSS rule measures something other than host commitment.** This run
exceeded 112 GiB at t≈640 s and kept going for another 230 s with 116 GiB of
host memory available and 5.31 GiB actually committed. The old limit would have
refused it, as it refused the two attempts before, on a number dominated by
reclaimable mapped checkpoint pages.

That does not make clean pages *free*. Evicting them costs a re-fault from disk
on the next prefetch, and bounded backing rereads those slices every pass, so a
working set larger than RAM would trade a pinned-memory failure for a disk-bound
decode. The streamed working set here is 128.48 − 34 ≈ 94.5 GiB against ~121 GiB
available, so it should fit — **unverified**, because generation never ran.

**Teardown, third real exercise:** cleared, no surviving process or context, no
escalation, no monitor error. `nvidia-smi` afterwards: clean.

## Why swap grew, and what it is not

The checkpoint is 128.48 GiB at fp16 on a 125 GiB host, and bounded backing
deliberately retains its mapping. The kernel therefore builds page cache that
exceeds RAM and pushes a small amount of cold **anonymous** memory to swap while
doing so. The trajectory is gradual — 16 MiB at t=586 s, 191 MiB at t=678 s,
256 MiB at t=869 s — and host availability never fell below 116.01 GiB.

That is not thrashing, and it is not the failure mode the 256 MiB threshold
exists to catch. Like the 112 GiB RSS limit before it, it is a proxy calibrated
for a workload that does not map a checkpoint larger than RAM. The limits that
would actually indicate danger — available memory, and foreign GPU processes —
were never close.

**The swap check is also not ownership-scoped, unlike every other owned-memory
check in this guard.** It reads `psutil.swap_memory().used` for the whole
machine. Our own processes' `VmSwap` peaked at **150.0 MiB** against the
system-wide growth of 256.2 MiB that triggered the refusal, so roughly 106 MiB
of the trip was not attributable to this run at all. Some swap growth was also
recorded at t=95 s, while our RSS was 0.5 GiB and the process was only hashing.
That is a defect in the check, not a finding about the workload.

Both halves are true and neither excuses the other: we did swap 150 MiB, which
is real, and the threshold that stopped us counted memory we did not move. A
run that swaps is not a run whose timings mean anything — that does not matter
for a correctness gate, but it would for any later comparison.

## What is still open

- **Actual70B has still never produced a correct output under Djinn.** Nothing
  here changes that. The run stopped during registration, one step short.
- The added host copy per block per pass remains unmeasured: no generation ran.
- The swap threshold is the next proxy to settle, prospectively and for both
  arms, exactly as the RSS rule was. Raising it is a decision, not a repair —
  and scoping it to owned processes is a separate repair that should happen
  regardless of where the threshold lands.
- `bounded` with `resident_aliases="exact"`, and `bounded` through the public
  turnover/reactivation service, remain unexercised combinations.
- No PASS is granted retroactively to any earlier attempt, and no default
  changed: `bounded` and `committed` are both opt-in.

## Note on the launcher, not the runtime

The external observer initially attached to the wrong process: the launch
script's own shell carried the `pgrep -f` pattern in its command line. The
observer **refused** it — its identity check requires an argument ending in
`/public_qualification.py` — so no misattributed data was recorded, and it was
re-attached to the real runner before the load phase. The launcher now selects
the guard's child by PID rather than by pattern. Nothing in the capture is
affected.
