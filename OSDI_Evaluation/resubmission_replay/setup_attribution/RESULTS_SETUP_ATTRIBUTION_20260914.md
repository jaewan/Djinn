# Where the E1 setup-cost gap actually goes — 2026-09-14

**Headline: the gap is 92.9 % retirement, not the content digest.** An earlier
attribution in `docs/AUDIT_SETUP_ATTRIBUTION_20260914.md` projected that ~75 % of
it was the registration digest. That projection was wrong, and this supersedes
it. The digest is **5.9 %**.

Measured on the free local A40 (driver 560.35.03, torch 2.8.0+cu128) plus a
decomposition of E1's own recorded artifact.

---

## 1. What E1's setup window actually contains

`artifacts/remaining_work_20260914/evaluation/e1/acquisition_v3/full200pilot/runs/*/result.json`
records a per-model timeline inside the setup window that the reduction does not
surface. Read directly:

**Native baseline — load, then pin. No retirement.**

| model | payload | load | pin | pin rate |
|---|---:|---:|---:|---:|
| llama7b | 13.48 GB | 0.387 s | 18.353 s | 0.73 GB/s |
| mistral7b | 14.48 GB | 9.545 s | 18.572 s | 0.78 GB/s |
| phi2 | 5.56 GB | 0.217 s | 7.268 s | 0.76 GB/s |
| **total** | 33.52 GB | **10.150 s** | **44.193 s** | |

Sum 54.343 s against a recorded window of 54.357 s.

**Public arm — register, observe, then retire.** The retirement is not
incidental: `switching_compare/public.py` retires each model inside setup so
that `"warm trace must start with an empty resident ring"`.

| model | register | retire |
|---|---:|---:|
| llama7b | 18.646 s | 6.363 s |
| mistral7b | 30.538 s | 5.903 s |
| phi2 | 7.670 s | **27.062 s** |
| **total** | **56.854 s** | **39.328 s** |

Sum 96.182 s against a recorded window of 96.668 s.

## 2. The decomposition

| term | value | share of the 42.311 s gap |
|---|---:|---:|
| Djinn register (56.854) − native load+pin (54.343) | **+2.511 s** | **5.9 %** |
| Djinn retire (39.328) − native equivalent (none) | **+39.328 s** | **92.9 %** |

**Djinn's registration is at near-parity with the baseline's load-and-pin**, and
it performs a full-content verification of every registered byte that the
baseline does not perform at all. Essentially the whole reported gap is a
teardown step the public arm runs and the native arm has no counterpart for.

Note what this does *not* say. The retirement is real work that the public arm
really did, inside the window that was really measured — it is not an accounting
error. But it exists to normalise the experiment, not because serving requires
it, and the headline reads as a statement about registration when 93 % of it is
teardown.

**Which headline, precisely.** Two different numbers circulate and must not be
mixed:

| window | native | public | gap | ratio |
|---|---:|---:|---:|---:|
| setup only | 54.357 s | 96.668 s | 42.311 s | **+77.84 %** |
| setup through terminal | 408.453 s | 506.593 s | 98.141 s | **+24.03 %** |

Everything in this document decomposes the **setup-only** gap. Retirement is
**93.0 %** of that 42.311 s, and **40.1 %** of the 98.141 s setup-through-terminal
gap. The widely quoted "24 %" is the second row; it is not the window decomposed
here.

## 3. Registration, instrumented

`registration_phase_trace` stamps the phases inside `ModelCacheV23`. One process
per model, page cache warmed for every checkpoint first, no capacity pressure:

| model | payload | register | digest | rate | text_load | rate | other |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama7b | 13.48 GB | 19.448 s | 16.401 s | 0.82 GB/s | 2.859 s | 4.71 GB/s | 0.19 s |
| mistral7b | 14.48 GB | 23.574 s | 19.707 s | 0.73 GB/s | 2.769 s | 5.23 GB/s | 1.10 s |
| phi2 | 5.56 GB | 8.198 s | 6.652 s | 0.84 GB/s | 1.371 s | 4.06 GB/s | 0.17 s |
| **total** | 33.52 GB | **51.220 s** | **42.760 s** | **0.78 GB/s** | 6.999 s | | |

So **the digest is 83.5 % of a registration** — the earlier projection was right
about *that* — but registration is only 5.9 % of the *gap*, because the baseline
spends almost exactly the same time pinning host memory that Djinn spends
hashing it. Both run at ~0.75 GB/s single-threaded. That coincidence of
magnitude is why the two setups come out near parity, and it is worth stating
plainly: **content verification costs about what the baseline already pays to
page-lock the same bytes.**

## 4. phi2's retirement reproduces exactly — an earlier section of this document said otherwise and was wrong

**Correction.** This section previously concluded that phi2's 27.062 s
retirement "does not reproduce" and was "a transient in that particular run",
and that 58 % of the setup gap therefore rested on an unreproducible
observation. **That was wrong, and the error was mine.**

E1 was re-prepared against current source and re-run. The setup phase reproduces:

| model | E1 register | re-run | E1 retire | re-run |
|---|---:|---:|---:|---:|
| llama7b | 18.646 s | 18.912 s | 6.363 s | 6.399 s |
| mistral7b | 30.538 s | 30.386 s | 5.903 s | 5.959 s |
| phi2 | 7.670 s | 7.876 s | **27.062 s** | **27.062 s** |
| **setup window** | | | **96.668 s** | **97.080 s** |

**How the earlier conclusion went wrong.** `retire_probe.py` calls
`cache.retire_ring_model` directly. The service reaches retirement through
`model_turnover.handle_control`, which first acquires the process-wide GPU
execution guard and then proves quiescence. The probe skipped both. It was a
reproduction that omitted the layer the time was in, and its disagreement with
E1 was evidence about the probe, not about E1.

The phase trace from the harness run localises it. For phi2, `retire_ring_model`
takes **2.507 s** while the service reports **27.062 s**, so **24.555 s** is
outside the transition. llama7b and mistral7b spend 0.003 s and 0.004 s outside
it respectively. The gap is specific to phi2 and it is deterministic across two
runs, so it is a structured wait rather than contention noise.

`turnover_elapsed_ms` spans three things reported as one number:

```python
started = time.perf_counter()
async with gpu_execution_guard(phase="model_turnover"):   # wait for the GPU mutex
    validator(); assert_quiescent(...)                     # prove quiescence
    with cache.ring_turnover_scope(...):
        receipt = cache.retire_ring_model(...)             # traced: 2.507 s
```

That window is now split into `guard_wait_ms`, `quiescence_ms` and
`transition_ms`; the re-run carrying the split is in progress.

**What stands, and what is withdrawn.** E1's recorded setup numbers are sound —
the whole window reproduces at 97.080 s against 96.668 s. Withdrawn: the claim
that the retirement outlier is unreproducible, the derived claim that 58 % of the
setup gap rests on a transient, and the recommendation to discount the gap on
that basis. The gap is real and reproducible. What remains open is *what* phi2
waits on, not *whether* it waits.

## 4b. The instrumented re-measurement

Retirement is now instrumented too, splitting the per-tensor loop into the host
destination's page-locking and the device copy. Run under E1's exact worker
environment, the trace adds nothing measurable (llama7b registers in 18.658 s
traced against 18.457 s untraced and E1's 18.646 s).

**Registration — 49.485 s**

| phase | seconds | share |
|---|---:|---:|
| `digest` (full content, 0.76–0.84 GB/s) | **42.171** | **85.2 %** |
| `ring_attach` | 6.580 | 13.3 % |
| unattributed | 0.729 | 1.5 % |
| `state_dict`, `ring_decision` | 0.005 | 0.0 % |

**Retirement — 14.403 s**

| phase | seconds | share | rate |
|---|---:|---:|---:|
| `retire_to_host` → **page-locking the host destination** | **12.720** | **88.3 %** | **2.64 GB/s** |
| `retire_to_host` → device copy (D2H) | 1.609 | 11.2 % | **20.83 GB/s** |
| `retire_entry_fence`, `retire_forget`, residual | 0.008 | 0.1 % | |

**Retirement is bound by `cudaHostAlloc`, not by the link.** The D2H runs at
20.8 GB/s — the practical PCIe 4.0 x16 ceiling, and the same figure the density
experiment measured for restores — while page-locking the destination runs
**7.9× slower**. Nearly nine tenths of retirement is the operating system
finding and locking physical pages.

The pinning is not gratuitous: it is what makes the retained image reload at
12.96 GB/s instead of 1.98 GB/s, and E1's trace reactivates 200 times. But it
means "retirement cost" is an allocation cost wearing a transfer's clothes, and
any attempt to speed it up must attack the allocation — by reusing pinned blocks
across turnovers, not by touching the copy.

**What this does and does not measure**

These phase splits are sound — registration does not pass through the turnover
path, and the retirement split is a true decomposition of the transition itself.
But the in-process probe they came from reaches retirement by calling
`cache.retire_ring_model` directly, so its *totals* omit the guard wait and the
quiescence proof that the service performs first (§4). A previous version of this
section used those totals to claim the setup gap reproduces at +17.56 % rather
than +76.99 %. **That claim is withdrawn.** The harness re-run reproduces the
recorded window at 97.080 s against 96.668 s.

Read the numbers above as what the *transition* costs once it starts:
registration is 85 % full-content digest, and the retirement transition is
88 % page-locking the host destination against 11 % device copy.

## 4c. Replaying E1 requires re-preparing its scope, and that is the right gate

Running E1's recorded job with instrumented runtime source refuses:

```
ValueError: selected source changed: djinn/backend/runtime/weight_hooks.py
```

The scope pins **597 source files** by SHA and verifies every one at launch. That
refusal is correct behaviour, not an obstacle to work around: a campaign result
is only meaningful against the source it was qualified on.

The supported route is to re-prepare, which
`selected_switching.prepare --base-scope ... --out ...` does in seconds, freezing
current source into a new contract. The re-prepared scope is **substantively
identical** to E1's — same trace, models, dtype, ring and Text budgets, and all
24 worker-environment variables; only the source fingerprint and the readiness
paths differ. The stage order is then enforced by the contract itself:
full200pilot's guard refuses without a complete, same-source control12 reduction.

Two things worth recording for whoever runs this next:

- **Any runtime change invalidates every frozen contract.** At the point of this
  work, 11 of the 597 pinned files differed from E1's contract — including
  `resilient_model_handler.py` from the ring-sizing fix and three files carrying
  uncommitted work. Re-preparation is therefore not an occasional step; it is
  required after any runtime edit before campaign numbers are quotable.
- **Re-preparation freezes whatever is in the working tree**, including
  uncommitted work. That makes it an owner decision about what the contract
  should contain, not a mechanical step.

## 4d. The tree digest, qualified through E1

Re-prepared against current source and run with `DJINN_TEXT_SEGMENT_DIGEST=full_tree`
and 16 threads. **Both stages qualify: control12 40 checks, full200pilot 416
checks, zero failures.** No reader obligation pins a digest value, so adopting
the tree hash does not break qualification -- which was the main adoption risk.

| full200pilot | native | Djinn, sequential | Djinn, tree |
|---|---:|---:|---:|
| setup | 55.047 s | +76.74 % | **+46.54 %** |
| through-terminal | 409.498 s | +23.80 % | **+21.75 %** |

Registration did exactly what was measured in isolation: **57.23 s -> 19.50 s,
a 37.73 s saving against a 37.34 s projection**, per model 18.7->3.9, 30.7->13.9,
7.9->1.7.

**But only 16.5 s of that reached the setup total, and only 8.2 s reached the
headline.** Retirement rose 39.72 -> 56.44 s in the same run, entirely because
phi2's stall moved 27.3 -> 43.9 s. llama7b and mistral7b retirement were
unchanged at 6.4 and 6.1 s, so this is the stall's own variance, not a
regression from the digest.

**The consequence is the finding.** phi2's stall is now **57 % of setup**, up
from 28 %, and it varies across runs from 27 to 60 s. Fixing the digest promoted
the stall from a second-order cost to the dominant one, and made the setup total
unstable: the same configuration now yields setup deltas anywhere from roughly
+20 % to +50 % depending on which stall draw a run gets.

So the digest gain is real, qualified, and **currently gated**. Until the stall
is resolved, a measured 37.7 s improvement shows up as somewhere between 8 and
30 s of headline movement, decided by variance rather than by the mechanism.
That makes the stall a prerequisite for publishing any setup number, not merely
an optimisation.

## 5. A second finding: a refused registration still pays the full digest

Registering all three into one cache under E1's own 26 GiB Text capacity, with
no retirement between them:

| model | register | digest | text_load | outcome |
|---|---:|---:|---:|---|
| llama7b | 19.706 s | 15.979 s | 3.324 s | registered |
| mistral7b | **18.095 s** | **18.091 s** | 0.001 s | **refused** |
| phi2 | 7.962 s | 6.637 s | 1.184 s | registered |

`Text Segment out of memory: 27960295424 > 22790930432`. mistral7b hashed all
14.48 GB — 18.09 s — and was then refused for capacity.

**This is not a reordering bug, and it should not be "fixed" by checking
capacity first.** Placement is content-addressed: an identical checkpoint
already in the Text Segment needs *zero* new space, and you cannot know whether
that is the case until you have the digest. A capacity precheck ahead of the
digest would refuse registrations that would in fact have shared an existing
entry for free. The wasted hash on a refusal is an inherent price of deciding
sharing by content, and belongs in the paper as a stated cost rather than in the
issue tracker.

What *is* worth examining is the routing decision. `model_cache_v23.py:377`
chooses resident-vs-streaming from **device free memory** (`mem_get_info`),
while the placement that actually refused was bounded by **Text Segment
headroom**. With 22.79 GB already allocated, the free-memory test said "fits
resident", and the Text Segment then had no room. A model that could have
streamed was routed to a path that could not take it. Reported, not changed —
this is core placement policy.

## 6. What to do with it

1. **Withdraw the digest attribution.** It is 5.9 % of the gap, not 75 %.
2. **Report the setup comparison as register-vs-load+pin** (+2.5 s, near parity)
   and state the retirement separately, with what it is for. That is both more
   honest and far more favourable than the current single number.
3. **Separate the retirement cost from the wait in front of it.** For phi2 the
   service reports 27.062 s, of which 2.507 s is the transition and 24.555 s is
   spent before it (§4). Quoting the first number as a retirement cost attributes
   a scheduling wait to the mechanism. The transition itself is page-locking
   bound at ~2.6 GB/s (§4b).
4. Keep §5's first paragraph as a disclosed design cost; look at the routing
   signal in §5's last paragraph separately.

## 7. Reproducing

```bash
cd OSDI_Evaluation/resubmission_replay/setup_attribution
OUT=../../../artifacts/setup_attribution_20260914
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$(git rev-parse --show-toplevel) \
  DJINN_TEXT_SEGMENT_DIGEST=full DJINN_HASH_MAPPED_PAGEOUT=0 \
  python measure.py $OUT                 # six unpressured cells
python measure.py $OUT sequence          # E1's order into one cache (add GENIE_VMU_TEXT_CAP_GB=26)
python reduce.py $OUT
```

`measure.py` refuses to run if it imports `djinn` from anywhere but the tree
under test — this venv carries an editable install pointing at a different
checkout, and a script run by path puts its own directory ahead of the cwd.

**Caveat on the native cells.** `measure.py`'s `native` arm does
`.to('cuda:0')` on a pageable model, which is *not* what E1's baseline does
(load, then pin). Its numbers vary with page-cache state — 63.5 s, 9.1 s and
18.9 s for the three models — and are **not** a comparator. §2's native figures
come from E1's own recorded artifact, not from those cells.
