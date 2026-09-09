# Tensor Process effect-opportunity census protocol v1.2

**Date:** 2026-08-21  
**Depends on:** EI-all-buffers closeout
`experiments/asplos_tensor_process_ei_all_buffers_results_v1.md`
(`ALL_BUFFERS_TIE`, internally confirmatory, not sealed).  
**Supersedes:**
`experiments/asplos_tensor_process_effect_opportunity_census_protocol_v1_1.md`  
**Status:** freeze of the **gate**, not of a population. **Do not screen. Do
not name a catalog. Do not draw rows. Do not run GPU work under this file.**  
**Not a paper result. Not two-host. Not an authorization to implement an
effect scheduler.**

A later **frame-freeze** commit must name the catalog **and** the
entry-to-transaction mapping before any row is drawn. Screening before that
commit is `STOP_RETCON`.

## Why this file exists

AdaBN showed that `requires_grad` is unsafe and that sharing frozen parameters
beats whole-model cloning. Neither fact required Djinn’s certificate. The
remaining question is whether PyTorch-derived effect knowledge has a real
**application population** beyond `named_buffers() ∪ requires_grad`.

This protocol states how that question will be asked. It does not answer it.

## Two-stage budget

```text
frame-freeze
    ↓
neutral transaction census
    ├── gate fails → STOP effects novelty; return to submission salvage
    └── gate passes → implement full effect closure and scheduling
```

No network work, scheduler implementation, new application optimization, or
paper headline begins before that decision.

If stage 1 fails: keep Tensor Process as architecture and AdaBN as a
correctness fixture. Salvage only what the original transparent PyTorch
GPU-disaggregation thesis can honestly support.

## Hypotheses (scored separately; never OR-ed into one headline)

| ID | Claim | Where decided |
|---|---|---|
| **H-storage** | Derived alias-closed write sets materially shrink private state versus all-buffers, with a measured production-capacity or end-to-end latency consequence on the A40. | Census |
| **H-scheduling** | Derived effects materially improve goodput versus a competent explicit R/W-set scheduler. | Scheduling campaign **after** census eligibility |
| **H-coverage** | The certificate is complete for the declared transaction, or the runtime fails closed **before execution**. | Census (every row) |

Call the runtime work **effect-aware scheduling**. Do not call it dynamic
semantic batching unless a later protocol demonstrates fused or stacked
execution. Disjoint writes plus different graphs permit concurrency, not a
combined GPU batch.

## Unit of a census row

Not a model. A row is:

```text
application
  + named transaction boundary
  + model construction
  + mode
  + state-ownership policy
```

Wide-ResNet `eval()` and Wide-ResNet AdaBN adaptation are different rows even
when they instantiate the same module class.

## Orthogonal labels (every row)

Exactly one value in **each** field. One field must not erase another.

**coverage**

| Value | Meaning |
|---|---|
| `SAFE` | Declared transaction is captured; no omitted mutation observed. |
| `UNSUPPORTED` | Export, operators, or harness refuse. Stays in the denominator. |
| `INCOMPLETE_CAPTURE` | Declared region is not what was captured. Coverage result; not a derived-write-set claim. |
| `UNSOUND` | Capture **claimed completeness** for a declared supported transaction, but a mutation was missed. |

**storage**

| Value | Meaning |
|---|---|
| `OPPORTUNITY` | `coverage=SAFE` and H-storage thresholds pass. |
| `TIE` | `coverage=SAFE` and derived D equals all-buffers D. |
| `NON_MATERIAL` | `coverage=SAFE` and D shrinks but systems-consequence thresholds fail. |
| `NOT_APPLICABLE` | Coverage is not `SAFE` (cannot score derived D). |

**boundary**

| Value | Meaning |
|---|---|
| `REAL` | Product has an adaptive or concurrent boundary (not N clones of one synthetic stream). |
| `NONE` | No such boundary. |
| `INDETERMINATE` | Cannot tell from the declared product (typical `UNSUPPORTED`). |

**Derived flag**

```text
SCHED_ELIGIBLE ⇔ coverage=SAFE ∧ boundary=REAL
  ∧ concurrent transactions can have disjoint certified write sets
```

`storage=TIE` does not block `SCHED_ELIGIBLE`. `boundary=NONE` does not
overwrite `storage=TIE`.

## H-coverage: any UNSOUND is fatal

`coverage=UNSOUND` on **any** row is:

```text
STOP_UNSOUND
```

Soundness is falsified for the claimed domain. Acceptable responses, all
prospective:

1. Fail closed **before execution** (the transaction never runs as certified).
2. Prospectively exclude the unsupported effect class in a new freeze, and
   treat in-class occurrence as `UNSUPPORTED` rather than a claimed-complete
   certificate.
3. Repair the mechanism and run a **new** frozen evaluation.

`INCOMPLETE_CAPTURE` may remain a coverage row. **`UNSOUND` may not.**

A 500 KiB all-buffers tie with a missed EMA write is not a tie; it is
`UNSOUND`.

## Sampling frame (unset)

| Field | Frozen rule | Current value |
|---|---|---|
| External source | Pinned catalog URL/path plus revision | **UNSET** |
| Selection authority | The frame-freeze commit; no later discretion | n/a |
| Draw procedure | Catalog order; never skip a drawn row | n/a |
| Replacement | **None.** Unbuildable entries remain rows (`UNSUPPORTED` or `INCOMPLETE_CAPTURE`). | n/a |
| Export failure | Final row outcome (`coverage=UNSUPPORTED`); not a reason to redraw | n/a |
| Minimum population | `N ≥ 8` transactions | not drawn |
| Minimum class span | `C ≥ 4` independently defined classes | not drawn |
| Class labels | Source task/mode categories, not Djinn mutation taxonomy | not drawn |
| Prevalence floor | `k/N ≥ 0.25` for storage opportunity **and** for `SCHED_ELIGIBLE` | not drawn |

Independently defined means class membership is fixed by the catalog **before**
effect bytes are measured. “Has `BUFFER_MUTATION`” is not a class. Do not drop
BatchNorm / AdaBN rows if drawn; they remain in N (expected `storage=TIE`).

Report **k/N with class span**. `2/8` is a different investment claim from
`2/50`.

## Frame-freeze required contents

The frame-freeze commit must determine **all** of the following **before**
inspecting effects. A catalog revision and ordered draw are not enough.

1. Exact catalog and revision (URL/path, commit or release).
2. Ordered candidate entries (the draw list).
3. **Deterministic catalog-entry-to-transaction mapping:** how an entry
   becomes a row (application, boundary name, mode, construction).
4. Train / eval / adaptation mode for that mapping.
5. Weights pin and data source.
6. Whether forward, loss, backward, and optimizer are inside the boundary.
7. Whether hooks and RNG / generator state are inside the boundary.
8. State-ownership policy (shared vs private, independently of Djinn).
9. Number of steps in the transaction.
10. Replacement policy: **none**.
11. Confirmation that export failure remains the row’s `coverage=UNSUPPORTED`.

Discretion must not move from “which model?” to “which region of this model
is the transaction?” If an entry has several natural modes, the mapping must
say which mode is drawn, in catalog order, without looking at D bytes.

## H-storage thresholds (frozen)

Count a row as `storage=OPPORTUNITY` only if `coverage=SAFE` and **all** of:

1. **Byte reduction.** Unique alias-closed derived private bytes
   `D_derived ≤ 0.50 * D_all_buffers`.
   `D_all_buffers` = `named_buffers() ∪ {p | p.requires_grad}` plus
   product-private tensors named in the ownership policy before measurement.
2. **Systems consequence**, at least one of:
   - **Measured bindable sessions** at the A40 **40 GiB** CUDA-allocated
     peak relevant to the declared SLO:
     `N_derived / N_all_buffers ≥ 1.20`, where `N` is the largest session
     count whose **production peak** (below) stays ≤ 40 GiB. The analytical
     `R + 2ND` formula is recorded but **cannot** pass this clause.
   - **End-to-end transaction latency** improves by ≥ 20%: paired ratio of
     medians `T_derived / T_all_buffers ≤ 0.80`, with the 95% bootstrap CI
     excluding the indifference region `[0.95, 1.05]`, CUDA-synchronized,
     20 paired trials after 2 excluded warm-ups, **and** absolute median
     difference `≥ 1.0 ms`.

Copy/rollback component times are reported mechanistically. They **do not**
promote a row by themselves.

Whole-model cloning is not the all-buffers baseline. Do not disable live Text
verification (A1) to manufacture a capacity pass.

### Memory that must be recorded (every `coverage=SAFE` row)

| Quantity | What |
|---|---|
| Steady resident bytes | Unique physical state after adopt, no in-flight transaction |
| Peak bytes, one active transaction | CUDA allocated peak during one production execute (includes live Text snapshot / compare if the runtime does that) |
| Peak bytes at declared concurrency | CUDA allocated peak at the product’s concurrent session/transaction count, or N=2 if the product is sequential |
| Certificate / runtime metadata bytes | Certificate, identity envelope, receipts, and other non-tensor overhead attributed to the row |
| Formula `R + 2ND` | Mechanistic only |

Bindable N uses the peak that would OOM the SLO, not idle resident bytes
alone.

## H-storage and SCHED_ELIGIBLE gates

Let `k_store` = number of rows with `storage=OPPORTUNITY`.  
Let `k_sched` = number of rows with `SCHED_ELIGIBLE`.  
Let `c_store` / `c_sched` = number of source classes represented in those sets.

**H-storage continues only if all hold:**

- `k_store ≥ 2`
- `c_store ≥ 2`
- `k_store / N ≥ 0.25`

**Scheduling-campaign eligibility continues only if all hold:**

- `k_sched ≥ 2`
- `c_sched ≥ 2`
- `k_sched / N ≥ 0.25`

Eligibility is not an H-scheduling pass. `2/50` does not authorize a large
implementation campaign.

## H-scheduling (not scored by this census)

If a later campaign is authorized, baselines must include **all three**:

1. Conservative **per-session** lock.
2. Explicit **per-state-key / declared R/W-set** scheduler.
3. Djinn **automatically derived** effect scheduler.

3 vs 1 is not sufficient. If 3 matches 2, the performance contribution is
derivation, not scheduling; then developer effort and soundness carry the
claim (G4 cautions this axis).

**H-scheduling thresholds** (frozen now, measured only later on
`SCHED_ELIGIBLE` rows that survived prevalence):

- Steady-state goodput ≥ **1.20×** baseline 2 (explicit R/W-set),
- equal correctness (byte-identical committed state and outputs vs oracle),
- same p99 SLO (frozen in that protocol),
- 95% bootstrap CI of the paired goodput ratio has lower bound **> 1.0**,
  point estimate ≥ 1.20.

## Stage-1 continue / kill

**Immediate kill:** any `coverage=UNSOUND` → `STOP_UNSOUND`.

**After the full draw,** kill effects-as-novelty if:

- `N < 8` or `C < 4`, or
- H-storage gate fails **and** scheduling-eligibility gate fails.

Continue only if H-storage passes, or scheduling eligibility passes **and** a
subsequent scheduling protocol is authorized and later itself passes.

## Measurements on every row (after the mapping names the row)

Record without dropping the row:

1. Mapped transaction contract (mode, steps, optimizer/hooks/RNG inclusion).
2. `coverage`, `storage`, `boundary`, `SCHED_ELIGIBLE`.
3. Unique registered-buffer bytes; alias-closed bytes actually written.
4. Unique trainable-parameter bytes; other mutable state and whether it is
   inside the captured region.
5. `D_all_buffers`, `D_derived`, formula `R+2ND`.
6. Steady resident, one-tx peak, concurrency peak, metadata bytes.
7. Measured bindable N at 40 GiB peak (both arms).
8. E2E latency paired summary if a timing consequence is claimed; always
   record copy/rollback component times.

## What a positive result would have to look like

A naturally drawn transaction with large registered state; each declared
step writes a small program-dependent alias-closed subset; Djinn captures the
complete transaction or fails closed; all-buffers copies the whole private
set; Djinn copies the certified write set; measured production peak or e2e
latency meets H-storage; prevalence `k/N ≥ 0.25` across ≥ 2 classes; an
explicit-effect baseline can match scheduling performance but needs
declarations that Djinn derives; no `UNSOUND` row exists.

## Non-goals

Naming a catalog in this commit. Screening. Two-host. Paper polish. Network
optimization. Scheduler implementation. PT2E salvage. Admitting Dropout or
Bernoulli. Resurrecting clone-vs-40-GiB as certificate value. Passing
capacity on `R+2ND` while A1 consumes the residue. Passing timing on a
10 μs → 8 μs copy. Calling disjoint graphs “dynamic batching.”
