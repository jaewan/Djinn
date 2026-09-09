# Tensor Process C0 — QAT observer probe results v1

**Date:** 2026-08-21 (A40 run 2026-08-22 ~03:50 UTC)  
**Protocol:** `experiments/asplos_tensor_process_c0_qat_observer_probe_protocol_v1.md`
(frozen before the first export)  
**Harness:** `experiments/tp/c0_qat_observer_probe.py`  
**Artifact:** `artifacts/asplos/tp_c0_qat_observer_probe_20260821/result.json`  
**Label:** `LOCAL_LOOPBACK`  
**Status:** complete. **Not a paper result. Not a capacity campaign. B4 is not
authorized.**

Device: NVIDIA A40 (`cuda:0`), idle at start (1 MiB, 0% util), `flock -s`
`host-performance.lock` + exclusive `gpu0-a40.lock`. Seed `20260821`.
`torch 2.8.0+cu128`. Tiny conv + 10-way head, batch 2 × `3×16×16`. No
BatchNorm. Capsule construction is production native certification (export +
`run_decompositions({})` + certify).

Pinned classes: `MinMaxObserver`, `MovingAverageMinMaxObserver`,
`HistogramObserver`, `FakeQuantize`, `FusedMovingAvgObsFakeQuantize` (the
object `get_default_qat_qconfig()` actually installs).

## Decision

`C0_OBSERVERS_IN_D`

Hand-placed `MinMaxObserver` in the traced forward admits with
`mutation_witness=present`. Decomposed `BUFFER_MUTATION` targets are
`observer.min_val` and `observer.max_val`. Those names land in D, not R.
`eval()` does **not** drop them.

That is a different effect class from B3 BatchNorm. BN residue vanishes in
`eval()` (`DEFER_POLICY_SAFE`). MinMaxObserver.forward always `copy_`s
`min_val`/`max_val`; it does not consult `self.training`. If calibration is
the app, `eval()` is not an honest escape.

This does **not** authorize B4. Binding size is out of scope (R ≈ 900 B).
Eager `prepare_qat` / `FakeQuantize` — the natural QAT program — refuse
export before the capsule opcode allowlist. Do not widen that allowlist.
Do not treat TinyConv+MinMaxObserver as a production QAT application.

## Rows

| Row | admitted | witness | BUFFER_MUTATION | observers land | R | D | mode | label | error (short) |
|---|---|---|---:|---|---:|---:|---|---|---|
| tiny_plain | yes | absent | 0 | none | 896 B | 360 B | control | CONTROL | |
| tiny_minmax_calibrate | yes | present | 2 | D | 900 B | 368 B | calibrate | C0_OBSERVERS_IN_D | |
| tiny_minmax_eval | yes | present | 2 | D | 900 B | 368 B | eval | C0_OBSERVERS_IN_D | |
| tiny_ma_minmax_calibrate | no | — | — | — | — | — | calibrate | C0_REFUSE | `UserError` data-dependent `Eq(u0, 1)` in observer forward |
| tiny_histogram_calibrate | no | — | — | — | — | — | calibrate | C0_REFUSE | same `UserError` in HistogramObserver forward |
| tiny_fakequant_calibrate | no | — | — | — | — | — | calibrate | C0_REFUSE | same `UserError` in FakeQuantize forward (`observer_enabled[0] == 1`) |
| tiny_fakequant_eval | no | — | — | — | — | — | eval | C0_REFUSE | same |
| tiny_fakequant_observers_disabled | no | — | — | — | — | — | observers_disabled | C0_REFUSE | same; `disable_observer` never reached a certificate |
| tiny_prepare_qat_calibrate | no | — | — | — | — | — | calibrate | C0_REFUSE | Dynamo skips `_observer_forward_hook` |
| tiny_prepare_qat_eval | no | — | — | — | — | — | eval | C0_REFUSE | same hook skip |
| tiny_prepare_qat_observers_disabled | no | — | — | — | — | — | observers_disabled | C0_REFUSE | same hook skip |

Mutation names on the admitted MinMax rows: `observer.min_val`,
`observer.max_val`. Trainable: `fc.weight`, `fc.bias`. Control R is the frozen
conv; D is the head. MinMax adds 4 B `eps` on R and 8 B of statistic buffers
on D.

Certify-phase `torch.export` `UserError` / Dynamo `Unsupported` are scored
`C0_REFUSE` because the capsule never admitted. They are not
`SelectiveCertificationError` and were not patched. Prepare/convert APIs
succeeded; export did not.

No row received `C0_POLICY_SAFE_IF_DISABLED`. The only admitted observer
family still mutates in `eval()`. The `disable_observer` rows never produced
a graph.

## Interpretation (not a paper claim)

1. **Effect class is real.** Calibration-mode observer statistics can appear
   as decomposed `BUFFER_MUTATION` and the capsule will put them in D.
   `requires_grad` does not mark `min_val`/`max_val`. This is the residue
   B2 reserved for a second authorization.
2. **`eval()` is not the BN escape.** MinMaxObserver updates in eval. That
   is stronger than B3's `DEFER_POLICY_SAFE` finding, for this observer
   class only.
3. **Natural QAT is not yet a B4 application.** Default eager QAT
   (`prepare_qat` → `FusedMovingAvgObsFakeQuantize` plus activation hooks)
   fails Dynamo (`_observer_forward_hook` skipped). Python `FakeQuantize`
   and `MovingAverageMinMaxObserver` fail export on a data-dependent
   `Eq(u0, 1)` guard (the `observer_enabled` / first-observation branch).
   Those refusals are coverage of the export surface, not a size miss, and
   not a reason to admit Bernoulli or to skip tracing.
4. **Do not start B4 on the tiny MinMax fixture.** B2 criterion 1 still
   wants natural structure, not a module invented to exercise observers.
   A later authorized probe could try an exportable observer path (fused
   ATen op that traces, or PT2E) on a large trunk. That is not this probe
   and is not B4.
5. `C0_NOT_IN_GRAPH` did not occur: no admitted row left observer stats
   outside the decomposed mutation list.

## Non-goals held

No N-sweep, no EI-cert latency, no two-host, no Tiny/ResNet-18 clone
campaign, no B4, no commit, no CAS/barrier/live-R drop, no opcode allowlist
change, no B2 retcon.
