# Tensor Process C0 — QAT observer feasibility probe protocol v1

**Date:** 2026-08-21  
**Depends on:** B2 freeze `experiments/asplos_tensor_process_b2_application_selection_protocol_v1.md`;
B3 result `DEFER_POLICY_SAFE` on BatchNorm
(`experiments/asplos_tensor_process_b3_application_probe_results_v1.md`).  
**Status:** frozen before the first export. **Not a paper result. Not a
capacity campaign. Not B4.**  
**Label:** `LOCAL_LOOPBACK`

B2 said quantization observers wait for an explicit second authorization.
This probe **is** that authorized screening. It does not adopt QAT as the
Phase B application and does not retcon B2 criteria (`STOP_RETCON`).

## Purpose

Does calibration-mode observer state appear as decomposed `BUFFER_MUTATION`?
Does `CompilerSelectiveCapsule` admit the program? Is there an `eval()` /
`disable_observer` escape that makes `requires_grad` complete (the BN
`DEFER_POLICY_SAFE` analog)?

Thesis: compiler-derived writable set licenses sharing a trunk that mutates
in-place buffers that `requires_grad` does not mark. BN residue vanishes in
`eval()`. QAT observers (`min_val` / `max_val` / histogram) mutate during
calibration; `eval()` is not an honest escape if **calibration is the app**.

## Pinned software (this venv)

- Python: `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python`
- `torch 2.8.0+cu128`
- Observer / fake-quant classes actually imported here (do not substitute):
  - `torch.ao.quantization.observer.MinMaxObserver`
  - `torch.ao.quantization.observer.MovingAverageMinMaxObserver`
  - `torch.ao.quantization.observer.HistogramObserver`
  - `torch.ao.quantization.fake_quantize.FakeQuantize`
  - `torch.ao.quantization.fake_quantize.FusedMovingAvgObsFakeQuantize`
    (this is what `get_default_qat_qconfig()` installs)
- APIs: `torch.ao.quantization.prepare_qat`, `get_default_qat_qconfig`,
  `disable_observer` from `torch.ao.quantization.fake_quantize`.
- `torch.ao.quantization` is deprecated toward torchao in 2.10. This probe
  uses the in-tree eager path that exists in 2.8; it does not migrate.

Statistic buffers of interest: `min_val`, `max_val`, `histogram`. FakeQuantize
also holds `scale`, `zero_point`, `observer_enabled`, `fake_quant_enabled`.
The effect-class question is the statistic buffers.

## Candidates (frozen list)

One tiny architecture. No EfficientNet. No ResNet-18 / Tiny-ImageNet clone
campaign. No architecture tour. `weights=None` is N/A (no torchvision trunk).

Shared construction, seed `20260821`:

- `TinyConvHead`: `Conv2d(3, 8, 3, padding=1)` frozen (`requires_grad=False`),
  global mean pool, `Linear(8, 10)` trainable. **No BatchNorm.**
- Inputs: batch 2 × `3×16×16`. Target `[2, 7]`.
- Device: this A40 (`cuda:0`) under `flock` if CUDA export works; CPU is
  acceptable if observers export without GPU. Record the device actually used.

Rows (name, construction, mode):

1. `tiny_plain` — no observer. Control: expect `mutation_witness=absent`.
2. `tiny_minmax_calibrate` — `MinMaxObserver` in `forward` after conv; `train()`.
3. `tiny_minmax_eval` — same module, `eval()`.
4. `tiny_ma_minmax_calibrate` — `MovingAverageMinMaxObserver`; `train()`.
5. `tiny_histogram_calibrate` — `HistogramObserver`; `train()`.
6. `tiny_fakequant_calibrate` — `FakeQuantize` wrapping `MinMaxObserver`;
   observers enabled; `train()`.
7. `tiny_fakequant_eval` — same, `eval()`.
8. `tiny_fakequant_observers_disabled` — same, `train()`, then
   `module.apply(disable_observer)`.
9. `tiny_prepare_qat_calibrate` — `qconfig = get_default_qat_qconfig()`;
   `prepare_qat`; observers enabled; `train()`. Freeze conv weights after
   prepare; keep the Linear head trainable.
10. `tiny_prepare_qat_eval` — same, `eval()`.
11. `tiny_prepare_qat_observers_disabled` — same, `train()`,
    `module.apply(disable_observer)`.

If `prepare_qat` / observer construction fails, record the exception on that
row and continue. Do not hack the capsule, opcode allowlist, or fail-closed
RNG rule to admit the program.

## Trusted premises (same as B3)

`CompilerSelectiveCapsule(..., certified_no_external_effects=True,
certified_worker_owned_inputs=True)`. Production constructor (export +
`run_decompositions({})` + native certify). Decomposed graph is authority;
raw export is not. Do not drop CAS, `_ReadOnlyStorageBarrier`, or live R
byte-check. Do not withhold replay/certificate to manufacture an edge.

## Columns

| Column | Definition |
|---|---|
| name | frozen row name |
| admitted | bool |
| error | `Type: message` on refuse / prepare failure, else empty |
| mutation_witness | certificate field, or empty on refuse |
| n_BUFFER_MUTATION | `len(mutation_targets)` |
| mutation_name_sample | first 12 mutation targets |
| observer_stat_buffers | module buffer names ending in `min_val` / `max_val` / `histogram` |
| observer_stats_in_mutations | intersection with `mutation_targets` |
| observers_land | `D` if any stat buffer is a mutation target; `R` if stat buffers exist but none mutate; `none` if no stat buffers; empty on refuse |
| R_bytes / D_bytes | capsule group unique storage |
| eval_or_disable | `calibrate` / `eval` / `observers_disabled` / `control` |
| device | actual device string |
| elapsed_s | wall time for that row |
| row_label | see Decision |

## Decision (probe, not paper)

Per row, after attempting capsule construction:

- Prepare/construction exception, no capsule: record error; `row_label` empty
  (not a graph refuse).
- `SelectiveCertificationError` (seeded ops, unsupported output kind,
  quantized/subclass state, mutating graph target, native-cert mismatch,
  export mutated seed state, …): `C0_REFUSE`. Refusal is a result. Do not
  widen the allowlist.
- Admitted, at least one observer statistic buffer is a decomposed
  `BUFFER_MUTATION` target: `C0_OBSERVERS_IN_D`.
- Admitted, statistic buffers exist on the module but none appear in
  `mutation_targets`: `C0_NOT_IN_GRAPH` (EMA-like disqualifier: mutation
  outside the traced forward).
- Admitted, `eval` or `observers_disabled`, statistic mutations **absent**,
  and the matching calibrate row was `C0_OBSERVERS_IN_D`:
  `C0_POLICY_SAFE_IF_DISABLED`. Disabling is honest **post-calibration**.
  It does not make calibration-mode residue optional in the BN sense.
- Control `tiny_plain`: not scored as an observer label; record witness only.

Overall probe decision (exactly one):

1. Any **calibrate** (observers enabled) row is `C0_OBSERVERS_IN_D` →
   overall `C0_OBSERVERS_IN_D`. Calibration is a real residue class that BN
   is not, because the honest calibration program keeps observers on.
   `C0_POLICY_SAFE_IF_DISABLED` on disable/eval rows is a companion fact
   about frozen-scale deployment, not a disqualifier of calibration.
2. Else every constructed calibrate row is `C0_NOT_IN_GRAPH` →
   `C0_NOT_IN_GRAPH`.
3. Else every constructed calibrate row is `C0_REFUSE` (or prepare failed
   with no admitted calibrate row) → `C0_REFUSE`.
4. Do not emit overall `C0_POLICY_SAFE_IF_DISABLED` as the probe winner.
   That label is row-level only.

This probe does **not** authorize B4. Binding size (`N · R > 40 GiB`) is out
of scope: the tiny module cannot bind. A later authorized step would attach
observers to a large trunk **only if** this probe returns
`C0_OBSERVERS_IN_D`.

## Non-goals

N-sweep, EI-cert latency, two-host, Tiny/ResNet-18 clone campaigns, B4,
paper claim, second server, dropping CAS / barrier / live R check, admitting
Bernoulli/Dropout, substituting torchao PT2E for this screen, retconning B2
after seeing graphs.
