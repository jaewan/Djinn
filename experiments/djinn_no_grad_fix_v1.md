# Emformer inference under `no_grad` — frozen protocol v1

Status: **prospectively frozen**, 2026-08-16, before the change was written.

## 1. The defect

`DJINN_EMFORMER_CAPACITY_RESULTS.md` established that the Emformer decoder runs
inference **without `no_grad`**, despite being in `.eval()`. A retained autograd
graph accumulates per stream:

| rounds | grad enabled | `no_grad` |
|---|---|---|
| 10 | 79.5 MiB | — |
| 30 | 205.9 MiB | **5.2 MiB** |
| 60 | 401.7 MiB | **5.3 MiB** |

**~6.6 MiB per boundary, unbounded**, against a true persistent state of 5.2 MiB.
Also ~11% slower per boundary (38.3 → 34.5 ms at N=1).

Every measurement in this project ran this way, including F10 and all five
transport-endpoint generations, with memory growing monotonically through each
run.

## 2. Scope — Emformer inference only

An audit of the three files that call `.infer()` found `no_grad` absent from all
Emformer sites. **The training workloads are already correct** and must not be
touched: `djinn_natural_workloads_v3.py` uses `no_grad` for the inference halves
of DQN and TGN (lines 170, 190, 569, 579) and `backward()` where gradients are
genuinely required (lines 195, 685). A blanket change would break them.

Sites to change, and nothing else:

| file | site |
|---|---|
| `djinn_emformer_rtt_gate.py` | `emformer_stream_step` (the registered transition) |
| `djinn_emformer_rtt_gate.py` | warm-up `.infer` |
| `djinn_emformer_rtt_gate.py` | native-arm `.infer` |
| `djinn_transport_endpoint_v5.py` | both arms' `.infer` |
| `djinn_natural_workloads_v3.py` | the Emformer adapter's `step()` only |

## 3. `no_grad`, not `inference_mode`

`inference_mode` is marginally faster and produces **inference tensors**, which
carry restrictions on later autograd use, saving for backward, and some
view/mutation paths. The continuation contract rebuilds tensors with
`set_`/`as_strided` and the store canonicalises with `clone().contiguous()`, so
inference tensors risk a failure in machinery unrelated to the defect being
fixed. `no_grad` was measured to give the identical 5.2 MiB flat footprint, so
the extra restriction buys nothing here.

## 4. Expected consequences, stated before the run

1. **The transition digest will change.** `emformer_stream_step` gains a
   `with` block, so its code object changes, so `spec.digest` changes. That is
   the identity contract working correctly — different deployed code, different
   identity — not a regression.
2. **F10 timings will change**, native and RTT arms both, by roughly −11%.
3. **Outputs must not change.** `no_grad` affects graph construction, not
   values. Any change in tokens, transcript, state digest, or alias signature is
   a **failure**, not an expected side effect.

## 5. Acceptance

- **F10 passes all six axes**: `outputs_tokens`, `outputs_text`,
  `metadata_tokens`, `metadata_scores`, `alias`, `final_state`.
- **The transcript is byte-identical to the pre-change run.** This is the real
  test: the fix must be invisible in the values.
- **Per-stream memory is flat** across a long run, not growing.
- Both suites pass; Section 9 probe 4/4; the sealed v3 gate summary digest
  re-reduces to `9fdf5e36…` unchanged — re-reducing a sealed artifact cannot be
  affected by a script change, and if it were, that would be the alarm.

## 6. What is deliberately not done

**The six-workload v3 gate is not re-run.** Its sealed artifact
(`natural_gate_v3_20260816_e9401e8`) is pinned to its runner commit and remains
authoritative for its verdicts. The Emformer adapter change would alter a future
re-run's memory figures but not its terminal status — admission is a contract
question, not a memory one, and the workload stays `unsupported_contract` either
way. Re-running six workloads with network acquisition to refresh figures that no
current claim depends on is not justified here; it is recorded as available.

Likewise the **transport endpoint is not re-qualified in this change**. v5 is
implemented and unqualified; this fix removes a confound from any future
qualification, which is a reason to do it first, not a reason to bundle them.
