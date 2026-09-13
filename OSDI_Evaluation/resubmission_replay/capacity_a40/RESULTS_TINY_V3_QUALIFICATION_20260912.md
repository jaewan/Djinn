# Tiny public qualification under the /3 acceptance boundary — 2026-09-12

One A40 acquisition pair. Closes the H0 public-registration exit gate and the
E0 fresh-qualification exit together. **Correctness and placement evidence only:
no timing, ratio, capacity advantage or 70B readiness claim follows from it.**

## Source identity

Git HEAD `f7f93982fee47bad1b48d239d45a26ef18b4950a` **plus uncommitted H0/E0
repairs**. The capture's own `source_manifest.json` (311 entries, rehashed by
the reader) binds the runtime that actually executed:

| Executed source | sha256 |
|---|---|
| `djinn/backend/runtime/ring_buffer.py` | `e0b9ccbc253518a17262b02fbd3632acb8f8f94176a81366afef50cdee118b77` |
| `djinn/backend/runtime/weight_hooks.py` | `3da85cd605d7e59900fcb9e384d6583c1192ae55ebd036c77353928946a00e8d` |
| `djinn/server/ring_buffer_model_cache.py` | `243f93c8136a2124820783827fd3c3b834aafc87964355ba84e690c65b1fdc6f` |
| `djinn/server/model_cache_v23.py` | `f4c99d53fd60122128a2d58659bdfeb3e1b442010521db02fbbb30cf14449fa7` |
| `djinn/server/server.py` | `d0862cf20a2e00a9dec789bc8d1b2be35c58ca8a2b74895bcf0c710c614972b5` |

Interpreter: Python 3.11.0, torch 2.8.0+cu128, transformers 4.44.2.
Model: TinyLlama-1.1B-Chat-v1.0 @ `fe8a4ea1…`, P48, 4 tokens, 0.5 GiB ring,
2 exact slots. A40 was idle at preflight (1 MiB used, no compute apps).

## Result

`artifacts/djinn70b_readiness_20260912/tiny_public_v3_comparison_v3.json`

```
schema  capacity-public-native-comparison/3
status  QUALIFIED        checks 48/48        unknown: none
geometry recorded        source manifest: 311 files rehashed
```

Both guards PASS under `a40-capacity-guard/2`, each binding its own role and
capture: public 36.89 s, native 8.94 s, teardown `cleared` with empty initial
**and** final owned process/GPU-context observations.

### Physical placement actually recorded

| Quantity | Value |
|---|---|
| Blocks | 25 (3 resident, 22 streamed) |
| Streamed blocks pinned | all |
| Block bytes | 2,200,096,768 |
| Checkpoint tensors / elements | 201 / 1,100,048,384 |
| Parameter names covered by blocks | 201 |
| Ring capacity | 536,870,912 |
| Resident / staging / unused | 219,164,672 / 262,144,000 / 55,562,240 |
| Slots | `(219164672, 131072000)`, `(350236672, 131072000)` |
| Streamed bytes per pass | 1,980,932,096 |

The inventory is closed against geometry parsed from the checkpoint's own
safetensors headers, not against anything the runtime reports:
`1,100,048,384 × 2 = 2,200,096,768`; resident + staging + unused = ring
capacity; slots lie inside the ring and do not overlap.

### Output

Public `[29889, 13, 1576, 21118]`, bit-exact final logits against the native
oracle, and a **second request in a fresh session returns identical IDs and
identical final logits**. One correct token cycle does not exercise slot reuse
or repeated cache lookup; this one does.

### The native oracle reproduces

The freshly acquired native reference is **bit-exactly identical** to the
preserved 2026-09-10 capture at
`Djinn_asplos_submission/artifacts/resubmission/capacity_a40_20260910/tiny`
(same `[4, 32000]` logits tensor, same IDs). The preserved custody is
reproducible on current source and hardware. It was re-acquired rather than
reused because a `/1` guard report names no role, no capture and no teardown;
the old one is preserved unchanged.

## Why the label is worth more than the previous one

The `/2` reader returned `QUALIFIED 28/28` for a Tiny capture whose entire
physical inventory had been replaced, in memory, by two invented one-byte
blocks. Reproduced on the preserved `tiny_public_v2` capture, and again on this
fresh one — same evidence, both readers:

| Reader | Intact fresh capture | Same capture, 25 blocks → 2 invented one-byte blocks |
|---|---|---|
| `/2` | QUALIFIED 28/28 | **QUALIFIED 28/28** |
| `/3` | QUALIFIED 48/48 | NOT_ESTABLISHED — `inventory_total_bytes`, `block_param_coverage`, `layout_partition` |

`/2` is retained verbatim so its recorded verdicts stay reproducible. Its
numerical gates were never the weakness: substituting the inventory leaves
every logit untouched, which is exactly why placement needs evidence of its own.

## Scope and limits

- **No performance claim.** Elapsed times are guard wall-clock for a cold
  correctness request on a shared-purpose machine, not a latency measurement.
- **Tiny is not 70B and A40 is not L4.** This qualifies the acceptance boundary
  and the repaired registration path on a small model. H1's host accounting and
  execution-budget work remain open, unchanged.
- **An inventory is not an observed copy.** These gates check that the layout
  the worker reports is consistent with the checkpoint's geometry and the ring's
  own ledger. Observed-copy evidence is a separate gate and is not claimed here.
- Older captures do **not** retroactively qualify under `/3`. Re-reduced,
  `tiny_public_v2` returns NOT_ESTABLISHED with nine explicit `unknown`
  obligations (legacy guard schema, absent per-block parameter names, absent
  slot/layout ledger). That is the intended outcome, not a new failure of that
  capture: unknown is not a pass, and its original `/2` verdict is preserved.

## Evidence

```
artifacts/djinn70b_readiness_20260912/
  tiny_public_v3/            capture: result.json, result_repeat.json,
                             worker_observations.json, checkpoint_inventory.json,
                             source_manifest.json + executed_source/, scope, inputs
  tiny_public_v3_guard/      guard.json (/2), command.json, samples.jsonl, process.log
  tiny_native_v3/            native reference incl. raw_logits.pt
  tiny_native_v3_guard/
  tiny_public_v3_comparison_v3.json
```

Local artifacts, not an independent backup; checkpoint weights are not included.
