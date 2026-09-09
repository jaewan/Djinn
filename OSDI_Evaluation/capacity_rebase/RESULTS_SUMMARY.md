# Capacity Rebase Results (OPT, measured 2026-08-02)

FlexGen forces OPT (OPT-only support). Prompt 512, greedy. Effective streaming
bandwidth reported per-config (NOT the retired 23 GB/s / 88% PCIe claim).

## OPT-30B on A100-40GB (ut, torch 2.9). Model FP16 = 55.8 GB.
Oversubscription: native = 55.8/40 ≈ 1.4× (card); by resident budget 1.7× (ring32) .. 5.1× (ring11).

| Arm | budget | TTFT (ms) | decode (ms/tok) | notes |
|---|---|---|---|---|
| Djinn native | ring 32 (57% res) | 2625 | 2604 | stream 23.8 GB, ~9.1 GB/s |
| Djinn capped | ring 11 (20% res) | 4428 | 4408 | stream 44.8 GB, ~10.2 GB/s |
| HF Accel native | device_map auto | 7544 | 7154 | |
| HF Accel capped | max_mem 11 GiB | 16308 | 15527 | |
| FlexGen native | w_gpu 53% | 2427 | 2433 | peak GPU 30.3 GB, OPT-only + bespoke API |
| FlexGen capped | w_gpu 18%, cache CPU | 4580 | 4637 | |

Djinn TTFT speedup vs HF: native 2.87×, capped 3.68×.
Djinn vs FlexGen: native within ~8% (2625 vs 2427), capped within ~4% (4428 vs 4580).
=> Djinn MATCHES specialized SOTA offloader (FlexGen) while transparent+general;
   both ~3× faster than HF Accelerate. FlexGen is OPT-only w/ offline weight conversion.

## OPT-66B on A40-48GB (na2, torch 2.4.1). Model FP16 = 122.4 GB.
Oversubscription: native = 122.4/48 ≈ 2.55× (card); by resident budget 3.06× (ring40) .. 5.1× (ring24).

| Arm | budget | TTFT (ms) | decode (ms/tok) | notes |
|---|---|---|---|---|
| Djinn native | ring 40 (33% res) | 4618 | 4474 | stream 82.4 GB, ~18.4 GB/s |
| Djinn capped | ring 24 (20% res) | 5353 | 5151 | stream ~98 GB, ~19 GB/s |
| HF Accel native | device_map auto | RUNNING on na2 (slow, 122GB) | | |
| HF Accel capped | max_mem 24 GiB | pending | | |
| FlexGen native/capped | | pending (needs 132GB numpy convert) | | |

Paper presents OPT-66B as a Djinn SCALING point (native+capped); HF/FlexGen-66B
optional (na2 battery still running as of writing). Paper builds clean without them.

## Paper edits (local Overleaf repo, NOT committed/pushed)
- Sec6_Evaluation.tex: rewrote ssec:eval_virt + tab:virt_metrics (OPT-30B/A100-40GB
  3-way + OPT-66B/A40 scaling); testbed line; eval_multimodel cross-ref.
- Ext_Abstract, Abstract, Ext_Conclusion, Ext_Introduction (x3), Ext_GPUFreeClient:
  retired "70B on 24GB L4, 3.21x vs HF" -> "OPT-30B/40GB + OPT-66B/48GB, matches
  FlexGen within 8%, 2.9-3.7x vs HF Accelerate, transparent".
- Retired the 23 GB/s / 88%-of-PCIe claim; report measured effective BW per-config
  (A100 ~9-10 GB/s, A40 ~18-19 GB/s) and flag the decode pipeline as a known limit.
- Extended builds 23pp, camera-ready 15pp, 0 errors, 0 undefined refs.

## Notes / honesty flags
- Decode uses synchronous-fallback streaming (I/O-bound), consistent with the
  paper's framing that decode at extreme oversubscription is physics-limited.
- Ring-buffer fixes applied for OPT support (not frozen files):
  weight_hooks.py (parent-layer pre-hook for pre-LN), ring_buffer.py
  (execution-order block_idx), djinn_capacity.py harness (keep non-block params
  resident; true model size pre-placeholder).
- GPU-only PyTorch OOMs on both (model > VRAM) — the capacity wall being unlocked.
