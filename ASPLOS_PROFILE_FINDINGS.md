# Request-path profile — findings

First measurement of the client→worker request path (previously never profiled).
Harness `scripts/asplos_profile_request_path.py`; artifact
`artifacts/asplos/request_path/summary.json`. Production `DjinnServer` on an
A100-PCIE-40GB (GPU-a6f9662c…), CPU-only client over loopback, distilgpt2 (small
on purpose: isolates request OVERHEAD, not GPU compute). env
`~/beanstalk-reasoning/.venv` (torch 2.5.1). 50 warm iters after 5 warmup, under
shared host-performance + exclusive gpu0 flocks. Latency is a profile of overhead,
NOT a throughput/capacity claim.

## Numbers
One-time costs:
- `djinn.init`: **5989 ms** (torch/transformers import + connection setup).
- ghost `from_pretrained`: **32 ms** — metadata-only, confirms the GPU-free ghost
  load is cheap (no weights on the client).
- COLD first `model()`: **16881 ms** — carries REGISTER_MODEL + first EXECUTE +
  first-CUDA-init/autotune on the worker. Large one-time cost worth calling out.

Warm per-request latency (p50 / p90 / mean, ms) and response size:
| prompt tokens | p50 | p90 | mean | response logits | eff. wire |
|---|---|---|---|---|---|
| 8   | 10.94 | 11.31 | 10.94 | 0.80 MB | ~73 MB/s |
| 128 | 79.42 | 98.91 | 98.30 | 12.87 MB | ~131 MB/s |
| 512 | 448.39 | 601.66 | 478.39 | 51.46 MB | ~108 MB/s |

Client boundary: **0 `djinn.server` imports during the run** (sentinel enforced).

## Findings
1. **The warm request path is response-serialization-bound, not compute-bound.**
   distilgpt2's forward is sub-ms, yet warm latency grows ~linearly with prompt
   length because the worker returns **full-sequence** logits
   (`[1, seq, 50257]` fp32 → seq·50257·4 B). At 512 tokens that is 51 MB per
   request. The ~11 ms floor at 8 tokens is the fixed request overhead
   (serialize + loopback RTT + dispatch + decode), consistent with the ~12–18 ms
   warm round-trip and ~2–3 ms OS-tax reported elsewhere.
2. **Effective wire throughput is only ~100 MB/s over loopback**, which should
   sustain GB/s — so the cost is serialization/copy, not the socket. This is the
   first evidence for where a request-path optimization would pay.
3. **Actionable, not yet done (semantic change, flagged not fixed):** a serving
   client almost never needs all-position logits; returning only the last-token
   logits (or the sampled token) would cut the 512-token response from 51 MB to
   ~0.2 MB and make latency compute-bound. The current full-logits contract is
   what the M0/M1 correctness oracles compare against, so changing it is a
   deliberate interface decision, not a silent tweak.
4. **Cold start is dominated by one-time worker init** (16.9 s), separable from
   per-request cost; a paper must not fold it into steady-state latency.

## Scope / honesty
Single model, single client, loopback (no real NIC), fp32 logits. No throughput,
concurrency, or capacity number here. This profiles the overhead of one warm
request and its dominant term; a fair end-to-end serving comparison is separate.
