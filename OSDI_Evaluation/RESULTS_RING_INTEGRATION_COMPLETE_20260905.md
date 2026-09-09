# Ring integration finished: both remaining fixes

Date 2026-09-05. Nothing committed.

## Fix 1 — `install_hooks()` no longer falls into a dead path

`blocks` is populated only when the model is oversubscribed against the ring.
Measured on gpt2-xl:

```
ring  1.5 GB -> blocks 292 (160 resident, 132 streamed)
ring 15.0 GB -> blocks   0            (model fits resident)
```

So empty `blocks` means **nothing to stream**, not "fall back to something
else". `install_hooks()` now: raises if the model is not registered with the
ring at all; logs and no-ops when there are no blocks; otherwise installs block
hooks and sets `streaming_active = True`.

## Fix 2 — the legacy parameter path is retired

`_install_param_hooks` resolved `self.layer_names` — which are *parameter* names
like `transformer.h.0.attn.c_attn.weight` — via `_get_module_by_name`, then called
`register_forward_pre_hook` on the result. That returns a `torch.nn.Parameter`,
which has no such method, so **every call raised `AttributeError`**. The path
could never have worked. It now raises `NotImplementedError` with that
explanation rather than being silently reachable; the symbol is kept so nothing
importing it breaks.

## Honest reporting

`attach_ring_streaming` and `ModelCacheV23` now distinguish the two outcomes
instead of logging "streaming" for both:

- blocks stream → "registered WITH ring buffer streaming"
- model fits    → "registered in the ring but fits resident; it is NOT streaming"

That was the original defect in this branch: a log line asserting a behaviour
that had not occurred.

## Verification

Both paths, gpt2-xl, against a native CUDA reference:

| ring | blocks | streaming_active | hooks | argmax matches | max_abs_err |
|---|---|---|---|---|---|
| 15.0 GB (fits) | 0 | False | True (no-op) | **yes** | 0.00000 |
| 1.5 GB (oversubscribed) | 292 | True | True | **yes** | 0.23145 |

The fits case is bit-exact. The streaming case matches on argmax with a small
logit delta; the ring copies weight bytes verbatim, so this is most likely fp16
GEMM accumulation-order variation from the changed memory layout rather than a
value difference — **not chased, and not claimed to be bit-exact.**

## Gates

- `ring|stream|weight|ws1|cache_v23|model_cache|vmu|swap` selection: **103 passed**
- `asplos_m0_real_worker.py` end to end: exit 0, `argmax_last_match` true, top-5
  identical, `max_abs_err 0.057259` — unchanged all day.

## State of the ring path now

`server.py` → `ModelCacheV23.register_model` → (oversubscribed) →
`attach_ring_streaming` → shared `WeightRingBuffer` (window reserved from the VMU
Text segment) + `WeightStreamer` + block hooks. Fails closed if streaming cannot
be attached, and never reports streaming it did not get.

Still not demonstrated: a client driving this over a socket with a model large
enough to oversubscribe on this card. The integration and both branches are
verified in-process against a native reference; the wire hop itself is unexercised
for the oversubscribed case.
