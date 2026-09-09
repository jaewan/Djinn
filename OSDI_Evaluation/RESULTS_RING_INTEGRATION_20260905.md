# Integrating the ring into the wire path — done, guarded, and blocked by a second bug

Date 2026-09-05. Nothing committed.

## What was changed

`ModelCacheV23.register_model`'s ring branch used to log "Using ring buffer for
streaming", store the model whole, and defer hook installation to
`RingBufferModelCache` — a component the primary path (`server.py:1807`,
"Register directly with ModelCacheV23 (skip ResilientModelHandler)") bypasses.
Nothing streamed.

1. **`attach_ring_streaming()`** — a shared helper in `ring_buffer_model_cache.py`
   that registers a model with a per-device shared `WeightRingBuffer` +
   `WeightStreamer` and installs its hooks. One implementation, two callers.
   Its window is reserved from the VMU Text segment (§3.2), so it costs no extra
   VRAM.
2. **`ModelCacheV23` calls it** instead of deferring. Capacity derives from the
   VMU Text budget × `RING_SHARE_OF_TEXT`.
3. **The branch now fails closed.** If streaming cannot be attached it logs and
   returns `False` rather than storing the model resident while reporting
   streaming. That was the exact failure mode this branch had.
4. **`GENIE_VMU_RING_THRESHOLD`** plumbs the routing fraction, which was
   hardcoded `0.8` here and again in `RingBufferConfig`. It decides whether a
   model streams, so it belongs in config.

## What the test showed

gpt2-xl registered through `ModelCacheV23` with the threshold lowered so the ring
branch fires:

- routing fired correctly and `attach_ring_streaming` ran;
- `ring.register_model` succeeded;
- **`install_hooks()` raised** `AttributeError: 'Parameter' object has no
  attribute 'register_forward_pre_hook'` (`weight_hooks.py:257`);
- the guard **refused registration** (`register_model -> False`) instead of
  claiming streaming;
- the model, left unhooked and resident, still produced correct output
  (argmax match, `max_abs_err 0.0`).

So the integration and its safety property are demonstrated. The path is still
blocked by a second, pre-existing bug.

## The second bug

`install_hooks()` uses block-granularity hooks **only if
`registration.blocks` is non-empty**, else falls back to `_install_param_hooks`,
which calls `register_forward_pre_hook` on a `torch.nn.Parameter` — a method
`Parameter` does not have. That legacy path cannot ever have run successfully.

`blocks` is populated when the model is **oversubscribed** against the ring. In
the capacity harness (2.9 GB model, 1.5 GB ring) it produced 292 blocks and the
block path worked — that is the run measured earlier today. In this test the
derived ring was ~15 GB and the model 2.9 GB, so nothing needed streaming, blocks
was empty, and the broken legacy path was taken.

Two consequences:
- a model that **fits** the ring should not install streaming hooks at all —
  there is nothing to stream — rather than falling into a dead legacy path;
- `RingBufferModelCache._register_with_ring_buffer` (`:248`) constructs the same
  manager and calls the same `install_hooks()`, so it has the same latent
  failure. Its ring path has evidently never been exercised in the fits-in-ring
  case.

## State

Implemented and guarded; **not yet proven end to end over the wire**. The
remaining work is small and well-defined: skip hook installation when nothing is
streamed, and either fix or delete `_install_param_hooks`. I stopped rather than
start a third fix in one pass.

Earlier claims that stand: the ring streams correctly in the oversubscribed case
(gpt2-xl through a 1.5 GB ring, ~110 ms/token, correct output), and it can take
its window from the VMU Text segment at zero extra VRAM.
