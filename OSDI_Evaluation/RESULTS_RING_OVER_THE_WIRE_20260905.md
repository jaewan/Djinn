# The ring cannot be reached over the wire — and the log says otherwise

Date 2026-09-05. Static trace of the production registration path, confirmed by
grep over the whole `djinn/` tree. No new measurement was needed.

## The chain, and where it breaks

A client registering a model reaches `server.py`'s registration handler, which
loads the model and then, at **`server.py:1807`**:

```python
# Register directly with ModelCacheV23 (skip ResilientModelHandler)
cache_v23 = get_model_cache_v23()
```

`ModelCacheV23.register_model` (`model_cache_v23.py:286-311`) then decides:

```python
should_use_ring_buffer = total_weight_gb > (available_vram_gb * 0.8)
if should_use_ring_buffer:
    logger.info(f"Model {label} is {total_weight_gb:.1f}GB (>...). Using ring buffer for streaming.")
    # Ring buffer will be handled by RingBufferModelCache wrapper in ResilientModelHandler
    # Just store the model as-is (hooks will be installed by the wrapper).
    self.models[fingerprint] = model
    return True
```

It defers the actual streaming to a wrapper that **the calling path just
explicitly skipped**. And nothing else picks it up:

- `RingBufferHookManager` is constructed in exactly one production location,
  `ring_buffer_model_cache.py:248`, inside
  `RingBufferModelCache._register_with_ring_buffer`.
- That is reachable only through `ResilientModelHandler`, which `server.py` uses
  only as the **fallback** after HuggingFace loading fails (`:1832`) and in
  `_handle_init_model` (`:2093`).
- **No client sends `init_model`** — grep across `djinn/frontend`, `djinn/core`
  and `djinn/wire` returns nothing.
- `server.py` never calls `install_ring_buffer_hooks` at all.

## Consequence

Over the wire, a model larger than 80% of free VRAM:

1. logs **"Using ring buffer for streaming"**,
2. has **no hooks installed**,
3. does **not stream**,
4. is stored whole as a resident module.

The log line asserts a behaviour that cannot occur on that path. That is worse
than an inert feature: it is a false positive in the one place an operator would
look to confirm streaming happened.

## This retro-explains the Aug-11 ring audit

`a40_job6_ring_path_audit_gpt2xl` reported `resident_parameters_bound_to_ring: 0`,
`streamed_parameters_replaced_by_placeholders: 0`, `binding_complete: false`,
all 581 parameters misbound — yet logits exact and the "streamed" run *faster*
than the reference (130 ms vs 884 ms). Every one of those is consistent with the
ring never being engaged and the model simply running resident. That audit was
not measuring a broken ring; it was measuring **an unreachable one**.

Earlier today I attributed that audit to `enable_ring_buffer=False`. The flag is
part of it, but this is the deeper cause: even with the flag on, the primary wire
path bypasses the component that installs the hooks.

## What this does and does not mean

It does **not** invalidate the capacity result. `capacity_rebase` drives
`WeightRingBuffer` / `WeightStreamer` / `install_ring_buffer_hooks` directly, and
today's end-to-end run confirmed real streaming of gpt2-xl through a 1.5 GB ring
with correct output. The mechanism works. What does not work is its **integration
into the served path**.

For the paper this is the sharpest possible statement of the gap already noted in
the component assessment: the measured system and the served system are different
systems, and here is the exact line where they diverge.

## Fix shape (not attempted)

Either route registration through `ResilientModelHandler` when the ring is
enabled, or have `ModelCacheV23` install the hooks itself instead of deferring to
a component its caller skips. Both are real changes to the admission path, which
is out of scope for today; the honest interim step is to make the misleading log
line conditional on hooks actually being installed.
