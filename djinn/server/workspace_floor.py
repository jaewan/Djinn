"""Geometry floor for the transient workspace of one forward (eager attention).

Used by admission for step shapes it has not observed. The high-water of
smaller observed shapes is not a bound for a larger one: eager attention
materializes scores of size heads x tokens x (context + tokens). Calibrated
against measured allocator peaks of Llama-2-7B FP16 eager (transformers 4.44.2,
matched7b_20261129/m0-eager.json and r2_diagnostics_20261129/d1-eager.json),
workspace = peak minus the KV the step allocates:
  2,048 new on 0 context: 1.150 GB measured, floor 1.445 GB;
  2,048 new on 2,048:     2.232 GB measured, floor 2.783 GB;
  16 new on 2,048:        0.009 GB measured, floor 0.045 GB.
Only defined for eager attention on Llama-style configs; returns None
otherwise, so callers fall back to their observed high-water.
"""
from typing import Optional

import torch

# Live bytes per attention-score element at the softmax peak: fp16 scores,
# fp16 scores + mask (a new tensor), fp32 softmax, fp16 cast, partly
# overlapping. Measured ~8.3 for fp16.
_SCORE_BYTES_EXTRA = 5   # per element, on top of element_size (fp16: 2 + ... = 9)
_CUSHION = 1.10
_FIXED = 32 * 1024 ** 2


def eager_workspace_floor_fn(model):
    """Return ``floor(tokens, context, batch=1) -> bytes`` for ``model``, or None."""
    config = getattr(model, "config", None)
    if config is None or getattr(config, "_attn_implementation", None) != "eager":
        return None
    heads = getattr(config, "num_attention_heads", None)
    kv_heads = getattr(config, "num_key_value_heads", heads)
    hidden = getattr(config, "hidden_size", None)
    inter = getattr(config, "intermediate_size", None)
    vocab = getattr(config, "vocab_size", None)
    if any(type(x) is not int or x <= 0 for x in (heads, kv_heads, hidden, inter, vocab)):
        return None
    if hidden % heads:
        return None
    width = hidden // heads
    try:
        dtype = next(model.parameters()).dtype
    except (AttributeError, StopIteration, TypeError):
        return None
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    elem = torch.empty((), dtype=dtype).element_size()

    def floor(tokens: int, context: int, batch: int = 1) -> Optional[int]:
        n, total = int(tokens), int(context) + int(tokens)
        if n <= 0 or total <= 0:
            return None
        scores = batch * heads * n * total * (2 * elem + _SCORE_BYTES_EXTRA)
        repeat = (2 * batch * heads * total * width * elem) if kv_heads < heads else 0
        logits = batch * n * vocab * (elem + 4)        # lm_head output + .float()
        mlp = batch * n * inter * elem * 3
        mask = batch * n * total * elem
        resid = batch * n * hidden * elem * 4
        return int((mask + resid + max(scores + repeat, mlp, logits)) * _CUSHION) + _FIXED

    return floor


# SDPA (flash / memory-efficient) does not materialise heads x tokens x context
# scores; its transient is dominated by the MLP, GQA key/value expansion (the
# 4.44.2 SDPA path repeats K/V to all heads), the 4-D causal mask and, when the
# output head runs on every position, the logits (lm_head output + .float()).
# Logits are NOT included here: admission adds them per request, because the
# number of logit rows depends on the request (last-token head or all rows).
# Uncalibrated beyond the statetenant runs: a cushion of 1.25, and admission
# still takes the larger of this and any observed peak for the shape.
_SDPA_CUSHION = 1.25


def _llama_geometry(model):
    config = getattr(model, "config", None)
    if config is None:
        return None
    heads = getattr(config, "num_attention_heads", None)
    kv_heads = getattr(config, "num_key_value_heads", heads)
    hidden = getattr(config, "hidden_size", None)
    inter = getattr(config, "intermediate_size", None)
    vocab = getattr(config, "vocab_size", None)
    if any(type(x) is not int or x <= 0 for x in (heads, kv_heads, hidden, inter, vocab)):
        return None
    if hidden % heads:
        return None
    try:
        dtype = next(model.parameters()).dtype
    except (AttributeError, StopIteration, TypeError):
        return None
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    elem = torch.empty((), dtype=dtype).element_size()
    return heads, kv_heads, hidden, inter, vocab, hidden // heads, elem


def sdpa_workspace_floor_fn(model):
    """Return ``floor(tokens, context, batch=1) -> bytes`` (logits excluded) for SDPA, or None."""
    config = getattr(model, "config", None)
    if config is None or getattr(config, "_attn_implementation", None) != "sdpa":
        return None
    geometry = _llama_geometry(model)
    if geometry is None:
        return None
    heads, kv_heads, hidden, inter, _vocab, width, elem = geometry

    def floor(tokens: int, context: int, batch: int = 1) -> Optional[int]:
        n, total = int(tokens), int(context) + int(tokens)
        if n <= 0 or total <= 0:
            return None
        repeat = (2 * batch * heads * total * width * elem) if kv_heads < heads else 0
        attn = batch * n * hidden * elem * 3                # q, attention output, o_proj
        mlp = batch * n * inter * elem * 3
        mask = batch * n * total * elem
        resid = batch * n * hidden * elem * 4
        return int((mask + resid + max(repeat + attn, mlp)) * _SDPA_CUSHION) + _FIXED

    return floor


def logits_bytes(model, rows: int, batch: int = 1) -> int:
    """Transient bytes of the output head for ``rows`` positions (output + float32 copy)."""
    geometry = _llama_geometry(model)
    if geometry is None or rows <= 0:
        return 0
    vocab, elem = geometry[4], geometry[6]
    return int(batch * rows * vocab * (elem + 4) * _SDPA_CUSHION)


def workspace_floor_fn(model):
    """The geometry floor for this model's attention implementation, or None."""
    return eager_workspace_floor_fn(model) or sdpa_workspace_floor_fn(model)
