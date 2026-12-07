"""Isolated HF reference. Rebuild each tenant's prefix, capture donor rows, patch public layers."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch
from transformers import DynamicCache

from runners.hf import load_model
from workload.models import resolve_snapshot
from workload.trace import clamp_ids, context_ids, load_trace, sha256, unit_ids


def after_block(rows, index):
    def observe(module, args, output):
        x = output[0] if isinstance(output, tuple) else output
        rows[index] = x.detach().clone()
    return observe


def substitute(row):
    def apply(module, args, output):
        if isinstance(output, tuple):
            return (row, *output[1:])
        return row
    return apply


def fired(model, ids, prefix, *, donor=None, patch=None):
    # The H2 public observable is the one-row head. This independently calls the
    # stock HF model on device and installs hooks via its public PyTorch API.
    with ExitStack() as hooks:
        def final_row(_module, args):
            return (args[0][:, -1:, :], *args[1:])
        hooks.callback(model.lm_head.register_forward_pre_hook(final_row).remove)
        if donor is not None:
            for i, layer in enumerate(model.model.layers):
                hooks.callback(layer.register_forward_hook(after_block(donor, i)).remove)
        if patch:
            for i, tensor in patch:
                hooks.callback(model.model.layers[i].register_forward_hook(substitute(tensor)).remove)
        cache = DynamicCache.from_legacy_cache(prefix) if prefix is not None else None
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    return out


def visible_digest(x):
    a = x.detach().cpu().contiguous().numpy()
    return dict(sha256=hashlib.sha256(a).hexdigest(), dtype=str(a.dtype), shape=list(a.shape))


@torch.inference_mode()
def oracle(model, path, duration, out):
    header, tenants, lines = load_trace(path)
    vocab = model.config.vocab_size
    device = next(model.parameters()).device
    out.write(json.dumps(dict(event="reference", trace_sha256=sha256(path), trace=path.name, duration=duration,
                              projection="last hidden row, full vocab, public HF", device=str(device))) + "\n")
    for sid, ten in tenants.items():
        start = ten["start_s"]
        def ids(seq):
            return torch.tensor([clamp_ids(seq, vocab)], device=device, dtype=torch.long)
        result = fired(model, ids(context_ids(ten, vocab)), None)
        prefix = result.past_key_values
        if hasattr(prefix, "to_legacy_cache"):
            prefix = prefix.to_legacy_cache()
        del result
        rows = {}
        for line in lines[sid]:
            start += line["think_before_s"]
            if start > duration:
                break  # latency is nonnegative; this bounds all possible offered keys
            clean = line["capture"] == "clean"
            x = ids(unit_ids(ten, line, vocab))
            ix = [(line["hook_layer"] + i) % len(model.model.layers) for i in range(line["span"])]
            patch = [(i, rows[i]) for i in ix] if not clean else None
            result = fired(model, x, prefix, donor=rows if clean else None, patch=patch)
            out.write(json.dumps(dict(event="visible", tenant=sid, step=line["step"],
                                      **visible_digest(result.logits))) + "\n")
            del result
        del prefix, rows
        out.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--traces", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--duration", type=float, default=420)
    a = p.parse_args()
    torch.set_num_threads(2)
    a.output.mkdir(exist_ok=True, parents=True)
    header, _, _ = load_trace(a.traces[0])
    model = load_model("llama3-8b", resolve_snapshot(header["models"]["llama3-8b"]))
    for trace in a.traces:
        path = a.output / (trace.stem + ".jsonl")
        with path.with_suffix(".partial").open("x") as f:
            oracle(model, trace, a.duration, f)
        path.with_suffix(".partial").rename(path)
