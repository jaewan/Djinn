"""CPU replay-readiness diagnostic for the *legacy breakpoint* suffix executor.

No checkpoint download, server, GPU, timing, or runtime edit. Small random models
test mechanics, not application quality. The native full forward is the oracle.
An exit status of 2 means this path is not qualified for a timing replay; it is
not converted into an expected-success regression test for broken behavior.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]


def compare(actual, expected):
    import torch
    if actual.shape != expected.shape:
        return {"allclose": False, "shape_matches": False}
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    return {
        "shape_matches": True,
        "finite": finite,
        "exact": bool(torch.equal(actual, expected)),
        "allclose": finite and bool(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)),
        "max_abs_error": float((actual - expected).abs().max()),
        "last_position_max_abs_error": float((actual[:, -1] - expected[:, -1]).abs().max()),
        "argmax_equal": bool(torch.equal(actual.argmax(-1), expected.argmax(-1))),
    }


def run_case(architecture, seed, cut):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
    from djinn.backend.runtime.breakpoint_hooks import BreakpointHookManager
    from djinn.server.breakpoint_executor import BreakpointExecutor

    torch.manual_seed(seed)
    if architecture == "gpt2":
        config = GPT2Config(vocab_size=128, n_embd=64, n_layer=3, n_head=4,
                            n_positions=32, use_cache=False,
                            resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                            _attn_implementation="eager")
        model = GPT2LMHeadModel(config).eval()
        layers, norm = model.transformer.h, model.transformer.ln_f
    else:
        config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=96,
                             num_hidden_layers=3, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=32,
                             use_cache=False, _attn_implementation="eager")
        model = LlamaForCausalLM(config).eval()
        layers, norm = model.model.layers, model.model.norm
    ids = torch.tensor([[1, 4, 9, 2, 8, 3, 10]], dtype=torch.long)
    collector = BreakpointHookManager(model, cut, "r6-cpu-readiness")
    captured = {}

    def hook(module, args, kwargs, output):
        # Call the production collector with exactly what its kwargs-blind hook
        # receives. Separately observe actual keyword context for diagnosis.
        captured["stored"] = collector._collect_activations(module, args, output)
        captured["keyword_tensor_names"] = sorted(k for k, v in kwargs.items()
                                                   if isinstance(v, torch.Tensor))
        captured["native_mask"] = kwargs.get("attention_mask")
        captured["activation"] = (output[0] if isinstance(output, tuple) else output).detach().clone()

    handle = layers[cut].register_forward_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            expected = model(ids).logits.detach().clone()
            repeated = model(ids).logits.detach().clone()
    finally:
        handle.remove()
    executor = BreakpointExecutor()
    executor._restored_activations = captured["stored"]
    with torch.no_grad():
        actual = executor._continue_from_layer(model, cut, captured["activation"],
                                               "r6-cpu-readiness")["logits"]
        # This control is independent of the Djinn suffix. At the final block,
        # the entire native tail is just the model's final norm and LM head.
        tail_control = model.lm_head(norm(captured["activation"])) if cut == 2 else None
        poisoned = captured["activation"].clone()
        poisoned[..., 0] += 1.0
        poison_output = executor._continue_from_layer(model, cut, poisoned,
                                                      "r6-poison-control")["logits"]
        # Follow-up localization controls, added after the initial failing
        # diagnostic. These alter only this disposable CPU model's hook, not
        # the repository runtime. They are not a production repair/oracle.
        norm_only, norm_and_mask = None, None
        if architecture == "llama":
            norm_hook = model.lm_head.register_forward_pre_hook(
                lambda module, args: (norm(args[0]),))
            try:
                norm_only = executor._continue_from_layer(
                    model, cut, captured["activation"], "r6-norm-only")["logits"]
                executor._restored_activations = dict(captured["stored"])
                if captured["native_mask"] is not None:
                    executor._restored_activations["attention_mask"] = captured["native_mask"]
                norm_and_mask = executor._continue_from_layer(
                    model, cut, captured["activation"], "r6-norm-and-mask")["logits"]
            finally:
                norm_hook.remove()
                executor._restored_activations = None
    return {
        "architecture": architecture, "seed": seed, "cut_zero_based": cut,
        "dtype": "float32", "device": "cpu", "input_ids": ids.tolist(),
        "config": config.to_dict(),
        "native_repeat": compare(repeated, expected),
        "production_suffix": compare(actual, expected),
        "independent_final_tail_control": compare(tail_control, expected) if tail_control is not None else None,
        "poison_changes_production_output": not torch.equal(poison_output, actual),
        "diagnostic_norm_only": compare(norm_only, expected) if norm_only is not None else None,
        "diagnostic_norm_and_saved_mask": compare(norm_and_mask, expected) if norm_and_mask is not None else None,
        "captured_keys": sorted(captured["stored"]),
        "actual_layer_keyword_tensors": captured["keyword_tensor_names"],
        "native_mask_present": captured["native_mask"] is not None,
        "stored_mask_present": "attention_mask" in captured["stored"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(REPO))
    import torch
    import transformers
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.ERROR)
    paths = [Path(__file__), REPO / "djinn/server/breakpoint_executor.py",
             REPO / "djinn/backend/runtime/breakpoint_hooks.py"]
    manifest = []
    for path in paths:
        data = path.read_bytes()
        target = args.out / "executed_source" / path.resolve().relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        manifest.append({"path": str(path.resolve().relative_to(REPO)),
                         "sha256": hashlib.sha256(data).hexdigest()})
    rows = [run_case(arch, seed, cut) for arch in ("gpt2", "llama")
            for seed in (7, 19) for cut in (0, 2)]
    qualified = all(r["production_suffix"]["allclose"] and r["native_repeat"]["exact"]
                    and r["poison_changes_production_output"] for r in rows)
    result = {
        "schema": "r6-whitebox-readiness/1", "scope": "CPU legacy suffix component only",
        "tolerance": {"atol": 1e-6, "rtol": 1e-5},
        "tolerance_policy": "fixed before acquisition; finite float32 tensors required; no post-result widening",
        "qualified": qualified, "cases": rows,
        "source": manifest, "invocation": sys.argv,
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "cuda_visible_devices": ""},
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in rows:
        print(row["architecture"], row["seed"], row["cut_zero_based"],
              json.dumps(row["production_suffix"], sort_keys=True))
    print("QUALIFIED" if qualified else "UNQUALIFIED: do not time this suffix path")
    return 0 if qualified else 2


if __name__ == "__main__":
    raise SystemExit(main())
