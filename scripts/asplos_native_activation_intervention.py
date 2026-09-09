#!/usr/bin/env python3
"""Native reference for the selected natural-idle application: activation intervention.

Selected by `experiments/asplos_application_selection_protocol_v1.md` (frozen) and
recorded in `..._results_v1.md`. This establishes the NATIVE side only: what the
application computes without Djinn, its exact correctness oracle, the state it
holds across idle boundaries, and where its boundaries are.

No Djinn code runs here and no comparative performance is computed. This is
Phase 4 of the screen: the native reference and trace.

The workflow reproduced is activation patching / causal tracing, the standard
mechanistic-interpretability method: run a clean prompt, capture a named module's
output, then run a corrupted prompt while substituting the captured activation,
and measure the causal effect on the model's prediction. The intervention is
user-authored per experiment -- which is the property that a fixed method surface
cannot anticipate.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

MODEL_ID = "distilgpt2"
MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"


def _load(model_id: str, revision: str, device: str):
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_id, revision=revision)
    model.eval().to(device)
    return tok, model


def _capture(model, module_path: str):
    """Capture one named module's output. Returns (handle, sink)."""
    sink = {}
    module = model.get_submodule(module_path)

    def hook(_mod, _inp, out):
        sink["value"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    return module.register_forward_hook(hook), sink


def _patch(model, module_path: str, replacement: torch.Tensor, position: int):
    """Substitute `replacement` at one sequence position of a module's output."""
    module = model.get_submodule(module_path)

    def hook(_mod, _inp, out):
        tensor = out[0] if isinstance(out, tuple) else out
        patched = tensor.clone()
        patched[:, position, :] = replacement[:, position, :]
        if isinstance(out, tuple):
            return (patched,) + tuple(out[1:])
        return patched

    return module.register_forward_hook(hook)


def run(device: str, module_path: str, seed: int) -> dict:
    torch.manual_seed(seed)
    tok, model = _load(MODEL_ID, MODEL_REVISION, device)

    clean = "The Eiffel Tower is located in the city of"
    corrupt = "The Colosseum is located in the city of"

    clean_ids = tok(clean, return_tensors="pt").input_ids.to(device)
    corrupt_ids = tok(corrupt, return_tensors="pt").input_ids.to(device)
    assert clean_ids.shape == corrupt_ids.shape, "prompts must align for patching"
    position = clean_ids.shape[1] - 1

    events: list[dict] = []

    def boundary(name: str, **extra):
        events.append({"event": name, "t_monotonic": time.monotonic(), **extra})

    # --- Phase 1: clean run, capture -------------------------------------
    boundary("clean_run_begin")
    handle, sink = _capture(model, module_path)
    with torch.no_grad():
        clean_out = model(clean_ids)
    handle.remove()
    captured = sink["value"]
    boundary(
        "clean_run_end",
        captured_bytes=captured.numel() * captured.element_size(),
        captured_shape=list(captured.shape),
        captured_dtype=str(captured.dtype),
    )

    # --- Idle boundary ----------------------------------------------------
    # In the real workflow this is the analyst reading the result and deciding
    # the next intervention. It is NOT simulated here: the native reference only
    # records that the boundary exists and what must survive it.
    boundary(
        "analysis_idle_boundary",
        state_that_must_survive_bytes=captured.numel() * captured.element_size(),
        immutable_weight_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
    )

    # --- Phase 2: corrupted baseline --------------------------------------
    boundary("corrupt_run_begin")
    with torch.no_grad():
        corrupt_out = model(corrupt_ids)
    boundary("corrupt_run_end")

    # --- Phase 3: patched run ---------------------------------------------
    boundary("patched_run_begin")
    handle = _patch(model, module_path, captured, position)
    with torch.no_grad():
        patched_out = model(corrupt_ids)
    handle.remove()
    boundary("patched_run_end")

    def top_k(logits, k=5):
        values, indices = logits[0, -1].topk(k)
        return [
            {"token": tok.decode([int(i)]), "id": int(i), "logit": float(v)}
            for v, i in zip(values, indices)
        ]

    clean_top = top_k(clean_out.logits)
    corrupt_top = top_k(corrupt_out.logits)
    patched_top = top_k(patched_out.logits)

    # Causal effect: how far the patched run's last-token logits moved from the
    # corrupted baseline toward the clean run. This is the application objective.
    delta_from_corrupt = float(
        (patched_out.logits[0, -1] - corrupt_out.logits[0, -1]).abs().max()
    )
    delta_from_clean = float(
        (patched_out.logits[0, -1] - clean_out.logits[0, -1]).abs().max()
    )

    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": device,
        "seed": seed,
        "module_path": module_path,
        "torch_version": torch.__version__,
        "prompts": {"clean": clean, "corrupt": corrupt, "patch_position": position},
        "oracle": {
            "clean_top5": clean_top,
            "corrupt_top5": corrupt_top,
            "patched_top5": patched_top,
            "patched_vs_corrupt_max_abs_logit_delta": delta_from_corrupt,
            "patched_vs_clean_max_abs_logit_delta": delta_from_clean,
            "intervention_had_effect": delta_from_corrupt > 0.0,
        },
        "state": {
            "immutable_weight_bytes": sum(
                p.numel() * p.element_size() for p in model.parameters()
            ),
            "captured_activation_bytes": captured.numel() * captured.element_size(),
            "captured_shape": list(captured.shape),
            "captured_dtype": str(captured.dtype),
        },
        "boundary_events": events,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--module-path", default="transformer.h.3")
    parser.add_argument("--seed", type=int, default=20260818)
    args = parser.parse_args()

    out = Path(args.report)
    out.mkdir(parents=True, exist_ok=False)
    result = run(args.device, args.module_path, args.seed)
    (out / "native_reference.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(
        {k: v for k, v in result.items() if k not in ("boundary_events",)},
        indent=2, sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
