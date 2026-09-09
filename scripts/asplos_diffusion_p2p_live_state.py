#!/usr/bin/env python3
"""Corrected live-state audit for canonical Prompt-to-Prompt.

The first characterization reported 3.39 GB by SUMMING attention bytes observed
over 50 steps. That is not live state. The canonical diffusers implementation
(examples/community/pipeline_prompt2prompt.py) does two things that invalidate
the sum:

  * spatial filter -- `forward()` only stores when `attn.shape[1] <= 32**2`, so
    high-resolution maps are never retained;
  * temporal accumulation -- `between_steps()` ADDS step_store into
    attention_store and then clears step_store, so the live set is one
    accumulated tensor per site, not one per site per step.

This measures boundary-resident bytes under those semantics: what must remain
live after request A completes and before request B is known.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REV = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
SPATIAL_LIMIT = 32 ** 2   # canonical filter


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()
    out = Path(args.report); out.mkdir(parents=True, exist_ok=False)

    torch.backends.cuda.matmul.allow_tf32 = True
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, revision=REV, torch_dtype=torch.float16, variant="fp16",
        use_safetensors=True, safety_checker=None, requires_safety_checker=False).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    seen = {"all_sites": [], "kept_sites": []}

    def mk(name):
        def h(mod, inp, out):
            hs = inp[0]
            if hs is None:
                return
            q = hs.shape[1]
            heads = getattr(mod, "heads", 8)
            b = hs.shape[0]
            nbytes = b * heads * q * 77 * 2
            seen["all_sites"].append((name, q, nbytes))
            if q <= SPATIAL_LIMIT:                     # canonical spatial filter
                seen["kept_sites"].append((name, q, nbytes))
        return h

    hooks = [m.register_forward_hook(mk(n))
             for n, m in pipe.unet.named_modules() if n.endswith("attn2")]
    g = torch.Generator("cuda").manual_seed(20260818)
    pipe("a photograph of an astronaut riding a horse",
         num_inference_steps=args.steps, generator=g, output_type="latent")
    for h in hooks:
        h.remove()

    steps = args.steps
    all_per_step = {}
    kept_per_step = {}
    for name, q, nb in seen["all_sites"]:
        all_per_step[name] = nb
    for name, q, nb in seen["kept_sites"]:
        kept_per_step[name] = nb

    unfiltered_one_step = sum(all_per_step.values())
    filtered_one_step = sum(kept_per_step.values())
    model_bytes = sum(p.numel() * p.element_size()
                      for m in (pipe.unet, pipe.vae, pipe.text_encoder) for p in m.parameters())

    rep = {
        "steps": steps,
        "cross_attn_sites_total": len(all_per_step),
        "cross_attn_sites_kept_by_spatial_filter": len(kept_per_step),
        "sites_excluded_by_spatial_filter": len(all_per_step) - len(kept_per_step),
        "query_lengths_all": sorted({q for _, q, _ in seen["all_sites"]}),
        "query_lengths_kept": sorted({q for _, q, _ in seen["kept_sites"]}),
        "unfiltered_one_step_bytes": unfiltered_one_step,
        "canonical_live_bytes_accumulated_store": filtered_one_step,
        "withdrawn_sum_over_steps_unfiltered": unfiltered_one_step * steps,
        "model_bytes": model_bytes,
        "canonical_live_over_model": filtered_one_step / model_bytes,
        "withdrawn_figure_over_model": (unfiltered_one_step * steps) / model_bytes,
        "overcount_factor": (unfiltered_one_step * steps) / max(filtered_one_step, 1),
    }
    (out / "p2p_live_state.json").write_text(json.dumps(rep, indent=2, sort_keys=True))
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
