#!/usr/bin/env python3
"""Native characterization of interactive latent-space diffusion editing.

Screen: experiments/asplos_diffusion_fallback_screen_v1_1.md, step 1 of section 5.
NO Djinn and NO Ray run here. This measures the workflow itself, so the
analytical opportunity gate (screen section 6) can be applied before either arm
is built.

The workflow characterised is interactive latent editing with partial denoising
restart: the user generates, observes, then chooses a follow-up edit that resumes
from a mid-denoising latent rather than starting over. That resume point is the
private state whose retention is the whole question.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
DTYPE = torch.float16


def _bytes(t) -> int:
    return t.numel() * t.element_size()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--resume-at", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20260818)
    args = ap.parse_args()

    out = Path(args.report)
    out.mkdir(parents=True, exist_ok=False)

    from diffusers import StableDiffusionPipeline

    torch.backends.cuda.matmul.allow_tf32 = True
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=DTYPE, variant="fp16", use_safetensors=True,
        safety_checker=None,
        requires_safety_checker=False,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    rep: dict = {"model": MODEL, "revision": REVISION, "dtype": str(DTYPE),
                 "steps": args.steps, "resume_at": args.resume_at, "seed": args.seed}

    # ---- immutable / shared model state ---------------------------------
    comps = {"unet": pipe.unet, "vae": pipe.vae, "text_encoder": pipe.text_encoder}
    model_bytes = {k: sum(_bytes(p) for p in m.parameters()) for k, m in comps.items()}
    rep["immutable_model_bytes"] = model_bytes
    rep["immutable_model_bytes_total"] = sum(model_bytes.values())

    # ---- capture the mid-denoising latent (the persistent private state) --
    captured: dict = {}

    def grab(_pipe, step_index, timestep, cb_kwargs):
        if step_index == args.resume_at:
            captured["latents"] = cb_kwargs["latents"].detach().clone()
            captured["step_index"] = step_index
            captured["timestep"] = float(timestep)
        return cb_kwargs

    gen = torch.Generator("cuda").manual_seed(args.seed)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    img1 = pipe("a photograph of an astronaut riding a horse", num_inference_steps=args.steps,
                generator=gen, callback_on_step_end=grab,
                callback_on_step_end_tensor_inputs=["latents"]).images[0]
    torch.cuda.synchronize()
    rep["full_generation_seconds"] = time.perf_counter() - t0

    lat = captured["latents"]
    rep["latent_shape"] = list(lat.shape)
    rep["latent_dtype"] = str(lat.dtype)
    rep["persistent_private_state_bytes_latent"] = _bytes(lat)
    rep["resume_timestep"] = captured["timestep"]

    # Text embeddings are also carried between edits when the prompt is reused.
    with torch.no_grad():
        emb = pipe.text_encoder(pipe.tokenizer(
            "a photograph of an astronaut riding a horse", padding="max_length",
            max_length=pipe.tokenizer.model_max_length, truncation=True,
            return_tensors="pt").input_ids.cuda())[0]
    rep["text_embedding_bytes"] = _bytes(emb)

    # Full trajectory, if an edit needed every step's latent.
    rep["full_trajectory_bytes_if_all_steps_kept"] = _bytes(lat) * args.steps

    # ---- recompute cost avoided by resuming ------------------------------
    # How long do the first `resume_at` steps cost? That is what retention saves
    # versus a recompute strategy.
    gen2 = torch.Generator("cuda").manual_seed(args.seed)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    _ = pipe("a photograph of an astronaut riding a horse",
             num_inference_steps=args.steps, generator=gen2,
             callback_on_step_end=lambda p, i, t, k: k,
             callback_on_step_end_tensor_inputs=["latents"],
             output_type="latent")
    torch.cuda.synchronize()
    full_latent_only = time.perf_counter() - t0
    rep["full_denoise_seconds_latent_only"] = full_latent_only
    rep["recompute_seconds_avoided_by_resume"] = full_latent_only * (args.resume_at / args.steps)

    # ---- ratios that decide the opportunity gate -------------------------
    rep["private_state_over_model"] = rep["persistent_private_state_bytes_latent"] / rep["immutable_model_bytes_total"]
    rep["trajectory_over_model"] = rep["full_trajectory_bytes_if_all_steps_kept"] / rep["immutable_model_bytes_total"]

    # Transfer time for the private state at plausible link rates.
    b = rep["persistent_private_state_bytes_latent"]
    rep["transfer_seconds_at_1GBps"] = b / 1e9
    rep["transfer_seconds_at_100MBps"] = b / 1e8
    rep["transfer_seconds_at_10MBps"] = b / 1e7

    (out / "characterization.json").write_text(json.dumps(rep, indent=2, sort_keys=True))
    img1.save(out / "edit1.png")
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
