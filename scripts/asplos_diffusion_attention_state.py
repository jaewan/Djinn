"""Best-case private state for diffusion editing: cached attention maps.

Prompt-to-prompt / attention-injection editing caches cross-attention maps across
layers and timesteps. If any diffusion editing workflow has large private state,
this is it, so it is measured before the fallback is judged.
"""
import json, torch
from diffusers import StableDiffusionPipeline

MODEL="stable-diffusion-v1-5/stable-diffusion-v1-5"
REV="451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
torch.backends.cuda.matmul.allow_tf32 = True
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL, revision=REV, torch_dtype=torch.float16, variant="fp16",
    use_safetensors=True, safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)

per_step = {"cross_attn_bytes": 0, "sites": 0}
hooks = []
def mk(name):
    def h(mod, inp, out):
        # attention module output; the map itself is (B*heads, q, kv)
        hs = inp[0]
        if hs is None: return
        q = hs.shape[1]
        kv = 77  # text tokens for cross-attention
        heads = getattr(mod, "heads", 8)
        b = hs.shape[0]
        per_step["cross_attn_bytes"] += b*heads*q*kv*2  # fp16 attention probs
        per_step["sites"] += 1
    return h

for name, mod in pipe.unet.named_modules():
    if name.endswith("attn2"):   # cross-attention to the text embedding
        hooks.append(mod.register_forward_hook(mk(name)))

steps = 50
g = torch.Generator("cuda").manual_seed(20260818)
_ = pipe("a photograph of an astronaut riding a horse", num_inference_steps=steps,
         generator=g, output_type="latent")
for h in hooks: h.remove()

model_bytes = sum(p.numel()*p.element_size() for m in (pipe.unet,pipe.vae,pipe.text_encoder) for p in m.parameters())
one_step = per_step["cross_attn_bytes"]/steps
rep = {
  "cross_attn_sites_per_step": per_step["sites"]//steps,
  "cross_attn_bytes_one_step": one_step,
  "cross_attn_bytes_all_steps": per_step["cross_attn_bytes"],
  "model_bytes": model_bytes,
  "attn_all_steps_over_model": per_step["cross_attn_bytes"]/model_bytes,
  "attn_one_step_over_model": one_step/model_bytes,
}
print(json.dumps(rep, indent=2))
