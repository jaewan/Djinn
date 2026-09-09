"""ASPLOS M1 part (b): ring-buffer streamed output must match a resident reference.

Closes the second M1 defect: the ring buffer's streamed-weight path (the
contribution that holds the paper's capacity numbers) had never been re-verified
for OUTPUT CORRECTNESS. This oracle runs the SAME model two ways and compares:

  reference  = model fully resident on the GPU (plain from_pretrained().cuda())
  streamed   = model driven through the ring buffer with a budget SMALLER than the
               model, so blocks are evicted and re-streamed on every forward and
               the streamed-bind path (hardened in M1 part (a)) is actually
               exercised -- including tied lm_head/wte weights.

Greedy decoding is deterministic, so if the streamed weights are the real weights
the two runs must emit the IDENTICAL token sequence; we also record the per-step
max-abs logit error. A mismatch is a correctness failure (reported, never
smoothed). With the M1(a) fix, a failed bind raises loudly instead of silently
corrupting -- so this run either matches, or fails with a diagnosable error.

Sequential (reference freed before the streamed model loads) so peak memory is
one model, not two -- this scales to a headline-size model by pointing --model at
it (subject to disk + the model-cache-writer lock; see ASPLOS_NEXT_SESSION.md).

Run under the GPU protocol, e.g.:
  flock -s /tmp/djinn-resource-locks/host-performance.lock \
    flock -x /tmp/djinn-resource-locks/gpu0.lock \
    env CUDA_VISIBLE_DEVICES=0 python scripts/asplos_m1_ring_correctness.py \
      --model gpt2-medium --ring-buffer-gb 0.3 --gen-tokens 8 \
      --out results/m1_ring_correctness_gpt2medium.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
# Make both `import djinn` (repo root) and the capacity_rebase harness importable
# when run as a script (only scripts/ is on sys.path by default, and djinn is not
# pip-installed in the env of record).
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "OSDI_Evaluation" / "capacity_rebase"))


PROMPT = "The history of computing began when"


def greedy(model, input_ids, gen_tokens, device):
    """Deterministic greedy decode; return (generated_ids, per_step_last_logits)."""
    ids = input_ids.to(device)
    step_logits = []
    with torch.no_grad():
        for _ in range(gen_tokens):
            out = model(ids)
            logits = out.logits if hasattr(out, "logits") else out[0]
            last = logits[:, -1, :].float().cpu()
            step_logits.append(last)
            nxt = int(last.argmax(dim=-1).item())
            ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
    gen = ids[0, input_ids.shape[1]:].tolist()
    return gen, step_logits


def binding_census(model, ring_buffer, registration):
    """Prove that the nominal streamed arm actually owns model parameters."""
    params = dict(model.named_parameters())
    buffer_start = ring_buffer.buffer.data_ptr()
    buffer_end = buffer_start + ring_buffer.buffer.numel() * ring_buffer.buffer.element_size()
    resident_bound = []
    streamed_placeholders = []
    missing = []
    misbound = []
    for name, allocation in registration.layer_allocations.items():
        param = params.get(name)
        if param is None:
            missing.append(name)
            continue
        if allocation.is_resident:
            if buffer_start <= param.data_ptr() < buffer_end:
                resident_bound.append(name)
            else:
                misbound.append(name)
        elif param.numel() == 1 and param.is_cuda:
            streamed_placeholders.append(name)
        else:
            misbound.append(name)
    expected_resident = sum(a.is_resident for a in registration.layer_allocations.values())
    expected_streamed = sum(not a.is_resident for a in registration.layer_allocations.values())
    return {
        "expected_resident_parameters": expected_resident,
        "expected_streamed_parameters": expected_streamed,
        "resident_parameters_bound_to_ring": len(resident_bound),
        "streamed_parameters_replaced_by_placeholders": len(streamed_placeholders),
        "missing_parameter_names": missing,
        "misbound_parameter_names": misbound,
        "binding_complete": (
            len(resident_bound) == expected_resident
            and len(streamed_placeholders) == expected_streamed
            and not missing
            and not misbound
            and expected_streamed > 0
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--ring-buffer-gb", type=float, default=0.3)
    ap.add_argument("--gen-tokens", type=int, default=8)
    ap.add_argument("--logit-tol", type=float, default=0.5,
                    help="max acceptable per-step max-abs logit error (fp16 path)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "M1(b) correctness run requires a GPU"
    device = "cuda:0"
    uuid = torch.cuda.get_device_properties(0).uuid if hasattr(
        torch.cuda.get_device_properties(0), "uuid") else "unknown"
    print(f"[m1b] device={torch.cuda.get_device_name(0)} uuid={uuid}", flush=True)

    # The correctness test compares streamed vs resident outputs on the SAME
    # input, so it does not need real text. Try the real tokenizer, but fall back
    # to a fixed synthetic in-vocab prompt if tokenizer loading fails (some Llama
    # repos ship only a tokenizer.model that transformers>=5 mis-parses as
    # tiktoken). Synthetic ids exercise the identical forward path.
    input_ids = None
    try:
        tok = AutoTokenizer.from_pretrained(
            args.model, revision=args.model_revision, use_fast=False
        )
        input_ids = tok(PROMPT, return_tensors="pt").input_ids
        print(f"[m1b] tokenized prompt -> {input_ids.shape[1]} tokens", flush=True)
    except Exception as e:
        print(f"[m1b] tokenizer unavailable ({type(e).__name__}); using synthetic "
              f"in-vocab input_ids", flush=True)
        # BOS(1) + arbitrary ids well within any >=32k Llama vocab.
        input_ids = torch.tensor([[1, 306, 626, 263, 4933, 393, 15619, 5183, 373]])

    # ---- (1) resident reference ----
    print("[m1b] loading resident reference ...", flush=True)
    ref = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.model_revision, torch_dtype=torch.float16
    ).to(device).eval()
    ref_size_gb = sum(p.numel() for p in ref.parameters()) * 2 / (1024**3)
    t0 = time.time()
    ref_ids, ref_logits = greedy(ref, input_ids, args.gen_tokens, device)
    ref_ms = (time.time() - t0) * 1000
    print(f"[m1b] reference ids={ref_ids} ({ref_ms:.0f} ms)", flush=True)
    del ref
    torch.cuda.empty_cache()

    # ---- (2) streamed through the ring buffer (budget < model) ----
    if args.ring_buffer_gb >= ref_size_gb:
        print(f"[m1b] WARNING: ring-buffer-gb={args.ring_buffer_gb} >= model "
              f"{ref_size_gb:.3f} GB; blocks may stay resident and NOT exercise "
              f"streaming. Lower the budget.", flush=True)
    from djinn_capacity import DjinnRingBufferMeasurement
    from measurement_protocol import create_standard_config

    cfg = create_standard_config(warmup_runs=0, measurement_runs=1,
                                 generated_tokens=args.gen_tokens)
    meas = DjinnRingBufferMeasurement(args.model, cfg, ring_buffer_gb=args.ring_buffer_gb)
    print(f"[m1b] loading streamed model (budget={args.ring_buffer_gb} GB, "
          f"model={ref_size_gb:.3f} GB) ...", flush=True)
    meas.load_model()  # replaces params with ring-buffer views/placeholders + hooks
    bindings = binding_census(
        meas.model, meas.ring_buffer, meas.model_registration
    )
    print(f"[m1b] binding census={json.dumps(bindings)}", flush=True)
    t0 = time.time()
    strm_ids, strm_logits = greedy(meas.model, input_ids, args.gen_tokens, device)
    strm_ms = (time.time() - t0) * 1000
    print(f"[m1b] streamed  ids={strm_ids} ({strm_ms:.0f} ms)", flush=True)

    # ---- compare ----
    ids_match = ref_ids == strm_ids
    per_step_err = [float((a - b).abs().max()) for a, b in zip(ref_logits, strm_logits)]
    max_err = max(per_step_err) if per_step_err else None
    resident_frac = min(1.0, args.ring_buffer_gb / ref_size_gb) if ref_size_gb else None

    result = {
        "oracle": "m1_ring_correctness",
        "model": args.model,
        "model_revision": args.model_revision,
        "model_size_gb": ref_size_gb,
        "ring_buffer_gb": args.ring_buffer_gb,
        "resident_fraction": resident_frac,
        "gen_tokens": args.gen_tokens,
        "prompt": PROMPT,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_uuid": str(uuid),
        "reference_token_ids": ref_ids,
        "streamed_token_ids": strm_ids,
        "token_ids_match": ids_match,
        "per_step_max_abs_logit_err": per_step_err,
        "max_abs_logit_err": max_err,
        "logit_tol": args.logit_tol,
        "reference_ms": ref_ms,
        "streamed_ms": strm_ms,
        "binding_census": bindings,
    }
    recorded_root = os.environ.get("DJINN_RECORDED_ARTIFACT_DIR")
    outp = Path(args.out) if args.out else (
        Path(recorded_root) / "ring_correctness.json"
        if recorded_root
        else REPO_ROOT / "results/m1_ring_correctness.json"
    )
    if not outp.is_absolute():
        outp = REPO_ROOT / outp
    outp.parent.mkdir(parents=True, exist_ok=True)
    if outp.exists():
        raise FileExistsError(f"refusing to overwrite {outp}")
    outp.write_text(json.dumps(result, indent=2))
    print(f"[m1b] wrote {outp}", flush=True)

    passed = (
        bindings["binding_complete"]
        and ids_match
        and (max_err is not None and max_err <= args.logit_tol)
    )
    print(f"[m1b] RESULT: token_ids_match={ids_match} max_abs_logit_err={max_err} "
          f"tol={args.logit_tol} -> {'PASS' if passed else 'FAIL'}", flush=True)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
