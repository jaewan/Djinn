"""FlexGen capacity baseline (OPT), driven through FlexGen's own CLI.

FlexGen (FMInference/FlexLLMGen, archived Dec 2024) is the standard offloading
baseline for running models larger than VRAM; reviewers of a capacity-unlock
claim will expect it. It supports OPT models only, which is why the rebased
capacity experiment uses OPT-30B/66B.

Rather than reimplement FlexGen's inference loop (which would risk a strawman),
this wrapper invokes FlexGen's canonical entry point
(`python -m flexllmgen.flex_opt`) with a chosen weight-placement policy and
parses the prefill/decode/total latency and peak-GPU-memory it reports itself.
The GPU budget is expressed as the fraction of weights kept on GPU
(`--percent w_gpu w_cpu ...`), computed from --gpu-budget-gb and the model's
FP16 size so it matches the budget used for the Djinn and HF arms.

We report FlexGen's numbers verbatim. If FlexGen errors (e.g. OOM at a given
policy) we record the failure rather than inventing a number.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

def _flexgen_module() -> str:
    """Which FlexGen package is installed.

    The project was renamed: the archived GitHub repo is FlexLLMGen and exposes
    `flexllmgen`, while the release on PyPI (0.1.8) still installs `flexgen`.
    This wrapper hardcoded the former, so with the PyPI package present it
    invoked a module that does not exist and the baseline could not run at all.
    Both are accepted; neither is assumed.
    """
    import importlib.util

    for name in ("flexllmgen", "flexgen"):
        if importlib.util.find_spec(name) is not None:
            return name
    raise SystemExit(
        "FlexGen is not installed: neither 'flexllmgen' nor 'flexgen' is "
        "importable. The comparison cannot be run, and a missing specialist "
        "baseline must not be replaced by a naive one."
    )


# FP16 weight size (GB) of the OPT models we use, for the GPU-percent math.
OPT_SIZE_GB = {
    "facebook/opt-30b": 60.0,
    "facebook/opt-66b": 132.0,
    "facebook/opt-13b": 26.0,
    "facebook/opt-6.7b": 13.4,
}


def parse_flexgen_stdout(text):
    """Extract latency/throughput/peak-mem from FlexGen's printed summary.

    FlexGen prints lines like:
        prefill latency: 3.14 s   prefill throughput: ...
        decode latency: 12.7 s    decode throughput: ...
        total latency: 15.9 s     total throughput: ...
        peak gpu mem: 21.3 GB     projected: ...
    We parse defensively (return None for anything absent).
    """
    def grab(pat):
        m = re.search(pat, text)
        return float(m.group(1)) if m else None

    return {
        "prefill_latency_s": grab(r"prefill latency:\s*([\d.]+)\s*s"),
        "decode_latency_s": grab(r"decode latency:\s*([\d.]+)\s*s"),
        "total_latency_s": grab(r"total latency:\s*([\d.]+)\s*s"),
        "prefill_throughput": grab(r"prefill throughput:\s*([\d.]+)"),
        "decode_throughput": grab(r"decode throughput:\s*([\d.]+)"),
        "total_throughput": grab(r"total throughput:\s*([\d.]+)"),
        "peak_gpu_mem_gb": grab(r"peak gpu mem:\s*([\d.]+)\s*GB"),
    }


def compute_percent(model, gpu_budget_gb):
    """Return the six-number --percent policy.

    weight_gpu% = min(100, budget / model_size * 100); the rest of the weights
    go to CPU. Attention cache and activations are placed on GPU (0 -> CPU only
    if that would exceed budget, but FlexGen manages cache separately). We keep
    cache/act on GPU (100/0) for the native point and let FlexGen fail loudly if
    that does not fit, matching how the other arms use the whole card.
    """
    size = OPT_SIZE_GB.get(model)
    if gpu_budget_gb is None or size is None:
        w_gpu = 100  # native: try to keep all weights on GPU (FlexGen will
                     # place what fits and report peak mem)
    else:
        w_gpu = max(0, min(100, int(gpu_budget_gb / size * 100)))
    w_cpu = 100 - w_gpu
    # cache on GPU, activations on GPU (FlexGen defaults). Under a tight budget
    # FlexGen may need cache on CPU; expose via --cache-cpu if needed.
    return [w_gpu, w_cpu, 100, 0, 100, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/opt-30b")
    ap.add_argument("--weights-path", required=True,
                    help="Directory for FlexGen's numpy weight cache (needs ~model-size free)")
    ap.add_argument("--offload-dir", default="/tmp/flexgen_offload")
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--gen-len", type=int, default=8)
    ap.add_argument("--gpu-batch-size", type=int, default=1)
    ap.add_argument("--gpu-budget-gb", type=float, default=None,
                    help="If set, cap weight_gpu% = budget/model_size. Omit for native.")
    ap.add_argument("--cache-cpu", action="store_true",
                    help="Place attention cache on CPU (needed under tight budgets)")
    ap.add_argument("--percent", nargs="+", type=int, default=None,
                    help="Override the six-number FlexGen policy directly")
    ap.add_argument("--output", default="results/flexgen_capacity.json")
    args = ap.parse_args()

    percent = args.percent or compute_percent(args.model, args.gpu_budget_gb)
    if args.cache_cpu:
        percent[2], percent[3] = 0, 100

    cmd = [
        sys.executable, "-m", f"{_flexgen_module()}.flex_opt",
        "--model", args.model,
        "--path", args.weights_path,
        "--offload-dir", args.offload_dir,
        "--prompt-len", str(args.prompt_len),
        "--gen-len", str(args.gen_len),
        "--gpu-batch-size", str(args.gpu_batch_size),
        "--percent", *[str(p) for p in percent],
    ]
    print("[flexgen] policy --percent", percent)
    print("[flexgen] cmd:", " ".join(cmd), flush=True)

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    out = proc.stdout + "\n" + proc.stderr
    print(out[-4000:])

    parsed = parse_flexgen_stdout(out)
    result = {
        "baseline": "flexgen",
        "model": args.model,
        "model_size_gb": OPT_SIZE_GB.get(args.model),
        "gpu_budget_gb": args.gpu_budget_gb,
        "percent_policy": percent,
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "returncode": proc.returncode,
        "wall_time_s": wall,
        "measurements": parsed,
    }
    # Derived comparable metrics (ms), matching the other arms' schema.
    if parsed["prefill_latency_s"] is not None:
        result["ttft_ms"] = parsed["prefill_latency_s"] * 1000
    if parsed["decode_latency_s"] is not None and args.gen_len > 1:
        result["decode_ms_per_tok"] = parsed["decode_latency_s"] * 1000 / (args.gen_len - 1)
    if proc.returncode != 0 and parsed["total_latency_s"] is None:
        result["status"] = "FAILED"
        result["error_tail"] = out[-1500:]
    else:
        result["status"] = "OK"

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.output, "w"), indent=2)
    print(f"\n[flexgen] status={result['status']} wrote {args.output}")


if __name__ == "__main__":
    main()
