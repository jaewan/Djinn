"""Model table shared by the generator and the runners (local HF snapshots)."""
from pathlib import Path

HUB = Path.home() / ".cache/huggingface/hub"

# name -> local snapshot dir, layer count, usable context, vocab size (from each config.json).
MODELS = {
    "llama3-8b": {"repo": "models--NousResearch--Meta-Llama-3-8B", "layers": 32, "max_ctx": 8192, "vocab": 128256},
    # longctx (7 Dec): same architecture and vocabulary, 128k context (llama3 RoPE scaling)
    "llama31-8b": {"repo": "models--NousResearch--Meta-Llama-3.1-8B", "layers": 32, "max_ctx": 131072,
                   "vocab": 128256},
    "llama2-7b": {"repo": "models--meta-llama--Llama-2-7b-hf", "layers": 32, "max_ctx": 4096, "vocab": 32000},
    "llama2-13b": {"repo": "models--meta-llama--Llama-2-13b-hf", "layers": 40, "max_ctx": 4096, "vocab": 32000},
    "tinyllama-1.1b": {"repo": "models--TinyLlama--TinyLlama-1.1B-Chat-v1.0", "layers": 22, "max_ctx": 2048,
                       "vocab": 32000},
}


def model_path(name):
    """Snapshot directory of a model (string; the trace header records it)."""
    snaps = HUB / MODELS[name]["repo"] / "snapshots"
    if not snaps.is_dir():
        return str(snaps)  # recorded even if absent (e.g. on a CPU-only dev host)
    return str(sorted(snaps.iterdir())[0])
