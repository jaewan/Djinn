"""Model table shared by the generator and the runners (local HF snapshots)."""
import os
from pathlib import Path

HUB = Path.home() / ".cache/huggingface/hub"
PINNED_LLAMA3 = (HUB / "models--NousResearch--Meta-Llama-3-8B" / "snapshots"
                 / "315b20096dc791d381d514deb5f8bd9c8d6d3061")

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


def resolve_snapshot(path):
    """Relocate a recorded Hub snapshot by repository and revision on another host."""
    path = Path(path).expanduser()
    if path.exists() or path.parent.name != "snapshots" or not path.parent.parent.name.startswith("models--"):
        return path
    cache = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", HUB.parent)) / "hub"))
    local = cache / path.parent.parent.name / "snapshots" / path.name
    return local if local.is_dir() else path
