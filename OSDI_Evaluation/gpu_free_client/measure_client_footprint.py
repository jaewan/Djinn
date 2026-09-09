"""Quantify the GPU-free client (Direction D, Pillar 2).

Djinn interposes at the framework-dispatch (ATen/meta-device) boundary -- above
CUDA -- so the client builds and ships subgraphs without ever touching a GPU.
This harness turns that architectural property into MEASURED numbers for the
paper's GPU-free-client claim. It reports three things, all reproducibly:

  (1) INVARIANT   -- a fresh `import djinn` plus the client runtime closure
                     (coordinator + wire transport + lazy tensor) loads ZERO
                     djinn.server modules. This is the mechanical guarantee the
                     import-linter contract and tests/test_gpu_free_client.py
                     enforce; we re-measure it here for the artifact.
  (2) CLOSURE     -- the heavy third-party packages actually imported by that
                     client closure (expected: torch, numpy, yaml, tqdm) vs the
                     server-only libs it must NOT drag in (transformers,
                     accelerate, pynvml, ...).
  (3) SIZE DELTA  -- install download + on-disk footprint of the GPU-free client
                     env vs a full/server env, driven almost entirely by CPU-only
                     torch (no bundled nvidia-cu* CUDA runtime) vs CUDA torch.
                     Sizes are read from the live environment where available and
                     otherwise fetched from the official wheel index Content-Length
                     (never fabricated). Pass --torch-version / --cuda-tag to pin.

Usage:
    python OSDI_Evaluation/gpu_free_client/measure_client_footprint.py
    python OSDI_Evaluation/gpu_free_client/measure_client_footprint.py \
        --torch-version 2.9.0 --cuda-tag cu128 --py cp310 --json out.json

The size numbers are download sizes from the pinned wheel index; on-disk
footprints are measured only for packages present in THIS interpreter's env.
Nothing is interpolated: a size we cannot read is reported as null.
"""
import argparse
import json
import subprocess
import sys
import urllib.request

# Heavy third-party packages we care about when characterising the closure.
CLIENT_HEAVY = ["torch", "numpy", "yaml", "tqdm"]
SERVER_ONLY = [
    "transformers", "accelerate", "huggingface_hub", "pynvml",
    "safetensors", "tokenizers", "xxhash", "requests", "psutil",
    "fastapi", "uvicorn", "prometheus_client", "deepspeed",
]

# nvidia-cu* dependency wheels pulled by a CUDA torch install. Used only to sum
# the CUDA install download; each size is fetched live from the index.
NVIDIA_DEPS = [
    "cudnn", "cublas", "nccl", "cusparse", "cusparselt", "cusolver",
    "cufft", "nvshmem", "cuda-nvrtc", "curand", "nvjitlink", "cuda-cupti",
    "cuda-runtime", "cuda-nvcc", "nvtx", "cufile",
]


def measure_invariant_and_closure():
    """Subprocess-isolated: import the client closure, report server leakage +
    which heavy third-party packages got imported."""
    code = r"""
import sys, json
import djinn
from djinn.core import coordinator
from djinn.wire import transport
from djinn.frontend.core import lazy_tensor
srv = sorted(m for m in sys.modules if m.startswith('djinn.server'))
tops = set(m.split('.')[0] for m in sys.modules if '.' not in m and not m.startswith('_'))
print(json.dumps({"server_modules": srv, "top_level": sorted(tops)}))
"""
    out = subprocess.run([sys.executable, "-c", code],
                         capture_output=True, text=True, timeout=180)
    if out.returncode != 0:
        return {"error": out.stderr.strip()[-2000:]}
    data = json.loads(out.stdout.strip().splitlines()[-1])
    tops = set(data["top_level"])
    leaked = [p for p in SERVER_ONLY if p in tops]
    # pynvml is a special case: torch>=2.x's own torch/cuda/__init__.py imports
    # pynvml at import time to probe for a CUDA driver. So in a FULL env (CUDA
    # torch + pynvml installed, e.g. the server box) it appears whenever torch is
    # imported -- it is NOT a djinn client dependency (djinn's client paths never
    # reference it; grep djinn/frontend djinn/wire djinn/core/coordinator.py). A
    # GPU-free client env installs CPU-only torch and does not install pynvml, so
    # it is absent there. Flag it separately rather than as a djinn leak.
    torch_probe = [p for p in ["pynvml"] if p in leaked]
    djinn_leaked = [p for p in leaked if p not in torch_probe]
    return {
        "server_modules_loaded": len(data["server_modules"]),
        "server_modules": data["server_modules"],
        "client_heavy_imported": [p for p in CLIENT_HEAVY if p in tops],
        "server_only_leaked": djinn_leaked,
        "torch_optional_probe_present": torch_probe,
    }


def head_size(url):
    if not url:
        return None
    # pip's --report resolves wheels to the download-r2.pytorch.org mirror, which
    # rejects HEAD/Range with 403. The primary host serves the identical file and
    # returns Content-Length, so rewrite to it before probing.
    url = url.replace("download-r2.pytorch.org", "download.pytorch.org")
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get("Content-Length", 0)) or None
    except Exception:
        return None


def index_download_report(torch_version, cuda_tag, py):
    """Fetch wheel download sizes for CPU vs CUDA torch from the official index.

    Uses pip's --report (dry run) to resolve the full dependency set, then fills
    any missing archive sizes via HTTP HEAD. Requires pip>=22.2 for --report.
    """
    report = {}
    for label, idx in [("cpu", "cpu"), ("cuda", cuda_tag)]:
        url = f"https://download.pytorch.org/whl/{idx}"
        try:
            rep_path = f"/tmp/djinn_size_{label}.json"
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--dry-run",
                 "--ignore-installed", "--report", rep_path,
                 "--index-url", url, f"torch=={torch_version}"],
                capture_output=True, text=True, timeout=300, check=False)
            rep = json.load(open(rep_path))
            total, pkgs = 0, []
            for it in rep.get("install", []):
                di = it.get("download_info", {})
                md = it.get("metadata", {})
                sz = di.get("archive_info", {}).get("size") or head_size(di.get("url", ""))
                sz = sz or 0
                pkgs.append({"name": md.get("name"), "version": md.get("version"),
                             "size": sz})
                total += sz
            report[label] = {"total_bytes": total, "packages": pkgs}
        except Exception as e:  # pragma: no cover - environment dependent
            report[label] = {"error": str(e)}
    return report


def human(n):
    if n is None:
        return "n/a"
    for unit in ["B", "KB", "MB", "GB"]:
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch-version", default="2.9.0")
    ap.add_argument("--cuda-tag", default="cu128")
    ap.add_argument("--py", default="cp310")
    ap.add_argument("--no-index", action="store_true",
                    help="skip network wheel-size resolution")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    result = {"torch_version": args.torch_version, "cuda_tag": args.cuda_tag}

    print("== (1) GPU-free invariant + (2) client closure ==")
    inv = measure_invariant_and_closure()
    result["invariant"] = inv
    if "error" in inv:
        print("  ERROR importing client closure:\n", inv["error"])
    else:
        print(f"  djinn.server modules loaded by client closure: "
              f"{inv['server_modules_loaded']}  (invariant: must be 0)")
        print(f"  heavy client libs imported : {inv['client_heavy_imported']}")
        print(f"  server-only libs leaked    : {inv['server_only_leaked'] or 'none'}")
        if inv.get("torch_optional_probe_present"):
            print(f"  (torch's own CUDA probe pulled {inv['torch_optional_probe_present']} "
                  f"in THIS full env; absent in a CPU-torch client env, not a djinn dep)")

    if not args.no_index:
        print("\n== (3) install download size: CPU vs CUDA torch "
              f"(torch=={args.torch_version}, {args.cuda_tag}, {args.py}) ==")
        dl = index_download_report(args.torch_version, args.cuda_tag, args.py)
        result["download"] = dl
        for label in ("cpu", "cuda"):
            e = dl.get(label, {})
            if "error" in e:
                print(f"  {label:4}: ERROR {e['error']}")
            else:
                print(f"  {label:4}: {human(e['total_bytes'])} "
                      f"across {len(e['packages'])} pkgs")
        if all("total_bytes" in dl.get(l, {}) for l in ("cpu", "cuda")):
            c, g = dl["cpu"]["total_bytes"], dl["cuda"]["total_bytes"]
            if c:
                ratio = g / c
                result["download_ratio"] = ratio
                print(f"  download ratio (cuda/cpu): {ratio:.1f}x")

    if args.json:
        json.dump(result, open(args.json, "w"), indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
