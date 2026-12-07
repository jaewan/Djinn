"""NDIF-style hook service for the composition baseline: a separate process (its own CUDA client under MPS).

One weight copy per model, one job at a time in arrival order, nothing kept between jobs. The step code is
NdifStyleRunner.tensor_step itself, so COMP's tensor tenants run exactly what the NDIF-style baseline runs.
Protocol (JSON lines): stdin {"id", "tenant", "line"} -> stdout {"id", "status", "start", "end", "detail"};
"ready" is printed once the models are loaded and warmed. Times are time.monotonic() (system-wide clock).

Usage (started by runners.composition.runner): python -m runners.composition.tensor_service MODELS_JSON [--device D] [--tiny]
"""
import json
import sys
import time

import torch

from runners.base import Unit
from runners.hf import load_model, sync
from runners.ndif_style.runner import NdifStyleRunner, PrefixCache


class Service(NdifStyleRunner):
    """NdifStyleRunner's execution without its replay loop."""

    def __init__(self, models, device, tiny):
        self.device, self.clock = device, time.monotonic
        self.models = {name: load_model(name, path, device, tiny) for name, path in models.items()}
        self.prefix_cache = PrefixCache("none", 0, device)    # the composition's service is stateless
        self.result = None

    def complete(self, unit, status, end, first=None, tokens_out=None, detail=""):
        self.result = {"status": status, "end": end, "detail": detail}

    def run_job(self, job):
        unit = Unit(job["line"], job["tenant"], 0.0)
        start = time.monotonic()
        try:
            with torch.no_grad():
                self.tensor_step(unit)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            self.result = {"status": "oom", "end": time.monotonic(), "detail": repr(e)[:200]}
        except Exception as e:  # noqa: BLE001 - a failed job is a recorded miss
            self.result = {"status": "error", "end": time.monotonic(), "detail": repr(e)[:200]}
        return {"id": job["id"], "start": start, **self.result}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    tiny = "--tiny" in args
    device = args[args.index("--device") + 1] if "--device" in args else "cuda"
    service = Service(json.loads(args[0]), device, tiny)
    with torch.no_grad():
        for model in service.models.values():  # warm-up: allocator and kernels
            model.model(input_ids=torch.ones(1, 64, dtype=torch.long, device=device), use_cache=False)
    sync(device)
    out = sys.stdout
    print("ready", flush=True)
    for raw in sys.stdin:
        if raw.strip():
            out.write(json.dumps(service.run_job(json.loads(raw))) + "\n")
            out.flush()
    if device.startswith("cuda"):
        print(json.dumps({"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved()}), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
