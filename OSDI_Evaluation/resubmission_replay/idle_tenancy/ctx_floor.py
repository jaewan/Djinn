"""Measure the fixed per-process GPU cost of merely existing as a CUDA tenant.

Reports what nvidia-smi attributes to THIS pid at each stage, which is the same
accounting the a401 tenancy trace uses, so the two are directly comparable.

Refuses to run if any other compute process is on the device: this is meant for
an idle card and must never perturb someone else's measurement. Allocates a few
hundred KiB and exits.

  CUDA_MODULE_LOADING=LAZY  python ctx_floor.py   # torch default
  CUDA_MODULE_LOADING=EAGER python ctx_floor.py   # all kernel images resident
"""
import os
import subprocess
import sys


def compute_apps():
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30).stdout
    return [[b.strip() for b in line.split(",")] for line in out.splitlines() if line.strip()]


def attributed():
    for bits in compute_apps():
        if bits and bits[0] == str(os.getpid()):
            return int(bits[1])
    return 0


def main():
    others = [b for b in compute_apps() if b and b[0] != str(os.getpid())]
    if others:
        print(f"refusing: {len(others)} other compute process(es) on the device", file=sys.stderr)
        return 1

    import torch
    stages = []
    torch.cuda.init()
    resident = torch.empty(1, dtype=torch.uint8, device="cuda:0")
    stages.append(("cuda context + 1 byte", attributed()))

    square = torch.empty(256, 256, dtype=torch.float16, device="cuda:0")
    product = square @ square                      # forces the cuBLAS handle
    torch.cuda.synchronize()
    stages.append(("+ cuBLAS handle (fp16 matmul)", attributed()))

    torch.nn.functional.softmax(product.float(), dim=-1)
    torch.cuda.synchronize()
    stages.append(("+ softmax/elementwise kernels", attributed()))

    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=30).stdout.strip()
    print(f"{torch.cuda.get_device_name(0)}  driver {driver}  torch {torch.__version__}  "
          f"cuda {torch.version.cuda}  CUDA_MODULE_LOADING={os.environ.get('CUDA_MODULE_LOADING', '(default)')}")
    for name, mib in stages:
        print(f"  {name:<32} {mib:>5} MiB attributed by nvidia-smi")
    print(f"  {'torch allocator reserved':<32} {torch.cuda.memory_reserved(0) // 1024 // 1024:>5} MiB")
    del resident
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
