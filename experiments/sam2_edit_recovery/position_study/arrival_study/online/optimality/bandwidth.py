"""Measure preallocated, one-way host/device transfers for the resident SAM checkpoint."""
import json
import os
import platform
import statistics
import subprocess
from time import perf_counter_ns

import torch

SIZE = round(40.251 * 2**20)
N = 31


def measure(src, dst):
    durations = []
    for i in range(5 + N):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        elapsed = (perf_counter_ns()-start)/1e6
        if i >= 5:
            durations.append(elapsed)
    assert torch.equal(dst, src.to(dst.device))
    return dict(median_ms=statistics.median(durations), samples_ms=durations)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    prop = torch.cuda.get_device_properties(device)
    a = torch.randint(256, (SIZE,), dtype=torch.uint8, device=device)
    b = torch.empty_like(a)
    data = {"gpu":prop.name, "total_mib":prop.total_memory/2**20, "cpu_affinity":sorted(os.sched_getaffinity(0)),
            "torch":str(torch.__version__), "host":platform.node(), "bytes":SIZE}
    data["device_copy"] = measure(a,b)
    for pinned in (True,False):
        host = torch.empty(SIZE, dtype=torch.uint8, pin_memory=pinned)
        host.fill_(137)
        label = "pinned" if pinned else "pageable"
        data[label] = {"h2d":measure(host,b), "d2h":measure(a,host)}
    data["link_after_copies"] = subprocess.check_output(["nvidia-smi",
        "--query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max",
        "--format=csv,noheader"], text=True).strip()
    print(json.dumps(data, indent=2))
