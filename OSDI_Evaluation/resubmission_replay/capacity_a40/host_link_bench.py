"""Measure the two bandwidths that decide the weight-streaming design.

Every per-pass figure in the capacity reports is a payload divided by one of
these. They were assumed before this existed, and one of them was assumed wrong:
an early microbenchmark allocated its source with `torch.empty`, so untouched
anonymous pages came from the shared zero page and the host copy looked ~50 %
faster than it is. Both numbers are measured here, on pre-faulted buffers, and
the projections are labelled as projections.

Nothing here touches a model, a capture or a guard. It is a hardware
characterisation of one machine.
"""
import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

#: One Llama-2-70B decoder layer at fp16 -- the unit a slot actually stages.
LAYER_BYTES = 1_711_308_928
#: Streamed payload for that model against a 34 GiB ring with two exact slots.
STREAMED_PAYLOAD_BYTES = 104_914_124_800


def _time(fn, iters=3, warmup=2):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return min(samples), max(samples)


def h2d_bandwidth(nbytes=LAYER_BYTES, iters=5):
    """Pinned host -> device, the transfer the ring actually issues."""
    if not torch.cuda.is_available():
        return None
    source = torch.zeros(nbytes, dtype=torch.uint8).pin_memory()
    target = torch.empty(nbytes, dtype=torch.uint8, device='cuda')
    stream = torch.cuda.Stream()

    def once():
        with torch.cuda.stream(stream):
            target.copy_(source, non_blocking=True)
        torch.cuda.synchronize()

    best, worst = _time(once, iters=iters)
    return dict(bytes=nbytes, best_gbps=nbytes/best/1e9, worst_gbps=nbytes/worst/1e9)


def host_stage_bandwidth(nbytes=LAYER_BYTES, thread_counts=(1, 2, 4, 8, 16)):
    """Pageable host -> pinned host: what `bounded` backing pays per block.

    Chunked across threads rather than left to ATen, because ATen's uint8 copy
    does not parallelise. It barely helps: writes into pinned memory are the
    limit, not the number of threads.
    """
    source = torch.zeros(nbytes, dtype=torch.uint8)
    target = torch.zeros(nbytes, dtype=torch.uint8).pin_memory()
    torch.set_num_threads(1)
    results = {}
    for threads in thread_counts:
        step = (nbytes + threads - 1)//threads
        spans = [(i*step, min(nbytes, (i+1)*step)) for i in range(threads)]

        def once():
            with ThreadPoolExecutor(threads) as pool:
                list(pool.map(lambda s: target[s[0]:s[1]].copy_(source[s[0]:s[1]]), spans))

        best, _ = _time(once)
        results[threads] = nbytes/best/1e9
    return results


def topology():
    """GPU NUMA affinity and per-node memory: a pinned payload larger than one
    node's memory cannot be node-local, whatever the allocator is asked for."""
    info = {}
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,pcie.link.gen.max,'
             'pcie.link.width.max', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=20).stdout.strip()
        info['gpu'] = out
    except (subprocess.SubprocessError, OSError) as exc:
        info['gpu'] = f'unavailable: {type(exc).__name__}'
    nodes = {}
    for path in sorted(Path('/sys/devices/system/node').glob('node*/meminfo')):
        for line in path.read_text().splitlines():
            if 'MemTotal' in line:
                nodes[path.parent.name] = int(line.split()[3]) * 1024
                break
    info['numa_node_bytes'] = nodes
    return info


def projections(h2d_gbps, stage_gbps, payload=STREAMED_PAYLOAD_BYTES):
    """Derived, not measured. No forward pass has ever been timed at this size."""
    out = dict(payload_bytes=payload, note='projections from measured bandwidths;'
               ' no 70B forward pass has been timed')
    if h2d_gbps:
        out['pinned_seconds_per_pass'] = payload / (h2d_gbps * 1e9)
    if stage_gbps:
        out['bounded_staging_seconds_per_pass'] = payload / (stage_gbps * 1e9)
        if h2d_gbps:
            out['staging_is_slower_by'] = h2d_gbps / stage_gbps
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path)
    p.add_argument('--bytes', type=int, default=LAYER_BYTES)
    a = p.parse_args(argv)

    h2d = h2d_bandwidth(a.bytes)
    stage = host_stage_bandwidth(a.bytes)
    best_stage = max(stage.values()) if stage else None
    result = dict(schema='host-link-bench/1', topology=topology(),
                  h2d_pinned_to_device=h2d, host_pageable_to_pinned_gbps=stage,
                  projections=projections(h2d and h2d['best_gbps'], best_stage))
    text = json.dumps(result, indent=2)
    if a.out:
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
