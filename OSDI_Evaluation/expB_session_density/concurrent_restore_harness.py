#!/usr/bin/env python3
"""Concurrent-arrival restore test: what happens when K agents return at once.

The density harness rotates sessions one at a time, so it measures restore
latency with no queueing. Real agents return concurrently. This measures the
burst case against the SAME production object (djinn/server/host_swap_pool_v2.py
:: HostSwapPool), changing only the arrival pattern.

Two serialization points are visible in that source and this test prices them:
  * restore_and_copy() holds one global threading.Lock for the whole issue path
    (host_swap_pool_v2.py:452), including the torch.empty_like GPU allocations.
  * every restore is issued on ONE shared self.restore_stream, so the H2D DMA
    of concurrent restores is stream-ordered, not parallel.

Reported per K: wall time for the whole burst measured to real GPU completion
(cuda synchronize after all K), per-call host-side issue latency, and the
effective aggregate H2D bandwidth. Nothing is estimated.
"""
from __future__ import annotations

import argparse, json, os, statistics, sys, threading, time
from datetime import datetime, timezone

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from djinn.server.host_swap_pool_v2 import HostSwapPool  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vram_control import free_gib, pin_free_vram  # noqa: E402

MB = 1024.0 ** 2
GB = 1024.0 ** 3


def make_kv(layers: int, kv_heads: int, head_dim: int, seq: int, dev: str):
    """One session's KV in HF legacy layout: tuple of (k, v) per layer, fp16."""
    return tuple(
        (torch.empty((1, kv_heads, seq, head_dim), dtype=torch.float16, device=dev),
         torch.empty((1, kv_heads, seq, head_dim), dtype=torch.float16, device=dev))
        for _ in range(layers)
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--layers", type=int, default=32)
    p.add_argument("--kv-heads", type=int, default=32)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--k-list", default="1,2,4,8,16,32")
    p.add_argument("--host-pool-gb", type=float, default=64.0)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--target-free-gb", type=float, default=None,
                   help="pin free VRAM here before every timed interval; "
                        "results are not comparable without it")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    if not torch.cuda.is_available():
        print("refusing to run without CUDA (will not fabricate)"); return 2
    dev = f"cuda:{a.gpu}"
    torch.cuda.set_device(a.gpu)

    kv_bytes = 2 * a.layers * a.kv_heads * a.head_dim * 2 * a.seq_len
    ks = [int(x) for x in a.k_list.split(",")]
    print(f"GPU={torch.cuda.get_device_name(a.gpu)} kv/session={kv_bytes/MB:.0f}MB "
          f"host_pool={a.host_pool_gb}GB repeats={a.repeats}")
    print(f"{'K':>4} {'wall_ms':>9} {'per_restore_ms':>15} {'issue_p50_ms':>13} "
          f"{'agg_GB/s':>9} {'ms/restore_vs_K1':>17}")

    rows, k1_wall = [], None
    for K in ks:
        walls, issues, frees = [], [], []
        for _ in range(a.repeats):
            pool = HostSwapPool(pool_size_gb=a.host_pool_gb)
            sids = []
            for i in range(K):
                sid = f"conc_{i:04d}"
                kv = make_kv(a.layers, a.kv_heads, a.head_dim, a.seq_len, dev)
                if pool.allocate_and_swap(sid, kv, gpu_device=a.gpu) == 0:
                    print(f"  swap rejected at i={i}; reduce K or raise pool"); return 3
                del kv
                sids.append(sid)
            torch.cuda.synchronize(a.gpu)
            ballast = pin_free_vram(a.target_free_gb, a.gpu)
            frees.append(free_gib(a.gpu))   # recorded beside the timed interval

            out, lat = [None] * K, [0.0] * K
            barrier = threading.Barrier(K)

            def worker(idx: int) -> None:
                barrier.wait()                      # release all threads together
                t0 = time.perf_counter()
                out[idx] = pool.restore_and_copy(sids[idx], gpu_device=a.gpu)
                lat[idx] = (time.perf_counter() - t0) * 1000.0

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(K)]
            t0 = time.perf_counter()
            for t in threads: t.start()
            for t in threads: t.join()
            torch.cuda.synchronize(a.gpu)           # true completion, not just issue
            walls.append((time.perf_counter() - t0) * 1000.0)
            issues.extend(lat)
            assert all(o is not None for o in out), "a restore returned None"
            del out
            del ballast
            pool.shutdown() if hasattr(pool, "shutdown") else None
            del pool
            torch.cuda.empty_cache()

        wall = statistics.median(walls)
        if K == 1: k1_wall = wall
        per = wall / K
        agg = (kv_bytes * K) / (wall / 1000.0) / GB
        rows.append(dict(K=K, wall_ms=wall, per_restore_ms=per,
                         issue_p50_ms=statistics.median(issues),
                         agg_gb_s=agg, kv_mb=kv_bytes / MB,
                         free_gib_at_start=statistics.median(frees),
                         dst_gib_needed=kv_bytes * K / GB))
        print(f"{K:>4} {wall:9.1f} {per:15.2f} {statistics.median(issues):13.2f} "
              f"{agg:9.2f} {per/(k1_wall or per):17.2f}x  free={statistics.median(frees):5.1f} "
              f"need={kv_bytes*K/GB:5.1f} GiB")

    if a.out:
        json.dump(dict(created_utc=datetime.now(timezone.utc).isoformat(),
                       gpu=torch.cuda.get_device_name(a.gpu),
                       kv_bytes=kv_bytes, config=vars(a), rows=rows),
                  open(a.out, "w"), indent=2)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
