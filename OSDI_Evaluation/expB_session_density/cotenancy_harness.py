#!/usr/bin/env python3
"""Co-tenancy: do Text streaming and Data parking contend on one card?

exp2/capacity_rebase streamed weights with no session parking. expB parked KV
with weights resident. Their sum is not their combination: both pull from one
PCIe link, measured at 19-20 GiB/s saturated, and KV restores already serialise.

Three arms on the same A40, same session set:
  data_only  -- K concurrent KV restores through the production HostSwapPool
  text_only  -- continuous large pinned H2D, standing in for ring weight
                streaming (faithful in traffic shape: big contiguous transfers
                on a private stream; it is NOT the WeightRingBuffer itself)
  cotenant   -- both at once

Reported per arm: KV restore wall/latency, weight-stream bandwidth, and the
degradation each imposes on the other. Nothing estimated.
"""
from __future__ import annotations
import argparse, json, os, statistics, sys, threading, time
from datetime import datetime, timezone
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from djinn.server.host_swap_pool_v2 import HostSwapPool  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vram_control import free_gib, pin_free_vram  # noqa: E402

GiB = 1024.0 ** 3
MB = 1024.0 ** 2


def make_kv(layers, kv_heads, head_dim, seq, dev):
    return tuple(
        (torch.empty((1, kv_heads, seq, head_dim), dtype=torch.float16, device=dev),
         torch.empty((1, kv_heads, seq, head_dim), dtype=torch.float16, device=dev))
        for _ in range(layers)
    )


class WeightStreamLoad:
    """Standing large-transfer H2D load on a private stream."""

    def __init__(self, chunk_mb: float, dev: int):
        self.n = int(chunk_mb * MB)
        self.host = torch.empty(self.n, dtype=torch.uint8, pin_memory=True)
        self.gpu = torch.empty(self.n, dtype=torch.uint8, device=f"cuda:{dev}")
        self.stream = torch.cuda.Stream(device=dev)
        self.dev = dev
        self._stop = threading.Event()
        self.bytes_moved = 0
        self.t0 = None
        self.t1 = None

    def _run(self):
        torch.cuda.set_device(self.dev)
        self.t0 = time.perf_counter()
        with torch.cuda.stream(self.stream):
            while not self._stop.is_set():
                self.gpu.copy_(self.host, non_blocking=True)
                self.stream.synchronize()
                self.bytes_moved += self.n
        self.t1 = time.perf_counter()

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def mark(self):
        """(bytes completed so far, now). Take one at burst start and one at
        burst end so the weight stream is measured over exactly the interval in
        which the other tenant was running.

        The previous code divided total bytes by the thread's whole lifetime,
        which included the uncontended warm-up. That inflated the weight rate
        and made a sum of two rates over two different intervals look like
        concurrent aggregate bandwidth.
        """
        return (self.bytes_moved, time.perf_counter())

    def stop(self) -> None:
        self._stop.set(); self.thread.join()


def kv_burst(pool, sids, dev, K):
    out, lat = [None] * K, [0.0] * K
    bar = threading.Barrier(K)

    def w(i):
        bar.wait()
        t = time.perf_counter()
        out[i] = pool.restore_and_copy(sids[i], gpu_device=dev)
        lat[i] = (time.perf_counter() - t) * 1000.0

    ts = [threading.Thread(target=w, args=(i,)) for i in range(K)]
    t0 = time.perf_counter()
    for t in ts: t.start()
    for t in ts: t.join()
    torch.cuda.synchronize(dev)
    wall = (time.perf_counter() - t0) * 1000.0
    assert all(o is not None for o in out), "a restore returned None"
    del out
    return wall, statistics.median(lat)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--layers", type=int, default=32)
    p.add_argument("--kv-heads", type=int, default=32)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--weight-chunk-mb", type=float, default=512.0)
    p.add_argument("--host-pool-gb", type=float, default=48.0)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--target-free-gb", type=float, default=None,
                   help="pin free VRAM here before every timed interval")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if not torch.cuda.is_available():
        print("refusing to run without CUDA"); return 2
    dev = a.gpu; torch.cuda.set_device(dev)
    kv_bytes = 2 * a.layers * a.kv_heads * a.head_dim * 2 * a.seq_len
    print(f"GPU={torch.cuda.get_device_name(dev)}  kv/session={kv_bytes/MB:.0f}MB  "
          f"K={a.k}  weight_chunk={a.weight_chunk_mb:.0f}MB  repeats={a.repeats}")

    res = {}
    for arm in ("data_only", "text_only", "cotenant"):
        walls, lats, bws, wins, wbs, frees = [], [], [], [], [], []
        for _ in range(a.repeats):
            load = None
            if arm in ("text_only", "cotenant"):
                load = WeightStreamLoad(a.weight_chunk_mb, dev)
            if arm in ("data_only", "cotenant"):
                pool = HostSwapPool(pool_size_gb=a.host_pool_gb)
                sids = []
                for i in range(a.k):
                    sid = f"cot_{i:04d}"
                    kv = make_kv(a.layers, a.kv_heads, a.head_dim, a.seq_len, f"cuda:{dev}")
                    assert pool.allocate_and_swap(sid, kv, gpu_device=dev) != 0, "swap rejected"
                    del kv; sids.append(sid)
                torch.cuda.synchronize(dev)
            ballast = pin_free_vram(a.target_free_gb, dev)
            frees.append(free_gib(dev))
            if load: load.start(); time.sleep(0.3)   # let the load reach steady state
            m0 = load.mark() if load else None
            if arm in ("data_only", "cotenant"):
                w, l = kv_burst(pool, sids, dev, a.k); walls.append(w); lats.append(l)
            else:
                time.sleep(1.0)
            m1 = load.mark() if load else None
            if load:
                load.stop()
                window_s = m1[1] - m0[1]
                wbytes = m1[0] - m0[0]
                bws.append(wbytes / window_s / GiB if window_s > 0 else 0.0)
                wins.append(window_s)
                wbs.append(wbytes)
            if arm in ("data_only", "cotenant"):
                del pool
            del ballast
            torch.cuda.empty_cache()
        kv_bytes_total = kv_bytes * a.k if walls else 0
        # Aggregate over ONE interval: (weight bytes + KV bytes) / that interval.
        aggs = []
        if wins:
            for i, wsec in enumerate(wins):
                moved = wbs[i] + (kv_bytes_total if walls else 0)
                aggs.append(moved / wsec / GiB)
        res[arm] = dict(
            kv_wall_ms=statistics.median(walls) if walls else None,
            kv_issue_p50_ms=statistics.median(lats) if lats else None,
            weight_gib_s=statistics.median(bws) if bws else None,
            window_s=statistics.median(wins) if wins else None,
            weight_bytes=statistics.median(wbs) if wbs else None,
            kv_bytes_total=kv_bytes_total or None,
            free_gib_at_start=statistics.median(frees) if frees else None,
            aggregate_gib_s=statistics.median(aggs) if aggs else (
                (kv_bytes_total / (statistics.median(walls) / 1000.0) / GiB)
                if walls else None),
        )
        r = res[arm]
        print(f"  {arm:10s} kv_wall={_f(r['kv_wall_ms'])} ms  "
              f"kv_p50={_f(r['kv_issue_p50_ms'])} ms  weight={_f(r['weight_gib_s'])} GiB/s  "
              f"AGGREGATE={_f(r['aggregate_gib_s'])} GiB/s  free={_f(r['free_gib_at_start'])} GiB")

    d, t, c = res["data_only"], res["text_only"], res["cotenant"]
    print("\ncontention:")
    if d["kv_wall_ms"] and c["kv_wall_ms"]:
        print(f"  KV burst wall      {d['kv_wall_ms']:.1f} -> {c['kv_wall_ms']:.1f} ms "
              f"({c['kv_wall_ms']/d['kv_wall_ms']:.2f}x)")
    if t["weight_gib_s"] and c["weight_gib_s"]:
        print(f"  weight bandwidth   {t['weight_gib_s']:.2f} -> {c['weight_gib_s']:.2f} GiB/s "
              f"({c['weight_gib_s']/t['weight_gib_s']:.2f}x)")
    print("\n  aggregate on a COMMON interval (not a sum of rates over different intervals):")
    for name in ("data_only", "text_only", "cotenant"):
        v = res[name]["aggregate_gib_s"]
        print(f"    {name:10s} {v:.2f} GiB/s" if v else f"    {name:10s}   n/a")
    if a.out:
        json.dump(dict(created_utc=datetime.now(timezone.utc).isoformat(),
                       gpu=torch.cuda.get_device_name(dev), kv_bytes=kv_bytes,
                       config=vars(a), arms=res), open(a.out, "w"), indent=2)
        print("wrote", a.out)
    return 0


def _f(x):
    return "  n/a " if x is None else f"{x:7.2f}"


if __name__ == "__main__":
    sys.exit(main())
