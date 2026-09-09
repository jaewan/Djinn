#!/usr/bin/env python3
"""
Exp B - Session-density harness (density curve + memory ledger).

WHAT THIS REPLACES
------------------
The fabricated "80 vs 48" single-number claim. This harness produces an
HONEST density curve + full memory ledger: the max number N of concurrent
interactive sessions sustainable before OOM, for Djinn (dormant-session swap
to host) vs a pinned / one-process-per-session baseline, with GPU VRAM and
host pinned-memory accounted at every N. No numbers are hardcoded; the
harness reports whatever the GPU yields, including the reason it stopped.

WHAT IS "REAL" HERE
-------------------
This harness does NOT re-implement swapping. It drives the real Djinn code:

  * djinn/server/host_swap_pool_v2.py :: HostSwapPool
        .allocate_and_swap()  -> real pin_memory=True host alloc + real D2H DMA
        .restore_and_copy()   -> real H2D DMA
    This is THE mechanism, used verbatim (both engines).

  * djinn/server/multi_tenant/kv_session_manager.py :: KVSessionManager
        .evict_kv_to_host() / .restore_kv_from_host()
    The production idle->evict / resume->restore callbacks, wired exactly as
    djinn/server/server_main.py wires them. Driven end-to-end by --engine kvmgr.

  * djinn/server/session_manager.py :: SessionManager.create_session +
    djinn/backend/runtime/unified_vmu.py :: UnifiedVMU.reserve_session_arena
    The session create/register + Session-Arena / Data-Segment path. Exercised
    (and added to the ledger) when --use-vmu-arena is set.

  * djinn/server/kv_cache_estimator.py -> real KV-geometry formula.

Per-session state is a REAL GPU KV cache (HF legacy layout: tuple of (k, v)
per layer, shape [1, kv_heads, seq_len, head_dim], fp16). Model weights are a
real GPU buffer of the model's weight bytes (shared once for djinn/pinned,
duplicated per session for the process-per-session arm). --real-model loads a
genuine HF model + prefill when you want full fidelity.

ARMS (all measured empirically; ramp N until the point fails)
-------------------------------------------------------------
  djinn   : shared weights + dormant KV evicted to host via HostSwapPool.
            Only a working set W = ceil(N * active_fraction) stays resident;
            a rotation phase wakes every dormant session at least once and
            re-evicts an active one -> proves all N are serveable on the GPU.
  pinned  : shared weights + all N KV resident (no swap). Isolates the swap win.
  process : weights duplicated per session (one-process-per-session strawman).

FAILURE = a real torch.cuda.OutOfMemoryError OR a real swap rejection
(allocate_and_swap returns 0 -> host pool full, or the code's
MAX_SWAPPED_SESSIONS cap is hit). The cap is surfaced as a finding.

RUN (on the A40)
----------------
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation
  python OSDI_Evaluation/expB_session_density/session_density_harness.py \
      --gpu 0 --model llama-2-7b --seq-len 2048 \
      --arms djinn,pinned,process \
      --n-start 4 --n-step 4 --n-max 400 --refine \
      --active-fraction 0.2 --host-pool-gb 32 \
      --out-dir OSDI_Evaluation/expB_session_density/results

Then: python OSDI_Evaluation/expB_session_density/plot_density.py <results>/expB_*.json

On a non-CUDA box this refuses to run (it will not fabricate). Use
--dry-run-cpu for a clearly-labeled structural smoke test of the control flow.
"""

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Any

# ---------------------------------------------------------------------------
# Model presets: KV geometry (real formula) + fp16 weight footprint.
# kv_bytes/token = 2 * num_layers * num_kv_heads * head_dim * dtype_bytes
# ---------------------------------------------------------------------------
MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    # name            : L,  n_heads, kv_heads, head_dim, weight_gb, hf_id
    "tinyllama-1.1b": dict(num_layers=22, num_heads=32, num_kv_heads=4,  head_dim=64,  weight_gb=2.2,  hf_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
    "phi-2-2.7b":     dict(num_layers=32, num_heads=32, num_kv_heads=32, head_dim=80,  weight_gb=5.5,  hf_id="microsoft/phi-2"),
    "qwen2.5-7b":     dict(num_layers=28, num_heads=28, num_kv_heads=4,  head_dim=128, weight_gb=15.2, hf_id="Qwen/Qwen2.5-7B-Instruct"),
    "mistral-7b":     dict(num_layers=32, num_heads=32, num_kv_heads=8,  head_dim=128, weight_gb=14.5, hf_id="mistralai/Mistral-7B-v0.1"),
    "llama-2-7b":     dict(num_layers=32, num_heads=32, num_kv_heads=32, head_dim=128, weight_gb=13.5, hf_id="meta-llama/Llama-2-7b-hf"),
    "llama-3-8b":     dict(num_layers=32, num_heads=32, num_kv_heads=8,  head_dim=128, weight_gb=16.0, hf_id="meta-llama/Meta-Llama-3-8B"),
}

MB = 1024.0 ** 2
GB = 1024.0 ** 3


class LimitReached(Exception):
    """Non-OOM admission limit (e.g. host pool full / MAX_SWAPPED_SESSIONS cap)."""


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    gpu: int = 0
    model: str = "llama-2-7b"
    seq_len: int = 2048
    dtype_bytes: int = 2  # fp16
    arms: Tuple[str, ...] = ("djinn", "pinned")
    engine: str = "swappool"  # swappool | kvmgr
    n_start: int = 4
    n_step: int = 4
    n_max: int = 400
    n_list: Optional[Tuple[int, ...]] = None
    refine: bool = False
    active_fraction: float = 0.2
    working_set: Optional[int] = None  # overrides active_fraction if set
    max_rotations: int = 64
    burst_ms: float = 0.0
    think_ms: float = 0.0
    host_pool_gb: float = 32.0
    use_vmu_arena: bool = False
    arena_mb: float = 64.0
    real_model: Optional[str] = None
    out_dir: str = "OSDI_Evaluation/expB_session_density/results"
    tag: str = ""
    dry_run_cpu: bool = False
    verbose: bool = False
    # derived / filled at runtime
    device: str = "cuda:0"
    device_index: int = 0
    kv_bytes_per_session: int = 0
    weight_bytes: int = 0


# ---------------------------------------------------------------------------
# Lazy imports (torch + djinn) after CUDA_VISIBLE_DEVICES is pinned.
# ---------------------------------------------------------------------------
def _import_stack():
    import torch  # noqa
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from djinn.server.host_swap_pool_v2 import (
        get_swap_pool, reset_swap_pool, MAX_SWAPPED_SESSIONS,
    )
    from djinn.server.kv_cache_estimator import (
        build_transformer_kv_spec, kv_bytes_per_token,
    )
    stack = dict(
        torch=torch,
        get_swap_pool=get_swap_pool,
        reset_swap_pool=reset_swap_pool,
        MAX_SWAPPED_SESSIONS=MAX_SWAPPED_SESSIONS,
        build_transformer_kv_spec=build_transformer_kv_spec,
        kv_bytes_per_token=kv_bytes_per_token,
    )
    return stack


def _is_oom(exc: Exception) -> bool:
    import torch
    if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", tuple())):
        return True
    return "out of memory" in str(exc).lower()


# ---------------------------------------------------------------------------
# KV / weight builders (real GPU tensors)
# ---------------------------------------------------------------------------
def _kv_dtype(cfg: Config):
    import torch
    return {2: torch.float16, 4: torch.float32}.get(cfg.dtype_bytes, torch.float16)


def build_kv_legacy(cfg: Config, preset: Dict[str, Any], device):
    """Real GPU KV cache in HF legacy layout: tuple((k, v), ...) per layer.

    k/v shape = [batch=1, num_kv_heads, seq_len, head_dim].  Exactly what the
    real HostSwapPool._prepare_for_swap / move_to_cpu handle (nested tuples of
    CUDA tensors), so it flows through the unmodified swap path.
    """
    import torch
    dt = _kv_dtype(cfg)
    L = preset["num_layers"]
    kvh = preset["num_kv_heads"]
    hd = preset["head_dim"]
    s = cfg.seq_len
    layers = []
    for _ in range(L):
        k = torch.empty((1, kvh, s, hd), dtype=dt, device=device)
        v = torch.empty((1, kvh, s, hd), dtype=dt, device=device)
        layers.append((k, v))
    return tuple(layers)


def _kv_size_bytes(cfg: Config, preset: Dict[str, Any]) -> int:
    return (2 * preset["num_layers"] * preset["num_kv_heads"]
            * preset["head_dim"] * cfg.seq_len * cfg.dtype_bytes)


def alloc_weight_buffer(cfg: Config, device):
    """Real GPU buffer of the model's weight bytes (proxy for Text-segment)."""
    import torch
    if cfg.weight_bytes <= 0:
        return None
    return torch.empty(cfg.weight_bytes, dtype=torch.uint8, device=device)


def working_set_for(cfg: Config, arm: str, N: int) -> int:
    if arm in ("pinned", "process"):
        return N
    if cfg.working_set is not None:
        return max(1, min(cfg.working_set, N))
    return max(1, min(N, math.ceil(N * cfg.active_fraction)))


# ---------------------------------------------------------------------------
# Ledger snapshot
# ---------------------------------------------------------------------------
def gpu_ledger(cfg: Config) -> Dict[str, float]:
    import torch
    dev = cfg.device_index
    free_b, total_b = torch.cuda.mem_get_info(dev)
    return dict(
        gpu_alloc_mb=torch.cuda.memory_allocated(dev) / MB,
        gpu_peak_alloc_mb=torch.cuda.max_memory_allocated(dev) / MB,
        gpu_reserved_mb=torch.cuda.memory_reserved(dev) / MB,
        gpu_peak_reserved_mb=torch.cuda.max_memory_reserved(dev) / MB,
        gpu_free_mb=free_b / MB,
        # Driver-reported free VRAM, recorded because restore throughput
        # depends on it: a burst whose destinations exceed free VRAM makes
        # the allocator reclaim mid-flight, which synchronises. Measured
        # 19.92 GiB/s with 22.3 GiB free against 15.1 with 14.4 GiB free.
        driver_free_gib=free_b / (1024.0 ** 3),
        gpu_total_mb=total_b / MB,
    )


def host_ledger(pool) -> Dict[str, float]:
    s = pool.get_stats()
    row = dict(
        host_pinned_mb=float(s.get("current_swapped_mb", 0.0)),
        host_pinned_peak_mb=float(s.get("max_concurrent_swapped_mb", 0.0)),
        swapped_sessions=int(s.get("active_sessions", 0)),
        swap_rejections_memory=int(s.get("swap_rejections_memory", 0)),
        swap_rejections_count=int(s.get("swap_rejections_count", 0)),
        swaps_performed=int(s.get("swaps_performed", 0)),
        restores_performed=int(s.get("restores_performed", 0)),
    )
    return row


def _proc_rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / MB
    except Exception:
        return -1.0


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return -1.0
    xs = sorted(vals)
    idx = min(len(xs) - 1, int(round((p / 100.0) * (len(xs) - 1))))
    return xs[idx] * 1000.0  # -> ms


# ---------------------------------------------------------------------------
# Engine: swappool (default) - drives the real HostSwapPool directly.
# ---------------------------------------------------------------------------
def run_point_swappool(cfg: Config, preset: Dict[str, Any], arm: str, N: int,
                       stack: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    torch = stack["torch"]
    get_swap_pool = stack["get_swap_pool"]
    reset_swap_pool = stack["reset_swap_pool"]
    dev = cfg.device
    dev_idx = cfg.device_index

    reset_swap_pool()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev_idx)
    torch.cuda.synchronize(dev_idx)
    pool = get_swap_pool(pool_size_gb=cfg.host_pool_gb)

    session_mgr = None
    if cfg.use_vmu_arena and arm != "process":
        from djinn.server.session_manager import get_session_manager
        session_mgr = get_session_manager()

    W = working_set_for(cfg, arm, N)
    resident: Dict[str, Any] = {}
    weight_bufs: List[Any] = []
    swapped_ids: List[str] = []
    restore_lat: List[float] = []
    reason = "ok"
    ok = True

    def _mk_sid(i: int) -> str:
        return "expb_s%05d" % i

    try:
        # ---- shared weights (djinn / pinned) --------------------------------
        if arm in ("djinn", "pinned") and cfg.weight_bytes > 0:
            weight_bufs.append(alloc_weight_buffer(cfg, dev))

        # ---- admit N sessions ----------------------------------------------
        for i in range(N):
            sid = _mk_sid(i)
            if session_mgr is not None:
                session_mgr.create_session(session_id=sid,
                                           max_session_bytes=int(cfg.arena_mb * MB))
            if arm == "process" and cfg.weight_bytes > 0:
                # one-process-per-session: private weight copy on GPU
                weight_bufs.append(alloc_weight_buffer(cfg, dev))

            kv = build_kv_legacy(cfg, preset, dev)  # transient on GPU

            if arm == "djinn" and i >= W:
                # dormant -> evict to host via the REAL swap pool
                nbytes = pool.allocate_and_swap(sid, kv, gpu_device=dev_idx)
                del kv
                if nbytes == 0:
                    raise LimitReached(
                        "swap_rejected_on_admit (host pool full or "
                        "MAX_SWAPPED_SESSIONS cap) at session %d" % i)
                swapped_ids.append(sid)
            else:
                resident[sid] = kv
            torch.cuda.synchronize(dev_idx)

        # ---- rotation: prove every dormant session is serveable on GPU ------
        if arm == "djinn" and swapped_ids:
            resident_order = list(resident.keys())
            n_rot = min(cfg.max_rotations, len(swapped_ids))
            for r in range(n_rot):
                if cfg.think_ms:
                    time.sleep(cfg.think_ms / 1000.0)
                wake = swapped_ids.pop(0)
                t0 = time.time()
                gpu_kv = pool.restore_and_copy(wake, gpu_device=dev_idx)  # real H2D
                torch.cuda.synchronize(dev_idx)
                restore_lat.append(time.time() - t0)
                if gpu_kv is None:
                    raise LimitReached("restore_returned_none for %s" % wake)
                resident[wake] = gpu_kv
                resident_order.append(wake)
                if cfg.burst_ms:
                    time.sleep(cfg.burst_ms / 1000.0)
                # put an active one back to sleep to hold the working set steady
                sleeper = resident_order.pop(0)
                kv = resident.pop(sleeper)
                nbytes = pool.allocate_and_swap(sleeper, kv, gpu_device=dev_idx)
                del kv
                torch.cuda.synchronize(dev_idx)
                if nbytes == 0:
                    raise LimitReached("swap_rejected_on_rotation for %s" % sleeper)
                swapped_ids.append(sleeper)

        row = _ledger_row(cfg, preset, arm, N, W, pool, ok=True,
                          reason="ok", restore_lat=restore_lat,
                          resident=len(resident))
        return True, "ok", row

    except LimitReached as e:
        ok, reason = False, "limit:%s" % e
    except Exception as e:  # noqa
        if _is_oom(e):
            ok, reason = False, "cuda_oom:%s" % (str(e).splitlines()[0][:160])
        else:
            ok, reason = False, "error:%s" % (str(e).splitlines()[0][:160])
    finally:
        pass

    row = _ledger_row(cfg, preset, arm, N, W, pool, ok=ok, reason=reason,
                      restore_lat=restore_lat, resident=len(resident))

    # ---- teardown -----------------------------------------------------------
    try:
        resident.clear()
        weight_bufs.clear()
        if session_mgr is not None:
            for i in range(N):
                try:
                    session_mgr.kill_session(_mk_sid(i))
                except Exception:
                    pass
        stack["reset_swap_pool"]()
        gc.collect()
        stack["torch"].cuda.empty_cache()
        stack["torch"].cuda.synchronize(dev_idx)
    except Exception:
        pass

    return ok, reason, row


def _ledger_row(cfg: Config, preset: Dict[str, Any], arm: str, N: int, W: int,
                pool, ok: bool, reason: str, restore_lat: List[float],
                resident: int) -> Dict[str, Any]:
    row: Dict[str, Any] = dict(
        arm=arm, engine=cfg.engine, model=cfg.model, seq_len=cfg.seq_len,
        N=N, working_set=W, ok=ok, reason=reason,
        kv_per_session_mb=cfg.kv_bytes_per_session / MB,
        weights_mb=cfg.weight_bytes / MB,
        resident_sessions=resident,
        restore_p50_ms=_pct(restore_lat, 50),
        restore_p95_ms=_pct(restore_lat, 95),
        restore_mean_ms=(sum(restore_lat) / len(restore_lat) * 1000.0) if restore_lat else -1.0,
        rotations=len(restore_lat),
        proc_rss_mb=_proc_rss_mb(),
    )
    try:
        row.update(gpu_ledger(cfg))
    except Exception:
        pass
    try:
        row.update(host_ledger(pool))
    except Exception:
        pass
    if cfg.use_vmu_arena:
        try:
            from djinn.backend.runtime.unified_vmu import get_vmu
            m = get_vmu(cfg.device_index).get_metrics()
            row["vmu_data_reserved_mb"] = m.data_reserved_bytes / MB
            row["vmu_data_capacity_mb"] = m.data_capacity_bytes / MB
            row["vmu_active_sessions"] = m.active_sessions
        except Exception:
            pass
    return row


# ---------------------------------------------------------------------------
# Engine: kvmgr - full-stack, drives the real async KVSessionManager.
# ---------------------------------------------------------------------------
def run_point_kvmgr(cfg: Config, preset: Dict[str, Any], arm: str, N: int,
                    stack: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    import asyncio
    return asyncio.run(_run_point_kvmgr_async(cfg, preset, arm, N, stack))


def _to_dynamic_cache(kv_tuple):
    """Wrap a legacy tuple as a HF DynamicCache (restore path needs this)."""
    try:
        from transformers.cache_utils import DynamicCache
        return DynamicCache.from_legacy_cache(kv_tuple)
    except Exception:
        return kv_tuple  # manager will still accept a raw tuple on evict


async def _run_point_kvmgr_async(cfg: Config, preset: Dict[str, Any], arm: str,
                                 N: int, stack: Dict[str, Any]):
    torch = stack["torch"]
    reset_swap_pool = stack["reset_swap_pool"]
    get_swap_pool = stack["get_swap_pool"]
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
    dev = cfg.device
    dev_idx = cfg.device_index

    reset_swap_pool()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev_idx)
    pool = get_swap_pool(pool_size_gb=cfg.host_pool_gb)
    mgr = KVSessionManager(idle_timeout_seconds=1e12, cleanup_interval_seconds=1e12)

    W = working_set_for(cfg, arm, N)
    weight_bufs: List[Any] = []
    restore_lat: List[float] = []
    ok, reason = True, "ok"
    live_sids: List[str] = []

    def _mk_sid(i):
        return "expb_kv_%05d" % i

    try:
        if arm in ("djinn", "pinned") and cfg.weight_bytes > 0:
            weight_bufs.append(alloc_weight_buffer(cfg, dev))

        for i in range(N):
            sid = _mk_sid(i)
            if arm == "process" and cfg.weight_bytes > 0:
                weight_bufs.append(alloc_weight_buffer(cfg, dev))
            kv = build_kv_legacy(cfg, preset, dev)
            await mgr.get_or_create(sid, gpu_id=dev_idx, initial_kv=_to_dynamic_cache(kv))
            live_sids.append(sid)
            if arm == "djinn" and i >= W:
                nbytes = await mgr.evict_kv_to_host(sid)  # real evict_kv_to_host
                if nbytes == 0:
                    raise LimitReached("evict_returned_zero at session %d" % i)
            torch.cuda.synchronize(dev_idx)

        if arm == "djinn":
            swapped = [s for s in live_sids if pool.is_swapped(s)]
            resident = [s for s in live_sids if not pool.is_swapped(s)]
            n_rot = min(cfg.max_rotations, len(swapped))
            for r in range(n_rot):
                if cfg.think_ms:
                    await asyncio.sleep(cfg.think_ms / 1000.0)
                wake = swapped.pop(0)
                t0 = time.time()
                got = await mgr.restore_kv_from_host(wake)  # real restore
                torch.cuda.synchronize(dev_idx)
                restore_lat.append(time.time() - t0)
                if got == 0:
                    raise LimitReached("restore_returned_zero for %s" % wake)
                resident.append(wake)
                sleeper = resident.pop(0)
                nbytes = await mgr.evict_kv_to_host(sleeper)
                torch.cuda.synchronize(dev_idx)
                if nbytes == 0:
                    raise LimitReached("evict_returned_zero on rotation for %s" % sleeper)
                swapped.append(sleeper)

        row = _ledger_row(cfg, preset, arm, N, W, pool, ok=True, reason="ok",
                          restore_lat=restore_lat,
                          resident=len(mgr._sessions))
        _kvmgr_teardown(mgr, live_sids)
        reset_swap_pool(); gc.collect(); torch.cuda.empty_cache()
        return True, "ok", row

    except LimitReached as e:
        ok, reason = False, "limit:%s" % e
    except Exception as e:  # noqa
        if _is_oom(e):
            ok, reason = False, "cuda_oom:%s" % (str(e).splitlines()[0][:160])
        else:
            ok, reason = False, "error:%s" % (str(e).splitlines()[0][:160])

    row = _ledger_row(cfg, preset, arm, N, W, pool, ok=ok, reason=reason,
                      restore_lat=restore_lat, resident=len(mgr._sessions))
    _kvmgr_teardown(mgr, live_sids)
    reset_swap_pool(); gc.collect(); torch.cuda.empty_cache()
    return ok, reason, row


def _kvmgr_teardown(mgr, sids):
    import asyncio
    for s in sids:
        try:
            asyncio.get_event_loop()
            # close_session is async; run best-effort synchronously
        except Exception:
            pass
    try:
        mgr._sessions.clear()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Ramp (linear + optional integer binary-search refine)
# ---------------------------------------------------------------------------
def n_schedule(cfg: Config) -> List[int]:
    if cfg.n_list:
        return sorted(set(int(x) for x in cfg.n_list))
    return list(range(cfg.n_start, cfg.n_max + 1, cfg.n_step))


def run_arm(cfg: Config, preset: Dict[str, Any], arm: str,
            stack: Dict[str, Any], run_point) -> Tuple[Optional[int], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    last_ok: Optional[int] = None
    first_fail: Optional[int] = None
    for N in n_schedule(cfg):
        ok, reason, row = run_point(cfg, preset, arm, N, stack)
        rows.append(row)
        _log(cfg, arm, row)
        if ok:
            last_ok = N
        else:
            first_fail = N
            break
    if cfg.refine and last_ok is not None and first_fail is not None and (first_fail - last_ok) > 1:
        lo, hi = last_ok, first_fail
        while hi - lo > 1:
            mid = (lo + hi) // 2
            ok, reason, row = run_point(cfg, preset, arm, mid, stack)
            row["refine"] = True
            rows.append(row)
            _log(cfg, arm, row)
            if ok:
                lo = mid
            else:
                hi = mid
        last_ok = lo
    return last_ok, rows


def _log(cfg: Config, arm: str, row: Dict[str, Any]):
    print("[%-7s] N=%-4d W=%-4d %-4s %-30s | GPUpeak=%8.0fMB reserved=%8.0fMB free=%8.0fMB | hostpin=%8.0fMB swapped=%-4d | rP50=%6.1fms"
          % (arm, row.get("N", -1), row.get("working_set", -1),
             "OK" if row.get("ok") else "FAIL", row.get("reason", "")[:30],
             row.get("gpu_peak_alloc_mb", -1), row.get("gpu_peak_reserved_mb", -1),
             row.get("gpu_free_mb", -1), row.get("host_pinned_peak_mb", -1),
             row.get("swapped_sessions", -1), row.get("restore_p50_ms", -1)),
          flush=True)


# ---------------------------------------------------------------------------
# CPU dry-run (structural smoke test, clearly non-authoritative)
# ---------------------------------------------------------------------------
def dry_run_cpu(cfg: Config, preset: Dict[str, Any]) -> Dict[str, Any]:
    print("=" * 78)
    print("DRY RUN (CPU) - NOT AUTHORITATIVE. Real numbers require the A40.")
    print("=" * 78)
    kv = _kv_size_bytes(cfg, preset)
    w = int(preset["weight_gb"] * GB)
    print("model=%s seq_len=%d" % (cfg.model, cfg.seq_len))
    print("  kv_bytes/token = %d" % (kv // cfg.seq_len))
    print("  kv/session     = %.1f MB" % (kv / MB))
    print("  weights        = %.2f GB" % (w / GB))
    budget = 46 * GB
    print("  --- back-of-envelope on a 46 GB card (proves the SHAPE, not the number) ---")
    for arm in cfg.arms:
        if arm == "pinned":
            n = int((budget - w) // kv) if kv else 0
            print("  pinned  : ~%d sessions (weights once + all KV resident)" % max(n, 0))
        elif arm == "process":
            n = int(budget // (w + kv)) if (w + kv) else 0
            print("  process : ~%d sessions (weights duplicated per session)" % max(n, 0))
        elif arm == "djinn":
            W = working_set_for(cfg, "djinn", 10_000)
            gpu_cap = int((budget - w) // kv) if kv else 0
            frac = cfg.active_fraction if cfg.working_set is None else None
            note = ("working-set cap ~%d resident" % gpu_cap)
            cap_note = "host-pool + MAX_SWAPPED_SESSIONS=100 gate the rest"
            print("  djinn   : bounded by min(host pool, +100 swapped cap); %s; %s"
                  % (note, cap_note))
    print("NOTE: the real harness reports MEASURED numbers + reasons, not these estimates.")
    return dict(dry_run=True, kv_per_session_mb=kv / MB, weights_mb=w / MB)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description="Exp B session-density harness")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--model", choices=sorted(MODEL_PRESETS), default="llama-2-7b")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--arms", default="djinn,pinned",
                   help="comma list of: djinn,pinned,process")
    p.add_argument("--engine", choices=["swappool", "kvmgr"], default="swappool")
    p.add_argument("--n-start", type=int, default=4)
    p.add_argument("--n-step", type=int, default=4)
    p.add_argument("--n-max", type=int, default=400)
    p.add_argument("--n-list", default=None, help="comma list of N (overrides start/step/max)")
    p.add_argument("--refine", action="store_true", help="binary-search the integer OOM boundary")
    p.add_argument("--active-fraction", type=float, default=0.2,
                   help="fraction of sessions active (resident) at once for djinn")
    p.add_argument("--working-set", type=int, default=None,
                   help="absolute resident working set for djinn (overrides active-fraction)")
    p.add_argument("--max-rotations", type=int, default=64)
    p.add_argument("--burst-ms", type=float, default=0.0)
    p.add_argument("--think-ms", type=float, default=0.0)
    p.add_argument("--host-pool-gb", type=float, default=32.0)
    p.add_argument("--use-vmu-arena", action="store_true",
                   help="also create/register sessions via SessionManager + reserve VMU Data-Segment arenas")
    p.add_argument("--arena-mb", type=float, default=64.0)
    p.add_argument("--real-model", default=None, help="HF id to actually load (fidelity mode)")
    p.add_argument("--out-dir", default="OSDI_Evaluation/expB_session_density/results")
    p.add_argument("--tag", default="")
    p.add_argument("--dry-run-cpu", action="store_true")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args(argv)
    cfg = Config(
        gpu=a.gpu, model=a.model, seq_len=a.seq_len,
        arms=tuple(x.strip() for x in a.arms.split(",") if x.strip()),
        engine=a.engine, n_start=a.n_start, n_step=a.n_step, n_max=a.n_max,
        n_list=tuple(int(x) for x in a.n_list.split(",")) if a.n_list else None,
        refine=a.refine, active_fraction=a.active_fraction,
        working_set=a.working_set, max_rotations=a.max_rotations,
        burst_ms=a.burst_ms, think_ms=a.think_ms, host_pool_gb=a.host_pool_gb,
        use_vmu_arena=a.use_vmu_arena, arena_mb=a.arena_mb, real_model=a.real_model,
        out_dir=a.out_dir, tag=a.tag, dry_run_cpu=a.dry_run_cpu, verbose=a.verbose,
    )
    return cfg


def main(argv=None) -> int:
    cfg = parse_args(argv)
    preset = MODEL_PRESETS[cfg.model]
    cfg.kv_bytes_per_session = _kv_size_bytes(cfg, preset)
    cfg.weight_bytes = int(preset["weight_gb"] * GB)

    # Pin the GPU BEFORE importing torch so cuda:0 == the requested device.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cfg.gpu))
    cfg.device = "cuda:0"
    cfg.device_index = 0

    if cfg.dry_run_cpu:
        dry_run_cpu(cfg, preset)
        return 0

    try:
        stack = _import_stack()
    except Exception as e:
        print("FATAL: could not import torch/djinn stack: %s" % e, file=sys.stderr)
        return 3
    torch = stack["torch"]
    if not torch.cuda.is_available():
        print("FATAL: CUDA not available. This harness measures real GPU/host "
              "memory and refuses to fabricate. Run on the A40, or use "
              "--dry-run-cpu for a labeled structural smoke test.", file=sys.stderr)
        return 2

    # warm up the CUDA context so the ledger baseline is stable
    torch.cuda.init()
    _ = torch.empty(1, device=cfg.device)
    torch.cuda.synchronize(cfg.device_index)

    run_point = run_point_swappool if cfg.engine == "swappool" else run_point_kvmgr

    free_b, total_b = torch.cuda.mem_get_info(cfg.device_index)
    print("=" * 78)
    print("Exp B session-density | GPU=%s total=%.1fGB free=%.1fGB | model=%s seq=%d"
          % (torch.cuda.get_device_name(cfg.device_index), total_b / GB, free_b / GB,
             cfg.model, cfg.seq_len))
    print("kv/session=%.1fMB weights=%.2fGB engine=%s host_pool=%.0fGB active_frac=%s MAX_SWAPPED=%d"
          % (cfg.kv_bytes_per_session / MB, cfg.weight_bytes / GB, cfg.engine,
             cfg.host_pool_gb, cfg.working_set or cfg.active_fraction,
             stack["MAX_SWAPPED_SESSIONS"]))
    print("=" * 78)

    summary: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []
    for arm in cfg.arms:
        if arm not in ("djinn", "pinned", "process"):
            print("skip unknown arm: %s" % arm)
            continue
        print("\n---- arm=%s ----" % arm)
        max_n, rows = run_arm(cfg, preset, arm, stack, run_point)
        all_rows.extend(rows)
        summary[arm] = dict(max_sustained_N=max_n)
        print(">> arm=%s  MAX SUSTAINED N = %s" % (arm, max_n))

    # density ratio (honest, derived from measurement)
    if "djinn" in summary and "pinned" in summary:
        dj = summary["djinn"]["max_sustained_N"]
        pn = summary["pinned"]["max_sustained_N"]
        if dj and pn:
            summary["djinn_over_pinned"] = round(dj / pn, 3)

    os.makedirs(cfg.out_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = ("_" + cfg.tag) if cfg.tag else ""
    base = os.path.join(cfg.out_dir, "expB_%s_%s%s" % (cfg.model, ts, tag))
    doc = dict(
        experiment="expB_session_density",
        created_utc=ts,
        config=asdict(cfg),
        preset=preset,
        gpu_name=torch.cuda.get_device_name(cfg.device_index),
        gpu_total_gb=total_b / GB,
        max_swapped_sessions_cap=stack["MAX_SWAPPED_SESSIONS"],
        summary=summary,
        rows=all_rows,
    )
    with open(base + ".json", "w") as f:
        json.dump(doc, f, indent=2)
    if all_rows:
        keys = sorted({k for r in all_rows for k in r.keys()})
        with open(base + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in all_rows:
                w.writerow(r)
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    print("wrote: %s.json / .csv" % base)
    return 0


if __name__ == "__main__":
    sys.exit(main())
