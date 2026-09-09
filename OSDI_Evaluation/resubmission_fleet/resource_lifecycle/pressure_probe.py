"""R9-V model-free KV/allocator/admission diagnostic; dry-run by default.

This is NOT a model, a forward-workspace predictor, a serving benchmark, or a
batch-generation qualification. The demand is one real, synthetic batched KV
restore through KVSessionManager, HostSwapPool and GpuReservationController.
Only HostSwapPool's best-effort VMU *accounting registration* is replaced by a
no-allocation facade. Copies, stream ordering, session ownership and physical
admission use their unmodified implementations. No controller high-water or
safety margin is changed. The standalone child must own these singleton seams.

The allocator-only witness intentionally does not invoke admission: it checks
same-shape address reuse before any pressure reclaim. The later admitted copy
may use new driver allocations after empty_cache; pointer identity is neither
required nor claimed across that boundary. External monitoring owns the GPU
census, resource ceiling, timeout and interpreter-exit observation.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch


GIB = 1024**3
MIB = 1024**2
LAYERS, KV_HEADS, TOKENS, HEAD_DIM = 28, 4, 8193, 128
KV_BYTES = LAYERS * 2 * KV_HEADS * TOKENS * HEAD_DIM * 2
SAFETY_BYTES = 5 * GIB // 2
PATTERN = "((flat_index % 251 + (seed * 31 + leaf * 17) % 251) % 251) - 125; fp16"
FIXTURE_SEAM = ("HostSwapPool constructor's best-effort get_vmu().register_host_pool "
                "uses a no-allocation accounting facade; no VMU/model/worker is constructed. "
                "Standalone pool/controller singleton bindings and a pass-through H2D call "
                "observer are scoped and restored. All copy/admission methods are original.")


class ProbeRefused(RuntimeError):
    """The declared diagnostic cannot be executed safely or discriminatingly."""


def require(condition, message):
    if not condition:
        raise ProbeRefused(message)


@dataclass(frozen=True)
class ProbeConfig:
    blocker_images: int = 4
    copy_batch_size: int = 8
    max_live_device_bytes: int = 40 * GIB
    max_ballast_bytes: int = 40 * GIB
    max_host_bytes: int = 16 * GIB
    min_host_available_bytes: int = 8 * GIB
    target_shortfall_bytes: int = 128 * MIB
    tolerance_bytes: int = 32 * MIB
    ballast_chunk_bytes: int = GIB
    device: int = 0

    def validate(self):
        for key, value in asdict(self).items():
            require(type(value) is int, "configuration must contain integer bytes/counts: " + key)
            require(value >= (0 if key == "device" else 1), "invalid configuration: " + key)
        require(self.device == 0, "standalone single visible CUDA device 0 only")
        require(1 <= self.blocker_images <= 8 and 1 <= self.copy_batch_size <= 8,
                "only 1..8 declared blocker images/copy batches are bounded")
        require(self.tolerance_bytes >= 2 * MIB, "tolerance is below allocator alignment")
        require(self.tolerance_bytes < self.target_shortfall_bytes < KV_BYTES,
                "shortfall must exceed tolerance and be smaller than one released image")
        require(self.ballast_chunk_bytes % (2 * MIB) == 0,
                "ballast chunks must be 2 MiB aligned")
        return self

    @property
    def copy_bytes(self):
        return self.copy_batch_size * KV_BYTES

    @property
    def blocker_bytes(self):
        return self.blocker_images * KV_BYTES

    def geometry(self):
        return dict(layers=LAYERS, kv_heads=KV_HEADS, tokens=TOKENS, head_dim=HEAD_DIM,
                    dtype="torch.float16", bytes_per_image=KV_BYTES,
                    blocker_images=self.blocker_images, blocker_shape=[1, KV_HEADS, TOKENS, HEAD_DIM],
                    copy_batch_size=self.copy_batch_size,
                    copy_shape=[self.copy_batch_size, KV_HEADS, TOKENS, HEAD_DIM],
                    copy_bytes=self.copy_bytes, blocker_bytes=self.blocker_bytes,
                    scope="synthetic batched exact-copy demand, not supported batched model generation")


def allocator_upper_bound(batch_size, images=1):
    """Conservative native-allocator fresh-segment budget for these fixed leaves.

    Native allocations below 10 MiB can request a 20 MiB segment. Larger leaves
    are rounded to 2 MiB here. No reuse is assumed in this preflight estimate.
    This is a fixture allocation bound, never a runtime workspace prediction.
    """
    leaf = batch_size * KV_BYTES // (2 * LAYERS)
    segment = max(20 * MIB, math.ceil(leaf / (2 * MIB)) * 2 * MIB)
    return images * 2 * LAYERS * segment


def setup_plan(config, memory, host_available):
    config.validate()
    largest_leaf = config.copy_bytes // (2 * LAYERS)
    # Pinned CachingHostAllocator reserves power-of-two blocks, not logical
    # tensor bytes. These 8193-token leaves sit just above power-of-two sizes.
    logical = config.copy_bytes + config.blocker_bytes
    rounded = pinned_rounded_bytes(config.copy_batch_size) + pinned_rounded_bytes(1, config.blocker_images)
    scratch = 4 * largest_leaf + 256 * MIB
    host_peak = rounded + scratch
    fresh_device = max(allocator_upper_bound(config.copy_batch_size),
                       allocator_upper_bound(1, config.blocker_images))
    require(host_peak <= config.max_host_bytes, "declared host payload/scratch exceeds host budget")
    require(host_available >= host_peak + config.min_host_available_bytes,
            "measured host available bytes cannot cover payload/scratch and host reserve")
    require(memory["free"] >= fresh_device + SAFETY_BYTES,
            "measured driver headroom cannot safely construct the bounded fixture")
    require(memory["allocated"] + max(config.copy_bytes, config.blocker_bytes)
            <= config.max_live_device_bytes, "fixture setup exceeds live-device ceiling")
    return dict(host_peak_bound=host_peak, host_logical_payload_bytes=logical,
                host_pinned_reserved_bound=rounded, host_cpu_scratch_bound=scratch,
                fresh_device_bound=fresh_device, host_available=host_available,
                safety_margin_bytes=SAFETY_BYTES)


def pinned_rounded_bytes(batch_size, images=1):
    leaf = batch_size * KV_BYTES // (2 * LAYERS)
    return (1 << (leaf - 1).bit_length()) * 2 * LAYERS * images


def pressure_plan(config, memory):
    """Plan once from actual warmed, blocker-resident memory; never OOM-search."""
    config.validate()
    target = config.copy_bytes + SAFETY_BYTES - config.target_shortfall_bytes
    require(target > SAFETY_BYTES, "planned pressure crosses the physical safety reserve")
    available = memory["free"] - target
    require(available > 0, "insufficient headroom for a controlled held-ballast experiment")
    ballast = available // (2 * MIB) * (2 * MIB)
    require(0 < ballast <= config.max_ballast_bytes, "required ballast exceeds declared bound")
    before_live = memory["allocated"] + ballast
    after_live = before_live - config.blocker_bytes + config.copy_bytes
    require(max(before_live, after_live) <= config.max_live_device_bytes,
            "before/after-copy live allocation would exceed the declared ceiling")
    require(memory["free"] - ballast >= SAFETY_BYTES,
            "ballast would cross the unchanged physical safety reserve")
    return dict(ballast_bytes=ballast, target_free_bytes=target,
                expected_free_bytes=memory["free"] - ballast,
                before_live_bound=before_live, after_live_bound=after_live,
                required_bytes=config.copy_bytes, safety_margin_bytes=SAFETY_BYTES,
                threshold_bytes=config.copy_bytes + SAFETY_BYTES,
                ballast_chunk_bytes=config.ballast_chunk_bytes)


def pressure_ready(config, snapshot):
    threshold = config.copy_bytes + SAFETY_BYTES
    free = snapshot["free"]
    require(abs(free - (threshold - config.target_shortfall_bytes)) <= config.tolerance_bytes,
            "actual ballast headroom missed the declared target; do not retune or retry")
    require(SAFETY_BYTES < free < threshold, "not safely below the exact-copy admission threshold")
    require(snapshot["allocated"] <= config.max_live_device_bytes, "live-device ceiling crossed")


def overlap_bytes(old, new):
    """Union-range intersection, without double-counting aliases."""
    def merged(rows):
        result = []
        for row in sorted(rows, key=lambda r: r["address"]):
            start, end = int(row["address"]), int(row["address"]) + int(row["bytes"])
            require(start >= 0 and end > start, "invalid allocator range")
            if result and start <= result[-1][1]:
                result[-1][1] = max(result[-1][1], end)
            else:
                result.append([start, end])
        return result
    a, b = merged(old), merged(new)
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def reuse_evidence(old_ranges, new_ranges, before, during, after):
    reused = overlap_bytes(old_ranges, new_ranges)
    allocations = (None if before.get("num_device_alloc") is None or during.get("num_device_alloc") is None
                   else during["num_device_alloc"] - before["num_device_alloc"])
    releases = (None if before.get("num_device_free") is None or during.get("num_device_free") is None
                else during["num_device_free"] - before["num_device_free"])
    stable = before["reserved"] == during["reserved"] and before["free"] == during["free"]
    return dict(overlap_bytes=reused, old_ranges=old_ranges, new_ranges=new_ranges,
                device_alloc_calls_delta=allocations, device_free_calls_delta=releases,
                reserved_and_driver_free_unchanged=stable,
                live_bytes_returned=before["allocated"] == after["allocated"],
                observed=reused > 0 and allocations == 0 and releases == 0 and stable,
                scope="allocator-only; before pressure empty_cache; not actual admission")


def pattern_tensor(torch, shape, leaf, seed):
    count = math.prod(shape)
    value = torch.arange(count, dtype=torch.int32, device="cpu")
    value.remainder_(251).add_((seed * 31 + leaf * 17) % 251).remainder_(251)
    return value.to(torch.float16).sub_(125).reshape(shape)


def _legacy(data):
    if isinstance(data, (tuple, list)):
        return data
    from djinn.server.host_swap_pool_v2 import _dynamic_cache_to_legacy
    return _dynamic_cache_to_legacy(data)


def tensor_ranges(data):
    return [dict(address=int(t.data_ptr()), bytes=t.numel() * t.element_size(),
                 shape=list(t.shape), dtype=str(t.dtype))
            for pair in _legacy(data) for t in pair]


def check_contents(torch, data, *, batch, seed, location):
    expected_shape = [batch, KV_HEADS, TOKENS, HEAD_DIM]
    pairs = _legacy(data)
    require(len(pairs) == LAYERS and all(len(pair) == 2 for pair in pairs), "KV layer/pair geometry changed")
    rows = []
    for leaf, tensor in enumerate(t for pair in pairs for t in pair):
        actual = tensor.detach().to(device="cpu")
        expected = pattern_tensor(torch, expected_shape, leaf, seed)
        row = dict(leaf=leaf, shape=list(tensor.shape), dtype=str(tensor.dtype),
                   device=str(tensor.device), pinned=bool(tensor.is_pinned()),
                   numel=tensor.numel(), bytes=tensor.numel() * tensor.element_size(),
                   exact=bool(torch.equal(actual, expected)),
                   actual_sha256=hashlib.sha256(memoryview(actual.contiguous().numpy())).hexdigest(),
                   expected_sha256=hashlib.sha256(memoryview(expected.numpy())).hexdigest())
        rows.append(row)
        require(row["shape"] == expected_shape and row["dtype"] == "torch.float16" and row["exact"],
                "full KV content/shape mismatch at " + str(leaf))
        require((location == "host" and tensor.device.type == "cpu" and row["pinned"])
                or (location == "device" and tensor.device.type == "cuda"), "KV is on the wrong tier")
        del actual, expected
    return dict(location=location, batch=batch, seed=seed, pattern=PATTERN,
                leaves=rows, bytes=sum(row["bytes"] for row in rows), exact=True)


class AccountingFacade:
    def __init__(self):
        self.registrations = []

    def register_host_pool(self, name, capacity):
        self.registrations.append(dict(name=name, capacity=int(capacity)))


@contextmanager
def runtime_fixture(config, copy_calls):
    """Scoped accounting-only seam; do not enter in a real server process."""
    import djinn.backend.runtime.unified_vmu as vmu
    import djinn.server.host_swap_pool_v2 as pools
    import djinn.server.gpu_reservation as reservations
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
    require(not vmu._global_vmus and pools._global_swap_pool is None and reservations._controller is None,
            "fixture requires fresh standalone VMU/pool/controller state")
    facade = AccountingFacade()
    with ExitStack() as scope:
        scope.enter_context(patch.object(vmu, "get_vmu", lambda *args, **kwargs: facade))
        pool = pools.HostSwapPool(pool_size_gb=config.max_host_bytes / GIB)
        controller = reservations.GpuReservationController()
        require(controller.safety_margin_bytes == SAFETY_BYTES, "default 2.5 GiB safety margin was overridden")
        require(all(v == 768 * MIB for v in controller.stats()["workspace_highwater_bytes"].values()),
                "default forward workspace was overridden")
        original_copy = pool.restore_and_copy
        def observed_copy(*args, **kwargs):
            record = dict(session_id=args[0], began_ns=time.monotonic_ns(), completed=False)
            copy_calls.append(record)
            result = original_copy(*args, **kwargs)
            record.update(completed=result is not None, ended_ns=time.monotonic_ns())
            return result
        scope.enter_context(patch.object(pool, "restore_and_copy", observed_copy))
        scope.enter_context(patch.object(pools, "_global_swap_pool", pool))
        scope.enter_context(patch.object(reservations, "_controller", controller))
        yield KVSessionManager(), pool, controller, facade


def host_available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ProbeRefused("MemAvailable is unavailable")


def snapshot_now(torch, manager, pool, controller, ballast):
    """Caller holds the GPU guard; synchronize before scalar-only observations."""
    torch.cuda.synchronize(0)
    free, total = torch.cuda.mem_get_info(0)
    stats = torch.cuda.memory_stats(0)
    sessions = {}
    for sid, session in manager._sessions.items():
        rows = _legacy(session.kv_cache) if session.kv_cache is not None else None
        sessions[sid] = dict(cache_len=int(rows[0][0].shape[-2]) if rows else None,
                             resident=session.kv_cache is not None, is_swapped=session.is_swapped,
                             logical_bytes=session.bytes_used,
                             resident_bytes=sum(t.numel() * t.element_size() for pair in rows for t in pair)
                             if rows else 0)
    return dict(allocated=int(torch.cuda.memory_allocated(0)), reserved=int(torch.cuda.memory_reserved(0)),
                free=int(free), total=int(total), peak_allocated=int(torch.cuda.max_memory_allocated(0)),
                peak_reserved=int(torch.cuda.max_memory_reserved(0)),
                num_device_alloc=stats.get("num_device_alloc"), num_device_free=stats.get("num_device_free"),
                inactive_split_bytes=stats.get("inactive_split_bytes.all.current"),
                sessions=sessions, host_mappings={sid: pool.get_swapped_size_bytes(sid)
                                                 for sid in pool.swapped_sessions},
                pool=pool.get_stats(), controller=controller.stats(),
                host=dict(torch.cuda.memory.host_memory_stats()),
                host_available_bytes=host_available_bytes(),
                held_ballast_bytes=sum(t.numel() * t.element_size() for t in ballast))


async def run_probe(config, emit=lambda event, **values: None):
    """Execute once in the externally monitored GPU child; no retries/retuning."""
    config.validate()
    import torch
    from djinn.server.gpu_serialization import gpu_execution_guard
    from djinn.server.gpu_reservation import GpuReservationRejected
    require(not torch.cuda.is_initialized(), "probe must begin before this child's CUDA context")
    require(os.environ.get("DJINN_SERIALIZE_GPU_EXECUTION", "1") not in ("0", "false", "False"),
            "the existing GPU execution guard must remain enabled")
    for key in ("DJINN_HBM_SAFETY_MARGIN_BYTES", "DJINN_DEFAULT_FORWARD_WORKSPACE_BYTES"):
        require(key not in os.environ, "diagnostic refuses policy overrides: " + key)
    torch.set_num_threads(1)
    emit("cuda_context_begin")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "exactly one visible GPU is required")
    require(torch.cuda.get_allocator_backend() == "native", "only the pinned native caching allocator is scoped")
    require(callable(getattr(torch.cuda.memory, "host_memory_stats", None)),
            "pinned host allocator observations are required")
    report = dict(schema="r9v-pressure-probe/1", configuration=asdict(config), geometry=config.geometry(),
                  fixture_seam=FIXTURE_SEAM, snapshots={}, attempts=[], content_checks=[], copy_calls=[],
                  qualified=False, failure=None, cleanup_errors=[],
                  scope="model-free allocation/copy/placement/admission diagnostic; no serving/capacity/speedup claim")
    ballast, reuse = [], []
    with runtime_fixture(config, report["copy_calls"]) as (manager, pool, controller, facade):
        report["policy_before"] = controller.stats()

        async def snap(tag):
            async with gpu_execution_guard(phase="r9v_observation"):
                value = snapshot_now(torch, manager, pool, controller, ballast)
            report["snapshots"][tag] = value
            emit("snapshot", tag=tag, allocated=value["allocated"], reserved=value["reserved"], free=value["free"])
            require(value["allocated"] <= config.max_live_device_bytes, "observed live-device ceiling crossed")
            require(value["host"].get("reserved_bytes.current", config.max_host_bytes + 1) <= config.max_host_bytes,
                    "observed pinned host reservation exceeds declared host ceiling")
            require(value["host"].get("reserved_bytes.peak", config.max_host_bytes + 1) <= config.max_host_bytes,
                    "observed pinned host reservation peak exceeds declared host ceiling")
            require(value["host_available_bytes"] >= config.min_host_available_bytes,
                    "observed host available bytes crossed the declared reserve")
            return value

        async def create(sid, batch, seed):
            async with gpu_execution_guard(phase="r9v_fixture_create"):
                pairs = []
                try:
                    for layer in range(LAYERS):
                        pair = []
                        for which in range(2):
                            cpu = pattern_tensor(torch, [batch, KV_HEADS, TOKENS, HEAD_DIM], 2 * layer + which, seed)
                            tensor = torch.empty(cpu.shape, dtype=torch.float16, device="cuda:0")
                            tensor.copy_(cpu)
                            pair.append(tensor)
                            del tensor, cpu
                        pairs.append(tuple(pair))
                    await manager.get_or_create(sid, 0, initial_kv=tuple(pairs))
                finally:
                    pairs.clear()
                torch.cuda.synchronize(0)

        async def content(sid, batch, seed, location):
            async with gpu_execution_guard(phase="r9v_integrity"):
                torch.cuda.synchronize(0)
                data = pool.get_swapped_data(sid) if location == "host" else manager._sessions[sid].kv_cache
                result = check_contents(torch, data, batch=batch, seed=seed, location=location)
                del data
            report["content_checks"].append(dict(session_id=sid, **result))
            emit("full_content_verified", session_id=sid, location=location, bytes=result["bytes"])

        async def attempt(label, expect_success):
            before = await snap(label + "_before")
            calls = len(report["copy_calls"])
            row = dict(label=label, phase="restore", required_bytes=config.copy_bytes,
                       safety_margin_bytes=controller.safety_margin_bytes,
                       before_snapshot=label + "_before", after_snapshot=label + "_after")
            report["attempts"].append(row)
            emit("restore_attempt_begin", label=label, required_bytes=config.copy_bytes)
            try:
                restored = await manager.restore_kv_from_host("r9v-copy")
                row.update(status="admitted", restored_bytes=restored)
                require(restored == config.copy_bytes, "actual copied bytes differ from exact demand")
            except GpuReservationRejected as rejection:
                row.update(status="rejected", rejection=rejection.response())
            row["copy_calls_delta"] = len(report["copy_calls"]) - calls
            after = await snap(label + "_after")
            row["reclaim_attempts_delta"] = (after["controller"]["cache_reclaim_attempts"]
                                               - before["controller"]["cache_reclaim_attempts"])
            emit("restore_attempt_end", label=label, status=row["status"], copy_calls_delta=row["copy_calls_delta"])
            require(row["status"] == ("admitted" if expect_success else "rejected"), "unexpected admission outcome")
            require(row["copy_calls_delta"] == int(expect_success), "copy did not follow the actual admission boundary")
            return row

        try:
            # Warm streams/context and remove only setup cache before observing pressure.
            async with gpu_execution_guard(phase="r9v_warmup"):
                warm = torch.ones(1024, dtype=torch.uint8, device="cuda:0")
                torch.cuda.synchronize(0)
                del warm
                torch.cuda.empty_cache()
            baseline = await snap("startup_clean")
            report["setup_plan"] = setup_plan(config, baseline, host_available_bytes())
            report["environment"] = dict(torch=torch.__version__, allocator=torch.cuda.get_allocator_backend(),
                                          device=torch.cuda.get_device_name(0), total=baseline["total"])
            emit("fixture_create_begin", **config.geometry())
            await create("r9v-copy", config.copy_batch_size, 100)
            require(await manager.evict_kv_to_host("r9v-copy") == config.copy_bytes, "copy source did not park")
            await content("r9v-copy", config.copy_batch_size, 100, "host")
            async with gpu_execution_guard(phase="r9v_setup_cache_release"):
                gc.collect()
                torch.cuda.synchronize(0)
                torch.cuda.empty_cache()
            old_ranges = []
            for index in range(config.blocker_images):
                sid = "r9v-blocker-" + str(index)
                await create(sid, 1, index)
                old_ranges.extend(tensor_ranges(manager._sessions[sid].kv_cache))
            resident = await snap("blockers_resident")
            report["pressure_plan"] = pressure_plan(config, resident)
            emit("ballast_begin", **report["pressure_plan"])
            remaining = report["pressure_plan"]["ballast_bytes"]
            async with gpu_execution_guard(phase="r9v_ballast"):
                while remaining:
                    size = min(remaining, config.ballast_chunk_bytes)
                    free, _ = torch.cuda.mem_get_info(0)
                    require(free - size >= SAFETY_BYTES, "measured ballast allocation would cross safety reserve")
                    tensor = torch.empty(size, dtype=torch.uint8, device="cuda:0")
                    tensor[0] = 37
                    tensor[-1] = 73
                    ballast.append(tensor)
                    del tensor
                    remaining -= size
                torch.cuda.synchronize(0)
            pressure_ready(config, await snap("pressure_ready"))
            await attempt("before_release", False)
            pressure_ready(config, report["snapshots"]["before_release_after"])
            await content("r9v-copy", config.copy_batch_size, 100, "host")
            emit("blocker_release_begin")
            for index in range(config.blocker_images):
                sid = "r9v-blocker-" + str(index)
                require(await manager.evict_kv_to_host(sid) == KV_BYTES, "blocker park did not release expected logical bytes")
                await content(sid, 1, index, "host")
            gc.collect()
            parked = await snap("blockers_parked")
            report["live_release_bytes"] = resident["allocated"] + report["pressure_plan"]["ballast_bytes"] - parked["allocated"]
            require(report["live_release_bytes"] == config.blocker_bytes, "live allocation did not drop by exact blocker KV bytes")
            require(parked["free"] < config.copy_bytes + SAFETY_BYTES,
                    "driver free already crosses threshold; this run cannot isolate controller reclaim")
            emit("blocker_release_complete", live_release_bytes=report["live_release_bytes"])

            # Independent same-shape allocation experiment, with its own conservative
            # fresh-allocation safety check. No model and no controller reservation.
            # One image is sufficient for a discriminating pointer witness and
            # keeps its worst-case fresh-allocation fallback bounded even when
            # the pressure setup contains several independently released images.
            fresh = allocator_upper_bound(1)
            if parked["free"] >= fresh + SAFETY_BYTES:
                before = await snap("allocator_reuse_before")
                new_ranges = []
                async with gpu_execution_guard(phase="r9v_allocator_only"):
                    try:
                        for _ in range(2 * LAYERS):
                            reuse.append(torch.empty([1, KV_HEADS, TOKENS, HEAD_DIM], dtype=torch.float16, device="cuda:0"))
                        new_ranges = [dict(address=int(t.data_ptr()), bytes=t.numel() * t.element_size(),
                                           shape=list(t.shape), dtype=str(t.dtype)) for t in reuse]
                        during = snapshot_now(torch, manager, pool, controller, ballast)
                        report["snapshots"]["allocator_reuse_during"] = during
                    finally:
                        reuse.clear()
                after = await snap("allocator_reuse_after")
                report["allocator_reuse"] = dict(before_snapshot="allocator_reuse_before",
                    during_snapshot="allocator_reuse_during", after_snapshot="allocator_reuse_after",
                    requested_bytes=KV_BYTES, requested_images=1,
                    **reuse_evidence(old_ranges, new_ranges, before, during, after))
                pressure_ready(config, after)
            else:
                report["allocator_reuse"] = dict(observed=False, skipped="fresh fallback exceeds safety reserve",
                                                 old_ranges=old_ranges, scope="allocator-only; not admission")
            await attempt("after_release", True)
            await content("r9v-copy", config.copy_batch_size, 100, "device")
            require(await manager.close_session("r9v-copy") == config.copy_bytes, "copy session close byte mismatch")
            await snap("copy_closed")
            # Restore every parked blocker through the real path, check every element,
            # then close it. This is integrity/cleanup, not another pressure outcome.
            for index in range(config.blocker_images):
                sid = "r9v-blocker-" + str(index)
                require(await manager.restore_kv_from_host(sid) == KV_BYTES, "blocker restore byte mismatch")
                await content(sid, 1, index, "device")
                require(await manager.close_session(sid) == KV_BYTES, "blocker close byte mismatch")
            report["qualified"] = True
        except Exception as exc:
            report["failure"] = dict(type=type(exc).__name__, message=str(exc))
            emit("probe_failed", **report["failure"])
        finally:
            emit("cleanup_begin")
            reuse.clear()
            for sid in list(manager._sessions):
                try:
                    await manager.close_session(sid)
                except Exception as exc:
                    report["cleanup_errors"].append(repr(exc))
            try:
                await snap("sessions_closed")
                async with gpu_execution_guard(phase="r9v_ballast_release"):
                    ballast.clear()
                    gc.collect()
                    torch.cuda.synchronize(0)
                await snap("ballast_released")
                async with gpu_execution_guard(phase="r9v_final_cache_release"):
                    torch.cuda.empty_cache()
                final = await snap("final_cache_released")
                report["cleanup"] = dict(sessions_empty=not final["sessions"], host_mappings_empty=not final["host_mappings"],
                                         ballast_empty=not ballast, active_reservations=controller.stats()["active"],
                                         interpreter_exit_observed_here=False)
            except Exception as exc:
                report["cleanup_errors"].append(repr(exc))
            report["policy_after"] = controller.stats()
            report["accounting_facade"] = facade.registrations
            policy_unchanged = (report["policy_before"]["workspace_highwater_bytes"] == report["policy_after"]["workspace_highwater_bytes"]
                                and report["policy_before"]["safety_margin_bytes"] == report["policy_after"]["safety_margin_bytes"])
            report["policy_unchanged"] = policy_unchanged
            report["qualified"] = bool(report["qualified"] and not report["cleanup_errors"] and policy_unchanged
                                        and all(report.get("cleanup", {}).get(k) for k in ("sessions_empty", "host_mappings_empty", "ballast_empty"))
                                        and report.get("cleanup", {}).get("active_reservations") == 0)
            emit("cleanup_complete", qualified=report["qualified"], cleanup_errors=report["cleanup_errors"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    for name, value in asdict(ProbeConfig()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    args = parser.parse_args(argv)
    config = ProbeConfig(**{key: getattr(args, key) for key in asdict(ProbeConfig())}).validate()
    if not args.execute:
        print(json.dumps(dict(execute=False, configuration=asdict(config), geometry=config.geometry(),
                              fixture_seam=FIXTURE_SEAM), indent=2))
        return 0
    require("DJINN_MONITOR_ANCHOR_NS" in os.environ and "DJINN_MONITOR_EVENT_LOG" in os.environ,
            "GPU execution requires the parent's existing external monitor")
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))
    from OSDI_Evaluation.resubmission_fleet.quick_pilot.monitor import emit_child_event
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "events.jsonl").open("x") as stream:
        def emit(event, **values):
            record = dict(event=event, monotonic_ns=time.monotonic_ns(), **values)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            emit_child_event(event, **values)
        emit("worker_body_begin", kind="r9v_pressure")
        try:
            report = asyncio.run(run_probe(config, emit))
        except Exception as exc:
            emit("worker_body_failed", error=repr(exc))
            report = dict(schema="r9v-pressure-probe/1", configuration=asdict(config),
                          geometry=config.geometry(), qualified=False, failure=repr(exc))
        with (args.output / "result.json").open("x") as stream_result:
            json.dump(report, stream_result, indent=2, allow_nan=False)
            stream_result.write("\n")
        emit("worker_body_complete", qualified=report["qualified"])
    # No capture member is changed after this point. The external monitor owns
    # the final child exit observation; its journal is outside this acquisition.
    from OSDI_Evaluation.resubmission_fleet.fleet_common import seal
    seal(args.output)
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
