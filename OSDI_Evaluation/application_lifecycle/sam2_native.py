#!/usr/bin/env python3
"""Measure one native SAM 2 video-predictor lifecycle.

Run latency and storage diagnostics as separate processes.  This program does not
claim that its command-line annotations are a recorded human interaction trace.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sam2-repo", type=Path, required=True)
    p.add_argument("--model-config", required=True,
                   help="Hydra config name, e.g. configs/sam2.1/sam2.1_hiera_l.yaml")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--video", type=Path, required=True,
                   help="JPEG-frame directory or video accepted by this SAM 2 checkout")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("latency", "diagnostic"), required=True,
                   help="Use separate processes/output files for the two modes")
    p.add_argument("--device", default="cuda")
    p.add_argument("--offload-state", action="store_true")
    p.add_argument("--phase-park", action="store_true",
                   help="Experimental native full CUDA-state park/restore between passes")
    p.add_argument("--drop-idle-cache", action="store_true",
                   help="Native alternative: discard recomputable last-frame feature cache at idle")
    p.add_argument("--synchronize-offload-consolidation", action="store_true",
                   help="Corrected native control: complete D2H before CPU mask consolidation")
    p.add_argument("--initial-frame", type=int, default=0)
    p.add_argument("--initial-point", nargs=3, action="append", metavar=("X", "Y", "LABEL"),
                   default=None, help="Repeatable; default is documented bedroom point 210 350 1")
    p.add_argument("--correction-frame", type=int, required=True)
    p.add_argument("--correction-point", nargs=3, action="append", metavar=("X", "Y", "LABEL"),
                   required=True)
    p.add_argument("--frame-count", type=int, default=16,
                   help="Maximum yielded frames in each propagation pass")
    p.add_argument("--object-id", type=int, default=1)
    p.add_argument("--vos-optimized", action="store_true")
    return p.parse_args()


def points(raw: list[list[str]]) -> tuple[list[list[float]], list[int]]:
    return [[float(x), float(y)] for x, y, _ in raw], [int(label) for _, _, label in raw]


def sync(torch: Any, device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def timed(torch: Any, device: str, label: str, fn: Any) -> tuple[Any, dict[str, Any]]:
    sync(torch, device)
    start = time.perf_counter_ns()
    value = fn()
    sync(torch, device)
    return value, {"label": label, "completed_ms": (time.perf_counter_ns() - start) / 1e6}


def storage_key(t: Any) -> tuple[str, int, int]:
    s = t.untyped_storage()
    return str(t.device), int(s.data_ptr()), int(s.nbytes())


def walk_tensors(root: Any) -> Iterable[tuple[tuple[str, ...], Any]]:
    """Walk ordinary containers/objects while preventing container cycles."""
    import torch
    seen: set[int] = set()
    stack = [((), root)]
    while stack:
        path, value = stack.pop()
        if isinstance(value, torch.Tensor):
            yield path, value
            continue
        ident = id(value)
        if ident in seen:
            continue
        seen.add(ident)
        if isinstance(value, dict):
            stack.extend((path + (str(k),), v) for k, v in reversed(list(value.items())))
        elif isinstance(value, (list, tuple, set)):
            stack.extend((path + (str(i),), v) for i, v in reversed(list(enumerate(value))))


def tensor_inventory(root: Any, excluded: set[tuple[str, int, int]] | None = None) -> dict[str, Any]:
    excluded = excluded or set()
    storages: dict[tuple[str, int, int], dict[str, Any]] = {}
    tensor_count = 0
    logical_bytes = 0
    for path, t in walk_tensors(root):
        tensor_count += 1
        logical_bytes += t.numel() * t.element_size()
        key = storage_key(t)
        if key not in excluded:
            entry = storages.setdefault(key, {"tensor": t, "paths": []})
            entry["paths"].append("/".join(path) or "<root>")
    by_device_dtype: dict[str, int] = defaultdict(int)
    by_device: dict[str, int] = defaultdict(int)
    storage_records = []
    for ordinal, ((device, pointer, nbytes), entry) in enumerate(storages.items()):
        representative = entry["tensor"]
        by_device_dtype[f"{device}/{representative.dtype}"] += nbytes
        by_device[device] += nbytes
        paths = entry["paths"]
        storage_records.append({
            "storage_id": f"storage_{ordinal:05d}", "device": device,
            "data_ptr": pointer, "bytes": nbytes, "dtype": str(representative.dtype),
            "representative_path": paths[0], "top_level_category": paths[0].split("/", 1)[0],
            "paths": paths, "alias_tensor_count": len(paths),
        })
    return {
        "tensor_count_including_aliases": tensor_count,
        "logical_tensor_bytes_including_aliases": logical_bytes,
        "unique_storage_count": len(storages),
        "unique_storage_bytes": sum(k[2] for k in storages),
        "unique_storage_bytes_by_device": dict(sorted(by_device.items())),
        "unique_storage_bytes_by_device_dtype": dict(sorted(by_device_dtype.items())),
        "excluded_shared_storage_count": len(excluded),
        "storages": storage_records,
    }


def model_tensors(model: Any) -> dict[str, dict[str, Any]]:
    return {
        "parameters": dict(model.named_parameters()),
        "buffers": dict(model.named_buffers()),
        # SAM2 also keeps positional encodings / RoPE caches as ordinary
        # attributes, outside registered buffers. Include their backing once.
        "module_attributes": {name: vars(module) for name, module in model.named_modules()},
    }


def boundary(torch: Any, device: str, label: str, model: Any, state: Any | None) -> dict[str, Any]:
    sync(torch, device)
    shared = model_tensors(model)
    shared_keys = {storage_key(t) for _, t in walk_tensors(shared)}
    result = {
        "label": label,
        "shared_model": tensor_inventory(shared),
        "private_state_excluding_shared": tensor_inventory(state, shared_keys) if state is not None else None,
    }
    if str(device).startswith("cuda"):
        result["cuda_allocator"] = {
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "max_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "max_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    return result


def mask_stats(torch: Any, frame_idx: int, object_ids: Any, masks: Any) -> dict[str, Any]:
    # Scalar observations intentionally complete before phase timing stops.
    binary = (masks > 0.0).detach().to("cpu").contiguous()
    digest = hashlib.sha256(binary.numpy().tobytes()).hexdigest()
    return {
        "frame_idx": int(frame_idx),
        "object_ids": [int(x) if isinstance(x, int) else str(x) for x in object_ids],
        "shape": list(masks.shape),
        "positive_pixels": int(binary.sum().item()),
        "binary_mask_sha256": digest,
        "logit_sum": float(masks.float().sum().item()),
    }


def consume_propagation(torch: Any, predictor: Any, state: Any, start: int, count: int) -> list[dict[str, Any]]:
    observations = []
    generator = predictor.propagate_in_video(
        # Upstream uses an inclusive range, so N requested outputs requires N - 1.
        state, start_frame_idx=start, max_frame_num_to_track=count - 1, reverse=False
    )
    try:
        for frame_idx, object_ids, masks in generator:
            observations.append(mask_stats(torch, frame_idx, object_ids, masks))
            del masks
    finally:
        generator.close()
        del generator
    return observations


def add_points_and_observe(torch: Any, predictor: Any, state: Any, frame: int,
                           object_id: int, xy: Any, labels: Any,
                           clear_old_points: bool) -> dict[str, Any]:
    output = predictor.add_new_points_or_box(
        state, frame, object_id, points=xy, labels=labels,
        clear_old_points=clear_old_points, normalize_coords=True
    )
    observation = mask_stats(torch, *output)
    del output
    return observation


def git_revision(repo: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              check=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def main() -> None:
    args = parse_args()
    if args.initial_point is None:
        args.initial_point = [["210", "350", "1"]]
    if args.frame_count <= 0:
        raise SystemExit("--frame-count must be positive")
    repo = args.sam2_repo.resolve()
    if not (repo / "sam2" / "build_sam.py").is_file():
        raise SystemExit(f"not a SAM 2 source checkout: {repo}")
    sys.path.insert(0, str(repo))
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is false")
    result: dict[str, Any] = {
        "schema": "sam2_native_lifecycle_v1",
        "mode": args.mode,
        "movement_timing_scope": "copy, state handoff and reference release; CUDA joined; no forced cyclic GC",
        "annotation_provenance": "explicit CLI inputs; not claimed to be a recorded human trace",
        "config": {
            "sam2_repo": str(repo), "sam2_revision": git_revision(repo),
            "model_config": args.model_config, "checkpoint": str(args.checkpoint.resolve()),
            "video": str(args.video.resolve()), "device": args.device,
            "offload_video_to_cpu": True, "offload_state_to_cpu": args.offload_state,
            "phase_park": args.phase_park,
            "drop_idle_cache": args.drop_idle_cache,
            "synchronize_offload_consolidation": args.synchronize_offload_consolidation,
            "initial_frame": args.initial_frame, "initial_points": args.initial_point,
            "correction_frame": args.correction_frame, "correction_points": args.correction_point,
            "frame_count_per_pass": args.frame_count, "object_id": args.object_id,
            "vos_optimized": args.vos_optimized,
        },
        "environment": {
            "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(args.device) if str(args.device).startswith("cuda") else None,
        },
        "phases": [], "boundaries": [], "outputs": {},
    }

    predictor, phase = timed(torch, args.device, "model_load", lambda: build_sam2_video_predictor(
        args.model_config, str(args.checkpoint), device=args.device, vos_optimized=args.vos_optimized
    ))
    result["phases"].append(phase)
    if args.synchronize_offload_consolidation:
        native_consolidate = type(predictor)._consolidate_temp_output_across_obj

        def synchronized_consolidate(self, inference_state, *positional, **keywords):
            # The pinned native offload path enqueues pred_masks.to(cpu,
            # non_blocking=True), then immediately interpolates/copies on CPU.
            # Finish that stream before the first host read, not after return.
            if inference_state["storage_device"].type == "cpu":
                torch.cuda.current_stream(inference_state["device"]).synchronize()
            return native_consolidate(self, inference_state, *positional, **keywords)

        predictor._consolidate_temp_output_across_obj = types.MethodType(synchronized_consolidate, predictor)
    state = None
    if args.mode == "diagnostic":
        result["boundaries"].append(boundary(torch, args.device, "model_loaded", predictor, None))

    with contextlib.ExitStack() as execution_context:
        execution_context.enter_context(torch.inference_mode())
        if str(args.device).startswith("cuda"):
            execution_context.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
        state, phase = timed(torch, args.device, "session_init", lambda: predictor.init_state(
            str(args.video), offload_video_to_cpu=True, offload_state_to_cpu=args.offload_state
        ))
        result["phases"].append(phase)
        if args.mode == "diagnostic":
            result["boundaries"].append(boundary(torch, args.device, "session_initialized", predictor, state))

        init_xy, init_labels = points(args.initial_point)
        initial_observation, phase = timed(torch, args.device, "initial_annotation", lambda: add_points_and_observe(
            torch, predictor, state, args.initial_frame, args.object_id, init_xy, init_labels, True
        ))
        result["phases"].append(phase)
        result["outputs"]["initial_annotation"] = initial_observation
        if args.mode == "diagnostic":
            result["boundaries"].append(boundary(torch, args.device, "initial_annotation_added", predictor, state))

        first, phase = timed(torch, args.device, "first_propagation", lambda: consume_propagation(
            torch, predictor, state, args.initial_frame, args.frame_count
        ))
        result["phases"].append(phase)
        result["outputs"]["first_propagation"] = first
        if args.mode == "diagnostic":
            result["boundaries"].append(boundary(torch, args.device, "first_propagation_complete", predictor, state))

        if args.drop_idle_cache:
            _, phase = timed(torch, args.device, "idle_drop_cache", lambda: state["cached_features"].clear())
            result["phases"].append(phase)
            if args.mode == "diagnostic":
                result["boundaries"].append(boundary(torch, args.device, "idle_cache_dropped", predictor, state))

        if args.phase_park:
            from phase_parking import park_cuda_state, restore_cuda_state
            def park_and_handoff():
                nonlocal state
                parked = park_cuda_state(state)
                state = parked.state
                return parked

            receipt, phase = timed(torch, args.device, "idle_park", park_and_handoff)
            result["phases"].append(phase)
            result["movement"] = {
                "bytes_each_direction": receipt.moved_storage_bytes,
                "unique_storages": receipt.moved_storage_count,
                "tensor_objects": receipt.moved_tensor_count,
                "policy": "all private CUDA backing, original CPU placement preserved",
            }
            if args.mode == "diagnostic":
                result["boundaries"].append(boundary(torch, args.device, "idle_parked", predictor, state))
            def restore_and_handoff():
                nonlocal state, receipt
                state = restore_cuda_state(receipt)
                del receipt

            _, phase = timed(torch, args.device, "resume_restore", restore_and_handoff)
            result["phases"].append(phase)
            if args.mode == "diagnostic":
                result["boundaries"].append(boundary(torch, args.device, "resume_restored", predictor, state))

        correction_xy, correction_labels = points(args.correction_point)
        correction_observation, phase = timed(torch, args.device, "correction_annotation", lambda: add_points_and_observe(
            torch, predictor, state, args.correction_frame, args.object_id,
            correction_xy, correction_labels, True
        ))
        result["phases"].append(phase)
        result["outputs"]["correction_annotation"] = correction_observation
        if args.mode == "diagnostic":
            result["boundaries"].append(boundary(torch, args.device, "correction_added", predictor, state))

        second, phase = timed(torch, args.device, "second_propagation", lambda: consume_propagation(
            torch, predictor, state, args.correction_frame, args.frame_count
        ))
        result["phases"].append(phase)
        result["outputs"]["second_propagation"] = second
        if args.mode == "diagnostic":
            result["boundaries"].append(boundary(torch, args.device, "second_propagation_complete", predictor, state))

        _, phase = timed(torch, args.device, "session_reset", lambda: predictor.reset_state(state))
        result["phases"].append(phase)
        if args.mode == "diagnostic":
            result["boundaries"].append(boundary(torch, args.device, "session_reset", predictor, state))

    sync(torch, args.device)
    close_start = time.perf_counter_ns()
    del state
    gc.collect()
    sync(torch, args.device)
    result["phases"].append({"label": "session_close", "completed_ms": (time.perf_counter_ns() - close_start) / 1e6})
    if str(args.device).startswith("cuda"):
        result["post_session_close_cuda_allocator"] = {
            "allocated_bytes": torch.cuda.memory_allocated(args.device),
            "reserved_bytes": torch.cuda.memory_reserved(args.device),
        }
    cleanup_start = time.perf_counter_ns()
    del predictor
    gc.collect()
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    sync(torch, args.device)
    result["phases"].append({"label": "final_model_process_cleanup", "completed_ms": (time.perf_counter_ns() - cleanup_start) / 1e6})
    if str(args.device).startswith("cuda"):
        result["post_close_cuda_allocator"] = {
            "allocated_bytes": torch.cuda.memory_allocated(args.device),
            "reserved_bytes": torch.cuda.memory_reserved(args.device),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
