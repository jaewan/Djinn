#!/usr/bin/env python3
"""R2 residency opportunity census frozen by protocol v1/v1.1.

The metadata pass deliberately does not import Djinn or run a model. It records the
whole frozen frame, computes Q1, chooses the physical subset using v1.1, and leaves
Q2/Q3 unknown for the later active-set pass.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

A40_MIB = 46_068
Q1_FRACTION = 0.25
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".ckpt")


def unique_tensor_bytes(tensors: list[Any]) -> int:
    """Count each physical storage once; views and duplicate names do not inflate."""
    seen: set[tuple[str, int, int]] = set()
    total = 0
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (str(tensor.device), int(storage.data_ptr()), int(storage.nbytes()))
        if key not in seen:
            seen.add(key)
            total += int(storage.nbytes())
    return total


def q2_packing(total_bytes: int, active_bytes: int, hbm_bytes: int) -> dict[str, Any]:
    if total_bytes <= 0 or active_bytes <= 0:
        return {"passes": False, "reason": "non_positive_bytes"}
    whole = hbm_bytes // total_bytes
    active = hbm_bytes // active_bytes
    return {
        "total_to_active_ratio": active_bytes / total_bytes,
        "whole_model_packing_floor": whole,
        "active_set_packing_floor": active,
        "packing_gain_instances": active - whole,
        "passes": active_bytes <= 0.75 * total_bytes and active >= whole + 1,
    }


def metadata_consistent(reported_bytes: int | None, files: list[dict[str, Any]]) -> bool | None:
    """A one-file checkpoint must agree with its repository size.

    Multi-format repositories legitimately contain duplicate encodings, so their
    raw sum is not an immutable-artifact total and is left unknown.
    """
    files = [f for f in files if f.get("size") is not None]
    if reported_bytes is None or len(files) != 1:
        return None
    size = int(files[0]["size"])
    tolerance = max(4096, int(size * 0.01))
    return abs(int(reported_bytes) - size) <= tolerance


def hf_metadata(entry: dict[str, Any], api: Any) -> dict[str, Any]:
    info = api.model_info(entry["id"], revision=entry["revision"], files_metadata=True)
    files = [
        {"path": s.rfilename, "size": getattr(s, "size", None)}
        for s in info.siblings
        if s.rfilename.endswith(WEIGHT_SUFFIXES)
    ]
    st = getattr(info, "safetensors", None)
    elements = int(st.total) if st is not None and getattr(st, "total", None) else None
    if elements is not None:
        fp16 = 2 * elements
        basis = "huggingface_safetensors_parameter_elements"
    else:
        preferred = [f for f in files if f["path"] in ("model.safetensors", "pytorch_model.bin")]
        if not preferred and len(files) == 1:
            preferred = files
        selected = preferred[0] if preferred else None
        # These pinned checkpoints are fp32; container overhead makes this a
        # conservative approximation, explicitly labelled rather than exact.
        fp16 = int(selected["size"] // 2) if selected and selected.get("size") else None
        basis = "half_single_fp32_checkpoint_file_approximation" if fp16 else "unavailable"
    return {
        "resolved_revision": info.sha,
        "weight_files": files,
        "safetensors_parameter_elements": elements,
        "estimated_fp16_immutable_bytes": fp16,
        "estimate_basis": basis,
        "metadata_consistency": metadata_consistent(fp16 * 2 if fp16 else None, files),
    }


def torchvision_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    import torch
    import torchvision.models as models

    task_modules = {
        "maskrcnn_resnet50_fpn_v2": models.detection,
        "swin3d_b": models.video,
        "raft_large": models.optical_flow,
    }
    namespace = task_modules.get(entry["constructor"], models)
    constructor = getattr(namespace, entry["constructor"])
    signature = inspect.signature(constructor)
    kwargs = {"weights": None}
    if "weights_backbone" in signature.parameters:
        kwargs["weights_backbone"] = None
    with torch.device("meta"):
        model = constructor(**kwargs)
    params = list(model.parameters())
    buffers = list(model.buffers())
    unique_objects = {id(t): t for t in params + buffers}
    elements = sum(t.numel() for t in unique_objects.values())
    duplicate_names = len(list(model.named_parameters(remove_duplicate=False))) - len(
        list(model.named_parameters(remove_duplicate=True))
    )
    return {
        "resolved_revision": entry["revision"],
        "parameter_and_buffer_elements": elements,
        "estimated_fp16_immutable_bytes": 2 * elements,
        "estimate_basis": "meta_module_unique_parameter_and_buffer_objects",
        "duplicate_parameter_names": duplicate_names,
        "metadata_consistency": None,
    }


def choose_physical_subset(rows: list[dict[str, Any]]) -> list[str]:
    known = [r for r in rows if r.get("estimated_fp16_immutable_bytes")]
    by_domain: dict[str, dict[str, Any]] = {}
    for row in known:
        old = by_domain.get(row["domain"])
        key = (row["estimated_fp16_immutable_bytes"], row["id"])
        if old is None or key > (old["estimated_fp16_immutable_bytes"], old["id"]):
            by_domain[row["domain"]] = row
    reps = sorted(
        by_domain.values(),
        key=lambda r: (-r["estimated_fp16_immutable_bytes"], r["id"]),
    )
    selected = [r["id"] for r in reps[:5]]
    for row in sorted(known, key=lambda r: (r["estimated_fp16_immutable_bytes"], r["id"])):
        if row["id"] not in selected:
            selected.append(row["id"])
            break
    return selected


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    q1 = [r for r in rows if r.get("q1_passes")]
    unavailable = [r for r in rows if r.get("estimated_fp16_immutable_bytes") is None]
    return {
        "entries": len(rows),
        "domains": len({r["domain"] for r in rows}),
        "maintainers": len({r["maintainer"] for r in rows}),
        "max_entries_one_maintainer": max(Counter(r["maintainer"] for r in rows).values()),
        "q1_pass_count": len(q1),
        "q1_ids": [r["id"] for r in q1],
        "metadata_unavailable_count": len(unavailable),
        "physical_subset": choose_physical_subset(rows),
        "population_verdict": "PENDING_ACTIVE_SET_MEASUREMENT",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")

    from huggingface_hub import HfApi
    api = HfApi()
    frame = json.loads(args.frame.read_text())
    rows = []
    for entry in frame["entries"]:
        row = dict(entry)
        try:
            measured = (torchvision_metadata(entry) if entry["source"] == "torchvision"
                        else hf_metadata(entry, api))
            row.update(measured)
            row["error"] = None
        except Exception as exc:  # retained as typed unavailability
            row.update({
                "estimated_fp16_immutable_bytes": None,
                "estimate_basis": "unavailable",
                "error": {"type": type(exc).__name__, "message": str(exc)},
            })
        size = row.get("estimated_fp16_immutable_bytes")
        row["a40_fraction"] = size / (A40_MIB * 1024 * 1024) if size else None
        row["whole_model_packing_floor"] = math.floor(A40_MIB * 1024 * 1024 / size) if size else None
        row["q1_passes"] = bool(size and size >= Q1_FRACTION * A40_MIB * 1024 * 1024)
        row["q2"] = "UNKNOWN_UNTIL_ACTIVE_TRACE"
        row["q3"] = "UNKNOWN_UNTIL_ACTIVE_TRACE"
        rows.append(row)

    report = {
        "schema": "djinn-r2-residency-census/v1",
        "protocol": "experiments/asplos_r2_residency_population_protocol_v1.md",
        "protocol_amendment": "experiments/asplos_r2_residency_population_protocol_v1_1.md",
        "frame": str(args.frame),
        "a40_mib": A40_MIB,
        "q1_fraction": Q1_FRACTION,
        "rows": rows,
        "summary": summarize(rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
