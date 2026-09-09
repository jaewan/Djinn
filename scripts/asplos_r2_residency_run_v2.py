#!/usr/bin/env python3
"""Run one frozen-frame entry for the R2 residency v2 screen."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from scripts.asplos_r2_residency_active_validation import (
    A40_MIB,
    FRAME_MODELS,
    ActiveStorageTrace,
    all_unique_tensors,
    load_diffusion,
    load_torchvision,
    load_transformer,
    transformer_cases,
    unique_bytes,
)
from scripts.asplos_r2_residency_phase_v2 import (
    evaluate_frontier,
    public_phase_frontier,
    storage_key,
)

ROOT = Path(__file__).resolve().parents[1]
FRAME_PATH = ROOT / "experiments/asplos_r2_residency_population_frame_v1.json"
SEEDS = (2026081901, 2026081902, 2026081903)
H_BYTES = A40_MIB * 1024 * 1024


@dataclass
class Invocation:
    name: str
    invoke: Callable[[], object]
    compile_target: Callable[..., object] | None = None
    compile_args: tuple[Any, ...] = ()
    compile_kwargs: dict[str, Any] | None = None


def _nonzero_tensor(tensor: torch.Tensor, seed: int) -> torch.Tensor:
    if tensor.numel() == 0 or torch.count_nonzero(tensor).item() != 0:
        return tensor
    if tensor.is_floating_point():
        generator = torch.Generator(device="cpu").manual_seed(seed)
        value = torch.randn(tensor.shape, generator=generator, dtype=torch.float32)
        return value.to(device=tensor.device, dtype=tensor.dtype)
    return torch.ones_like(tensor)


def transformer_invocations(model_id: str, model: torch.nn.Module) -> list[Invocation]:
    result = []
    for (name, args), seed in zip(transformer_cases(model_id, model), SEEDS, strict=True):
        args = {key: _nonzero_tensor(value, seed + i) for i, (key, value) in enumerate(args.items())}
        result.append(Invocation(
            name=name,
            invoke=lambda args=args: model(**args),
            compile_target=model,
            compile_kwargs=args,
        ))
    return result


def _random(shape: tuple[int, ...], seed: int, *, dtype=torch.float32) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand(shape, generator=generator, dtype=dtype).to("cuda:0")


def torchvision_invocations(model_id: str, model: torch.nn.Module) -> list[Invocation]:
    result = []
    for seed, n in zip(SEEDS, (1, 2, 4), strict=True):
        if "maskrcnn" in model_id:
            size = {1: 320, 2: 480, 4: 640}[n]
            args = ([_random((3, size, size), seed)],)
            name = f"image_{size}"
        elif "swin3d" in model_id:
            frames = {1: 4, 2: 8, 4: 16}[n]
            args = (_random((1, 3, frames, 112, 112), seed),)
            name = f"frames_{frames}"
        elif "raft" in model_id:
            size = {1: 128, 2: 256, 4: 384}[n]
            args = (_random((1, 3, size, size), seed), _random((1, 3, size, size), seed + 1))
            name = f"image_{size}"
        else:
            args = (_random((n, 3, 224, 224), seed),)
            name = f"batch_{n}"
        kwargs = {"num_flow_updates": 2} if "raft" in model_id else {}
        result.append(Invocation(
            name=name,
            invoke=lambda args=args, kwargs=kwargs: model(*args, **kwargs),
            compile_target=model,
            compile_args=args,
            compile_kwargs=kwargs,
        ))
    return result


def diffusion_invocations(pipe: object) -> list[Invocation]:
    prompts = [
        "a red square with a small blue circle",
        "a detailed photograph of a mountain lake at sunrise",
        "abstract geometric art in orange and violet",
    ]
    result = []
    for i, (prompt, seed) in enumerate(zip(prompts, SEEDS, strict=True)):
        generator = torch.Generator(device="cuda:0").manual_seed(seed)
        result.append(Invocation(
            name=f"prompt_{i}",
            invoke=lambda prompt=prompt, generator=generator: pipe(
                prompt,
                num_inference_steps=2,
                guidance_scale=1.0,
                height=512,
                width=512,
                output_type="np",
                generator=generator,
            ),
        ))
    return result


def compile_capture(first: Invocation) -> dict[str, Any]:
    if first.compile_target is None:
        return {
            "status": "inapplicable",
            "graph_count": None,
            "graph_break_count": None,
            "failure": {"type": "NonModulePipeline", "message": "no nn.Module request root"},
        }
    try:
        explanation = torch._dynamo.explain(first.compile_target)(
            *first.compile_args, **(first.compile_kwargs or {})
        )
        return {
            "status": "measured",
            "graph_count": int(explanation.graph_count),
            "graph_break_count": int(explanation.graph_break_count),
            "failure": None,
        }
    except Exception as exc:
        return {
            "status": "failed",
            "graph_count": None,
            "graph_break_count": None,
            "failure": {"type": type(exc).__name__, "message": str(exc)},
        }


def incumbent(source: str) -> str:
    if source == "huggingface_diffusers":
        return "Diffusers model/sequential/group offload plus whole-pipeline LRU"
    if source == "torchvision":
        return "explicit public-module offload plus whole-model LRU"
    return "Accelerate/device-map or explicit public-module offload plus whole-model LRU"


def measure(entry: dict[str, Any]) -> dict[str, Any]:
    model_id = entry["id"]
    if entry["source"] == "torchvision":
        model = load_torchvision(model_id)
        roots = {"model": model}
        invocations = torchvision_invocations(model_id, model)
    elif entry["source"] == "huggingface_diffusers":
        pipe, _legacy_roots = load_diffusion(model_id, entry["revision"])
        roots = {
            name: component for name, component in sorted(pipe.components.items())
            if isinstance(component, torch.nn.Module)
        }
        invocations = diffusion_invocations(pipe)
    else:
        model, roots = load_transformer(model_id, entry["revision"])
        invocations = transformer_invocations(model_id, model)

    tensors = all_unique_tensors(roots)
    allowset = {storage_key(tensor) for tensor in tensors}
    total_bytes = unique_bytes(tensors)
    frontier = public_phase_frontier(roots)
    phase = evaluate_frontier(frontier, [case.invoke for case in invocations], hbm_bytes=H_BYTES)

    active_cases = []
    for case in invocations:
        with ActiveStorageTrace(roots, allowset) as trace, torch.inference_mode():
            value = case.invoke()
        active_cases.append({
            "case": case.name,
            "active_immutable_bytes": trace.bytes(trace.active),
            "runtime_created_registered_bytes": trace.bytes(trace.runtime_created),
        })
        del value
    active_values = [case["active_immutable_bytes"] for case in active_cases]
    active_delta = max(active_values) - min(active_values)
    q3 = bool(active_delta >= 0.25 * total_bytes and active_delta >= 0.10 * H_BYTES)
    no_runtime_immutable = all(case["runtime_created_registered_bytes"] == 0 for case in active_cases)
    if not no_runtime_immutable:
        phase["phase_valid"] = False
        phase["q2_passes"] = False

    normalized_bytes = total_bytes // 2 if entry["source"] == "torchvision" else total_bytes
    q1 = normalized_bytes >= 0.25 * H_BYTES
    metadata = json.loads((
        ROOT / "artifacts/asplos/r2_residency_population_sealed_20260819_4c4ddf7/raw/metadata_census.json"
    ).read_text())
    physical_subset = set(metadata["summary"]["physical_subset"])
    return {
        "id": model_id,
        "domain": entry["domain"],
        "maintainer": entry["maintainer"],
        "status": "measured",
        "identity": {
            "revision": entry["revision"],
            "torch": torch.__version__,
            "dtype_basis": "fp32 default" if entry["source"] == "torchvision" else "fp16 checkpoint load",
        },
        "q1_passes": q1,
        "q2_passes": bool(phase["q2_passes"]),
        "q3_passes": q3,
        "byte_quantities": {
            "physical_immutable_bytes": total_bytes,
            "normalized_fp16_immutable_bytes": normalized_bytes,
            "min_active_immutable_bytes": min(active_values),
            "max_active_immutable_bytes": max(active_values),
            "active_delta_bytes": active_delta,
            "phase_bytes": phase["phase_bytes"],
        },
        "phase_frontier": phase["phase_frontier"],
        "always_resident_bytes": phase["always_resident_bytes"],
        "temporal_validation": {
            "phase_valid": phase["phase_valid"],
            "storage_partition_exact": phase["storage_partition_exact"],
            "runtime_created_storages_excluded": no_runtime_immutable,
            "per_input": phase["temporal_validation"],
        },
        "unavailable_reason": None,
        "incumbent_category": incumbent(entry["source"]),
        "compile_capture": compile_capture(invocations[0]),
        "v1_physical_subset": model_id in physical_subset,
        "active_cases": active_cases,
        "phase_detail": phase,
    }


def unavailable(entry: dict[str, Any], exc: Exception) -> dict[str, Any]:
    return {
        "id": entry["id"],
        "domain": entry["domain"],
        "maintainer": entry["maintainer"],
        "status": "unavailable",
        "identity": {"revision": entry["revision"], "torch": torch.__version__},
        "q1_passes": False,
        "q2_passes": False,
        "q3_passes": False,
        "byte_quantities": {},
        "phase_frontier": [],
        "always_resident_bytes": None,
        "temporal_validation": {},
        "unavailable_reason": {"type": type(exc).__name__, "message": str(exc)},
        "incumbent_category": incumbent(entry["source"]),
        "compile_capture": {"status": "not_run", "graph_count": None, "graph_break_count": None, "failure": None},
        "v1_physical_subset": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(FRAME_MODELS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    frame = json.loads(FRAME_PATH.read_text())
    entry = next(row for row in frame["entries"] if row["id"] == args.model)
    try:
        row = measure(entry)
    except Exception as exc:
        row = unavailable(entry, exc)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: row.get(key) for key in ("id", "status", "q1_passes", "q2_passes", "q3_passes", "unavailable_reason")}, sort_keys=True))
    return 0 if row["status"] == "measured" else 2


if __name__ == "__main__":
    raise SystemExit(main())
