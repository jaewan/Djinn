#!/usr/bin/env python3
"""Physical active-storage validation for the v1.1-selected R2 subset.

Run once per selected id under the exclusive GPU lock. Results are descriptive
inputs to Q2/Q3; a failed load or forward is written as unavailable, never replaced.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable

import torch

A40_MIB = 46_068
FRAME_MODELS = {
    "torchvision/convnext_large": "0.23.0+cu128",
    "torchvision/maskrcnn_resnet50_fpn_v2": "0.23.0+cu128",
    "torchvision/swin3d_b": "0.23.0+cu128",
    "torchvision/raft_large": "0.23.0+cu128",
    "google/vit-large-patch16-224": "9e2727f4250d3973839eecfa5c4b42e41b709a50",
    "openai/clip-vit-base-patch32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    "facebook/wav2vec2-large-960h-lv60-self": "54074b1c16f4de6a5ad59affb4caa8f2ea03a119",
    "stabilityai/stable-diffusion-xl-base-1.0": "462165984030d82259a11f4367a4eed129e94a7b",
    "stable-diffusion-v1-5/stable-diffusion-v1-5": "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    "openai/whisper-medium": "abdf7c39ab9d0397620ccaea8974cc764cd0953e",
    "MIT/ast-finetuned-audioset-10-10-0.4593": "f826b80d28226b62986cc218e5cec390b1096902",
    "facebook/esm2_t33_650M_UR50D": "08e4846e537177426273712802403f7ba8261b6c",
    "google-bert/bert-large-uncased": "6da4b6a26a1877e173fca3225479512db81a5e5b",
    "FacebookAI/roberta-large": "722cf37b1afa9454edce342e7895e588b6ff1d59",
    "facebook/detr-resnet-50": "1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b",
    "nvidia/segformer-b5-finetuned-ade-640-640": "739f5d4692954e4a185eac280dec1ba5a7d52f1d",
    "microsoft/swin-large-patch4-window12-384-in22k": "df0f89cc75d470a35ff4bb5d0e53fbdbbe377bb3",
    "huggingface/time-series-transformer-tourism-monthly": "2a40ad41f6ffe61e7bef6099b08c6c2fce36ac35",
}


def storage_key(tensor: torch.Tensor) -> tuple[int, int, str]:
    storage = tensor.untyped_storage()
    return int(storage.data_ptr()), int(storage.nbytes()), str(tensor.device)


def direct_immutable(module: torch.nn.Module) -> Iterable[torch.Tensor]:
    yield from module.parameters(recurse=False)
    yield from module.buffers(recurse=False)


def unique_bytes(tensors: Iterable[torch.Tensor]) -> int:
    return sum(k[1] for k in {storage_key(t) for t in tensors})


class ActiveStorageTrace:
    def __init__(
        self,
        roots: dict[str, torch.nn.Module],
        immutable_allowset: set[tuple[int, int, str]] | None = None,
    ):
        self.roots = roots
        self.immutable_allowset = immutable_allowset
        self.active: set[tuple[int, int, str]] = set()
        self.runtime_created: set[tuple[int, int, str]] = set()
        self.by_root: dict[str, set[tuple[int, int, str]]] = {k: set() for k in roots}
        self._handles = []

    def __enter__(self):
        for root_name, root in self.roots.items():
            for module in root.modules():
                def mark(_module, _args, name=root_name):
                    keys = {storage_key(t) for t in direct_immutable(_module)}
                    if self.immutable_allowset is not None:
                        self.runtime_created.update(keys - self.immutable_allowset)
                        keys &= self.immutable_allowset
                    self.active.update(keys)
                    self.by_root[name].update(keys)
                self._handles.append(module.register_forward_pre_hook(mark))
        return self

    def __exit__(self, *_):
        for handle in self._handles:
            handle.remove()

    @staticmethod
    def bytes(keys: set[tuple[int, int, str]]) -> int:
        return sum(k[1] for k in keys)


def all_unique_tensors(roots: dict[str, torch.nn.Module]) -> list[torch.Tensor]:
    result = []
    seen_objects = set()
    for root in roots.values():
        for tensor in list(root.parameters()) + list(root.buffers()):
            if id(tensor) not in seen_objects:
                seen_objects.add(id(tensor))
                result.append(tensor)
    return result


def gpu_used_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return int(total - free)


def load_transformer(model_id: str, revision: str):
    import transformers
    from transformers import AutoConfig, TimeSeriesTransformerForPrediction

    kwargs = {"revision": revision, "dtype": torch.float16}
    if model_id.startswith("huggingface/time-series"):
        model = TimeSeriesTransformerForPrediction.from_pretrained(model_id, **kwargs)
    else:
        config = AutoConfig.from_pretrained(model_id, revision=revision)
        architectures = list(getattr(config, "architectures", None) or [])
        if len(architectures) != 1:
            raise RuntimeError(f"expected one declared checkpoint architecture, got {architectures}")
        model_class = getattr(transformers, architectures[0])
        model = model_class.from_pretrained(model_id, config=config, **kwargs)
    return model.to("cuda:0").eval(), {"model": model}


def transformer_cases(model_id: str, model: torch.nn.Module) -> list[tuple[str, dict[str, torch.Tensor]]]:
    device = torch.device("cuda:0")
    if "whisper" in model_id:
        bins = int(model.config.num_mel_bins)
        # The pinned Whisper implementation requires canonical padding to 3000
        # mel frames. Batch is therefore the natural request mode varied here.
        return [(f"batch_{n}", {
            "input_features": torch.zeros((n, bins, 3000), device=device, dtype=torch.float16),
            "decoder_input_ids": torch.full(
                (n, 1), model.config.decoder_start_token_id, device=device, dtype=torch.long
            ),
        }) for n in (1, 2, 4)]
    if "clip-" in model_id:
        size = int(model.config.vision_config.image_size)
        vocab = int(model.config.text_config.vocab_size)
        return [(f"batch_{n}", {
            "pixel_values": torch.zeros((n, 3, size, size), device=device, dtype=torch.float16),
            "input_ids": torch.arange(16, device=device).remainder(vocab)[None, :].expand(n, -1),
        }) for n in (1, 2, 4)]
    if "vit-" in model_id:
        size = int(model.config.image_size)
        return [(f"batch_{n}", {
            "pixel_values": torch.zeros((n, 3, size, size), device=device, dtype=torch.float16)
        }) for n in (1, 2, 4)]
    if "wav2vec2" in model_id:
        return [(f"samples_{n}", {
            "input_values": torch.zeros((1, n), device=device, dtype=torch.float16)
        }) for n in (16000, 32000, 64000)]
    if model_id.startswith("MIT/ast-"):
        mel = int(model.config.num_mel_bins)
        frames = int(model.config.max_length)
        return [(f"batch_{n}", {
            "input_values": torch.zeros((n, frames, mel), device=device, dtype=torch.float16)
        }) for n in (1, 2, 4)]
    if "detr-" in model_id:
        return [(f"image_{n}", {
            "pixel_values": torch.zeros((1, 3, n, n), device=device, dtype=torch.float16)
        }) for n in (480, 640, 800)]
    if "segformer" in model_id:
        return [(f"image_{n}", {
            "pixel_values": torch.zeros((1, 3, n, n), device=device, dtype=torch.float16)
        }) for n in (320, 480, 640)]
    if "swin-" in model_id:
        size = int(model.config.image_size)
        return [(f"batch_{n}", {
            "pixel_values": torch.zeros((n, 3, size, size), device=device, dtype=torch.float16)
        }) for n in (1, 2, 4)]
    if "time-series" in model_id:
        cfg = model.config
        length = int(cfg.context_length + max(cfg.lags_sequence))
        cases = []
        for batch in (1, 2, 4):
            args: dict[str, torch.Tensor] = {
                "past_values": torch.zeros((batch, length), device=device, dtype=torch.float16),
                "past_time_features": torch.zeros((batch, length, cfg.num_time_features), device=device, dtype=torch.float16),
                "past_observed_mask": torch.ones((batch, length), device=device, dtype=torch.float16),
                "future_time_features": torch.zeros((batch, cfg.prediction_length, cfg.num_time_features), device=device, dtype=torch.float16),
            }
            if cfg.num_static_categorical_features:
                args["static_categorical_features"] = torch.zeros(
                    (batch, cfg.num_static_categorical_features), device=device, dtype=torch.long)
            if cfg.num_static_real_features:
                args["static_real_features"] = torch.zeros(
                    (batch, cfg.num_static_real_features), device=device, dtype=torch.float16)
            cases.append((f"batch_{batch}", args))
        return cases
    vocab = int(model.config.vocab_size)
    return [(f"tokens_{n}", {"input_ids": torch.arange(n, device=device).remainder(vocab)[None, :]})
            for n in (16, 64, 256)]


def load_diffusion(model_id: str, revision: str):
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    pipeline_class = (StableDiffusionXLPipeline if "stable-diffusion-xl" in model_id
                      else StableDiffusionPipeline)
    pipe = pipeline_class.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16,
        use_safetensors=True, variant="fp16",
    ).to("cuda:0")
    roots = {
        name: component for name, component in {
            "text_encoder": getattr(pipe, "text_encoder", None),
            "text_encoder_2": getattr(pipe, "text_encoder_2", None),
            "unet": getattr(pipe, "unet", None),
            "vae": getattr(pipe, "vae", None),
            "safety_checker": getattr(pipe, "safety_checker", None),
            "image_encoder": getattr(pipe, "image_encoder", None),
        }.items() if isinstance(component, torch.nn.Module)
    }
    return pipe, roots


def run_transformer(model_id: str, revision: str) -> dict[str, Any]:
    model, roots = load_transformer(model_id, revision)
    cases = transformer_cases(model_id, model)
    return run_cases(roots, [(name, lambda args=args: model(**args)) for name, args in cases])


def run_diffusion(model_id: str, revision: str) -> dict[str, Any]:
    pipe, roots = load_diffusion(model_id, revision)
    prompts = ["a red square", "a detailed photograph of a mountain lake", "abstract geometric art"]
    cases = [
        (f"prompt_{i}", lambda prompt=prompt: pipe(
            prompt, num_inference_steps=2, guidance_scale=1.0,
            height=512, width=512, output_type="np",
        )) for i, prompt in enumerate(prompts)
    ]
    result = run_cases(roots, cases)
    result["stable_manual_phases"] = ["text_encoders", "unet", "vae"]
    return result


def load_torchvision(model_id: str):
    import torchvision.models as models

    name = model_id.split("/", 1)[1]
    namespaces = {
        "maskrcnn_resnet50_fpn_v2": models.detection,
        "swin3d_b": models.video,
        "raft_large": models.optical_flow,
    }
    constructor = getattr(namespaces.get(name, models), name)
    kwargs = {"weights": None}
    import inspect
    if "weights_backbone" in inspect.signature(constructor).parameters:
        kwargs["weights_backbone"] = None
    # Torchvision constructors declare/default to fp32. Unlike pinned HF
    # checkpoints, no fp16 deployment dtype is part of these frame entries.
    model = constructor(**kwargs).to(device="cuda:0", dtype=torch.float32).eval()
    return model


def run_torchvision(model_id: str) -> dict[str, Any]:
    model = load_torchvision(model_id)
    device = torch.device("cuda:0")
    if "maskrcnn" in model_id:
        cases = [(f"image_{n}", lambda n=n: model([
            torch.zeros((3, n, n), device=device, dtype=torch.float32)
        ])) for n in (320, 480, 640)]
    elif "swin3d" in model_id:
        cases = [(f"frames_{n}", lambda n=n: model(
            torch.zeros((1, 3, n, 112, 112), device=device, dtype=torch.float32)
        )) for n in (4, 8, 16)]
    elif "raft" in model_id:
        cases = [(f"image_{n}", lambda n=n: model(
            torch.zeros((1, 3, n, n), device=device, dtype=torch.float32),
            torch.zeros((1, 3, n, n), device=device, dtype=torch.float32),
            num_flow_updates=2,
        )) for n in (128, 256, 384)]
    else:
        cases = [(f"batch_{n}", lambda n=n: model(
            torch.zeros((n, 3, 224, 224), device=device, dtype=torch.float32)
        )) for n in (1, 2, 4)]
    return run_cases({"model": model}, cases)


def run_cases(roots: dict[str, torch.nn.Module], cases: list[tuple[str, Any]]) -> dict[str, Any]:
    tensors = all_unique_tensors(roots)
    immutable_allowset = {storage_key(t) for t in tensors}
    total_bytes = unique_bytes(tensors)
    after_load = gpu_used_bytes()
    outputs = []
    min_active = None
    max_active = 0
    max_phase = 0
    torch.cuda.reset_peak_memory_stats()
    for name, invoke in cases:
        torch.cuda.synchronize()
        started = time.perf_counter()
        with ActiveStorageTrace(roots, immutable_allowset) as trace, torch.inference_mode():
            value = invoke()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        active = trace.bytes(trace.active)
        phases = {k: trace.bytes(v) for k, v in trace.by_root.items()}
        max_phase = max([max_phase, *phases.values()])
        min_active = active if min_active is None else min(min_active, active)
        max_active = max(max_active, active)
        outputs.append({
            "case": name,
            "active_immutable_bytes": active,
            "active_fraction": active / total_bytes if total_bytes else None,
            "component_active_bytes": phases,
            "runtime_created_registered_bytes": trace.bytes(trace.runtime_created),
            "elapsed_s": elapsed,
            "output_type": type(value).__name__,
        })
        del value
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    hbm = A40_MIB * 1024 * 1024
    whole_pack = hbm // total_bytes if total_bytes else 0
    # Only SDXL declares stable sequential roots. For monolithic models the phase
    # active set is the full request active set, not a submodule chosen post hoc.
    phase_bytes = max_phase if len(roots) > 1 else max_active
    phase_pack = hbm // phase_bytes if phase_bytes else 0
    q2 = bool(
        len(roots) > 1 and phase_bytes <= 0.75 * total_bytes
        and phase_pack >= whole_pack + 1
    )
    q3 = bool(
        min_active is not None and max_active - min_active >= 0.25 * total_bytes
        and max_active - min_active >= 0.10 * hbm
    )
    return {
        "loaded_unique_immutable_bytes": total_bytes,
        "loaded_object_count": len(tensors),
        "gpu_device_used_after_load_bytes": after_load,
        "torch_peak_allocated_bytes": peak_allocated,
        "torch_peak_reserved_bytes": peak_reserved,
        "cases": outputs,
        "min_active_immutable_bytes": min_active,
        "max_active_immutable_bytes": max_active,
        "max_stable_phase_bytes": phase_bytes,
        "whole_model_packing_floor": whole_pack,
        "phase_packing_floor": phase_pack,
        "q2_passes": q2,
        "q3_passes": q3,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(FRAME_MODELS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    if not torch.cuda.is_available():
        raise RuntimeError("physical validation requires CUDA")
    baseline = gpu_used_bytes()
    report: dict[str, Any] = {
        "schema": "djinn-r2-residency-active-validation/v1",
        "model": args.model,
        "revision": FRAME_MODELS[args.model],
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory // (1024 * 1024),
        "device_used_baseline_bytes": baseline,
    }
    try:
        if args.model.startswith("torchvision/"):
            measured = run_torchvision(args.model)
        elif "stable-diffusion" in args.model:
            measured = run_diffusion(args.model, FRAME_MODELS[args.model])
        else:
            measured = run_transformer(args.model, FRAME_MODELS[args.model])
        report.update(measured)
        report["status"] = "measured"
        report["error"] = None
    except Exception as exc:
        report["status"] = "unavailable"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report.get(k) for k in (
        "model", "status", "loaded_unique_immutable_bytes", "q2_passes", "q3_passes", "error"
    )}, sort_keys=True), flush=True)
    return 0 if report["status"] == "measured" else 2


if __name__ == "__main__":
    raise SystemExit(main())
