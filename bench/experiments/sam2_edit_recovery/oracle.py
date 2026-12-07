"""Independent same-device SAM 2 oracle; no serving code is imported.

Each episode starts with a new upstream predictor inference state. Full-resolution
masks/logits are compared here and represented in the oracle by SHA-256 of their
actual contiguous bytes. This process never opens a serving session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from prepare_inputs import DEFAULT_ASSETS, REVISION, rgb_digest, sha256

HERE = Path(__file__).resolve().parent


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def summary(tensor: torch.Tensor) -> dict:
    if tensor.dtype != torch.float32:
        raise ValueError(f"Expected actual FP32 logits, got {tensor.dtype}")
    arr = tensor.detach().to(device="cpu").contiguous().numpy()
    mask = np.ascontiguousarray(arr > 0, dtype=np.uint8)
    return {
        "shape": list(arr.shape),
        "logit_dtype": str(arr.dtype),
        "mask_dtype": str(mask.dtype),
        "foreground_pixels": int(mask.sum()),
        "mask_bytes": mask.nbytes,
        "logit_bytes": arr.nbytes,
        "mask_sha256": digest(mask.tobytes()),
        "logit_sha256": digest(arr.tobytes()),
    }


def episode(predictor, path: Path, object_id: int, edits: list[dict], *,
            offload_video_to_cpu: bool = False, offload_state_to_cpu: bool = False) -> dict:
    state = predictor.init_state(str(path), offload_video_to_cpu=offload_video_to_cpu,
                                 offload_state_to_cpu=offload_state_to_cpu)
    outputs = {}
    for number, edit in enumerate(edits):
        frame, ids, values = predictor.add_new_points_or_box(
            state, frame_idx=edit["frame"], obj_id=object_id,
            points=edit["points"], labels=edit["labels"], clear_old_points=edit["clear_old_points"],
        )
        if frame != 0 or list(ids) != [object_id]:
            raise AssertionError(f"Unexpected edit identity: {frame}, {ids}")
        outputs[f"edit_{number + 1}_preview"] = values[0, 0].detach().to("cpu").clone()
    for frame, ids, values in predictor.propagate_in_video(state, start_frame_idx=0):
        if list(ids) != [object_id]:
            raise AssertionError(f"Unexpected tracking identity: {ids}")
        outputs[f"tracked_frame_{frame}"] = values[0, 0].detach().to("cpu").clone()
    if set(outputs) != {*(f"edit_{i+1}_preview" for i in range(len(edits))), "tracked_frame_0", "tracked_frame_1"}:
        raise AssertionError(f"Unexpected outputs: {set(outputs)}")
    return outputs


def score_mask(actual_bytes: bytes, expected: dict) -> bool:
    return len(actual_bytes) == expected["mask_bytes"] and digest(actual_bytes) == expected["mask_sha256"]


def mask_bytes(logits: torch.Tensor) -> bytes:
    return np.ascontiguousarray(logits.cpu().numpy() > 0, dtype=np.uint8).tobytes()


def compare(want: torch.Tensor, got: torch.Tensor) -> dict:
    if want.shape != got.shape or want.dtype != got.dtype:
        raise AssertionError("Oracle control has a different tensor shape or dtype")
    return {
        "different_mask_pixels": int(((want > 0) != (got > 0)).sum().item()),
        "different_logit_values": int((want != got).sum().item()),
        "scorer_accepts_mask": score_mask(mask_bytes(got), summary(want)),
        "logit_hash_matches": summary(want)["logit_sha256"] == summary(got)["logit_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--offload-video-to-cpu", action="store_true")
    parser.add_argument("--offload-state-to-cpu", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # SAM selects its global SDPA kernels according to CUDA visibility even
    # when its predictor is on CPU. Match the original CPU probe before the
    # first torch/SAM import; merely passing device='cpu' is insufficient.
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif args.device.startswith("cuda") and args.offload_state_to_cpu:
        # The upstream predictor reads nonblocking D2H mask copies on the CPU.
        # Use synchronous CUDA in the independent reference process only.
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    global torch
    import torch
    protocol_file = HERE / "protocol.json"
    protocol = json.loads(protocol_file.read_text())
    assets = args.assets.resolve()
    checkout = assets / "sam2"
    got_revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if got_revision != REVISION:
        raise ValueError(f"Unexpected predictor revision {got_revision}")
    checkpoint = assets / "checkpoints/sam2.1_hiera_tiny.pt"
    if sha256(checkpoint) != protocol["assets"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from frozen protocol")
    for user in ("alice", "bob"):
        for index, expected in enumerate(protocol["assets"][f"{user}_frames"]):
            actual = rgb_digest(args.inputs / user / f"{index:05}.jpg")
            if actual["rgb_sha256"] != expected["rgb_sha256"] or (actual["height"], actual["width"]) != (expected["height"], expected["width"]):
                raise ValueError(f"Decoded frame mismatch: {user} {index}")
    sys.path.insert(0, str(checkout))
    from sam2.build_sam import build_sam2_video_predictor

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    alice = protocol["users"]["alice"]
    bob = protocol["users"]["bob"]
    placement = {"offload_video_to_cpu": args.offload_video_to_cpu,
                 "offload_state_to_cpu": args.offload_state_to_cpu}
    with torch.inference_mode():
        predictor = build_sam2_video_predictor(protocol["config"], str(checkpoint), device=args.device)
        outputs = {
            "alice_initial_only": episode(predictor, args.inputs / "alice", 2, [alice["initial"]], **placement),
            "alice_single": episode(predictor, args.inputs / "alice", 2, [alice["initial"], alice["correction"]], **placement),
            "alice_double": episode(predictor, args.inputs / "alice", 2, [alice["initial"], alice["correction"], alice["correction"]], **placement),
            "bob_single": episode(predictor, args.inputs / "bob", 1, [bob["initial"]], **placement),
        }
    for prefix, first, second in (("edit_1_preview", "alice_initial_only", "alice_single"),
                                  ("edit_1_preview", "alice_single", "alice_double"),
                                  ("edit_2_preview", "alice_single", "alice_double")):
        if not torch.equal(outputs[first][prefix], outputs[second][prefix]):
            raise AssertionError(f"Isolated oracle disagrees on repeated input {prefix}")
    refs = {episode_name: {name: summary(value) for name, value in values.items()}
            for episode_name, values in outputs.items()}
    reference = outputs["alice_single"]
    controls = {}
    for label, other, preview in (("omit", outputs["alice_initial_only"], "edit_1_preview"),
                                  ("duplicate", outputs["alice_double"], "edit_3_preview")):
        controls[label] = {
            "preview": compare(reference["edit_2_preview"], other[preview]),
            "tracked_frame_0": compare(reference["tracked_frame_0"], other["tracked_frame_0"]),
            "tracked_frame_1": compare(reference["tracked_frame_1"], other["tracked_frame_1"]),
        }
        if any(value["scorer_accepts_mask"] or value["logit_hash_matches"] for value in controls[label].values()):
            raise AssertionError(f"The scorer failed to reject {label}")
    if args.device == "cpu":
        frozen = protocol["baseline"]["frozen_pixel_differences"]
        for label in ("omit", "duplicate"):
            if controls[label]["preview"]["different_mask_pixels"] != frozen[label]["preview"] or controls[label]["tracked_frame_1"]["different_mask_pixels"] != frozen[label]["frame_1"]:
                raise AssertionError(f"CPU oracle disagrees with frozen {label} control")
    result = {
        "description": "Direct pinned upstream same-backend oracle, independent of serving arms",
        "protocol_sha256": sha256(protocol_file),
        "sam2_revision": got_revision,
        "torch": str(torch.__version__),
        "device": args.device,
        "autocast": False,
        "seed": 0,
        "references": refs,
        "negative_controls": controls,
    }
    if args.device.startswith("cuda"):
        result["oracle_cuda_launch_blocking"] = os.environ.get("CUDA_LAUNCH_BLOCKING", "0")
        result["gpu"] = torch.cuda.get_device_name(torch.device(args.device))
        result["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(torch.device(args.device))
    if args.offload_video_to_cpu or args.offload_state_to_cpu:
        result["placement"] = placement
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"oracle": str(args.out), "negative_controls": controls}, indent=2))


if __name__ == "__main__":
    main()
