"""Check whether delivering one published SAM 2 correction twice changes its answer.

Run with `python -B cpu_probe.py` from this directory. An optional positional
argument points to an alternate sam2_assets directory with the pinned checkout,
Tiny checkpoint and bedroom frames. The probe prints JSON and uses only CPU.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TQDM_DISABLE"] = "1"

import torch


SOURCE = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
INITIAL = ((200, 300),)
CORRECTED = ((200, 300), (275, 175))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def episode(predictor, video, mode):
    state = predictor.init_state(str(video))
    # One object, on frame 0, photographed at the original resolution.
    def add(points, labels):
        frame, ids, values = predictor.add_new_points_or_box(
            state, 0, 2, points=points, labels=labels, clear_old_points=True
        )
        assert frame == 0 and list(ids) == [2]
        return values[0, 0].clone()

    preview = add(INITIAL, (1,))
    if mode != "initial_only":
        # Simulate two submissions of this exact edit. Only the delivery
        # policy changes. The cache is a session-local reference, not an RPC.
        replies = {}
        key = ("edit-1", 0, 2, CORRECTED, (1, 0))
        deliveries = 2 if mode in {"execute_twice", "replay_receipt"} else 1
        for _ in range(deliveries):
            if mode == "replay_receipt" and key in replies:
                preview = replies[key]
            else:
                preview = add(CORRECTED, (1, 0))
                if mode == "replay_receipt":
                    replies[key] = preview

    observed = {"edit_preview": preview}
    for frame, ids, values in predictor.propagate_in_video(state, start_frame_idx=0):
        assert list(ids) == [2]
        observed[f"tracked_frame_{frame}"] = values[0, 0].clone()
    assert set(observed) == {"edit_preview", "tracked_frame_0", "tracked_frame_1"}
    return observed


def compare(reference, result):
    report = {}
    for phase, expected in reference.items():
        got = result[phase]
        assert got.shape == expected.shape and got.dtype == expected.dtype
        mask = got > 0
        report[phase] = {
            "different_mask_pixels": (mask ^ (expected > 0)).sum().item(),
            "different_logit_values": (got != expected).sum().item(),
            "foreground_pixels": mask.sum().item(),
            "mask_sha256": hashlib.sha256(mask.byte().numpy().tobytes()).hexdigest(),
            "logit_sha256": hashlib.sha256(got.contiguous().numpy().tobytes()).hexdigest(),
        }
    return report


def main():
    from prepare_inputs import DEFAULT_ASSETS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="?", type=Path,
                        default=DEFAULT_ASSETS)
    assets = parser.parse_args().assets.resolve()
    checkout = assets / "sam2"
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCE:
        raise ValueError(f"Expected upstream {SOURCE}, got {revision}")
    sys.path.insert(0, str(checkout))
    from sam2.build_sam import build_sam2_video_predictor

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    checkpoint = assets / "checkpoints/sam2.1_hiera_tiny.pt"
    frames = [assets / "videos/bedroom" / name for name in ("00000.jpg", "00001.jpg")]
    with tempfile.TemporaryDirectory() as temporary, torch.inference_mode():
        video = Path(temporary)
        for frame in frames:
            (video / frame.name).symlink_to(frame)
        predictor = build_sam2_video_predictor(CONFIG, str(checkpoint), device="cpu")
        modes = ("execute_once", "initial_only", "execute_twice", "replay_receipt", "single_edit_twin")
        observations = {mode: episode(predictor, video, mode) for mode in modes}
    reference = observations["execute_once"]
    results = {mode: compare(reference, values) for mode, values in observations.items()}
    assert all(results[mode] == results["execute_once"] for mode in ("single_edit_twin", "replay_receipt"))
    print(json.dumps({
        "sam2_revision": revision, "torch": str(torch.__version__), "device": "cpu",
        "output_dtype": str(reference["edit_preview"].dtype),
        "mask_shape": list(reference["edit_preview"].shape), "config": CONFIG,
        "input_sha256": {p.name: sha256(p) for p in [checkpoint, *frames]},
        "comparison": "Each row compared with one accepted frame-0 correction on a fresh session.",
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
