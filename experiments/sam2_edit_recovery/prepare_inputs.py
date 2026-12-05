"""Prepare the two frozen two-frame inputs without modifying the source assets.

The predictor's image-folder loader filters by filename suffix but uses PIL to
read pixels. The SAV frames are stored losslessly as PNG bytes with .jpg names:
this avoids an otherwise unreported second JPEG compression of the video frames.
OpenCV's FFmpeg backend is used only here, not by either serving process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from PIL import Image

WORKSPACE = Path(__file__).resolve().parents[3]
DEFAULT_ASSETS = WORKSPACE / "Djinn_v4_integrated_data_plane/artifacts/asplos/sam2_assets"
REVISION = "2b90b9f5ceec907a1c18123530e92e794ad901a4"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rgb_digest(path: Path) -> dict:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        return {"width": rgb.width, "height": rgb.height,
                "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "file_sha256": sha256(path), "format": img.format}


def foreground_at(rle: dict, x: int, y: int) -> bool:
    """Query COCO's compressed, column-major RLE without a pycocotools dependency."""
    counts, p, s = [], 0, rle["counts"]
    while p < len(s):
        count, shift = 0, 0
        while True:
            c = ord(s[p]) - 48
            p += 1
            count |= (c & 0x1f) << (5 * shift)
            shift += 1
            if not (c & 0x20):
                if c & 0x10:
                    count |= -1 << (5 * shift)
                break
        if len(counts) > 2:
            count += counts[-2]
        counts.append(count)
    height, width = rle["size"]
    if sum(counts) != height * width or not (0 <= x < width and 0 <= y < height):
        raise ValueError("Invalid RLE or coordinate")
    index, end = y + x * height, 0
    for i, count in enumerate(counts):
        end += count
        if index < end:
            return bool(i % 2)
    raise ValueError("RLE did not cover queried coordinate")


def extract(video: Path, output: Path) -> None:
    import cv2
    import numpy as np
    reader = cv2.VideoCapture(str(video))
    if not reader.isOpened() or reader.getBackendName() != "FFMPEG":
        raise RuntimeError("Need OpenCV with the FFmpeg video backend")
    records = []
    for index in range(2):
        ok, bgr = reader.read()
        if not ok:
            raise RuntimeError(f"Cannot decode frame {index}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        name = f"{index:05}.jpg"
        Image.fromarray(rgb).save(output / name, format="PNG", compress_level=6)
        records.append({"name": name, "source_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()})
    reader.release()
    (output / "decode.json").write_text(json.dumps({
        "opencv": cv2.__version__, "backend": "FFMPEG", "frames": records,
    }, indent=2) + "\n")


def prepare(assets: Path, output: Path, cv_python: Path) -> dict:
    checkout = assets / "sam2"
    got = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if got != REVISION:
        raise ValueError(f"SAM 2 revision {got} != {REVISION}")
    subprocess.run(["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--", "sam2"], check=True)
    bedroom = assets / "videos/bedroom"
    video = checkout / "sav_dataset/example/sav_000001.mp4"
    manual = checkout / "sav_dataset/example/sav_000001_manual.json"
    checkpoint = assets / "checkpoints/sam2.1_hiera_tiny.pt"
    output.mkdir(parents=True, exist_ok=True)
    alice, bob = output / "alice", output / "bob"
    alice.mkdir(exist_ok=True)
    bob.mkdir(exist_ok=True)
    for index in range(2):
        name = f"{index:05}.jpg"
        destination = alice / name
        source = (bedroom / name).resolve()
        if destination.is_symlink() and destination.resolve() == source:
            continue
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Refusing to replace {destination}")
        destination.symlink_to(source)
    subprocess.run([str(cv_python), str(Path(__file__).resolve()), "--extract", str(video), str(bob)], check=True)
    decoded = json.loads((bob / "decode.json").read_text())
    oracle_manual = json.loads(manual.read_text())
    masklet_index = oracle_manual["masklet_id"].index(1)
    inside = foreground_at(oracle_manual["masklet"][0][masklet_index], 176, 504)
    if not inside:
        raise ValueError("Bob's positive point is outside manual masklet 1")
    alice_frames = [rgb_digest(alice / f"{i:05}.jpg") for i in range(2)]
    bob_frames = [rgb_digest(bob / f"{i:05}.jpg") for i in range(2)]
    for source, prepared in zip(decoded["frames"], bob_frames):
        if source["source_rgb_sha256"] != prepared["rgb_sha256"]:
            raise ValueError("Decoded SAV RGB changed during frame preparation")
    result = {
        "sam2_revision": got,
        "checkpoint_sha256": sha256(checkpoint),
        "sav_mp4_sha256": sha256(video),
        "sav_manual_sha256": sha256(manual),
        "manual_masklet_id": 1,
        "manual_masklet_frame": 0,
        "bob_point_xy": [176, 504],
        "point_in_manual_masklet": inside,
        "bob_decoder": {k: v for k, v in decoded.items() if k != "frames"},
        "alice_frames": alice_frames,
        "bob_frames": bob_frames,
        "bob_source_frames_rgb_sha256": [f["source_rgb_sha256"] for f in decoded["frames"]],
    }
    # The frozen contract identifies the input contents, not merely filenames.
    # PNG container encoders may differ across machines, so match the decoded
    # RGB bytes rather than requiring identical compressed PNG bytes.
    protocol_path = Path(__file__).resolve().parent / "protocol.json"
    if protocol_path.exists():
        expected = json.loads(protocol_path.read_text())["assets"]
        for key in ("sam2_revision", "checkpoint_sha256", "sav_mp4_sha256", "sav_manual_sha256",
                    "manual_masklet_id", "manual_masklet_frame", "bob_point_xy", "point_in_manual_masklet",
                    "bob_source_frames_rgb_sha256"):
            if result[key] != expected[key]:
                raise ValueError(f"Input {key} differs from frozen protocol")
        for user in ("alice", "bob"):
            for actual, frozen in zip(result[f"{user}_frames"], expected[f"{user}_frames"]):
                for key in ("width", "height", "rgb_sha256"):
                    if actual[key] != frozen[key]:
                        raise ValueError(f"Decoded {user} {key} differs from frozen protocol")
    (output / "input_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cv-python", type=Path, default=Path(os.environ.get("SAM2_CV_PYTHON", WORKSPACE / ".venv-composition/bin/python")))
    parser.add_argument("--extract", nargs=2, metavar=("VIDEO", "OUTPUT"))
    args = parser.parse_args()
    if args.extract:
        extract(*(Path(p) for p in args.extract))
    elif args.out is not None:
        print(json.dumps(prepare(args.assets.resolve(), args.out.resolve(), args.cv_python), indent=2))
    else:
        parser.error("--out is required")


if __name__ == "__main__":
    main()
