"""Write a G4 environment receipt and seal an artifact directory.

G4 v2 §10 requires: Python version, Ray version and wheel digest, torch/CUDA
versions, an installation receipt, hardware identity, commit, and a dirty-state
manifest. Sealing is the repository convention: `sha256sum ./file` lines in
`MANIFEST.sha256`, covering every file in the directory except the manifest.

A path that already contains a manifest is refused rather than overwritten: no
artifact path is reused, including a failed one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                              timeout=120).stdout.strip()
    except Exception as exc:                                   # pragma: no cover
        return f"<unavailable: {exc}>"


def _wheel_digest(distribution: str) -> dict:
    """sha256 of the installed wheel, recovered from the pip cache if present."""
    out = {"distribution": distribution}
    try:
        import importlib.metadata as md
        dist = md.distribution(distribution)
        out["version"] = dist.version
        url = dist.read_text("direct_url.json")
        if url:
            out["direct_url"] = json.loads(url)
        # RECORD is a per-file hash list; digest it so the receipt is one value
        # that changes if any installed file changes.
        record = dist.read_text("RECORD") or ""
        out["record_sha256"] = hashlib.sha256(record.encode()).hexdigest()
        out["record_lines"] = len(record.splitlines())
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def environment() -> dict:
    import torch
    receipt = {
        "python": sys.version,
        "python_version": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "nvidia_smi": _sh("nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                          "--format=csv,noheader"),
        "git_commit": _sh("git", "rev-parse", "HEAD"),
        "git_branch": _sh("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty_tracked": _sh("git", "status", "--porcelain", "--untracked-files=no"),
        "env_vars_of_record": {
            k: os.environ.get(k) for k in
            ("CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES", "RAY_DEDUP_LOGS")
        },
        "wheels": [_wheel_digest(d) for d in ("ray", "torch", "torchaudio")],
    }
    try:
        import ray
        receipt["ray"] = ray.__version__
    except Exception as exc:
        receipt["ray"] = f"<unavailable: {exc}>"
    try:
        import torchaudio
        receipt["torchaudio"] = torchaudio.__version__
    except Exception as exc:
        receipt["torchaudio"] = f"<unavailable: {exc}>"
    return receipt


def seal(directory: Path) -> int:
    manifest = directory / "MANIFEST.sha256"
    if manifest.exists():
        raise SystemExit(f"{manifest} exists; artifact paths are never reused")
    (directory / "environment.json").write_text(
        json.dumps(environment(), indent=2, sort_keys=True))
    lines = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name == "MANIFEST.sha256":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  ./{path.relative_to(directory)}")
    manifest.write_text("\n".join(lines) + "\n")
    print(f"sealed {len(lines)} files under {directory}")
    for line in lines:
        print("  " + line)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    return seal(args.directory)


if __name__ == "__main__":
    raise SystemExit(main())
