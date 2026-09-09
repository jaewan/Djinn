"""Measure the installed GPU-free client and CUDA server environments offline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROBE = r'''
import importlib.metadata as md
import json
import os
import site
import sys
from pathlib import Path


def unique_regular_bytes(paths):
    seen = set()
    total = 0
    files = 0
    for raw in paths:
        path = Path(raw)
        try:
            stat = path.stat()
        except (FileNotFoundError, OSError):
            continue
        if not path.is_file():
            continue
        key = (stat.st_dev, stat.st_ino)
        if key in seen:
            continue
        seen.add(key)
        total += stat.st_size
        files += 1
    return {"logical_bytes": total, "regular_files": files}


site_roots = sorted({str(Path(p).resolve()) for p in site.getsitepackages()})
site_files = []
for root in site_roots:
    site_files.extend(p for p in Path(root).rglob("*") if p.is_file())

distributions = []
for dist in md.distributions():
    paths = []
    for entry in dist.files or []:
        try:
            paths.append(Path(dist.locate_file(entry)).resolve())
        except Exception:
            pass
    size = unique_regular_bytes(paths)
    distributions.append({
        "name": dist.metadata.get("Name", "unknown"),
        "version": dist.version,
        **size,
    })
distributions.sort(key=lambda item: item["name"].lower())

# This is the actual supported client closure, not merely `import djinn`.
import torch
import djinn
from djinn.backend.runtime import initialization
server_modules = sorted(name for name in sys.modules if name == "djinn.server" or name.startswith("djinn.server."))

print(json.dumps({
    "executable": sys.executable,
    "prefix": sys.prefix,
    "python": sys.version,
    "site_roots": site_roots,
    "site_packages": unique_regular_bytes(site_files),
    "distributions": distributions,
    "torch_version": torch.__version__,
    "torch_cuda_build": torch.version.cuda,
    "torch_cuda_device_count": torch.cuda.device_count(),
    "djinn_server_modules_loaded": server_modules,
}, sort_keys=True))
'''


def probe(interpreter: Path, hide_cuda: bool) -> dict:
    env = dict(__import__("os").environ)
    if hide_cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [str(interpreter), "-c", PROBE],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"probe failed for {interpreter} rc={result.returncode}: {result.stderr[-3000:]}"
        )
    return json.loads(result.stdout.strip().splitlines()[-1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-python", required=True)
    parser.add_argument("--server-python", required=True)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    recorded_root = __import__("os").environ.get("DJINN_RECORDED_ARTIFACT_DIR")
    report_dir = (
        Path(args.report)
        if args.report
        else Path(recorded_root) / "client_footprint"
        if recorded_root
        else Path("artifacts/asplos/a40_client_footprint_scratch")
    )
    report_dir.mkdir(parents=True, exist_ok=False)

    # Do not resolve venv interpreter symlinks: invoking the link is how Python
    # selects the intended environment and its site-packages.
    client = probe(Path(args.client_python).absolute(), hide_cuda=True)
    server = probe(Path(args.server_python).absolute(), hide_cuda=True)
    client_bytes = client["site_packages"]["logical_bytes"]
    server_bytes = server["site_packages"]["logical_bytes"]
    summary = {
        "metric": "unique-inode logical bytes under each environment's site-packages",
        "network_used": False,
        "client": client,
        "server": server,
        "server_to_client_ratio": server_bytes / client_bytes,
        "client_isolation_ok": (
            client["torch_cuda_build"] is None
            and client["torch_cuda_device_count"] == 0
            and not client["djinn_server_modules_loaded"]
        ),
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        "client_bytes": client_bytes,
        "server_bytes": server_bytes,
        "server_to_client_ratio": summary["server_to_client_ratio"],
        "client_isolation_ok": summary["client_isolation_ok"],
    }, indent=2))
    return 0 if summary["client_isolation_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
