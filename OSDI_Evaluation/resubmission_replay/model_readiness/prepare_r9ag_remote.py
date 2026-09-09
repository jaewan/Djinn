"""Explicit source-only transfer for one isolated R9-AG na1 workspace.

No model, credential, arbitrary root JSON, environment dump, capture or package
installation is copied. Build and verify do not import Torch or initialize a
GPU. Existing remote stack/checkpoint/captures remain read-only references.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


REPO = Path(__file__).resolve().parents[3]
STACK_ROOT = "/home/anna_yoon/djinn_r9af_na1_ptJluzLe"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def selected_sources(root):
    runtime = sorted((root / "djinn").rglob("*.py"))
    if len(runtime) != 287:
        raise ValueError("review the explicit runtime source inventory before transfer")
    selected = set(runtime)
    for name in ("whitebox_13b_timing", "whitebox_13b_actual", "whitebox_13b"):
        package = root / "OSDI_Evaluation/resubmission_replay" / name
        selected.update(package.glob("*.py"))
        work_order = package / "WORK_ORDER.md"
        if work_order.is_file(): selected.add(work_order)
    selected.update((root / "OSDI_Evaluation/resubmission_continuation").glob("*.py"))
    selected.update(root / name for name in (
        "DJINN_RESUBMISSION_MASTER_PLAN.md", "OSDI_Evaluation/__init__.py",
        "OSDI_Evaluation/resubmission_pilot/run_guarded.py",
        "OSDI_Evaluation/resubmission_replay/model_readiness/prepare_r9ag_remote.py"))
    # Namespace packages need no invented __init__; include any real ancestors.
    for directory in (root / "OSDI_Evaluation/resubmission_replay", root / "OSDI_Evaluation/resubmission_continuation",
                      root / "OSDI_Evaluation/resubmission_pilot", root / "OSDI_Evaluation/resubmission_replay/model_readiness"):
        if (directory / "__init__.py").is_file(): selected.add(directory / "__init__.py")
    for path in selected:
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError("source must be an ordinary scoped file: " + str(path))
        if path.suffix not in {".py", ".md"} or path.name == ".api.json":
            raise ValueError("non-source transfer refused")
    return sorted(selected)


def build(out, remote_source):
    root, out = REPO.resolve(), Path(out).resolve()
    target = Path(remote_source)
    if (not target.is_absolute() or target.name != "source"
            or target.parent.parent != Path("/home/anna_yoon")
            or not target.parent.name.startswith("djinn_r9ag_na1_")):
        raise ValueError("fresh owned na1 source target required")
    selected = selected_sources(root)
    out.mkdir(parents=True, exist_ok=False)
    rows, payloads = [], []
    for path in selected:
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        fields = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        if fields(before) != fields(after) or len(data) != after.st_size:
            raise RuntimeError("source changed while copying: " + str(path))
        name = path.relative_to(root).as_posix()
        rows.append({"original": str(path), "file": name, "sha256": digest(data), "bytes": len(data)})
        payloads.append((name, data))
    origin = {"schema": "r9ag-source-transfer/1", "local_source_root": str(root),
        "remote_source_root": str(target), "runtime_python_count": 287, "files": rows,
        "reused_stack_read_only": STACK_ROOT + "/site-packages",
        "reused_reference_root_read_only": STACK_ROOT + "/captures",
        "gpu_executed": False, "credentials_copied": False}
    encoded = (json.dumps(origin, sort_keys=True, indent=2) + "\n").encode()
    with (out / "transfer_origin.json").open("xb") as stream: stream.write(encoded)
    with tarfile.open(out / "source.tar.gz", "w:gz") as archive:
        for name, data in payloads + [("transfer_origin.json", encoded)]:
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode, entry.mtime = len(data), 0o644, 0
            archive.addfile(entry, io.BytesIO(data))
    result = {"source_files": len(rows), "runtime_files": 287,
        "transfer_origin_sha256": digest(encoded), "archive_sha256": digest((out / "source.tar.gz").read_bytes()),
        "bytes": sum(row["bytes"] for row in rows), "remote_source": str(target),
        "archive": str(out / "source.tar.gz")}
    with (out / "build.json").open("x") as stream: json.dump(result, stream, indent=2)
    print(json.dumps(result))


def verify(root):
    root = Path(root).resolve()
    encoded = (root / "transfer_origin.json").read_bytes()
    origin = json.loads(encoded)
    if origin["schema"] != "r9ag-source-transfer/1" or origin["remote_source_root"] != str(root):
        raise ValueError("transfer origin target differs")
    names = [row["file"] for row in origin["files"]]
    if len(names) != len(set(names)):
        raise ValueError("duplicate source identity")
    for row in origin["files"]:
        name = Path(row["file"])
        if name.is_absolute() or ".." in name.parts or name.suffix not in {".py", ".md"}:
            raise ValueError("unsafe source identity")
        path = root / name
        if path.is_symlink(): raise ValueError("source symlink not permitted")
        data = path.read_bytes()
        if len(data) != row["bytes"] or digest(data) != row["sha256"]:
            raise ValueError("copied source differs: " + str(name))
    actual = sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())
    if actual != sorted(names + ["transfer_origin.json"]):
        raise ValueError("unexpected or missing source-tree file")
    print(json.dumps({"verified": True, "source_files": len(names), "runtime_files": 287,
        "transfer_origin_sha256": digest(encoded), "root": str(root), "gpu_executed": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("build", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--remote-source")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.role == "build":
        if args.out is None or args.remote_source is None: parser.error("fresh out and remote source required")
        build(args.out, args.remote_source)
    else:
        if args.root is None: parser.error("explicit copied root required")
        verify(args.root)
