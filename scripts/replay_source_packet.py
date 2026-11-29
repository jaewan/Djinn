#!/usr/bin/env python3
"""Prepare source previews or check committed clones; never commit, push or launch CUDA.

This is intentionally not a history rewrite or evidence backup. It includes
tracked and untracked source files, refuses likely secrets, and omits raw data.
The original worktree and Git index are not changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

SCHEMA = "djinn-source-preview/1"
ROOTS = {"djinn", "tests", "scripts", "docs", "experiments", "OSDI_Evaluation", "Evaluation",
         "state_census", "requirements", ".github"}
ROOT_FILES = {".gitignore", ".gitattributes", "pyproject.toml", "requirements.txt", "LICENSE", "LICENSE.md"}
SUFFIXES = {".py", ".md", ".json", ".toml", ".yaml", ".yml", ".sh", ".txt", ".csv", ".svg", ".patch", ".sha256"}
EXCLUDED = {"artifacts", "executed_source", "__pycache__", ".git", ".claude", ".pytest_cache",
            "run_logs", "oracle_runs", "results", "node_modules", "OSDI_Paper"}
MAX_SOURCE_BYTES = 10 * 1024**2
MANIFEST = "SOURCE_PACKET_MANIFEST.json"
ORIGIN = "transfer_origin.json"
SECRET_PATTERNS = (
    rb"hf_[A-Za-z0-9]{24,}", rb"gh[pousr]_[A-Za-z0-9]{30,}",
    rb"github_pat_[A-Za-z0-9_]{30,}", rb"AKIA[0-9A-Z]{16}",
    rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
)
ENTRYPOINTS = (
    "djinn.server.server", "djinn.server.continuation_executor", "djinn.server.model_turnover",
    "djinn.server.server_main",
    "djinn.frontend.core.remote_tensor_rpc", "djinn.frontend.core.remote_tensor_plan",
    "djinn.server.remote_tensor_runtime", "djinn.server.remote_tensor_groups",
    "djinn.server.remote_region_executor",
    "OSDI_Evaluation.transformer_full.qualify",
    "OSDI_Evaluation.transformer_full.audit_qualification",
    "OSDI_Evaluation.capacity_rebase.djinn_public_arm",
    "OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.run",
    "OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.run",
    "OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.retained",
    "OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.djinn_arm",
    "OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.audit",
    "OSDI_Evaluation.resubmission_replay.response_attribution.service_run",
    "OSDI_Evaluation.resubmission_replay.original_roster.service",
    "OSDI_Evaluation.resubmission_replay.original_roster.reduce",
    "OSDI_Evaluation.resubmission_replay.forward_overhead.acquire",
    "state_census.audit.inventory", "Evaluation.common.djinn_init",
)


def selected(name):
    path = Path(name)
    if path.is_absolute() or not path.parts or any(x in {".", ".."} for x in path.parts):
        return False
    if any(x in EXCLUDED or x.startswith((".venv", "capture_", "preparation_", "results_")) for x in path.parts[:-1]):
        return False
    if path.name.startswith((".api", ".env")) or path.name in {MANIFEST, ORIGIN, "reviews.txt"}:
        return False
    if len(path.parts) == 1:
        return path.name in ROOT_FILES or path.suffix == ".md"
    return path.parts[0] in ROOTS and path.suffix in SUFFIXES


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            result.update(block)
    return result.hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def source_files(root):
    names = set(git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z").decode().split("\0"))
    chosen, missing = [], []
    for name in sorted(n for n in names if n and selected(n)):
        path = root / name
        if not path.exists():
            missing.append(name)
            continue
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError("nonregular/escaping source: " + name)
        if path.stat().st_size > MAX_SOURCE_BYTES:
            raise ValueError("source exceeds bounded source-only size: " + name)
        chosen.append(path)
    return chosen, missing


def inspect(root):
    root = Path(root).resolve()
    paths, missing = source_files(root)
    findings = []
    for path in paths:
        data = path.read_bytes()
        for number, pattern in enumerate(SECRET_PATTERNS):
            if re.search(pattern, data):
                # Never display the matching bytes, surrounding context, or token.
                findings.append({"path": str(path.relative_to(root)), "pattern": number})
    return paths, {"selected_files": len(paths), "selected_bytes": sum(p.stat().st_size for p in paths),
                   "tracked_deletions_preserved": missing, "suspected_secret_files": findings,
                   "scanner_complete_security_proof": False}


def export(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    if out.exists() or out.is_relative_to(root):
        raise ValueError("use a new output directory outside the source worktree")
    paths, inspection = inspect(root)
    if inspection["suspected_secret_files"]:
        raise ValueError("suspected secrets; inspect the path-only audit, do not export")
    out.mkdir(parents=True, exist_ok=False)
    record = {"schema": SCHEMA, "kind": "working_tree_preview_not_a_commit", "complete": False,
              "github_published": False, "source_root": str(root), "head": git(root, "rev-parse", "HEAD").decode().strip(),
              "inspection": inspection, "files": [], "excluded": "raw evidence, weights, caches, credentials, nested manuscript Git repo"}
    try:
        for path in paths:
            relative = path.relative_to(root)
            expected = digest(path)
            target = out / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            if expected != digest(target) or expected != digest(path):
                raise RuntimeError("source changed during copy: " + str(relative))
            record["files"].append({"path": str(relative), "bytes": target.stat().st_size, "sha256": expected})
        final_paths, final_missing = source_files(root)
        if final_paths != paths or final_missing != inspection["tracked_deletions_preserved"]:
            raise RuntimeError("source inventory changed during export")
        if any(digest(root / row["path"]) != row["sha256"] for row in record["files"]):
            raise RuntimeError("source changed after an earlier copy")
        # Existing acquisition snapshots explicitly support copied non-Git sources.
        origin = {"schema": "replay-source-preview-origin/1", "source_head": record["head"],
                  "source_root": str(root), "git_commit_represents_preview": False,
                  "credential_copied": False, "manifest": MANIFEST}
        (out / ORIGIN).write_text(json.dumps(origin, indent=2) + "\n")
        record["files"].append({"path": ORIGIN, "bytes": (out / ORIGIN).stat().st_size, "sha256": digest(out / ORIGIN)})
        record["complete"] = True
    finally:
        (out / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
    return verify(out)


def verify(root):
    root = Path(root).resolve()
    record = json.loads((root / MANIFEST).read_text())
    if record.get("schema") != SCHEMA or record.get("complete") is not True:
        raise ValueError("incomplete/unknown source preview")
    expected = {}
    for row in record["files"]:
        name = row["path"]
        if name in expected or (name != ORIGIN and not selected(name)):
            raise ValueError("duplicate/unselected manifest member: " + name)
        path = root / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError("missing/nonregular/escaping member: " + name)
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError("source preview differs: " + name)
        expected[name] = row
    observed = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() or p.is_symlink()}
    if observed != set(expected) | {MANIFEST}:
        raise ValueError("source preview membership differs")
    return {"verified": True, "files": len(expected), "bytes": sum(x["bytes"] for x in expected.values()),
            "manifest_sha256": digest(root / MANIFEST), "github_published": False, "preview": str(root)}


def _smoke_imports(root):
    root = Path(root).resolve()
    code = '''
import importlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
names=json.loads(sys.argv[2])
for name in names: importlib.import_module(name)
import torch,transformers
assert not torch.cuda.is_initialized(), "CPU import smoke initialized CUDA"
checked=[]
for name,module in list(sys.modules.items()):
    if name.split('.')[0] in {'djinn','OSDI_Evaluation','state_census','Evaluation'}:
        filename=getattr(module,'__file__',None)
        if filename:
            assert pathlib.Path(filename).resolve().is_relative_to(root), 'import escaped source tree: '+name
            checked.append(name)
print(json.dumps({'entrypoints':len(names),'source_imports_verified':len(checked),'cuda_initialized':False,
 'torch':torch.__version__,'transformers':transformers.__version__,'kind':'CPU_import_smoke_not_GPU_qualification'}))
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for key in ("PYTHONPATH", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACE_API_KEY"):
        env.pop(key, None)
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(root), json.dumps(ENTRYPOINTS)],
                   cwd=root, env=env, check=True, timeout=120)


def smoke(root):
    verify(root)
    _smoke_imports(root)
    return verify(root)


def checkout_identity(root):
    """Require a real, clean checkout; a preview or an editable install is not one."""
    root = Path(root).resolve()
    if Path(git(root, "rev-parse", "--show-toplevel").decode().strip()).resolve() != root:
        raise ValueError("root must be the Git checkout root")
    if git(root, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ValueError("checkout has uncommitted or untracked changes")
    return {"commit": git(root, "rev-parse", "HEAD").decode().strip(),
            "tracked_files": len(git(root, "ls-files", "-z").split(b"\0")) - 1}


def smoke_checkout(root):
    before = checkout_identity(root)
    _smoke_imports(root)
    if checkout_identity(root) != before:
        raise ValueError("checkout changed during smoke test")
    return {**before, "clean": True, "root": str(Path(root).resolve()),
            "kind": "CPU_checkout_smoke_not_GPU_qualification",
            "remote_availability_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "export", "verify", "smoke", "smoke-checkout"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "inspect":
        _, result = inspect(args.root)
    elif args.command == "export":
        if args.out is None: parser.error("export requires --out")
        result = export(args.root, args.out)
    elif args.command == "smoke-checkout":
        result = smoke_checkout(args.root)
    else:
        result = (verify if args.command == "verify" else smoke)(args.root)
    print(json.dumps(result, indent=2))
    return 2 if result.get("suspected_secret_files") else 0


if __name__ == "__main__":
    raise SystemExit(main())
