"""Shared publication-grade artifact handling for ASPLOS experiments."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _capture(argv: list[str], cwd: Path | None = None, timeout: int = 120) -> dict:
    try:
        result = subprocess.run(
            argv, cwd=str(cwd) if cwd else None, capture_output=True, text=True,
            timeout=timeout, check=False,
        )
        return {
            "argv": argv,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    except Exception as exc:
        return {"argv": argv, "error": repr(exc)}


def _path_fact(repo: Path, status: str, relative: str) -> dict:
    path = repo / relative
    fact = {"status": status, "path": relative}
    try:
        info = path.lstat()
        fact.update({"mode": stat.S_IMODE(info.st_mode), "size": info.st_size})
        if path.is_symlink():
            fact["symlink_target"] = os.readlink(path)
        elif path.is_file():
            fact["sha256"] = sha256_file(path)
    except OSError as exc:
        fact["stat_error"] = repr(exc)
    return fact


def repository_facts(repo: Path) -> dict:
    head = _capture(["git", "rev-parse", "HEAD"], repo)
    tree = _capture(["git", "write-tree"], repo)
    status = _capture(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"], repo,
    )
    entries = []
    raw = status.get("stdout", "")
    fields = raw.split("\0")
    index = 0
    while index < len(fields):
        field = fields[index]
        index += 1
        if not field:
            continue
        code, relative = field[:2], field[3:]
        entry = _path_fact(repo, code, relative)
        if code[0] in {"R", "C"} and index < len(fields):
            entry["source_path"] = fields[index]
            index += 1
        entries.append(entry)
    diff = _capture(["git", "diff", "--binary", "HEAD", "--"], repo, timeout=300)
    diff_bytes = diff.get("stdout", "").encode()
    return {
        "head": head.get("stdout", "").strip() or None,
        "index_tree": tree.get("stdout", "").strip() or None,
        "dirty": bool(entries),
        "dirty_entries": entries,
        "tracked_diff_sha256": hashlib.sha256(diff_bytes).hexdigest(),
        "git_status_returncode": status.get("returncode"),
    }


def environment_facts() -> dict:
    packages = {}
    for name in ("torch", "transformers", "numpy", "safetensors", "pytest"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    selected_env = {
        key: os.environ.get(key)
        for key in (
            "CUDA_VISIBLE_DEVICES", "HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE",
            "TRANSFORMERS_CACHE", "PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        )
    }
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "kernel": platform.release(),
        "packages": packages,
        "selected_environment": selected_env,
    }


def gpu_facts() -> dict:
    result = _capture([
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,driver_version,pci.bus_id",
        "--format=csv,noheader,nounits",
    ])
    return result


def performance_state_facts() -> dict:
    """Capture host/GPU state that can materially affect latency trials."""
    return {
        "cpu": _capture(["lscpu", "--json"]),
        "memory": _capture(["free", "-b"]),
        "gpu_dynamic": _capture([
            "nvidia-smi",
            "--query-gpu=uuid,persistence_mode,pstate,clocks.current.sm,"
            "clocks.current.memory,power.draw,power.limit,temperature.gpu,"
            "clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ]),
    }


def huggingface_snapshot_facts(model_id: str, revision: str) -> dict:
    """Resolve one exact offline snapshot and hash every regular input file."""
    roots = [
        os.environ.get("HF_HUB_CACHE"),
        os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
        os.path.expanduser("~/.cache/huggingface/hub"),
    ]
    folder = "models--" + model_id.replace("/", "--")
    snapshot = None
    for root in roots:
        candidate = Path(root) / folder / "snapshots" / revision if root else None
        if candidate and candidate.is_dir():
            snapshot = candidate
            break
    if snapshot is None:
        raise FileNotFoundError(f"offline snapshot not found: {model_id}@{revision}")
    files = {}
    for path in sorted(snapshot.rglob("*")):
        if path.is_file():
            files[path.relative_to(snapshot).as_posix()] = {
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    return {
        "model_id": model_id,
        "revision": revision,
        "snapshot": str(snapshot),
        "files": files,
    }


def resource_census() -> dict:
    return {
        "utc": utc_now(),
        "gpu_processes": _capture([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]),
        "listening_tcp": _capture(["ss", "-ltnp"]),
        "disk": _capture(["df", "-B1", "."]),
    }


def launch_logged_process(
    argv: list[str], log_path: Path, *, env: dict, cwd: Path
):
    """Launch without a PIPE, so verbose children cannot deadlock on logging."""
    log_handle = log_path.open("w", buffering=1)
    process = subprocess.Popen(
        argv,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        cwd=str(cwd),
    )
    return process, log_handle


def wait_for_log_marker(
    process: subprocess.Popen, log_path: Path, marker: str, timeout: float
) -> tuple[bool, str]:
    """Poll a file-backed log with a real deadline and child-exit detection."""
    deadline = time.monotonic() + timeout
    text = ""
    while time.monotonic() < deadline:
        try:
            text = log_path.read_text(errors="replace")
        except OSError:
            text = ""
        if marker in text:
            return True, text
        if process.poll() is not None:
            return False, text
        time.sleep(0.1)
    return False, text


def stop_logged_process(
    process: subprocess.Popen, log_handle, log_path: Path, timeout: float = 60
) -> tuple[int, str]:
    """Terminate, escalate, definitively reap, close, and return the full log."""
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=timeout)
    log_handle.flush()
    log_handle.close()
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        text = ""
    return process.returncode, text


class ResourceLocks:
    """Acquire and record the canonical host/GPU locks for a complete run."""

    def __init__(self, gpu_index: str | None):
        root = Path("/tmp/djinn-resource-locks")
        self.specs = [
            (root / "host-performance.lock", fcntl.LOCK_EX, "exclusive"),
        ]
        if gpu_index is not None:
            self.specs.append(
                (root / f"gpu{gpu_index}.lock", fcntl.LOCK_EX, "exclusive")
            )
        self.handles = []
        self.records = []

    def __enter__(self):
        for path, operation, mode in self.specs:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("a+")
            started = time.monotonic()
            fcntl.flock(handle.fileno(), operation)
            acquired = time.monotonic()
            record = {
                "path": str(path), "mode": mode, "pid": os.getpid(),
                "acquired_utc": utc_now(),
                "wait_seconds": round(acquired - started, 6),
                "device": os.fstat(handle.fileno()).st_dev,
                "inode": os.fstat(handle.fileno()).st_ino,
            }
            self.handles.append(handle)
            self.records.append(record)
        return self

    def __exit__(self, _type, _value, _traceback):
        released = utc_now()
        for handle, record in reversed(list(zip(self.handles, self.records))):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
            record["released_utc"] = released


class ArtifactRun:
    """Stage a run privately, then atomically publish sealed evidence."""

    def __init__(self, final_path: Path, repo: Path, argv: list[str]):
        self.final = final_path.resolve()
        self.repo = repo.resolve()
        self.argv = argv
        # Capture before the run creates its own untracked reservation/staging
        # paths, otherwise the experiment would contaminate its dirty manifest.
        self.repository = repository_facts(self.repo)
        self.reservation = self.final.parent / f".{self.final.name}.reserved"
        self.stage = self.final.parent / (
            f".{self.final.name}.inprogress.{os.getpid()}.{uuid.uuid4().hex}"
        )
        self.started_utc = utc_now()
        self.provenance = {}

    def begin(self) -> Path:
        self.final.parent.mkdir(parents=True, exist_ok=True)
        if self.final.exists():
            raise FileExistsError(f"refusing existing artifact directory: {self.final}")
        descriptor = os.open(
            self.reservation, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
        try:
            os.write(descriptor, f"pid={os.getpid()} utc={self.started_utc}\n".encode())
        finally:
            os.close(descriptor)
        self.stage.mkdir(mode=0o700)
        return self.stage

    def write_initial_provenance(self, extra: dict | None = None) -> None:
        self.provenance = {
            "schema": "djinn.asplos.run/v1",
            "run_id": self.stage.name,
            "started_utc": self.started_utc,
            "argv": self.argv,
            "cwd": str(self.repo),
            "pid": os.getpid(),
            "repository": self.repository,
            "environment": environment_facts(),
            "gpu": gpu_facts(),
            "performance_state": performance_state_facts(),
            "rng": {
                "seeds": None,
                "complete": False,
                "note": "RNG provenance was not declared by the command wrapper.",
            },
            "preflight": resource_census(),
        }
        if extra:
            self.provenance.update(extra)
        self._write_provenance()

    def _write_provenance(self) -> None:
        (self.stage / "provenance.json").write_text(
            json.dumps(self.provenance, indent=2, sort_keys=True, default=str) + "\n"
        )

    def finalize(self, returncode: int, extra: dict | None = None) -> Path:
        self.provenance.update({
            "ended_utc": utc_now(),
            "returncode": returncode,
            "status": "passed" if returncode == 0 else "failed",
            "cleanup": resource_census(),
        })
        if extra:
            self.provenance.update(extra)
        freeze = _capture([sys.executable, "-m", "pip", "freeze", "--all"], self.repo)
        (self.stage / "pip-freeze.txt").write_text(freeze.get("stdout", ""))
        inspect = _capture([sys.executable, "-m", "pip", "inspect"], self.repo)
        (self.stage / "pip-inspect.json").write_text(inspect.get("stdout", ""))
        self._write_provenance()
        self._write_hash_manifest()
        if self.final.exists():
            raise FileExistsError(f"artifact destination appeared during run: {self.final}")
        os.rename(self.stage, self.final)
        self.reservation.unlink()
        self._make_read_only()
        return self.final

    def _write_hash_manifest(self) -> None:
        lines = []
        for path in sorted(self.stage.rglob("*")):
            if path.is_file() and path.name != "manifest.sha256":
                digest = sha256_file(path)
                lines.append(f"{digest}  {path.relative_to(self.stage).as_posix()}")
        (self.stage / "manifest.sha256").write_text("\n".join(lines) + "\n")

    def _make_read_only(self) -> None:
        for path in sorted(self.final.rglob("*"), reverse=True):
            path.chmod(0o555 if path.is_dir() else 0o444)
        self.final.chmod(0o555)

    def abandon_reservation(self) -> None:
        if self.reservation.exists():
            self.reservation.unlink()


def verify_artifact_manifest(artifact: Path) -> dict:
    """Verify both hashes and the complete sealed file set.

    ``sha256sum -c`` accepts unlisted extras. Publication verification must not:
    an added or replaced file changes the artifact even if every listed hash
    remains valid.
    """
    artifact = artifact.resolve()
    manifest = artifact / "manifest.sha256"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing artifact manifest: {manifest}")
    expected = {}
    for line_number, line in enumerate(manifest.read_text().splitlines(), 1):
        if not line:
            continue
        try:
            digest, relative = line.split("  ", 1)
        except ValueError as exc:
            raise ValueError(f"malformed manifest line {line_number}") from exc
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or relative in expected:
            raise ValueError(f"unsafe or duplicate manifest path: {relative!r}")
        expected[relative] = digest
    observed = {
        path.relative_to(artifact).as_posix()
        for path in artifact.rglob("*")
        if path.is_file() and path != manifest
    }
    missing = sorted(set(expected) - observed)
    extras = sorted(observed - set(expected))
    mismatched = []
    for relative in sorted(set(expected) & observed):
        path = artifact / relative
        if path.is_symlink() or sha256_file(path) != expected[relative]:
            mismatched.append(relative)
    result = {
        "ok": not (missing or extras or mismatched),
        "files": len(observed),
        "missing": missing,
        "extras": extras,
        "mismatched": mismatched,
    }
    if not result["ok"]:
        raise ValueError(f"artifact manifest verification failed: {result}")
    return result
