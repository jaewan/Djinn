#!/usr/bin/env python3
"""Exclusive, atomic launcher for the frozen v1.1 mutable-memory campaign."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "asplos_guarded_capsule_mutable_memory_run.py"
DEFAULT_RESNET_PYTHON = (
    ROOT.parent / ".venv-six-natural-2d0a544" / "bin" / "python"
)
ARM_ORDERS = (
    ("capsule_clear", "capsule_retain", "native"),
    ("capsule_retain", "native", "capsule_clear"),
    ("native", "capsule_clear", "capsule_retain"),
)
ARM_RECORD = {
    "native": "word_lm_native_memory",
    "capsule_clear": "word_lm_capsule_clear_memory",
    "capsule_retain": "word_lm_capsule_retain_memory",
}


def process_start_ticks(pid: int) -> int:
    payload = Path(f"/proc/{pid}/stat").read_text()
    return int(payload[payload.rfind(")") + 2:].split()[19])


def campaign_plan() -> list[dict[str, Any]]:
    plan = [{
        "launch_index": 0, "record": "word_lm_effect_gate",
        "repetition": 0, "order_position": 0, "python_role": "word",
    }]
    launch_index = 1
    for repetition in range(5):
        for position, arm in enumerate(ARM_ORDERS[repetition % len(ARM_ORDERS)]):
            plan.append({
                "launch_index": launch_index, "record": ARM_RECORD[arm],
                "arm": arm, "repetition": repetition,
                "order_position": position, "python_role": "word",
            })
            launch_index += 1
    for repetition in range(5):
        plan.append({
            "launch_index": launch_index, "record": "resnet18_effect_gate",
            "repetition": repetition, "order_position": 0,
            "python_role": "resnet",
        })
        launch_index += 1
    assert launch_index == 21
    return plan


def _atomic_json(path: Path, value: Any) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def create_output_directory(path: Path) -> None:
    # No reuse, resume, overwrite, or implicit merge of campaign directories.
    path.mkdir(parents=True, exist_ok=False)


def absolute_executable(path: Path) -> Path:
    """Make a command path absolute without dereferencing a venv symlink."""
    return Path(os.path.abspath(os.fspath(path)))


def run_campaign(output: Path, *, word_python: Path, resnet_python: Path) -> None:
    word_python = absolute_executable(word_python)
    resnet_python = absolute_executable(resnet_python)
    for executable in (word_python, resnet_python):
        if not executable.is_file():
            raise FileNotFoundError(executable)
    create_output_directory(output)
    campaign_uuid = str(uuid.uuid4())
    start_utc = datetime.now(timezone.utc).isoformat()
    parent_pid = os.getpid()
    parent_ticks = process_start_ticks(parent_pid)
    plan = campaign_plan()
    manifest = {
        "schema": "djinn.mutable-memory.campaign/v1",
        "status": "RUNNING_NOT_A_RESULT", "campaign_uuid": campaign_uuid,
        "start_utc": start_utc, "parent_pid": parent_pid,
        "parent_process_start_ticks": parent_ticks,
        "word_python": str(word_python), "resnet_python": str(resnet_python),
        "plan": plan, "completed_launches": [],
    }
    _atomic_json(output / "campaign_manifest.json", manifest)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT)
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for item in plan:
        python = word_python if item["python_role"] == "word" else resnet_python
        command = [
            str(python), str(RUNNER), "--record", item["record"],
            "--repetition", str(item["repetition"]),
            "--order-position", str(item["order_position"]),
            "--campaign-uuid", campaign_uuid,
            "--launch-index", str(item["launch_index"]),
            "--campaign-start-utc", start_utc,
            "--campaign-parent-pid", str(parent_pid),
            "--campaign-parent-start-ticks", str(parent_ticks),
            "--campaign-word-python", str(word_python),
            "--campaign-resnet-python", str(resnet_python),
        ]
        completed = subprocess.run(
            command, cwd=ROOT, env=environment, text=True,
            capture_output=True, check=False,
        )
        stem = f"{item['launch_index']:02d}_{item['record']}_r{item['repetition']}"
        if completed.returncode != 0:
            _atomic_json(output / f"{stem}.failure.json", {
                "returncode": completed.returncode, "command": command,
                "stdout": completed.stdout, "stderr": completed.stderr,
            })
            manifest["status"] = "FAILED_NOT_A_RESULT"
            manifest["failed_launch"] = item
            _atomic_json(output / "campaign_manifest.json", manifest)
            raise RuntimeError(f"campaign child failed at launch {item['launch_index']}")
        try:
            raw = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            manifest["status"] = "FAILED_NOT_A_RESULT"
            manifest["failed_launch"] = item
            _atomic_json(output / "campaign_manifest.json", manifest)
            raise RuntimeError("campaign child did not emit one JSON record") from error
        _atomic_json(output / f"{stem}.json", raw)
        if completed.stderr:
            _atomic_json(output / f"{stem}.stderr.json", {"stderr": completed.stderr})
        manifest["completed_launches"].append(item["launch_index"])
        _atomic_json(output / "campaign_manifest.json", manifest)
    manifest["status"] = "RAW_COMPLETE_NOT_FINALIZED"
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(output / "campaign_manifest.json", manifest)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--word-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--resnet-python", type=Path, default=DEFAULT_RESNET_PYTHON)
    args = parser.parse_args()
    run_campaign(
        args.output.resolve(), word_python=args.word_python,
        resnet_python=args.resnet_python,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
