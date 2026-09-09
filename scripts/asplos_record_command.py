"""Run one acceptance command and publish a sealed provenance artifact."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from asplos_experiment import (
    ArtifactRun,
    ResourceLocks,
    huggingface_snapshot_facts,
    resource_census,
    utc_now,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument(
        "--gpu-index",
        default=None,
        help="also hold the canonical exclusive lock for this GPU index",
    )
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument(
        "--rng-seeds",
        default=None,
        help="comma-separated RNG seeds used by the recorded command",
    )
    parser.add_argument("--rng-note", default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        parser.error("a command is required after --")
    if args.gpu_index is not None and not args.gpu_index.isdigit():
        parser.error("--gpu-index must be one physical device index")
    if bool(args.model_id) != bool(args.model_revision):
        parser.error("--model-id and --model-revision must be supplied together")

    artifact = ArtifactRun(Path(args.report), REPO_ROOT, sys.argv)
    stage = artifact.begin()
    locks = None
    process = None
    stdout_handle = None
    stderr_handle = None
    cleanup_while_locked = None
    model_facts = None
    try:
        with ResourceLocks(args.gpu_index) as locks:
            extra = {
                "locks": locks.records,
                "recorded_command": command,
                "command_started_utc": utc_now(),
            }
            if args.model_id:
                model_facts = huggingface_snapshot_facts(
                    args.model_id, args.model_revision
                )
                extra["model"] = {
                    **model_facts,
                    "network_policy": "offline-cache-only",
                }
            if args.rng_seeds:
                seeds = [int(value) for value in args.rng_seeds.split(",")]
                extra["rng"] = {
                    "seeds": seeds,
                    "complete": True,
                    "note": args.rng_note or "Declared by command wrapper.",
                }
            artifact.write_initial_provenance(extra)
            stdout_handle = (stage / "stdout.log").open("w")
            stderr_handle = (stage / "stderr.log").open("w")
            command_env = os.environ.copy()
            command_env["DJINN_RECORDED_ARTIFACT_DIR"] = str(stage)
            if model_facts is not None:
                command_env["DJINN_EXPECTED_MODEL_MANIFEST_JSON"] = json.dumps(
                    model_facts, sort_keys=True
                )
            process = subprocess.Popen(
                command,
                cwd=str(REPO_ROOT),
                env=command_env,
                stdout=stdout_handle,
                stderr=stderr_handle,
                text=True,
            )
            returncode = process.wait()
            stdout_handle.close()
            stderr_handle.close()
            stdout_handle = stderr_handle = None
            cleanup_while_locked = resource_census()
        published = artifact.finalize(
            returncode,
            {
                "locks": locks.records,
                "command_ended_utc": utc_now(),
                "cleanup": cleanup_while_locked,
                "cleanup_captured_while_locked": True,
            },
        )
    except BaseException as exc:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=30)
        for handle in (stdout_handle, stderr_handle):
            if handle is not None:
                handle.close()
        try:
            if artifact.stage.exists():
                (artifact.stage / "fatal_error.txt").write_text(repr(exc) + "\n")
                artifact.finalize(
                    70,
                    {
                        "locks": locks.records if locks else [],
                        "fatal_error": repr(exc),
                    },
                )
            else:
                artifact.abandon_reservation()
        except Exception as finalize_exc:
            print(f"could not finalize failed artifact: {finalize_exc}", file=sys.stderr)
        raise

    print(f"sealed artifact written to {published}")
    return returncode


if __name__ == "__main__":
    sys.exit(main())
