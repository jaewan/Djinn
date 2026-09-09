"""Focused R9-AD CPU capture, reusing the qualified node/subtest recorder.

Only this pilot's two new test files and bounded wrapper controls are selected.
The explicit child entrypoint is this file; no module __file__ is replaced.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, write_json
from OSDI_Evaluation.resubmission_replay import r9ac_qualify as machinery

SCHEMA = "r9ad-focused-cpu-qualification/1"
TARGETS = [str((HERE / name).relative_to(REPO)) for name in (
    "test_r9ad_switching_pilot.py", "test_r9ad_flow_and_reduction.py",
    "test_r9ad_qualify.py",
)]
FORCED = dict(machinery.FORCED)


@contextmanager
def selected_scope():
    """Process-local configuration; restored even if child collection fails."""
    previous = machinery.TARGETS, machinery.SCHEMA
    machinery.TARGETS, machinery.SCHEMA = list(TARGETS), SCHEMA
    try:
        yield
    finally:
        machinery.TARGETS, machinery.SCHEMA = previous


def pytest_arguments(out):
    with selected_scope():
        return machinery.pytest_arguments(out)


def execute_pytest(out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("R9-AD requires CUDA hidden before startup and Python -B")
    invocation = json.loads((out / "invocation.json").read_text())
    if (invocation.get("schema") != SCHEMA or invocation.get("targets") != TARGETS
            or invocation.get("pytest_main_arguments") != pytest_arguments(out)):
        raise ValueError("exact prospective R9-AD target/argument inventory required")
    with selected_scope():
        return machinery.execute_pytest(out)


def source_paths():
    paths = [Path(__file__).resolve(), Path(machinery.__file__).resolve(),
             Path(machinery.shared.__file__).resolve(), REPO / "pyproject.toml"]
    paths += list((REPO / "djinn").rglob("*.py"))
    # Direct package files only: never recurse into sealed source snapshots.
    for directory in (HERE, HERE.parent / "switching_compare", HERE.parent / "switching_policy"):
        paths += [path for path in directory.iterdir()
                  if path.is_file() and path.suffix in {".py", ".json", ".md"}]
    return sorted(set(paths))


def summarize(out, returncode, boundary):
    with selected_scope():
        result = machinery.summarize(out, returncode, boundary)
    result.update(old_115_test_suite_rerun=False, selected_test_files=list(TARGETS),
                  interpretation="CPU adapter/reducer/runner checks only; no 200-request GPU qualification")
    return result


def qualify(out, timeout):
    out = out.resolve()
    if timeout <= 0 or not all((REPO / name).is_file() for name in TARGETS):
        raise ValueError("positive timeout and all exact pilot test files required")
    snapshot(out, source_paths())
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "_pytest", "--out", str(out)]
    write_json(out / "invocation.json", {"schema": SCHEMA, "command": command,
        "targets": list(TARGETS), "pytest_main_arguments": pytest_arguments(out),
        "cwd": str(REPO), "forced_environment": FORCED, "timeout_s": timeout,
        "gpu_execution_authorized": False})
    exit_record = {"command": command, "returncode": None, "exception": None}
    result = {"schema": SCHEMA, "qualified": False, "gpu_qualification": False}
    start = time.monotonic_ns()
    try:
        with (out / "pytest.log").open("x") as stream:
            completed = subprocess.run(command, cwd=REPO, env=dict(os.environ, **FORCED),
                stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        exit_record["returncode"] = completed.returncode
        result = summarize(out, completed.returncode, machinery.shared.source_boundary(out))
    except BaseException as exc:
        exit_record.update(exception=repr(exc), traceback=traceback.format_exc())
    finally:
        if not (out / "source_boundary.json").exists():
            machinery.shared.source_boundary(out)
        exit_record["elapsed_s"] = (time.monotonic_ns() - start) / 1e9
        write_json(out / "exit.json", exit_record)
        write_json(out / "summary.json", result)
        seal(out)
    print(json.dumps({"out": str(out), "manifest_sha256": digest(out / "manifest.json"), **result}))
    return 0 if result["qualified"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("run", "_pytest"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    return execute_pytest(args.out.resolve()) if args.role == "_pytest" else qualify(args.out, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
