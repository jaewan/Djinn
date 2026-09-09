"""Sealed CPU-only combined focused regression qualification for R9-AA.

This does not re-run the GPU witness, overwrite historical captures, or claim
full-repository regression coverage. Every actual pytest node and phase is
recorded alongside complete stdout, JUnit XML, source copies and exit status.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, write_json

TARGETS = [
    "OSDI_Evaluation/resubmission_replay/turnover/test_contract.py",
    "OSDI_Evaluation/resubmission_replay/turnover/test_public.py",
    "OSDI_Evaluation/resubmission_replay/original_axes/test_common_endpoint.py",
    "tests/test_r9aa_turnover_service.py",
    "tests/test_r9aa_ring_turnover.py",
    "tests/test_gpu_serialization.py",
    "tests/test_explicit_model_registration.py",
    "tests/test_ring_registration_exclusivity.py",
    "tests/test_ring_resident_params_bound.py",
    "OSDI_Evaluation/resubmission_continuation/test_gpu_guard_cancellation.py",
    "OSDI_Evaluation/resubmission_composition/c3_boundary/test_cancellation_guard.py",
]


def pytest_arguments(out):
    return ["-q", "-ra", "--tb=long", "-o", "junit_family=xunit1",
            "--junitxml=" + str(out / "junit.xml"), *TARGETS]


def execute_pytest(out):
    """Child process: the environment is forced before importing torch/pytest."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU qualification requires CUDA_VISIBLE_DEVICES='' before process startup")
    import torch
    import pytest
    before = {"cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
              "cuda_initialized": torch.cuda.is_initialized(), "visible_gpu_count": torch.cuda.device_count()}
    if before["cuda_initialized"] or before["visible_gpu_count"] != 0:
        raise RuntimeError("CPU qualification unexpectedly sees or initialized CUDA")

    class Recorder:
        def __init__(self):
            self.collected, self.reports, self.collection_errors = [], [], []

        def pytest_collection_finish(self, session):
            self.collected = [item.nodeid for item in session.items]

        def pytest_collectreport(self, report):
            if report.failed:
                self.collection_errors.append({"nodeid": report.nodeid, "longrepr": str(report.longrepr)})

        def pytest_runtest_logreport(self, report):
            self.reports.append({"nodeid": report.nodeid, "phase": report.when,
                "outcome": report.outcome, "duration_s": report.duration,
                "wasxfail": getattr(report, "wasxfail", None),
                "longrepr": str(report.longrepr) if report.longrepr else None})

    recorder = Recorder()
    start = time.monotonic_ns()
    code = int(pytest.main(pytest_arguments(out), plugins=[recorder]))
    after = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
             "cuda_initialized": torch.cuda.is_initialized(), "visible_gpu_count": torch.cuda.device_count()}
    rows = []
    for nodeid in recorder.collected:
        reports = [r for r in recorder.reports if r["nodeid"] == nodeid]
        outcome = ("failed" if any(r["outcome"] == "failed" for r in reports)
                   else "skipped" if any(r["outcome"] == "skipped" for r in reports)
                   else "passed" if any(r["phase"] == "call" and r["outcome"] == "passed" for r in reports)
                   and any(r["phase"] == "teardown" and r["outcome"] == "passed" for r in reports)
                   else "incomplete")
        rows.append({"nodeid": nodeid, "outcome": outcome, "phases": reports})
    value = {"schema": "r9aa-focused-pytest-nodes/1", "collected_nodeids": recorder.collected,
             "nodes": rows, "collection_errors": recorder.collection_errors,
             "pytest_exit_code": code, "counts": dict(Counter(r["outcome"] for r in rows)),
             "elapsed_s": (time.monotonic_ns() - start) / 1e9,
             "environment_before": before, "environment_after": after,
             "python": sys.version, "python_executable": sys.executable,
             "pytest_version": pytest.__version__, "torch_version": torch.__version__}
    write_json(out / "nodes.json", value)
    return code


def source_boundary(out):
    manifest = json.loads((out / "source_manifest.json").read_text())
    rows = []
    for entry in manifest["files"]:
        original = Path(entry["original"])
        current = digest(original) if original.is_file() else None
        rows.append({"file": entry["file"], "original": entry["original"],
            "captured_sha256": entry["sha256"], "end_sha256": current,
            "same": current == entry["sha256"], "executable_python_source": original.suffix == ".py"})
    value = {"schema": "r9aa-focused-source-boundary/1", "rows": rows,
             "executable_sources_unchanged": all(r["same"] for r in rows if r["executable_python_source"]),
             "non_executable_context_changes": [r for r in rows if not r["same"] and not r["executable_python_source"]],
             "note": "Plan/prose may be edited after snapshot; their captured bytes remain historical context."}
    write_json(out / "source_boundary.json", value)
    return value


def qualify(out, timeout):
    out = out.resolve()
    missing = [name for name in TARGETS if not (REPO / name).is_file()]
    if missing:
        raise FileNotFoundError("missing requested focused tests: " + repr(missing))
    extra = [REPO / name for name in TARGETS] + list((REPO / "djinn").rglob("*.py"))
    for directory in (Path(__file__).parent, REPO / "OSDI_Evaluation/resubmission_replay/original_axes",
                      REPO / "OSDI_Evaluation/resubmission_composition/c3_boundary"):
        extra.extend(p for p in directory.iterdir() if p.is_file() and p.suffix in {".py", ".patch", ".json", ".md"})
    extra.append(REPO / "pyproject.toml")
    snapshot(out, extra=extra)
    command = [sys.executable, str(Path(__file__).resolve()), "_pytest", "--out", str(out)]
    forced = {"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPO), "PYTHONUNBUFFERED": "1",
              "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
              "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    write_json(out / "invocation.json", {"schema": "r9aa-focused-invocation/1", "command": command,
        "pytest_main_arguments": pytest_arguments(out), "cwd": str(REPO), "forced_environment": forced,
        "timeout_s": timeout, "targets": TARGETS, "gpu_execution_authorized": False})
    print(json.dumps({"snapshot_complete": str(out), "test_files": len(TARGETS)}), flush=True)
    exit_record = {"command": command, "returncode": None, "exception": None}
    result = {"schema": "r9aa-focused-integration/1", "qualified": False,
              "full_repository_suite": False, "gpu_qualification": False}
    started = time.monotonic_ns()
    try:
        with (out / "pytest.log").open("x") as log:
            process = subprocess.run(command, cwd=REPO, env=dict(os.environ, **forced),
                stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        exit_record["returncode"] = process.returncode
        nodes = json.loads((out / "nodes.json").read_text())
        xml_cases = list(ET.parse(out / "junit.xml").getroot().iter("testcase"))
        boundary = source_boundary(out)
        result.update(counts=nodes["counts"], collected=len(nodes["collected_nodeids"]), junit_cases=len(xml_cases),
            failures=[r["nodeid"] for r in nodes["nodes"] if r["outcome"] == "failed"],
            skips=[{"nodeid": r["nodeid"], "reasons": [p["longrepr"] for p in r["phases"] if p["outcome"] == "skipped"]}
                   for r in nodes["nodes"] if r["outcome"] == "skipped"],
            collection_errors=nodes["collection_errors"], source_unchanged=boundary["executable_sources_unchanged"],
            non_executable_context_changes=[r["original"] for r in boundary["non_executable_context_changes"]])
        result["qualified"] = (process.returncode == 0 and nodes["pytest_exit_code"] == 0
            and bool(nodes["collected_nodeids"]) and len(nodes["collected_nodeids"]) == len(set(nodes["collected_nodeids"]))
            and len(xml_cases) == len(nodes["collected_nodeids"]) and not nodes["collection_errors"]
            and not any(nodes["counts"].get(key, 0) for key in ("failed", "incomplete"))
            and boundary["executable_sources_unchanged"]
            and nodes["environment_before"] == nodes["environment_after"]
            and nodes["environment_after"] == {"cuda_visible_devices": "", "cuda_initialized": False, "visible_gpu_count": 0})
    except BaseException as exc:
        exit_record.update(exception=repr(exc), traceback=traceback.format_exc())
    finally:
        exit_record["elapsed_s"] = (time.monotonic_ns() - started) / 1e9
        write_json(out / "exit.json", exit_record)
        write_json(out / "summary.json", result)
        seal(out)
    print(json.dumps({"capture": str(out), **result}), flush=True)
    return 0 if result["qualified"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("run", "_pytest"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    return execute_pytest(args.out) if args.role == "_pytest" else qualify(args.out, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
