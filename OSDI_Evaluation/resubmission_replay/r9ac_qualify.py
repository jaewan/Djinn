"""R9-AC focused CPU qualification, reusing the established node/phase recorder.

Only the three new lane test files and bounded qualifier tests are selected.
Primary test nodes and pytest-subtests reports stay separate. No GPU/full suite.
"""
from __future__ import annotations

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

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, write_json
from OSDI_Evaluation.resubmission_replay.turnover import qualify_integration as shared
from OSDI_Evaluation.resubmission_replay.switching_compare.qualify import SubtestRecorder

SCHEMA = "r9ac-focused-cpu-qualification/1"
TARGETS = ["OSDI_Evaluation/resubmission_replay/" + name for name in (
    "execution_attribution/test_r9ac_attribution.py",
    "forward_overhead/test_r9ac_forward_overhead.py",
    "model_readiness/test_readiness.py",
    "test_r9ac_qualify.py",
)]
FORCED = {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": str(REPO), "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}


def pytest_arguments(out):
    previous = shared.TARGETS
    try:
        shared.TARGETS = list(TARGETS)
        return ["--import-mode=importlib", "-p", "no:cacheprovider", *shared.pytest_arguments(out)]
    finally:
        shared.TARGETS = previous


def execute_pytest(out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("R9-AC requires CUDA hidden before startup and Python -B")
    invocation = json.loads((out / "invocation.json").read_text())
    if (invocation.get("targets") != TARGETS
            or invocation.get("pytest_main_arguments") != pytest_arguments(out)):
        raise ValueError("exact prospective R9-AC target/argument inventory required")
    sys.path[:] = [str(REPO)] + [p for p in sys.path if p != str(REPO)]
    import pytest
    recorder, original_main = SubtestRecorder(), pytest.main
    original_targets = shared.TARGETS
    shared.TARGETS = list(TARGETS)

    def recorded(*args, **kwargs):
        if len(args) != 1 or args[0] != shared.pytest_arguments(out):
            raise RuntimeError("reused recorder changed its pytest arguments")
        # Restore before collection: importing this qualifier from its own tests
        # must not inherit an expanded target list or launch another qualification.
        shared.TARGETS = original_targets
        kwargs["plugins"] = list(kwargs.get("plugins") or []) + [recorder]
        return original_main(pytest_arguments(out), **kwargs)

    pytest.main = recorded
    try:
        return shared.execute_pytest(out)
    finally:
        pytest.main = original_main
        shared.TARGETS = original_targets
        write_json(out / "subtests.json", {"schema": SCHEMA,
            "primary_reports": recorder.primary, "subtest_reports": recorder.subtests,
            "subtest_counts": dict(Counter(r["outcome"] for r in recorder.subtests)),
            "sys_path_at_pytest": list(sys.path),
            "scope": "Subtest reports are not added to the collected primary-node count."})


def source_paths():
    paths = [Path(__file__).resolve(), HERE / "test_r9ac_qualify.py",
        Path(shared.__file__).resolve(), HERE / "switching_compare/qualify.py",
        REPO / "pyproject.toml"]
    paths += list((REPO / "djinn").rglob("*.py"))
    # Deliberately nonrecursive: model_readiness contains sealed captures.
    for directory in ("execution_attribution", "forward_overhead", "model_readiness",
                      "switching_compare", "switching_policy"):
        paths += [p for p in (HERE / directory).iterdir()
                  if p.is_file() and p.suffix in {".py", ".json", ".md"}]
    return sorted(set(paths))


def summarize(out, returncode, boundary):
    nodes = json.loads((out / "nodes.json").read_text())
    phases = json.loads((out / "subtests.json").read_text())
    xml = ET.parse(out / "junit.xml").getroot()
    cases = list(xml.iter("testcase"))
    suites = list(xml.iter("testsuite"))
    collected = nodes["collected_nodeids"]
    reports, subs = phases["primary_reports"], phases["subtest_reports"]
    by_node = {name: [r for r in reports if r["nodeid"] == name] for name in collected}
    expected_phases = Counter({"setup": 1, "call": 1, "teardown": 1})
    covered = {(case.get("file"), case.get("name")) for case in cases}
    missing = [name for name in collected
        if (name.split("::", 1)[0], name.rsplit("::", 1)[-1]) not in covered]
    problems = {name: sum(len(case.findall(name)) for case in cases)
                for name in ("failure", "error", "skipped")}
    cpu = {"cuda_visible_devices": "", "cuda_initialized": False, "visible_gpu_count": 0}
    checks = {
        "pytest_exit_zero": returncode == nodes["pytest_exit_code"] == 0,
        "exact_unique_collected_inventory": bool(collected) and len(collected) == len(set(collected))
            and [r["nodeid"] for r in nodes["nodes"]] == collected
            and {name.split("::", 1)[0] for name in collected} == set(TARGETS),
        "complete_primary_phases": bool(by_node) and set(by_node) == {r["nodeid"] for r in reports}
            and all(Counter(r["phase"] for r in rows) == expected_phases
                    and all(r["outcome"] == "passed" for r in rows) for rows in by_node.values()),
        "all_nodes_passed": nodes["counts"] == {"passed": len(collected)},
        "no_collection_errors": not nodes["collection_errors"],
        "subtests_passed_and_owned": all(r["phase"] == "call" and r["outcome"] == "passed"
            and r["nodeid"] in by_node for r in subs)
            and phases["subtest_counts"] == dict(Counter(r["outcome"] for r in subs)),
        "junit_covers_primary_nodes": len(cases) == len(collected) and not missing and not any(problems.values()),
        "cuda_hidden_and_uninitialized": nodes["environment_before"] == nodes["environment_after"] == cpu,
        "executable_sources_unchanged": boundary["executable_sources_unchanged"],
        "execution_inputs_unchanged": not any(Path(r["original"]).suffix in
            {".json", ".toml", ".yaml", ".yml"}
            for r in boundary["non_executable_context_changes"]),
    }
    return {"schema": SCHEMA, "qualified": all(checks.values()), "checks": checks,
        "primary_collected": len(collected), "primary_counts": nodes["counts"],
        "subtest_reports": len(subs), "subtest_counts": phases["subtest_counts"],
        "junit_testcase_elements": len(cases),
        "junit_reported_tests": sum(int(s.get("tests", 0)) for s in suites),
        "junit_problems": problems, "junit_missing_primary_nodes": missing,
        "collection_errors": nodes["collection_errors"], "elapsed_s": nodes["elapsed_s"],
        "non_executable_context_changes": boundary["non_executable_context_changes"],
        "full_repository_suite": False, "old_382_test_suite_rerun": False, "gpu_qualification": False}


def qualify(out, timeout):
    out = out.resolve()
    if timeout <= 0 or not all((REPO / name).is_file() for name in TARGETS):
        raise ValueError("positive timeout and all exact test files required")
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
            process = subprocess.run(command, cwd=REPO, env=dict(os.environ, **FORCED),
                stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        exit_record["returncode"] = process.returncode
        result = summarize(out, process.returncode, shared.source_boundary(out))
    except BaseException as exc:
        exit_record.update(exception=repr(exc), traceback=traceback.format_exc())
    finally:
        if not (out / "source_boundary.json").exists():
            shared.source_boundary(out)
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
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    return execute_pytest(args.out.resolve()) if args.role == "_pytest" else qualify(args.out, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
