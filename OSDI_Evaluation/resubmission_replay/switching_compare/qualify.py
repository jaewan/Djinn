"""Sealed, focused CPU qualification of the R9-AA and R9-AB packets.

Reuse R9-AA's pytest execution, node/phase Recorder and argument construction.
An additional child-only recorder distinguishes subtest reports from collected
test nodes: JUnit's reported test count need not equal its testcase elements or
pytest's collected count. No full-repository suite or GPU acquisition is run.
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

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, write_json
from OSDI_Evaluation.resubmission_replay.turnover import qualify_integration as shared

SCHEMA = "r9ab-focused-qualification/1"
# The historical AA tests use bare `contract` and `test_contract` imports.
# Importlib separates test-module names but intentionally does not add their
# directories to sys.path. Declare that one inherited import root explicitly.
FOCUSED_PYTHONPATH = os.pathsep.join((str(REPO), str(HERE.parent / "turnover")))
MANDATORY = tuple(shared.TARGETS) + tuple(
    str((HERE / name).relative_to(REPO)) for name in
    ("test_contract.py", "test_baseline.py", "test_public.py", "test_reduce.py", "test_qualify.py"))
OPTIONAL = tuple(str((HERE / name).relative_to(REPO)) for name in
    ("test_overhead_probe.py", "test_execution_mode_probe.py"))
RUNNER_REGRESSION_TARGETS = [
    "OSDI_Evaluation/resubmission_replay/turnover/test_contract.py",
    "OSDI_Evaluation/resubmission_replay/turnover/test_public.py",
    "OSDI_Evaluation/resubmission_replay/switching_compare/test_contract.py",
    "OSDI_Evaluation/resubmission_replay/switching_compare/test_public.py",
]


def select_targets():
    missing = [name for name in MANDATORY if not (REPO / name).is_file()]
    if missing:
        raise FileNotFoundError("missing mandatory focused tests: " + repr(missing))
    return list(MANDATORY) + [name for name in OPTIONAL if (REPO / name).is_file()]


def set_targets(targets):
    if (len(targets) != len(set(targets)) or not set(MANDATORY) <= set(targets)
            or not set(targets) <= set(MANDATORY + OPTIONAL)):
        raise ValueError("focused target inventory changed")
    shared.TARGETS = list(targets)


def pytest_arguments(out, targets):
    previous = shared.TARGETS
    try:
        set_targets(targets)
        # Several packets deliberately reuse test_contract.py/test_public.py.
        # Prepend mode aliases them to one module; importlib preserves the
        # distinct paths without deleting user bytecode or renaming test files.
        return ["--import-mode=importlib", *shared.pytest_arguments(out)]
    finally:
        shared.TARGETS = previous


def prepare_legacy_test_imports():
    # Running this file directly puts switching_compare ahead of PYTHONPATH.
    # AA's bare imports must resolve to AA, not the unrelated AB contract.
    legacy = str(HERE.parent / "turnover")
    sys.path[:] = [legacy, str(REPO)] + [p for p in sys.path if p not in {legacy, str(REPO)}]
    loaded = sys.modules.get("contract")
    if loaded is not None and Path(getattr(loaded, "__file__", "")).resolve() != Path(legacy) / "contract.py":
        raise RuntimeError("legacy contract was already imported from the wrong packet")


class SubtestRecorder:
    """Preserve primary phases and actual subtest reports without conflating them."""
    def __init__(self):
        self.primary, self.subtests = [], []

    def pytest_runtest_logreport(self, report):
        row = {"nodeid": report.nodeid, "phase": report.when,
            "outcome": report.outcome, "duration_s": report.duration,
            "report_type": type(report).__name__,
            "longrepr": str(report.longrepr) if report.longrepr else None}
        context = getattr(report, "context", None)
        if type(report).__name__ in {"SubtestReport", "SubTestReport"}:
            row["context"] = {"message": repr(getattr(context, "msg", None)),
                "arguments": {str(k): repr(v) for k, v in
                    getattr(context, "kwargs", {}).items()}}
            self.subtests.append(row)
        else:
            self.primary.append(row)


def execute_pytest(out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("child requires CUDA hidden before startup and Python -B")
    invocation = json.loads((out / "invocation.json").read_text())
    previous_targets = shared.TARGETS
    regression = invocation.get("runner_regression", False)
    collect_only = invocation.get("collection_only", False)
    import_mode = invocation.get("import_mode", "importlib")
    if type(regression) is not bool or type(collect_only) is not bool:
        raise ValueError("runner scope flags must be booleans")
    if regression:
        if invocation["targets"] != RUNNER_REGRESSION_TARGETS or import_mode not in {"importlib", "prepend"}:
            raise ValueError("runner regression is restricted to the four duplicate-name files")
        shared.TARGETS = list(RUNNER_REGRESSION_TARGETS)
    else:
        if collect_only or import_mode != "importlib":
            raise ValueError("complete qualification requires execution with importlib")
        set_targets(invocation["targets"])
    prepare_legacy_test_imports()
    import_path = list(sys.path)
    import pytest
    recorder, original_main = SubtestRecorder(), pytest.main

    def with_subtest_recorder(*args, **kwargs):
        # The shared runner has now constructed its complete argument list.
        # Restore the helper's original targets BEFORE test-module imports, so
        # importing this qualifier from its own regression test cannot inherit
        # an already-expanded list and duplicate the R9-AB targets.
        shared.TARGETS = previous_targets
        if len(args) != 1 or not isinstance(args[0], list):
            raise RuntimeError("shared pytest invocation shape changed")
        args = (["--import-mode=" + import_mode,
                 *(["--collect-only"] if collect_only else []), *args[0]],)
        kwargs["plugins"] = list(kwargs.get("plugins") or []) + [recorder]
        return original_main(*args, **kwargs)

    # The shared runner owns its nested Recorder and writes nodes.json exactly
    # once. Add a plugin without copying that execution loop or editing it.
    pytest.main = with_subtest_recorder
    try:
        return shared.execute_pytest(out)
    finally:
        pytest.main = original_main
        shared.TARGETS = previous_targets
        write_json(out / "subtests.json", {"schema": SCHEMA,
            "primary_reports": recorder.primary, "subtest_reports": recorder.subtests,
            "subtest_counts": dict(Counter(r["outcome"] for r in recorder.subtests)),
            "sys_path_at_pytest_start": import_path,
            "legacy_contract_file": getattr(sys.modules.get("contract"), "__file__", None),
            "runner_regression": regression, "collection_only": collect_only,
            "note": "Subtests are reported separately, never added to collected test-node passes."})


def evidence_inputs():
    from OSDI_Evaluation.resubmission_replay.switching_compare.mutation_audit import capture_paths
    records = []
    for directory in capture_paths():
        for path in (directory / "manifest.json",
                     directory.parent / (directory.name + ".guard.status.json"),
                     directory.parent / (directory.name + ".guard.census.jsonl")):
            records.append({"path": str(path.resolve()),
                "sha256": digest(path) if path.is_file() else None})
    return records


def summarize(out, returncode, boundary):
    nodes = json.loads((out / "nodes.json").read_text())
    subtests = json.loads((out / "subtests.json").read_text())
    invocation = json.loads((out / "invocation.json").read_text())
    root = ET.parse(out / "junit.xml").getroot()
    cases = list(root.iter("testcase"))
    suites = list(root.iter("testsuite"))
    collected = nodes["collected_nodeids"]
    primary = subtests["primary_reports"]
    subs = subtests["subtest_reports"]
    phases = {nodeid: [r for r in primary if r["nodeid"] == nodeid] for nodeid in collected}
    complete_primary = all(Counter(r["phase"] for r in reports) ==
        Counter({"setup": 1, "call": 1, "teardown": 1})
        and all(r["outcome"] == "passed" for r in reports) for reports in phases.values())
    # xunit1 preserves file + name. Several collected class methods may share
    # these fields; the authoritative exact node identities remain nodes.json.
    case_keys = {(c.get("file"), c.get("name")) for c in cases}
    missing_xml = [nodeid for nodeid in collected
        if (nodeid.split("::", 1)[0], nodeid.rsplit("::", 1)[-1]) not in case_keys]
    xml_problem_tags = {name: sum(len(c.findall(name)) for c in cases)
                        for name in ("failure", "error", "skipped")}
    nested_runs = []
    for case in cases:
        properties = {p.get("name"): p.get("value") for p in case.findall("properties/property")
                      if p.get("name", "").startswith("nested_pytest_")}
        if properties:
            nested_runs.append({"parent_test": case.get("name"),
                **{k: v for k, v in properties.items() if k != "nested_pytest_stdout"},
                "full_output": "junit.xml property nested_pytest_stdout"})
    expected_environment = {"cuda_visible_devices": "", "cuda_initialized": False,
                            "visible_gpu_count": 0}
    input_before = json.loads((out / "evidence_inputs.json").read_text())
    input_after = evidence_inputs()
    write_json(out / "evidence_inputs_after.json", input_after)
    checks = {
        "pytest_exit_zero": returncode == nodes["pytest_exit_code"] == 0,
        "complete_unique_node_inventory": bool(collected)
            and len(collected) == len(set(collected))
            and [r["nodeid"] for r in nodes["nodes"]] == collected,
        "all_selected_files_collected": {n.split("::", 1)[0] for n in collected} == set(invocation["targets"]),
        "no_collection_errors": not nodes["collection_errors"],
        "primary_phases_complete_and_passed": complete_primary
            and {r["nodeid"] for r in primary} == set(collected),
        "all_nodes_passed_without_skips": nodes["counts"] == {"passed": len(collected)},
        "subtests_passed_and_owned": all(r["outcome"] == "passed" and r["phase"] == "call"
            and r["nodeid"] in phases for r in subs),
        "junit_covers_nodes_without_problems": bool(cases) and not missing_xml and not any(xml_problem_tags.values()),
        "cuda_remained_uninitialized_and_hidden": nodes["environment_before"] ==
            nodes["environment_after"] == expected_environment,
        "executable_sources_unchanged": boundary["executable_sources_unchanged"],
        "saved_evidence_identity_unchanged": input_before == input_after,
    }
    return {"schema": SCHEMA, "qualified": all(checks.values()), "checks": checks,
        "full_repository_suite": False, "gpu_qualification": False,
        "counts": nodes["counts"], "collected": len(collected),
        "subtest_counts": subtests["subtest_counts"], "subtest_reports": len(subs),
        "nested_pytest_runs_not_added_to_primary_counts": nested_runs,
        "junit_testcase_elements": len(cases),
        "junit_reported_tests": sum(int(s.get("tests", "0")) for s in suites),
        "junit_problem_tags": xml_problem_tags, "junit_unrepresented_nodes": missing_xml,
        "failures": [r["nodeid"] for r in nodes["nodes"] if r["outcome"] == "failed"],
        "skips": [{"nodeid": r["nodeid"], "phases": r["phases"]}
                  for r in nodes["nodes"] if r["outcome"] == "skipped"],
        "collection_errors": nodes["collection_errors"],
        "optional_tests_absent_at_snapshot": invocation["optional_tests_absent_at_snapshot"],
        "non_executable_context_changes": boundary["non_executable_context_changes"],
        "scope": "Only the recorded focused files; skips or missing saved evidence do not qualify complete coverage."}


def qualify(out, timeout):
    if timeout <= 0:
        raise ValueError("positive timeout required")
    out = out.resolve()
    targets = select_targets()
    extra = [REPO / name for name in targets] + list((REPO / "djinn").rglob("*.py"))
    for directory in (HERE, HERE.parent / "turnover", HERE.parent / "switching_policy",
                      HERE.parent / "original_axes", REPO / "OSDI_Evaluation/resubmission_composition/c3_boundary"):
        extra.extend(p for p in directory.iterdir() if p.is_file()
                     and p.suffix in {".py", ".patch", ".json", ".md"})
    # Include pytest configuration and any ancestor conftest.py actually found.
    extra.append(REPO / "pyproject.toml")
    for name in targets:
        parent = (REPO / name).parent
        while parent.is_relative_to(REPO):
            extra.extend(p for p in (parent / "conftest.py", parent / "__init__.py") if p.is_file())
            parent = parent.parent
    extra.extend(p for p in (REPO / "pytest.ini", REPO / "setup.cfg", REPO / "tox.ini") if p.is_file())
    snapshot(out, extra=extra)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "_pytest", "--out", str(out)]
    forced = {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": FOCUSED_PYTHONPATH,
        "PYTHONUNBUFFERED": "1", "PYTEST_ADDOPTS": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false"}
    write_json(out / "invocation.json", {"schema": SCHEMA, "command": command,
        "pytest_main_arguments": pytest_arguments(out, targets), "cwd": str(REPO),
        "forced_environment": forced, "timeout_s": timeout, "targets": targets,
        "runner_regression": False, "collection_only": False, "import_mode": "importlib",
        "legacy_test_import_root": str(HERE.parent / "turnover"),
        "optional_tests_absent_at_snapshot": [p for p in OPTIONAL if p not in targets],
        "gpu_execution_authorized": False})
    write_json(out / "evidence_inputs.json", evidence_inputs())
    print(json.dumps({"snapshot_complete": str(out), "test_files": len(targets)}), flush=True)
    result = {"schema": SCHEMA, "qualified": False, "full_repository_suite": False, "gpu_qualification": False}
    exit_record = {"command": command, "returncode": None, "exception": None}
    started = time.monotonic_ns()
    try:
        with (out / "pytest.log").open("x") as log:
            process = subprocess.run(command, cwd=REPO, env=dict(os.environ, **forced),
                stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        exit_record["returncode"] = process.returncode
    except BaseException as exc:
        exit_record.update(exception=repr(exc), traceback=traceback.format_exc())
    finally:
        try:
            boundary = shared.source_boundary(out)
            result = summarize(out, exit_record["returncode"], boundary)
        except BaseException as exc:
            result.update(reduction_error=repr(exc), reduction_traceback=traceback.format_exc())
        exit_record["elapsed_s"] = (time.monotonic_ns() - started) / 1e9
        write_json(out / "exit.json", exit_record)
        write_json(out / "summary.json", result)
        seal(out)
    print(json.dumps({"capture": str(out), "qualified": result["qualified"],
        "counts": result.get("counts"), "subtest_counts": result.get("subtest_counts"),
        "failed_checks": [k for k, ok in result.get("checks", {}).items() if not ok],
        "collection_errors": result.get("collection_errors"),
        "reduction_error": result.get("reduction_error")}), flush=True)
    return 0 if result["qualified"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("run", "_pytest", "dry-run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.role == "dry-run":
        targets = select_targets()
        print(json.dumps({"schema": SCHEMA, "gpu_execution": False, "targets": targets,
            "optional_tests_absent": [p for p in OPTIONAL if p not in targets]}))
        return 0
    return execute_pytest(args.out) if args.role == "_pytest" else qualify(args.out, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
