"""Bounded wrapper controls, never a recursive run of the selected suite."""
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from OSDI_Evaluation.resubmission_replay.switching_pilot import qualify as q


def records(out):
    names = [path + "::sample" for path in q.TARGETS]
    cpu = {"cuda_visible_devices": "", "cuda_initialized": False, "visible_gpu_count": 0}
    nodes = {"collected_nodeids": names, "nodes": [{"nodeid": name} for name in names],
        "counts": {"passed": len(names)}, "pytest_exit_code": 0, "collection_errors": [],
        "environment_before": cpu, "environment_after": dict(cpu), "elapsed_s": .1}
    phases = {"primary_reports": [{"nodeid": name, "phase": phase, "outcome": "passed"}
            for name in names for phase in ("setup", "call", "teardown")],
        "subtest_reports": [{"nodeid": names[0], "phase": "call", "outcome": "passed"}],
        "subtest_counts": {"passed": 1}}
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite", tests=str(len(names) + 1))
    for name in names:
        path, function = name.split("::")
        ET.SubElement(suite, "testcase", file=path, name=function)
    ET.ElementTree(root).write(out / "junit.xml")
    return nodes, phases


def summarize(out, nodes, phases, boundary=None):
    q.write_json(out / "nodes.json", nodes)
    q.write_json(out / "subtests.json", phases)
    return q.summarize(out, 0, boundary or {"executable_sources_unchanged": True,
                                          "non_executable_context_changes": []})


def test_primary_nodes_and_subtests_stay_separate(tmp_path):
    result = summarize(tmp_path, *records(tmp_path))
    assert result["qualified"]
    assert result["primary_collected"] == result["junit_testcase_elements"] == 3
    assert result["subtest_reports"] == 1 and result["junit_reported_tests"] == 4
    assert result["selected_test_files"] == q.TARGETS
    assert result["old_115_test_suite_rerun"] is result["old_382_test_suite_rerun"] is False


@pytest.mark.parametrize("mutation", ["old_targets", "missing_phase", "failed_subtest",
                                      "foreign_subtest", "cuda_initialized", "source_drift", "input_drift"])
def test_missing_or_changed_evidence_refuses(tmp_path, mutation):
    nodes, phases = records(tmp_path)
    boundary = {"executable_sources_unchanged": True, "non_executable_context_changes": []}
    if mutation == "old_targets": nodes["collected_nodeids"][0] = "other/test_old.py::sample"
    elif mutation == "missing_phase": phases["primary_reports"].pop()
    elif mutation == "failed_subtest": phases["subtest_reports"][0]["outcome"] = "failed"
    elif mutation == "foreign_subtest": phases["subtest_reports"][0]["nodeid"] = "other/test_old.py::sample"
    elif mutation == "cuda_initialized": nodes["environment_after"]["cuda_initialized"] = True
    elif mutation == "source_drift": boundary["executable_sources_unchanged"] = False
    else: boundary["non_executable_context_changes"] = [{"original": "switching_pilot/protocol.json"}]
    assert not summarize(tmp_path, nodes, phases, boundary)["qualified"]


def test_selected_scope_restores_globals_without_entrypoint_replacement(tmp_path):
    before = q.machinery.TARGETS, q.machinery.SCHEMA, q.machinery.__file__
    with pytest.raises(RuntimeError, match="injected"):
        with q.selected_scope():
            assert q.machinery.TARGETS == q.TARGETS
            assert q.machinery.SCHEMA == q.SCHEMA
            assert q.machinery.__file__ == before[2]
            raise RuntimeError("injected")
    assert q.machinery.TARGETS is before[0]
    assert (q.machinery.SCHEMA, q.machinery.__file__) == before[1:]
    args = q.pytest_arguments(tmp_path)
    assert args[:3] == ["--import-mode=importlib", "-p", "no:cacheprovider"]
    assert args[-len(q.TARGETS):] == q.TARGETS


def test_actual_own_child_entrypoint_refuses_changed_inventory(tmp_path):
    q.write_json(tmp_path / "invocation.json", {"schema": q.SCHEMA, "targets": [],
        "pytest_main_arguments": q.pytest_arguments(tmp_path)})
    completed = subprocess.run([sys.executable, "-B", str(Path(q.__file__).resolve()),
        "_pytest", "--out", str(tmp_path)], env=dict(os.environ, **q.FORCED), cwd=q.REPO,
        capture_output=True, text=True, timeout=20)
    assert completed.returncode != 0
    assert "exact prospective R9-AD target/argument inventory required" in completed.stderr
    assert not (tmp_path / "nodes.json").exists()


def test_sources_include_actual_reused_machinery_and_not_sealed_subtrees():
    paths = q.source_paths()
    assert all("executed_source" not in path.parts for path in paths)
    assert all((q.REPO / name) in paths for name in q.TARGETS)
    assert Path(q.machinery.__file__).resolve() in paths
    assert Path(q.machinery.shared.__file__).resolve() in paths
    assert q.HERE.parent / "switching_compare/qualify.py" in paths
    assert q.HERE.parent / "switching_compare/public.py" in paths
    assert q.HERE.parent / "switching_compare/baseline.py" in paths
    assert q.HERE.parent / "switching_policy/policy.py" in paths
    assert len([path for path in paths if path.is_relative_to(q.REPO / "djinn")]) == 287
