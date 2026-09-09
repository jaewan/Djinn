"""Bounded runner controls. These never recursively launch the selected suite."""
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from OSDI_Evaluation.resubmission_replay import r9ac_qualify as q


def records(out):
    names = [path + "::sample" for path in q.TARGETS]
    cpu = {"cuda_visible_devices": "", "cuda_initialized": False, "visible_gpu_count": 0}
    primary = [{"nodeid": name, "phase": phase, "outcome": "passed"}
               for name in names for phase in ("setup", "call", "teardown")]
    nodes = {"collected_nodeids": names, "nodes": [{"nodeid": n} for n in names],
        "counts": {"passed": len(names)}, "pytest_exit_code": 0, "collection_errors": [],
        "environment_before": cpu, "environment_after": dict(cpu), "elapsed_s": .1}
    phases = {"primary_reports": primary,
        "subtest_reports": [{"nodeid": names[0], "phase": "call", "outcome": "passed"}],
        "subtest_counts": {"passed": 1}}
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite", tests=str(len(names)+1))
    for name in names:
        path, function = name.split("::")
        ET.SubElement(suite, "testcase", file=path, name=function)
    ET.ElementTree(root).write(out/"junit.xml")
    return nodes, phases


def save(out, nodes, phases):
    (out/"nodes.json").write_text(json.dumps(nodes))
    (out/"subtests.json").write_text(json.dumps(phases))


def test_primary_nodes_and_subtests_are_not_combined(tmp_path):
    nodes, phases = records(tmp_path)
    save(tmp_path, nodes, phases)
    result = q.summarize(tmp_path, 0, {"executable_sources_unchanged": True,
        "non_executable_context_changes": []})
    assert result["qualified"]
    assert result["primary_collected"] == result["junit_testcase_elements"] == 4
    assert result["subtest_reports"] == 1 and result["junit_reported_tests"] == 5


@pytest.mark.parametrize("mutation", ["missing_phase", "duplicate_node", "unknown_file",
    "failed_subtest", "foreign_subtest", "cuda_initialized", "source_drift", "input_drift"])
def test_missing_failed_and_unowned_evidence_refuses(tmp_path, mutation):
    nodes, phases = records(tmp_path)
    boundary = {"executable_sources_unchanged": True, "non_executable_context_changes": []}
    if mutation == "missing_phase":
        phases["primary_reports"].pop()
    elif mutation == "duplicate_node":
        nodes["collected_nodeids"].append(nodes["collected_nodeids"][0])
    elif mutation == "unknown_file":
        nodes["collected_nodeids"][0] = "other.py::sample"
    elif mutation == "failed_subtest":
        phases["subtest_reports"][0]["outcome"] = "failed"
    elif mutation == "foreign_subtest":
        phases["subtest_reports"][0]["nodeid"] = "other.py::sample"
    elif mutation == "cuda_initialized":
        nodes["environment_after"]["cuda_initialized"] = True
    elif mutation == "input_drift":
        boundary["non_executable_context_changes"] = [{"original": "forward_overhead/source_inventory.json"}]
    else:
        boundary["executable_sources_unchanged"] = False
    save(tmp_path, nodes, phases)
    assert not q.summarize(tmp_path, 0, boundary)["qualified"]


def test_actual_child_entrypoint_refuses_changed_target_inventory(tmp_path):
    (tmp_path/"invocation.json").write_text(json.dumps({"targets": [],
        "pytest_main_arguments": q.pytest_arguments(tmp_path)}))
    result = subprocess.run([sys.executable, "-B", str(Path(q.__file__).resolve()),
        "_pytest", "--out", str(tmp_path)], env=dict(os.environ, **q.FORCED),
        cwd=q.REPO, capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    assert "exact prospective R9-AC target/argument inventory required" in result.stderr
    assert not (tmp_path/"nodes.json").exists()


def test_sources_do_not_recurse_into_sealed_readiness_captures():
    paths = q.source_paths()
    assert all("executed_source" not in p.parts and not any(part.startswith("capture_") for part in p.parts)
               for p in paths)
    assert Path(q.__file__).resolve() in paths
    assert q.HERE/"forward_overhead/source_inventory.json" in paths
    assert q.HERE/"switching_compare/baseline.py" in paths
    assert q.HERE/"switching_compare/public.py" in paths
    assert len([p for p in paths if p.is_relative_to(q.REPO/"djinn") and p.suffix == ".py"]) == 287
