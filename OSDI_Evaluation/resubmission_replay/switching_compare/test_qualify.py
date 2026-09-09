"""CPU-only runner regressions; no GPU or writes into saved captures."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from OSDI_Evaluation.resubmission_replay.switching_compare import qualify


DUPLICATE_NAMES = list(qualify.RUNNER_REGRESSION_TARGETS)


def run_duplicate_names(out, import_mode, *, collect_only=False):
    (out / "invocation.json").write_text(json.dumps({"targets": DUPLICATE_NAMES,
        "runner_regression": True, "collection_only": collect_only, "import_mode": import_mode}))
    result = subprocess.run([sys.executable, "-B", str(Path(qualify.__file__).resolve()),
        "_pytest", "--out", str(out)],
        cwd=qualify.REPO, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=qualify.FOCUSED_PYTHONPATH, PYTEST_ADDOPTS="",
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    return result, json.loads((out / "nodes.json").read_text()), json.loads((out / "subtests.json").read_text())


def test_runner_arguments_preserve_target_inventory_without_global_drift():
    before = list(qualify.shared.TARGETS)
    selected = qualify.select_targets()
    args = qualify.pytest_arguments(Path("/not-created-by-argument-construction"), selected)
    assert args.count("--import-mode=importlib") == 1
    assert args[-len(selected):] == selected
    assert len(selected) == len(set(selected))
    assert set(DUPLICATE_NAMES) <= set(selected)
    assert qualify.shared.TARGETS == before


def test_duplicate_filename_packets_execute_as_distinct_modules(tmp_path, record_property):
    result, nodes, subtests = run_duplicate_names(tmp_path, "importlib")
    record_property("nested_pytest_mode", "importlib_execution")
    record_property("nested_pytest_returncode", result.returncode)
    record_property("nested_pytest_stdout", result.stdout)
    assert result.returncode == 0, result.stdout
    nodeids = nodes["collected_nodeids"]
    assert nodeids and len(nodeids) == len(set(nodeids))
    assert {node.split("::", 1)[0] for node in nodeids} == set(DUPLICATE_NAMES)
    assert nodes["counts"] == {"passed": len(nodeids)} and not nodes["collection_errors"]
    assert nodes["environment_after"] == {"cuda_visible_devices": "", "cuda_initialized": False, "visible_gpu_count": 0}
    assert Path(subtests["legacy_contract_file"]) == qualify.HERE.parent / "turnover/contract.py"
    record_property("nested_pytest_primary_passed", len(nodeids))
    record_property("nested_pytest_subtests_passed", subtests["subtest_counts"].get("passed", 0))
    record_property("nested_pytest_nodeids", json.dumps(nodeids))
    assert "import file mismatch" not in result.stdout


def test_prepend_control_reproduces_the_collection_failure(tmp_path):
    result, nodes, _ = run_duplicate_names(tmp_path, "prepend", collect_only=True)
    assert result.returncode == 2, result.stdout
    assert nodes["collection_errors"]
    assert "import file mismatch" in result.stdout
    assert "switching_compare/test_contract.py" in result.stdout
    assert "switching_compare/test_public.py" in result.stdout


def test_subtests_are_not_counted_as_primary_phases():
    recorder = qualify.SubtestRecorder()
    common = dict(nodeid="fixture.py::test_parent", when="call", outcome="passed",
                  duration=0.01, longrepr=None)
    recorder.pytest_runtest_logreport(SimpleNamespace(**common))
    report = type("SubtestReport", (), {})()
    report.__dict__.update(common, context=SimpleNamespace(msg=None, kwargs={"arm": "djinn"}))
    recorder.pytest_runtest_logreport(report)
    assert len(recorder.primary) == len(recorder.subtests) == 1
    assert recorder.subtests[0]["context"]["arguments"] == {"arm": "'djinn'"}
    assert recorder.primary[0]["nodeid"] == recorder.subtests[0]["nodeid"]
