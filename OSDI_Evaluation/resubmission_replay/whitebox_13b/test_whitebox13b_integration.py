"""Main-owned cross-lane integration, not another actual-model experiment."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.whitebox_13b import protocol, run_cpu


def test_tiny_factory_reproducible_without_changing_rng():
    scope = protocol.tiny_protocol()
    before = torch.random.get_rng_state().clone()
    first = run_cpu.model_from_scope(scope)
    second = run_cpu.model_from_scope(scope)
    assert len(first.model.layers) == 40
    assert torch.equal(before, torch.random.get_rng_state())
    assert sum(p.numel() for p in first.parameters()) == protocol.geometry(scope)["parameter_numel"]
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    assert not torch.cuda.is_initialized()


def test_actual_profile_refuses_before_model_construction(monkeypatch):
    import transformers
    def forbidden(*args, **kwargs):
        pytest.fail("actual-model constructor reached")
    monkeypatch.setattr(transformers, "LlamaForCausalLM", forbidden)
    with pytest.raises(ValueError, match="tiny-only"):
        run_cpu.model_from_scope(protocol.actual_protocol())


def test_changed_default_dtype_refuses_before_random_construction(monkeypatch):
    import transformers
    def forbidden(*args, **kwargs):
        pytest.fail("constructor reached despite mismatched initialization dtype")
    monkeypatch.setattr(transformers, "LlamaForCausalLM", forbidden)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with pytest.raises(ValueError, match="FP32 default dtype"):
            run_cpu.model_from_scope(protocol.tiny_protocol())
    finally:
        torch.set_default_dtype(previous)


@pytest.fixture(scope="module")
def integrated(tmp_path_factory):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b.acquire import run_component
    from OSDI_Evaluation.resubmission_replay.whitebox_13b.reduce import reduce_report
    out = tmp_path_factory.mktemp("whitebox13b_main_integration_")
    scope = protocol.tiny_protocol()
    report = run_component(scope, run_cpu.model_from_scope(scope), out)
    loader = lambda metadata: torch.load(out / metadata["tensor_file"], map_location="cpu", weights_only=True)
    return out, scope, report, loader, reduce_report


def test_cross_lane_whole_matrix(integrated):
    _, scope, report, loader, reduce_report = integrated
    assert report["scope"] == scope
    result = reduce_report(report, loader)
    assert result["qualified"], result
    assert len(result["rows"]) == 5
    assert result["tiny_cpu_qualified"]
    for key in ("actual_model_qualified", "public_path_qualified", "physical_reclamation_qualified", "performance_comparison"):
        assert result[key] is False


def test_real_generated_report_missing_final_case_refuses(integrated):
    _, _, report, loader, reduce_report = integrated
    assert reduce_report(report, loader)["qualified"]
    changed = deepcopy(report)
    changed["rows"].pop()
    assert not reduce_report(changed, loader)["qualified"]


def test_real_generated_last_output_corruption_refuses(integrated):
    _, _, report, loader, reduce_report = integrated
    assert reduce_report(report, loader)["qualified"]
    last = report["rows"][-1]["outputs"]["production_identity_after"]["tensor_file"]
    def corrupted(metadata):
        value = loader(metadata)
        if metadata["tensor_file"] == last:
            value = value.clone()
            value.flatten()[-1] += 1.0
        return value
    assert not reduce_report(report, corrupted)["qualified"]


def test_dry_run_creates_nothing_and_imports_no_torch(tmp_path):
    proposed = tmp_path / "must-not-exist"
    code = (
        "import sys; from OSDI_Evaluation.resubmission_replay.whitebox_13b.run_cpu import main; "
        "assert 'torch' not in sys.modules; "
        f"assert main(['--dry-run','--out',{str(proposed)!r}]) == 0; "
        "assert 'torch' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-B", "-c", code], text=True, capture_output=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"), timeout=30)
    assert result.returncode == 0, result.stderr
    value = json.loads(result.stdout)
    assert value["actual"]["status"] == "NOT_LAUNCHABLE"
    assert value["gpu_executed"] is False and value["model_values_loaded"] is False
    assert not proposed.exists()


def test_existing_output_is_not_overwritten(tmp_path):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b.acquire import run_component
    scope = protocol.tiny_protocol()
    target = tmp_path / "report.json"
    target.write_text("owner evidence\n")
    with pytest.raises(RuntimeError, match="fresh result"):
        run_component(scope, run_cpu.model_from_scope(scope), tmp_path)
    assert target.read_text() == "owner evidence\n"


def test_absolute_script_dry_run_outside_repo(tmp_path):
    result = subprocess.run([sys.executable, "-B", str(Path(run_cpu.__file__).resolve()), "--dry-run"],
        cwd=tmp_path, text=True, capture_output=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1"), timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["actual"]["status"] == "NOT_LAUNCHABLE"


def test_deleted_source_is_recorded_as_boundary_failure(tmp_path):
    source = tmp_path / "no-longer-present.py"
    manifest = {"files": [{"original": str(source), "sha256": "a"*64}]}
    (tmp_path / "source_manifest.json").write_text(json.dumps(manifest))
    result = run_cpu.boundary(tmp_path)
    assert not result["unchanged"]
    assert result["files"][0]["live_sha256"] is None
    assert "FileNotFoundError" in result["files"][0]["error"]
