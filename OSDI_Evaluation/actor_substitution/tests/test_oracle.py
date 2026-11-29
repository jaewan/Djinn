from pathlib import Path
import json

import pytest
import torch

from OSDI_Evaluation.actor_substitution.oracle import native_reference, tensor_record
from OSDI_Evaluation.actor_substitution.contract import EvidenceFailure

ARTIFACT = Path(__file__).resolve().parents[3] / "artifacts" / "actor_substitution_20260929"


def test_h1_reference_observes_both_cross_call_aliases_and_snapshot():
    history = json.loads((ARTIFACT / "HISTORIES_PUBLIC.json").read_text())["histories"][0]
    result = native_reference(history)["observations"]
    initial = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    expected = initial.t().clone() + 2
    expected[:, 1:3] += 2
    assert result["v_after_u"] == tensor_record(expected)
    assert result["s"] == tensor_record(initial.t())
    assert result["shared_survivor"] == tensor_record(initial)
    # Defect plant: a view copy cannot observe x's subsequent write.
    isolated = initial.t().clone()
    assert tensor_record(isolated) != result["v_after_x"]


def test_h2_known_uncommitted_reference_has_no_tentative_value_effect():
    history = json.loads((ARTIFACT / "HISTORIES_PUBLIC.json").read_text())["histories"][1]
    result = native_reference(history)["observations"]
    initial = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    assert result["x_rollback"] == tensor_record(initial)
    assert result["v_committed"] == tensor_record((initial + 2).t())


def test_snapshot_plant_detects_cpu_alias_not_ownership():
    value = torch.arange(4, dtype=torch.float32)
    wanted = tensor_record(value.clone())
    invalid_snapshot = value.detach().cpu()
    value.add_(1)
    assert tensor_record(invalid_snapshot) != wanted


def test_missing_final_cleanup_fails_oracle():
    with pytest.raises(EvidenceFailure, match="release all"):
        native_reference({"steps": [{"op": "open", "owner": "A"}]})
def test_runtime_provenance_path_preserves_nested_backend_directory(tmp_path):
    from types import SimpleNamespace
    from OSDI_Evaluation.actor_substitution.runner_cpu import runtime_evidence
    from OSDI_Evaluation.actor_substitution.contract import file_sha256

    directory = tmp_path / "H1" / "managed-instance"
    directory.mkdir(parents=True)
    backend = SimpleNamespace(work_dir=directory, runtime_evidence=lambda label: {"label": label})
    record = runtime_evidence(backend, "before_history", tmp_path)
    assert record["path"] == "H1/managed-instance/runtime-evidence-before_history.json"
    assert file_sha256(tmp_path / record["path"]) == record["sha256"]
