"""Machine gate for the R1 Tensor Process contract freeze."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from djinn.core.tensor_process import (
    CONTRACT_SCHEMA,
    MODEL_VERSION,
    LifecycleState,
    ResourceActionKind,
    TensorProcessReferenceModel,
)


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs/asplos/tensor_process_contract_v0.json"
MANIFEST = ROOT / "docs/asplos/tensor_process_contract_v0.sha256"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_files_match_the_content_manifest():
    for line in MANIFEST.read_text().splitlines():
        expected, relative = line.split("  ", 1)
        assert _sha256(ROOT / relative) == expected, relative


def test_machine_contract_matches_the_reference_model_surface():
    record = json.loads(RECORD.read_text())
    assert record["contract"] == CONTRACT_SCHEMA
    assert record["model_version"] == MODEL_VERSION
    assert record["implementation"] == "djinn/core/tensor_process.py"
    assert set(record["lifecycle_states"]) == {item.value for item in LifecycleState}
    assert set(record["resource_actions"]) == {
        item.value for item in ResourceActionKind
    }
    for transition in record["transitions"]:
        assert callable(getattr(TensorProcessReferenceModel, transition))


def test_contract_keeps_external_effects_outside_exactly_once_scope():
    record = json.loads(RECORD.read_text())
    scope = record["guarantee_scope"].lower()
    assert "exactly-once publication" in scope
    assert "external effects are outside scope" in scope
    assert record["unknown_policy"] == "refuse_claim_bearing_operation"
