from __future__ import annotations

from scripts.asplos_r2_semantic_gate_v1_1 import reduce_semantic_gate_v1_1
from tests.test_asplos_r2_semantic_gate import _field, _record


def _ground_irrelevance(field):
    field["irrelevance_evidence"] = True
    field["irrelevance_explanation"] = "Source establishes invariance for this action."


def test_old_false_relevance_bypass_is_invalid():
    assert reduce_semantic_gate_v1_1(_record())["verdict"] == "INVALID_S"


def test_positive_irrelevance_evidence_keeps_defer_branch_reachable():
    record = _record()
    for unit in record["units"]:
        for field in unit["fields"].values():
            _ground_irrelevance(field)
        unit["fields"]["artifact_validity"] = _field(relevant=True, matched=True)
    assert reduce_semantic_gate_v1_1(record)["verdict"] == "DEFER_S_EXPLICIT"


def test_unknown_relevance_is_indeterminate():
    record = _record()
    for unit in record["units"]:
        for field in unit["fields"].values():
            _ground_irrelevance(field)
        unit["fields"]["storage_topology"]["decision_relevant"] = None
    assert reduce_semantic_gate_v1_1(record)["verdict"] == "INDETERMINATE_S_EVIDENCE"


def test_pass_branch_remains_reachable():
    record = _record()
    for unit in record["units"]:
        for field in unit["fields"].values():
            _ground_irrelevance(field)
        unit["fields"]["storage_topology"] = _field(relevant=True, matched=False)
    assert reduce_semantic_gate_v1_1(record)["verdict"] == "PASS_S_PHASE"


def test_name_only_baseline_remains_invalid():
    record = _record()
    for unit in record["units"]:
        for field in unit["fields"].values():
            _ground_irrelevance(field)
    record["units"][0]["baseline_identity_complete"] = False
    assert reduce_semantic_gate_v1_1(record)["verdict"] == "INVALID_S"
