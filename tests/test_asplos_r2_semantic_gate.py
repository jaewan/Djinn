from __future__ import annotations

import copy

from scripts.asplos_r2_semantic_gate import EXPECTED_FIELDS, EXPECTED_UNITS, reduce_semantic_gate


def _field(*, relevant=False, matched=True):
    return {
        "decision_relevant": relevant,
        "natural_field_available": True,
        "source_physical_link": True,
        "semantic_action_changes": relevant,
        "baseline_equivalent": matched,
        "equal_access_difference": not matched,
        "natural_occurrence_evidence": True,
        "plant_named": True,
    }


def _record():
    return {
        "units": [
            {
                "id": unit,
                "baseline_identity_complete": True,
                "fields": {name: _field() for name in EXPECTED_FIELDS},
            }
            for unit in EXPECTED_UNITS
        ]
    }


def test_defer_when_every_relevant_fact_is_explicitly_matched():
    record = _record()
    for unit in record["units"]:
        unit["fields"]["artifact_validity"] = _field(relevant=True, matched=True)
    assert reduce_semantic_gate(record)["verdict"] == "DEFER_S_EXPLICIT"


def test_pass_requires_a_natural_equal_access_differential_in_both_units():
    record = _record()
    for unit in record["units"]:
        unit["fields"]["storage_topology"] = _field(relevant=True, matched=False)
    result = reduce_semantic_gate(record)
    assert result["verdict"] == "PASS_S_PHASE"
    assert result["r3_authorized"] is True


def test_one_unit_only_cannot_pass():
    record = _record()
    record["units"][0]["fields"]["storage_topology"] = _field(relevant=True, matched=False)
    assert reduce_semantic_gate(record)["verdict"] == "INDETERMINATE_S_EVIDENCE"


def test_missing_natural_linkage_is_indeterminate_not_negative():
    record = _record()
    field = _field(relevant=True, matched=False)
    field["source_physical_link"] = None
    record["units"][0]["fields"]["storage_topology"] = field
    assert reduce_semantic_gate(record)["verdict"] == "INDETERMINATE_S_EVIDENCE"


def test_equal_pytorch_access_defeats_a_claimed_differential():
    record = _record()
    for unit in record["units"]:
        field = _field(relevant=True, matched=False)
        field["equal_access_difference"] = False
        unit["fields"]["storage_topology"] = field
    assert reduce_semantic_gate(record)["verdict"] == "INDETERMINATE_S_EVIDENCE"


def test_name_only_baseline_is_invalid():
    record = _record()
    record["units"][0]["baseline_identity_complete"] = False
    assert reduce_semantic_gate(record)["verdict"] == "INVALID_S"


def test_missing_unit_or_field_is_invalid():
    record = _record()
    record["units"].pop()
    assert reduce_semantic_gate(record)["verdict"] == "INVALID_S"
    record = _record()
    del record["units"][0]["fields"]["execution_validity"]
    assert reduce_semantic_gate(record)["verdict"] == "INVALID_S"


def test_plant_and_natural_occurrence_are_nonvacuous():
    for key in ("plant_named", "natural_occurrence_evidence"):
        record = _record()
        for unit in record["units"]:
            unit["fields"]["effects_and_versions"] = _field(relevant=True, matched=False)
            unit["fields"]["effects_and_versions"][key] = False
        assert reduce_semantic_gate(record)["verdict"] == "INDETERMINATE_S_EVIDENCE"


def test_input_is_not_mutated():
    record = _record()
    before = copy.deepcopy(record)
    reduce_semantic_gate(record)
    assert record == before
