from copy import deepcopy

from scripts.asplos_r2_operator_reopening_gate import (
    phase_relevant,
    qualify,
    reduce_units,
)


def _unit(identifier, organization, *, kind="operator_report", group=None):
    return {
        "id": identifier,
        "organization": organization,
        "kind": kind,
        "dedup_group": group or identifier,
        "accessible": True,
        "deployed_non_llm": True,
        "natural_population": True,
        "gpu_specific": True,
        "immutable_residency_or_loading": True,
        "measured_consequence": True,
        "causal_evidence": True,
        "incumbent_or_response": True,
        "public_trace_records": kind == "public_trace",
        "natural_model_identity": kind == "public_trace",
        "natural_arrivals": kind == "public_trace",
        "gpu_residency_or_loading_outcome": kind == "public_trace",
        "stable_component_boundary": True,
        "component_specific_outcome": True,
        "whole_workflow_indivisible": False,
    }


def test_one_trace_plus_two_phase_organizations_passes():
    units = [_unit("trace", "A", kind="public_trace"), _unit("report", "B")]
    result = reduce_units(units)
    assert result["verdict"] == "PASS_O_PHASE"
    assert result["qualifying_public_traces"] == 1


def test_trace_without_second_phase_organization_defers_phase():
    units = [_unit("trace", "A", kind="public_trace")]
    assert reduce_units(units)["verdict"] == "DEFER_O_PHASE"


def test_six_reports_three_orgs_pass_broad_but_not_phase_when_indivisible():
    units = []
    for index in range(6):
        unit = _unit(f"r{index}", f"org{index % 3}")
        unit["whole_workflow_indivisible"] = True
        units.append(unit)
    assert reduce_units(units)["verdict"] == "DEFER_O_PHASE"


def test_five_reports_do_not_pass_broad_gate():
    units = [_unit(f"r{i}", f"org{i % 3}") for i in range(5)]
    assert reduce_units(units)["verdict"] == "DEFER_O"


def test_trace_requires_all_released_record_fields():
    trace = _unit("trace", "A", kind="public_trace")
    for field in (
        "public_trace_records",
        "natural_model_identity",
        "natural_arrivals",
        "gpu_residency_or_loading_outcome",
    ):
        planted = deepcopy(trace)
        planted[field] = False
        assert not qualify(planted)


def test_phase_requires_component_outcome_and_non_indivisible_workflow():
    report = _unit("report", "B")
    planted = deepcopy(report)
    planted["component_specific_outcome"] = False
    assert not phase_relevant(planted)
    planted = deepcopy(report)
    planted["whole_workflow_indivisible"] = True
    assert not phase_relevant(planted)


def test_deduplication_prevents_paper_and_trace_double_counting():
    trace = _unit("trace", "A", kind="public_trace", group="same-service")
    paper = _unit("paper", "A", group="same-service")
    result = reduce_units([paper, trace])
    assert result["independent_units"] == 1
    assert result["qualifying_public_traces"] == 1


def test_inaccessible_boundary_is_non_vacuous():
    four = []
    for index in range(4):
        unit = _unit(f"u{index}", "A")
        unit["accessible"] = False
        four.append(unit)
    assert reduce_units(four)["verdict"] == "DEFER_O"
    fifth = _unit("u4", "A")
    fifth["accessible"] = False
    assert reduce_units([*four, fifth])["verdict"] == "INDETERMINATE_O"
