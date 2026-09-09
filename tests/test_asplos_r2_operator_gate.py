from scripts.asplos_r2_operator_gate import reduce_operator_gate


def row(i, organization, *, phase=False, trace=False):
    return {
        "id": f"r{i}", "organization": organization, "accessible": True,
        "operator_deployment": True, "non_llm_separable": True,
        "immutable_residency_causal": True, "gpu_memory_specific": True,
        "observed_or_forced_design": True, "phase_relevant": phase,
        "public_trace_direct": trace,
    }


def test_six_reports_three_organizations_and_two_phase_organizations_pass():
    rows = [row(i, "abc"[i % 3], phase=i in (0, 1)) for i in range(6)]
    assert reduce_operator_gate(rows)["verdict"] == "PASS_O_PHASE"


def test_broad_operator_evidence_without_phase_relevance_defers_phase_action():
    rows = [row(i, "abc"[i % 3]) for i in range(6)]
    assert reduce_operator_gate(rows)["verdict"] == "DEFER_O_PHASE"


def test_direct_trace_passes_broad_gate_but_not_phase_action():
    assert reduce_operator_gate([row(0, "a", trace=True)])["verdict"] == "DEFER_O_PHASE"


def test_inaccessible_trace_does_not_pass():
    item = row(0, "a", trace=True)
    item["accessible"] = False
    assert reduce_operator_gate([item])["verdict"] == "DEFER_O"


def test_five_reports_are_insufficient():
    rows = [row(i, "abc"[i % 3], phase=True) for i in range(5)]
    assert reduce_operator_gate(rows)["verdict"] == "DEFER_O"


def test_more_than_four_inaccessible_is_indeterminate():
    rows = [row(i, "a") for i in range(5)]
    for item in rows:
        item["accessible"] = False
    assert reduce_operator_gate(rows)["verdict"] == "INDETERMINATE_O"


def test_missing_required_field_is_indeterminate():
    item = row(0, "a")
    item.pop("gpu_memory_specific")
    assert reduce_operator_gate([item])["verdict"] == "INDETERMINATE_O"


def test_missing_organization_is_indeterminate_without_crashing():
    item = row(0, "a")
    item.pop("organization")
    assert reduce_operator_gate([item])["verdict"] == "INDETERMINATE_O"
