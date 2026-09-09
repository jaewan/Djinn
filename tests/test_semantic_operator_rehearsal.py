from scripts.asplos_semantic_operator_rehearsal import run_rehearsal


def test_rehearsal_is_permanently_synthetic_and_indeterminate():
    result = run_rehearsal()
    assert result["evidence_class"] == "synthetic_development_only"
    assert result["closes_semantic_gate"] is False
    assert result["comparison_status"] == "INDETERMINATE_MISSING_NATURAL_LINK"
    assert result["semantic_action"] == "REFUSE_UNKNOWN"
    assert result["pointer_or_tensor_value_exported"] is False
