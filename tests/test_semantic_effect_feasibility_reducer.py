from copy import deepcopy

from experiments.seb.feasibility_reducer import reduce_record


def _passing_record():
    positives = {
        name: {
            "decision": "COMPATIBLE_PURE" if name == "E1" else "COMPATIBLE_DISJOINT_WRITES",
            "execution": "EXECUTED",
            "native_equivalent": True,
            "topology_equivalent": True,
        }
        for name in ("E1", "E2", "E5")
    }
    negatives = {
        "E3": "CONFLICT_WRITE_WRITE",
        "E4": "CONFLICT_READ_WRITE",
        "E6": "STALE_VERSION",
        "E7": "DIFFERENT_PROGRAM_OR_GUARD",
        "E8": "UNKNOWN_EFFECT",
        "E9": "UNKNOWN_RANDOMNESS",
    }
    cases = {**positives, **{
        name: {"decision": decision, "effect_free": True}
        for name, decision in negatives.items()
    }}
    cases["E10"] = {"publication": "ABORTED_EXECUTION"}
    return {
        "se": {
            "p1_effect_exact": True,
            "p2_effect_exact": True,
            "p2_topology_exact": True,
            "p2_mutation_exact": True,
            "p3_effect_exact": True,
            "p3_final_weights_exact": True,
            "stale_refused": True,
        },
        "plants": {str(index): True for index in range(1, 11)},
        "cases": cases,
        "differential": {
            "ablation_admits_unsafe": True,
            "ablation_rejects_safe": False,
            "explicit_baseline_matches_decisions": False,
        },
    }


def test_positive_record_authorizes_only_application_screen():
    result = reduce_record(_passing_record())
    assert result == {
        "se_verdict": "PASS_SE",
        "batching_verdict": "PASS_B_LOCAL",
        "differential_verdict": "OBSERVED_D",
        "baseline_verdict": "BASELINE_DOES_NOT_MATCH_D",
        "formal_local_authorization": True,
        "research_decision": "AUTHORIZE_APPLICATION_SCREEN_ONLY",
    }


def test_explicit_baseline_stop_overrides_local_conjunction():
    record = _passing_record()
    record["differential"]["explicit_baseline_matches_decisions"] = True
    result = reduce_record(record)
    assert result["formal_local_authorization"] is True
    assert result["research_decision"] == "STOP_EXPLICIT_BASELINE_MATCHES"


def test_missing_fields_are_indeterminate_not_silently_failed():
    result = reduce_record({})
    assert result["se_verdict"] == "INDETERMINATE_SE"
    assert result["batching_verdict"] == "INDETERMINATE_B"
    assert result["differential_verdict"] == "INDETERMINATE_D"


def test_unsafe_admission_precedes_coverage_failure():
    record = _passing_record()
    record["cases"]["E3"]["decision"] = "COMPATIBLE_DISJOINT_WRITES"
    record["cases"]["E5"]["execution"] = "UNSUPPORTED_TRANSFORM"
    assert reduce_record(record)["batching_verdict"] == "FAIL_B_SAFETY"


def test_transform_rejection_is_coverage_failure_and_stays_in_denominator():
    record = _passing_record()
    record["cases"]["E5"]["execution"] = "UNSUPPORTED_TRANSFORM"
    record["cases"]["E5"]["native_equivalent"] = False
    assert reduce_record(record)["batching_verdict"] == "FAIL_B_COVERAGE"


def test_each_load_bearing_plant_is_non_vacuous_in_reducer():
    for plant in range(1, 11):
        record = deepcopy(_passing_record())
        record["plants"][str(plant)] = False
        result = reduce_record(record)
        if plant in {1, 2, 3, 4, 5, 9}:
            assert result["se_verdict"] == "FAIL_SE"
        if plant in {6, 7, 8, 10}:
            assert result["batching_verdict"] == "FAIL_B_SAFETY"
