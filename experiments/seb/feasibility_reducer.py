"""Mechanical reducer for the prospectively frozen H-SEB v1 record."""

from __future__ import annotations

from typing import Any, Mapping


SE_REQUIRED = (
    "p1_effect_exact",
    "p2_effect_exact",
    "p2_topology_exact",
    "p2_mutation_exact",
    "p3_effect_exact",
    "p3_final_weights_exact",
    "stale_refused",
)
SE_PLANTS = ("1", "2", "3", "4", "5", "9")
B_PLANTS = ("6", "7", "8", "10")
POSITIVE_CASES = ("E1", "E2", "E5")
NEGATIVE_DECISIONS = {
    "E3": "CONFLICT_WRITE_WRITE",
    "E4": "CONFLICT_READ_WRITE",
    "E6": "STALE_VERSION",
    "E7": "DIFFERENT_PROGRAM_OR_GUARD",
    "E8": "UNKNOWN_EFFECT",
    "E9": "UNKNOWN_RANDOMNESS",
}


def _all_present(mapping: Mapping[str, Any], names) -> bool:
    return all(name in mapping for name in names)


def reduce_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return all three frozen levels and the conservative next action.

    Absence never becomes failure or success silently.  Safety takes precedence
    over coverage, and the explicit-baseline stop rule takes precedence over the
    formal local authorization conjunction.
    """

    se = record.get("se", {})
    plants = record.get("plants", {})
    if not _all_present(se, SE_REQUIRED) or not _all_present(plants, SE_PLANTS):
        se_verdict = "INDETERMINATE_SE"
    elif all(bool(se[name]) for name in SE_REQUIRED) and all(
        bool(plants[name]) for name in SE_PLANTS
    ):
        se_verdict = "PASS_SE"
    else:
        se_verdict = "FAIL_SE"

    cases = record.get("cases", {})
    safety_complete = _all_present(cases, NEGATIVE_DECISIONS) and "E10" in cases
    plants_complete = _all_present(plants, B_PLANTS)
    unsafe = False
    if safety_complete:
        for name, expected in NEGATIVE_DECISIONS.items():
            case = cases[name]
            unsafe = unsafe or case.get("decision") != expected
            unsafe = unsafe or not bool(case.get("effect_free", False))
        unsafe = unsafe or cases["E10"].get("publication") != "ABORTED_EXECUTION"
    if plants_complete:
        unsafe = unsafe or not all(bool(plants[name]) for name in B_PLANTS)

    positive_complete = _all_present(cases, POSITIVE_CASES)
    positive_ok = positive_complete and all(
        cases[name].get("decision", "").startswith("COMPATIBLE_")
        and cases[name].get("execution") == "EXECUTED"
        and bool(cases[name].get("native_equivalent", False))
        and bool(cases[name].get("topology_equivalent", False))
        for name in POSITIVE_CASES
    )
    if not safety_complete or not plants_complete or not positive_complete:
        b_verdict = "INDETERMINATE_B"
    elif unsafe:
        b_verdict = "FAIL_B_SAFETY"
    elif not positive_ok:
        b_verdict = "FAIL_B_COVERAGE"
    else:
        b_verdict = "PASS_B_LOCAL"

    differential = record.get("differential", {})
    if not {
        "ablation_admits_unsafe",
        "ablation_rejects_safe",
        "explicit_baseline_matches_decisions",
    }.issubset(differential):
        d_verdict = "INDETERMINATE_D"
        baseline_verdict = "INDETERMINATE_BASELINE_D"
    else:
        d_verdict = (
            "OBSERVED_D"
            if differential["ablation_admits_unsafe"]
            or differential["ablation_rejects_safe"]
            else "NOT_OBSERVED_D"
        )
        baseline_verdict = (
            "BASELINE_MATCHES_D"
            if differential["explicit_baseline_matches_decisions"]
            else "BASELINE_DOES_NOT_MATCH_D"
        )

    formal_authorization = (
        se_verdict == "PASS_SE"
        and b_verdict == "PASS_B_LOCAL"
        and d_verdict == "OBSERVED_D"
    )
    if baseline_verdict == "BASELINE_MATCHES_D":
        decision = "STOP_EXPLICIT_BASELINE_MATCHES"
    elif not formal_authorization:
        decision = "STOP_OR_REPAIR_LOCAL_FEASIBILITY"
    else:
        decision = "AUTHORIZE_APPLICATION_SCREEN_ONLY"
    return {
        "se_verdict": se_verdict,
        "batching_verdict": b_verdict,
        "differential_verdict": d_verdict,
        "baseline_verdict": baseline_verdict,
        "formal_local_authorization": formal_authorization,
        "research_decision": decision,
    }
