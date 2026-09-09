#!/usr/bin/env python3
"""Mechanical reducer for the frozen R2 semantic differential gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED_UNITS = {"alibaba_gentd26_socc25", "roboflow_inference_issue_2448"}
EXPECTED_FIELDS = {
    "artifact_validity",
    "storage_topology",
    "effects_and_versions",
    "execution_validity",
}
BOOLEAN_OR_UNKNOWN = {
    "decision_relevant",
    "natural_field_available",
    "source_physical_link",
    "semantic_action_changes",
    "baseline_equivalent",
    "equal_access_difference",
    "natural_occurrence_evidence",
    "plant_named",
}


def _valid_tristate(value: Any) -> bool:
    return value is None or isinstance(value, bool)


def reduce_semantic_gate(record: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    units = record.get("units")
    if not isinstance(units, list):
        return {"verdict": "INVALID_S", "errors": ["units must be a list"]}

    by_id = {u.get("id"): u for u in units if isinstance(u, dict)}
    if set(by_id) != EXPECTED_UNITS or len(units) != len(EXPECTED_UNITS):
        errors.append("the two frozen operator units must appear exactly once")

    winners: dict[str, list[str]] = {}
    unknown_relevant: list[str] = []
    unmatched_relevant: list[str] = []
    all_relevant_explicitly_matched = True

    for unit_id in sorted(EXPECTED_UNITS):
        unit = by_id.get(unit_id, {})
        if unit.get("baseline_identity_complete") is not True:
            errors.append(f"{unit_id}: strongest baseline is not content/version complete")
        fields = unit.get("fields")
        if not isinstance(fields, dict) or set(fields) != EXPECTED_FIELDS:
            errors.append(f"{unit_id}: field set must equal the frozen four classes")
            continue
        unit_winners: list[str] = []
        for field_name in sorted(EXPECTED_FIELDS):
            field = fields[field_name]
            if not isinstance(field, dict):
                errors.append(f"{unit_id}/{field_name}: field record must be an object")
                continue
            for key in BOOLEAN_OR_UNKNOWN:
                if key not in field or not _valid_tristate(field[key]):
                    errors.append(f"{unit_id}/{field_name}: invalid or missing {key}")
            if errors:
                continue

            relevant = field["decision_relevant"]
            if relevant is None:
                unknown_relevant.append(f"{unit_id}/{field_name}/relevance")
                all_relevant_explicitly_matched = False
                continue
            if not relevant:
                continue

            required = [
                "natural_field_available",
                "source_physical_link",
                "semantic_action_changes",
                "baseline_equivalent",
                "equal_access_difference",
                "natural_occurrence_evidence",
                "plant_named",
            ]
            if any(field[k] is None for k in required):
                unknown_relevant.append(f"{unit_id}/{field_name}")
                all_relevant_explicitly_matched = False
                continue

            causal = (
                field["natural_field_available"]
                and field["source_physical_link"]
                and field["semantic_action_changes"]
                and not field["baseline_equivalent"]
                and field["equal_access_difference"]
                and field["natural_occurrence_evidence"]
                and field["plant_named"]
            )
            if causal:
                unit_winners.append(field_name)
            if field["baseline_equivalent"] is not True:
                all_relevant_explicitly_matched = False
                unmatched_relevant.append(f"{unit_id}/{field_name}")
        winners[unit_id] = unit_winners

    if errors:
        return {"verdict": "INVALID_S", "errors": errors}

    pass_gate = all(winners[u] for u in EXPECTED_UNITS)
    if pass_gate:
        verdict = "PASS_S_PHASE"
    elif all_relevant_explicitly_matched and not unknown_relevant:
        verdict = "DEFER_S_EXPLICIT"
    else:
        verdict = "INDETERMINATE_S_EVIDENCE"

    return {
        "verdict": verdict,
        "winners": winners,
        "unknown_relevant": unknown_relevant,
        "unmatched_relevant": unmatched_relevant,
        "r3_authorized": verdict == "PASS_S_PHASE",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = reduce_semantic_gate(json.loads(args.input.read_text()))
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
