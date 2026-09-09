#!/usr/bin/env python3
"""Corrected v1.1 reducer: false relevance requires positive evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.asplos_r2_semantic_gate import EXPECTED_FIELDS, EXPECTED_UNITS


TRISTATE_KEYS = {
    "decision_relevant",
    "natural_field_available",
    "source_physical_link",
    "semantic_action_changes",
    "baseline_equivalent",
    "equal_access_difference",
    "natural_occurrence_evidence",
    "plant_named",
}


def reduce_semantic_gate_v1_1(record: dict[str, Any]) -> dict[str, Any]:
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
            malformed = False
            for key in TRISTATE_KEYS:
                if key not in field or field[key] not in (True, False, None):
                    errors.append(f"{unit_id}/{field_name}: invalid or missing {key}")
                    malformed = True
            if malformed:
                continue

            relevant = field["decision_relevant"]
            if relevant is False:
                grounded = field.get("irrelevance_evidence") is True
                explanation = field.get("irrelevance_explanation")
                if not grounded or not isinstance(explanation, str) or not explanation.strip():
                    errors.append(f"{unit_id}/{field_name}: false relevance lacks positive evidence")
                continue
            if relevant is None:
                unknown_relevant.append(f"{unit_id}/{field_name}/relevance")
                all_relevant_explicitly_matched = False
                continue

            required = [
                "natural_field_available", "source_physical_link",
                "semantic_action_changes", "baseline_equivalent",
                "equal_access_difference", "natural_occurrence_evidence", "plant_named",
            ]
            if any(field[k] is None for k in required):
                unknown_relevant.append(f"{unit_id}/{field_name}")
                all_relevant_explicitly_matched = False
                continue
            causal = (
                field["natural_field_available"] and field["source_physical_link"]
                and field["semantic_action_changes"] and not field["baseline_equivalent"]
                and field["equal_access_difference"] and field["natural_occurrence_evidence"]
                and field["plant_named"]
            )
            if causal:
                unit_winners.append(field_name)
            if field["baseline_equivalent"] is not True:
                unmatched_relevant.append(f"{unit_id}/{field_name}")
                all_relevant_explicitly_matched = False
        winners[unit_id] = unit_winners

    if errors:
        return {"verdict": "INVALID_S", "errors": errors}
    if all(winners[u] for u in EXPECTED_UNITS):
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
    result = reduce_semantic_gate_v1_1(json.loads(args.input.read_text()))
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
