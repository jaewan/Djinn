#!/usr/bin/env python3
"""Mechanical reducer for the frozen R2 operator reopening protocol v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


BASE_FIELDS = (
    "accessible",
    "deployed_non_llm",
    "natural_population",
    "gpu_specific",
    "immutable_residency_or_loading",
    "measured_consequence",
    "causal_evidence",
    "incumbent_or_response",
)
TRACE_FIELDS = (
    "public_trace_records",
    "natural_model_identity",
    "natural_arrivals",
    "gpu_residency_or_loading_outcome",
)
PHASE_FIELDS = (
    "stable_component_boundary",
    "component_specific_outcome",
)


def qualify(unit: dict[str, Any]) -> bool:
    if not all(bool(unit.get(field)) for field in BASE_FIELDS):
        return False
    if unit.get("kind") == "public_trace":
        return all(bool(unit.get(field)) for field in TRACE_FIELDS)
    return unit.get("kind") == "operator_report"


def phase_relevant(unit: dict[str, Any]) -> bool:
    return (
        qualify(unit)
        and all(bool(unit.get(field)) for field in PHASE_FIELDS)
        and not bool(unit.get("whole_workflow_indivisible"))
    )


def reduce_units(units: list[dict[str, Any]]) -> dict[str, Any]:
    missing = sum(not bool(unit.get("accessible")) for unit in units)
    if missing > 4:
        return {
            "verdict": "INDETERMINATE_O",
            "reason": "more_than_four_inaccessible_units",
        }

    # One operating population is one unit even when a trace, paper and slides all
    # describe it. Prefer the public trace because it carries the stronger branch.
    by_group: dict[str, dict[str, Any]] = {}
    for unit in units:
        group = str(unit["dedup_group"])
        incumbent = by_group.get(group)
        if incumbent is None or (
            unit.get("kind") == "public_trace"
            and incumbent.get("kind") != "public_trace"
        ):
            by_group[group] = unit
    independent = list(by_group.values())
    qualifying = [unit for unit in independent if qualify(unit)]
    traces = [unit for unit in qualifying if unit.get("kind") == "public_trace"]
    reports = [unit for unit in qualifying if unit.get("kind") == "operator_report"]
    report_orgs = {str(unit["organization"]) for unit in reports}
    phase = [unit for unit in qualifying if phase_relevant(unit)]
    phase_orgs = {str(unit["organization"]) for unit in phase}

    broad_pass = bool(traces) or (len(reports) >= 6 and len(report_orgs) >= 3)
    phase_pass = len(phase) >= 2 and len(phase_orgs) >= 2
    if broad_pass and phase_pass:
        verdict = "PASS_O_PHASE"
    elif broad_pass:
        verdict = "DEFER_O_PHASE"
    else:
        verdict = "DEFER_O"
    return {
        "verdict": verdict,
        "independent_units": len(independent),
        "qualifying_units": len(qualifying),
        "qualifying_public_traces": len(traces),
        "qualifying_reports": len(reports),
        "report_organizations": sorted(report_orgs),
        "phase_relevant_units": len(phase),
        "phase_organizations": sorted(phase_orgs),
        "unit_results": {
            str(unit["id"]): {
                "qualifies": qualify(unit),
                "phase_relevant": phase_relevant(unit),
                "dedup_group": unit["dedup_group"],
                "organization": unit["organization"],
            }
            for unit in units
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("coding", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    coding = json.loads(args.coding.read_text())
    result = reduce_units(coding["units"])
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
