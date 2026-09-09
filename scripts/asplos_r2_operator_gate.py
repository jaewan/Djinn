#!/usr/bin/env python3
"""Mechanical reducer for the frozen R2 operator-evidence gate O."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


REQUIRED = {
    "id", "organization", "accessible", "operator_deployment",
    "non_llm_separable", "immutable_residency_causal", "gpu_memory_specific",
    "observed_or_forced_design", "phase_relevant", "public_trace_direct",
}


def reduce_operator_gate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    missing = [row.get("id", f"row_{i}") for i, row in enumerate(rows) if not REQUIRED <= row.keys()]
    inaccessible = [row for row in rows if not row.get("accessible")]
    reports = [
        row for row in rows
        if row.get("accessible")
        and row.get("operator_deployment")
        and row.get("non_llm_separable")
        and row.get("immutable_residency_causal")
        and row.get("gpu_memory_specific")
        and row.get("observed_or_forced_design")
    ]
    direct_traces = [
        row for row in rows
        if row.get("accessible") and row.get("public_trace_direct")
    ]
    organizations = {row.get("organization") for row in reports if row.get("organization")}
    phase = [row for row in reports if row.get("phase_relevant")]
    phase_orgs = {row.get("organization") for row in phase if row.get("organization")}

    if missing or len(inaccessible) > 4:
        verdict = "INDETERMINATE_O"
    elif direct_traces or (len(reports) >= 6 and len(organizations) >= 3):
        verdict = "PASS_O_PHASE" if len(phase) >= 2 and len(phase_orgs) >= 2 else "DEFER_O_PHASE"
    else:
        verdict = "DEFER_O"
    return {
        "verdict": verdict,
        "corpus_count": len(rows),
        "inaccessible_count": len(inaccessible),
        "missing_field_rows": missing,
        "qualifying_public_trace_count": len(direct_traces),
        "qualifying_operator_report_count": len(reports),
        "qualifying_operator_ids": [row["id"] for row in reports],
        "qualifying_organization_count": len(organizations),
        "phase_relevant_qualifying_count": len(phase),
        "phase_relevant_organization_count": len(phase_orgs),
        "organization_histogram": dict(
            Counter(row.get("organization") for row in reports if row.get("organization"))
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("coding", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = json.loads(args.coding.read_text())
    result = reduce_operator_gate(data["rows"])
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        if args.out.exists():
            raise FileExistsError(f"refusing to overwrite {args.out}")
        args.out.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
