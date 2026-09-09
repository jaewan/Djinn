#!/usr/bin/env python3
"""Pure, mechanically checked population reducer for R2 residency v2."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


PASS = "PASS_P"
DEFER = "DEFER_P"
INDETERMINATE = "INDETERMINATE_P"

REQUIRED_FIELDS = frozenset({
    "id",
    "domain",
    "maintainer",
    "status",
    "identity",
    "q1_passes",
    "q2_passes",
    "q3_passes",
    "byte_quantities",
    "phase_frontier",
    "always_resident_bytes",
    "temporal_validation",
    "unavailable_reason",
    "incumbent_category",
    "compile_capture",
    "v1_physical_subset",
})


def _complete(row: Mapping[str, Any]) -> bool:
    return REQUIRED_FIELDS <= row.keys()


def reduce_population(
    rows: Iterable[Mapping[str, Any]],
    *,
    expected_ids: set[str],
    plants_passed: bool,
    identity_complete: bool,
) -> dict[str, Any]:
    """Apply the frozen v2 rule without accepting a caller-provided verdict."""
    rows = list(rows)
    observed_ids = [str(row.get("id")) for row in rows]
    frame_complete = (
        len(observed_ids) == len(expected_ids)
        and len(set(observed_ids)) == len(observed_ids)
        and set(observed_ids) == expected_ids
    )
    missing_required_fields = [
        str(row.get("id", f"row_{i}"))
        for i, row in enumerate(rows)
        if not _complete(row)
    ]
    unavailable = [row for row in rows if row.get("status") != "measured"]
    measured = [row for row in rows if row.get("status") == "measured"]
    qualifiers = [
        row for row in measured
        if bool(row.get("q1_passes") or row.get("q2_passes") or row.get("q3_passes"))
    ]
    domains = {str(row["domain"]) for row in qualifiers if "domain" in row}
    maintainers = {str(row["maintainer"]) for row in qualifiers if "maintainer" in row}
    non_diffusion = [row for row in qualifiers if row.get("domain") != "diffusion"]

    indeterminate_reasons = []
    if len(unavailable) > 6:
        indeterminate_reasons.append(f"{len(unavailable)} unavailable entries > 6")
    if missing_required_fields:
        indeterminate_reasons.append("required fields missing")
    if not plants_passed:
        indeterminate_reasons.append("non-vacuity plant failure")
    if not identity_complete or not frame_complete:
        indeterminate_reasons.append("frozen frame/result identity incomplete")

    pass_conditions = {
        "qualifying_count_at_least_6": len(qualifiers) >= 6,
        "qualifying_domains_at_least_3": len(domains) >= 3,
        "qualifying_maintainers_at_least_3": len(maintainers) >= 3,
        "non_diffusion_qualifiers_at_least_4": len(non_diffusion) >= 4,
        "measured_entries_at_least_6": len(measured) >= 6,
        "unavailable_entries_at_most_6": len(unavailable) <= 6,
    }
    if indeterminate_reasons:
        verdict = INDETERMINATE
    elif all(pass_conditions.values()):
        verdict = PASS
    else:
        verdict = DEFER

    return {
        "population_gate": verdict,
        "frame_entries": len(rows),
        "measured_entries": len(measured),
        "unavailable_entries": len(unavailable),
        "qualifying_count": len(qualifiers),
        "qualifying_ids": [str(row["id"]) for row in qualifiers],
        "qualifying_domains": sorted(domains),
        "qualifying_maintainers": sorted(maintainers),
        "non_diffusion_qualifying_count": len(non_diffusion),
        "pass_conditions": pass_conditions,
        "indeterminate_reasons": indeterminate_reasons,
    }
