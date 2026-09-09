#!/usr/bin/env python3
"""Validate, mechanically reduce, and seal R2 residency v2 rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.asplos_r2_residency_reduce_v2 import (
    DEFER,
    INDETERMINATE,
    PASS,
    reduce_population,
)

ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "experiments/asplos_r2_residency_population_frame_v1.json"
PROTOCOL = ROOT / "experiments/asplos_r2_residency_population_protocol_v2.md"
AMENDMENT = ROOT / "experiments/asplos_r2_residency_population_protocol_v2_1.md"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_filename(model_id: str) -> str:
    return model_id.replace("/", "__") + ".json"


def _plant_row(i: int, *, qualifies: bool = False, unavailable: bool = False) -> dict:
    return {
        "id": f"plant{i}",
        "domain": ["vision", "audio", "nlp", "diffusion"][i % 4],
        "maintainer": ["a", "b", "c", "d"][i % 4],
        "status": "unavailable" if unavailable else "measured",
        "identity": {},
        "q1_passes": qualifies,
        "q2_passes": False,
        "q3_passes": False,
        "byte_quantities": {},
        "phase_frontier": [],
        "always_resident_bytes": 0,
        "temporal_validation": {},
        "unavailable_reason": {} if unavailable else None,
        "incumbent_category": "plant",
        "compile_capture": {},
        "v1_physical_subset": False,
    }


def plant_receipt() -> dict[str, object]:
    expected = {f"plant{i}" for i in range(18)}
    cases = {
        "pass_6_of_18": ([_plant_row(i, qualifies=i < 6) for i in range(18)], PASS),
        "defer_5_of_18": ([_plant_row(i, qualifies=i < 5) for i in range(18)], DEFER),
        "indeterminate_7_unavailable": (
            [_plant_row(i, unavailable=i < 7) for i in range(18)], INDETERMINATE
        ),
    }
    observed = {}
    for name, (rows, expected_verdict) in cases.items():
        verdict = reduce_population(
            rows, expected_ids=expected, plants_passed=True, identity_complete=True
        )["population_gate"]
        observed[name] = {"expected": expected_verdict, "observed": verdict, "passed": verdict == expected_verdict}
    return {"cases": observed, "all_passed": all(case["passed"] for case in observed.values())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")

    frame = json.loads(FRAME.read_text())
    expected = {entry["id"] for entry in frame["entries"]}
    by_id = {entry["id"]: entry for entry in frame["entries"]}
    rows = [json.loads((args.source / row_filename(model_id)).read_text()) for model_id in sorted(expected)]
    plants = plant_receipt()
    identities_match = all(
        row.get("id") in by_id
        and row.get("identity", {}).get("revision") == by_id[row["id"]]["revision"]
        for row in rows
    )
    summary = reduce_population(
        rows,
        expected_ids=expected,
        plants_passed=bool(plants["all_passed"]),
        identity_complete=identities_match,
    )
    result = {
        "schema": "djinn-r2-residency-population-result/v2",
        "protocol_sha256": sha(PROTOCOL),
        "amendment_sha256": sha(AMENDMENT),
        "frame_sha256": sha(FRAME),
        "summary": summary,
        "plant_receipt": plants,
        "rows": rows,
        "interpretation": {
            "research_action": "operator_and_semantic_gates_only" if summary["population_gate"] == PASS else "DEFER_R2",
            "implementation_authorized": False,
            "safe_packing_claimed": False,
            "deployment_prevalence_claimed": False,
        },
    }

    args.out.mkdir(parents=True)
    raw = args.out / "raw"
    raw.mkdir()
    for model_id in sorted(expected):
        shutil.copy2(args.source / row_filename(model_id), raw / row_filename(model_id))
    (args.out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    provenance = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": sys.version,
        "pip_freeze": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
        "protocol_sha256": sha(PROTOCOL),
        "amendment_sha256": sha(AMENDMENT),
        "frame_sha256": sha(FRAME),
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    manifest = []
    for path in sorted(p for p in args.out.rglob("*") if p.is_file()):
        manifest.append(f"{sha(path)}  {path.relative_to(args.out)}")
    (args.out / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
