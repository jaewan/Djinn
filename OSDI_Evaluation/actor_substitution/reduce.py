"""Reduce a validated paired CPU packet; never infer physical cost or GPU safety."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .contract import require
from .validate import validate_run


def reduce_pair(contract, actor, actor_commitment, djinn, djinn_commitment):
    checks = [validate_run(contract, actor, actor_commitment),
              validate_run(contract, djinn, djinn_commitment)]
    require([c["arm"] for c in checks] == ["actor", "djinn"], "paired arm identity")
    require(checks[0]["source_manifest_sha256"] == checks[1]["source_manifest_sha256"],
            "paired source differs")
    required = ["H1", "H2", "H3a", "H3b_delivered", "H3b_abandoned", "H4"]
    for check in checks:
        require([h["history"] for h in check["histories"]] == required, "incomplete paired CPU gate")
        require(check["negative_controls"] is True, "missing backend negative controls")
    arms = {}
    for name, run in (("actor", actor), ("djinn", djinn)):
        rows = json.loads((Path(run) / "RESULTS.json").read_text())
        records = [step for row in rows for step in row["steps"]]
        arms[name] = {
            "histories_offered": len(rows), "histories_passed": sum(r["status"] == "passed" for r in rows),
            "steps_offered": len(records),
            "successful_steps": sum(s["outcome"] == "success" for s in records),
            "expected_known_refusal_steps": sum(s["outcome"] == "known_uncommitted" for s in records),
            "exact_observations": sum(s["request"]["op"] in ("observe", "check") for s in records),
            "backend_negative_controls_passed": 2,
        }
    return {"schema": "djinn.actor_substitution.cpu_reduction/v1",
            "decision": "CPU_SUBSTITUTE_COST_UNRESOLVED", "arms": arms,
            "source_manifest_sha256": checks[0]["source_manifest_sha256"],
            "scope": "separate CPU endpoint processes; one frozen instance of each history",
            "gpu_safety_qualified": False, "physical_cost_parity_qualified": False,
            "application_benefit_qualified": False, "performance_comparison": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--actor-commitment", type=Path, required=True)
    parser.add_argument("--djinn", type=Path, required=True)
    parser.add_argument("--djinn-commitment", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(reduce_pair(args.contract, args.actor, args.actor_commitment,
                                 args.djinn, args.djinn_commitment), indent=2))


if __name__ == "__main__":
    main()
