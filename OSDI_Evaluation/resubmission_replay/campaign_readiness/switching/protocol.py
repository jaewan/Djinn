"""Frozen actual P23/G50 switching control and one instrumented 200 pilot.

This is current-build A40 revalidation. The accepted R9-AI scope remains intact;
its numerical/asset contract is carried forward, not relabelled as a new run.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random
import re

from OSDI_Evaluation.resubmission_replay.actual_roster import protocol as actual
from OSDI_Evaluation.resubmission_replay.switching_pilot import protocol as recipe

SCHEMA = "r9aj-actual-switching-pilot/1"
KEYS, GIB = actual.KEYS, actual.GIB
STAGES = ("control12", "full200pilot")
ACCEPTED_SOURCE = "f369f188cfd6914aed84bc64c320dd9aef719168"
PORTS = dict(control=16990, data=16991, client_control=16992,
             client_data=16993, observer=16994)
fingerprint, file_sha, cache_root = actual.fingerprint, actual.file_sha, actual.cache_root
require = actual.require


def read(path):
    def unique(rows):
        result = dict(rows)
        require(len(rows) == len(result), "duplicate JSON key")
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def trace(stage):
    require(stage in STAGES, "unknown switching stage")
    if stage == "control12":
        return list(actual.TRACE)
    # The inherited recipe's seed, sampler, weights and length are unchanged;
    # only its original-model rank mapping is made explicit here.
    return random.Random(recipe.SEED).choices(list(KEYS), weights=[1, .5, 1 / 3], k=recipe.REQUESTS)


def trace_digest(sequence):
    return hashlib.sha256(json.dumps(sequence, separators=(",", ":")).encode()).hexdigest()


def expected_owners(sequence):
    return [f"r9ab-{index:03d}-{key}" for index, key in enumerate(sequence)]


def fixed_fields(stage):
    sequence = trace(stage)
    pilot = stage == "full200pilot"
    fields = actual.fixed_fields("roster")
    fields.update(schema=SCHEMA, stage=stage, trace=sequence, ports=dict(PORTS),
        purpose="one_bounded_actual_A40_instrumented_switching_pilot",
        pilot_requests=len(sequence), publication_statistics=False, repetitions=1,
        first_kernel_use="charged_inside_trace; host_preparation_does_not_warm_kernels",
        output_contract="all_50_IDs_and_complete_raw_FP32_final_logits",
        public_endpoint="complete_wire_response_to_CPU_client",
        baseline_endpoint="complete_CPU_output_in_native_retained_worker",
        instrumentation="model_copy_API_wrappers_inside_execution; inventories_outside_response",
        observer_storage="lossless_append_only_copy_ledger_and_exact_prefix_references",
        observer_cpu_cost="cumulative_history_scans; no_linear_CPU_cost_claim",
        timing_claim="single_instrumented_exploratory_comparison; no_RPC_tax_subtraction",
        native_reuse="disabled; fresh_same_scope_same_source_same_device_reference_required",
        owner_namespace="r9ab-ordinal-model_in_fresh_owned_worker",
        trace_recipe={"sampler": "Python3.11 random.Random.choices weights1,1/2,1/3" if pilot else
                       "unchanged original_roster.protocol.TRACE diagnostic control",
            "seed": recipe.SEED if pilot else None, "rank_order": list(KEYS),
            "counts": dict(Counter(sequence)), "trace_sha256": trace_digest(sequence)},
        registration_timeout_s=1200, worker_startup_timeout_s=180,
        public_client_timeout_s=5400 if pilot else 1500, worker_exit_timeout_s=60,
        deadline_s=6000 if pilot else 1800,
        output_disk_free_required_bytes=(16 if pilot else 8) * GIB,
        deadline_basis="R9-AI /2 maximum 12-request whole-role guard 258.003s; "
            "200/12 linear whole-role extrapolation <4301s; full client5400/outer6000s "
            "includes setup, cumulative observation and capture allowance. "
            "Main must accept new-driver control before full launch; timeout stays failure.")
    fields["worker_environment"].update(R9AB_OVERHEAD_DIAGNOSTIC="0",
        R9AB_EXECUTION_MODE_DIAGNOSTIC="0", R9AC_EXECUTION_ATTRIBUTION="0")
    return fields


def accepted_scope(spec):
    """Reconstruct only the prior immutable contract for compatibility checks."""
    return {**actual.fixed_fields("roster"), "models": copy.deepcopy(spec["models"]),
            "asset_receipt_sha256": spec["asset_receipt_sha256"]}


def qualification_record(directory, prior):
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    directory = Path(directory).resolve()
    verify(directory)
    result = read(directory / "reduction.json")
    require(result["schema"] == "r9ai-actual-roster-reduction/2"
            and result["qualified"] is True and result["actual_g50_qualified"] is True,
            "accepted actual G50 qualification required")
    checks = {row["name"]: row for row in result["checks"]}
    require(len(checks) == len(result["checks"]) == 36 and all(
        row["status"] == "PASS" and row["passed"] is True for row in checks.values()),
        "complete accepted 36-check R9-AI qualification required")
    require(checks["prospective_actual_scope"]["detail"] == fingerprint(prior)
            and checks["sealed_capture_inputs"]["detail"]["scope_sha256"] == fingerprint(prior),
            "qualification belongs to another actual scope")
    inputs = read(directory / "inputs.json")
    references = [Path(path).parent for path in inputs if Path(path).parts[-2:] == ("reference", "manifest.json")]
    require(len(references) == 1, "qualification native provenance missing/ambiguous")
    reference = references[0]
    require(file_sha(reference / "manifest.json") == inputs[str(reference / "manifest.json")],
            "accepted reference identity changed")
    verify(reference)
    require(read(reference / "protocol.json") == prior
            and read(reference / "source_manifest.json")["head"] == ACCEPTED_SOURCE,
            "accepted qualification source/scope differs")
    return {"directory": str(directory), "manifest_sha256": file_sha(directory / "manifest.json"),
            "reduction_sha256": file_sha(directory / "reduction.json"),
            "scope_sha256": fingerprint(prior), "source_head": ACCEPTED_SOURCE,
            "qualified_checks": 36, "standing": "accepted_R9AI_actual_G50; not_this_pilot"}


def make_scope(receipt, prior, qualification, *, stage="control12"):
    actual.validate_scope(prior)
    require(prior == actual.make_scope(receipt), "sealed assets do not reproduce accepted actual scope")
    spec = {**fixed_fields(stage), "models": copy.deepcopy(prior["models"]),
        "asset_receipt_sha256": fingerprint(receipt), "accepted_qualification": copy.deepcopy(qualification)}
    return validate_scope(spec)


def validate_scope(spec, files=False):
    fixed = fixed_fields(spec.get("stage"))
    require(set(spec) == set(fixed) | {"models", "asset_receipt_sha256", "accepted_qualification"},
            "switching scope fields differ")
    require(all(spec[k] == value and type(spec[k]) is type(value) for k, value in fixed.items()),
            "exact prospective switching trace/resource/endpoint contract differs")
    prior = accepted_scope(spec)
    actual.validate_scope(prior, files=files)
    q = spec["accepted_qualification"]
    require(set(q) == {"directory", "manifest_sha256", "reduction_sha256", "scope_sha256",
                      "source_head", "qualified_checks", "standing"}
            and Path(q["directory"]).is_absolute() and q["scope_sha256"] == fingerprint(prior)
            and q["source_head"] == ACCEPTED_SOURCE and type(q["qualified_checks"]) is int
            and q["qualified_checks"] == 36 and q["standing"] == "accepted_R9AI_actual_G50; not_this_pilot"
            and all(re.fullmatch("[0-9a-f]{64}", q[key]) for key in
                    ("manifest_sha256", "reduction_sha256", "scope_sha256")),
            "accepted qualification binding missing or changed")
    if files:
        require(qualification_record(q["directory"], prior) == q, "qualification provenance changed")
    return spec


def load_scope(path, verify_payloads=True):
    return validate_scope(read(path), files=verify_payloads)


def predictions(spec):
    from OSDI_Evaluation.resubmission_replay.switching_policy.policy import plan_lru, audit_lru_history
    validate_scope(spec)
    result = {}
    for arm, placement, field in (("public", "contiguous", "expected_ring_bytes"),
                                  ("baseline", "packed", "expected_weight_bytes")):
        sizes = {key: row[field] for key, row in spec["models"].items()}
        rows = plan_lru(spec["trace"], sizes, spec["gpu_weight_budget_bytes"], placement)
        result[arm] = {"predicted_not_observed": True,
            **audit_lru_history(spec["trace"], sizes, spec["gpu_weight_budget_bytes"], rows, placement),
            "trace_weight_d2h_bytes": sum(spec["models"][key]["expected_weight_bytes"]
                for row in rows for key in row["evicted"]) if arm == "public" else 0}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--accepted-scope", type=Path, required=True)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, default="control12")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    prior = actual.load_scope(args.accepted_scope)
    spec = make_scope(read(args.assets), prior, qualification_record(args.qualification, prior), stage=args.stage)
    validate_scope(spec, files=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(spec, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"scope_sha256": fingerprint(spec), "trace": spec["trace_recipe"],
                      "predictions": predictions(spec), "gpu_executed": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
