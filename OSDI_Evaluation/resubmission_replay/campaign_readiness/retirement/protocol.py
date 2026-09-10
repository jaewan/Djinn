"""Frozen equal-allocation retirement contrast; CPU-only protocol and provenance.

The only between-mode scientific difference is retirement_mode. Old R9-AJ
scopes/receipts stay intact and are qualified prerequisites, never new timings.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re

from OSDI_Evaluation.resubmission_replay.campaign_readiness.switching import protocol as switching

SCHEMA = "r9ak-retirement-contrast/1"
EXPERIMENT_SCHEMA = "r9ak-retirement-experiment/1"
MODES = ("copy_back", "reuse_image")
ORDER = ("reference", "baseline", "copy_back_0", "reuse_image_0", "reuse_image_1", "copy_back_1")
KEYS, GIB = switching.KEYS, switching.GIB
read, require = switching.read, switching.require
fingerprint, file_sha, cache_root = switching.fingerprint, switching.file_sha, switching.cache_root
expected_owners = switching.expected_owners
ACCEPTED_PRODUCER = "877a8897e2aafea47707dd7f70d7e5ce5443be61"
LINK_KEYS = {"directory", "stage", "manifest_sha256", "reduction_sha256", "scope_sha256", "qualified_checks"}


def fixed_fields(mode):
    require(mode in MODES, "unknown exact retirement mode")
    fields = switching.fixed_fields("control12")
    fields.update(schema=SCHEMA, retirement_mode=mode,
        purpose="bounded_equal_host_allocation_copy_decision_diagnostic",
        native_reuse="fresh_reference_and_baseline; reuse_across_mode_only_with_explicit_compatibility",
        timing_claim="small_ABBA_instrumented_diagnostic; no_DMA_or_publication_speedup_claim",
        deadline_basis="accepted R9AJ control guard at most268.984s plus identical image integrity/preparation; finite1800s outer",
        image_policy={"bootstrap": "normal_setup_retire_then_retain_detached_pinned_parameter_views",
            "install": "once_after_all_three_setup_retirements", "owner": "cache_model_fingerprint_revision_generation",
            "mode_mutable": False, "unique_parameter_image_bytes": 33519663104,
            "resident_parameter_allocation_during_trace": "none_in_either_mode",
            "auxiliary": "existing_preserve_copy_and_reactivation_placement_in_both_modes",
            "integrity": "complete_parameter_digests_after_setup_and_terminal_outside_response",
            "unknown_memory": "unknown_not_zero; logical_storage_union_separate_from_RSS",
            "failure": "poison_after_image_write_starts; retain_backing_until_quiescent_cleanup"},
        diagnostic_contract={"same_copy_observers": True, "extra_fences": False,
            "default_runtime_path_changed": False, "transport_changed": False,
            "baseline_changed": False, "hidden_warmup": False,
            "first_use_inside_trace": True, "publication_statistics": False})
    return fields


def prior_scope(spec, stage="control12"):
    return {**switching.fixed_fields(stage), "models": copy.deepcopy(spec["models"]),
            "asset_receipt_sha256": spec["asset_receipt_sha256"],
            "accepted_qualification": copy.deepcopy(spec["accepted_qualification"])}


def qualification_record(directory, expected):
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    directory = Path(directory).resolve()
    switching.validate_scope(expected)
    verify(directory)
    result = read(directory / "reduction.json")
    count = 42 if expected["stage"] == "control12" else 418
    checks = result.get("checks", [])
    by_name = {row["name"]: row for row in checks}
    require(result.get("schema") == "r9aj-actual-switching-reduction/1"
            and result.get("qualified") is True and len(checks) == len(by_name) == count
            and all(row.get("status") == "PASS" and row.get("passed") is True for row in checks),
            "complete accepted R9AJ reduction required")
    require(by_name["sealed_same_scope_source_device_inputs"]["detail"]["scope_sha256"] == fingerprint(expected),
            "R9AJ qualification belongs to another scope")
    inputs = read(directory / "inputs.json")
    require(isinstance(inputs, dict) and inputs, "qualification inputs missing")
    references = []
    for filename, identity in inputs.items():
        path = Path(filename)
        require(path.is_absolute() and file_sha(path) == identity, "prior qualification input changed/missing")
        if path.name == "manifest.json":
            verify(path.parent)
            if path.parent.name == "reference":
                references.append(path.parent)
    require(len(references) == 1, "accepted reference provenance ambiguous")
    reference = references[0]
    require(read(reference / "protocol.json") == expected
            and read(reference / "source_manifest.json")["head"] == ACCEPTED_PRODUCER,
            "prior actual-model execution identity differs")
    return dict(directory=str(directory), stage=expected["stage"],
        manifest_sha256=file_sha(directory / "manifest.json"), reduction_sha256=file_sha(directory / "reduction.json"),
        scope_sha256=fingerprint(expected), qualified_checks=count)


def make_scope(control, accepted_controls, mode):
    switching.validate_scope(control)
    require(control["stage"] == "control12", "new contrast requires exact original control12")
    return validate_scope({**fixed_fields(mode), "models": copy.deepcopy(control["models"]),
        "asset_receipt_sha256": control["asset_receipt_sha256"],
        "accepted_qualification": copy.deepcopy(control["accepted_qualification"]),
        "accepted_controls": copy.deepcopy(accepted_controls)})


def validate_scope(spec, files=False):
    require(isinstance(spec, dict), "scope must be a mapping")
    fixed = fixed_fields(spec.get("retirement_mode"))
    require(set(spec) == set(fixed) | {"models", "asset_receipt_sha256", "accepted_qualification", "accepted_controls"},
            "exact retirement scope fields differ")
    require(all(fingerprint(spec[key]) == fingerprint(value) for key, value in fixed.items()),
            "retirement scope trace/resource/image/endpoint contract differs")
    base = prior_scope(spec)
    switching.validate_scope(base, files=files)
    links = spec["accepted_controls"]
    require(isinstance(links, dict) and set(links) == {"control12", "full200pilot"}, "both accepted pilot links required")
    for stage, count in (("control12", 42), ("full200pilot", 418)):
        row = links[stage]
        expected = prior_scope(spec, stage)
        require(isinstance(row, dict) and set(row) == LINK_KEYS
                and Path(row["directory"]).is_absolute() and row["stage"] == stage
                and type(row["qualified_checks"]) is int and row["qualified_checks"] == count
                and row["scope_sha256"] == fingerprint(expected)
                and all(isinstance(row[key], str) and re.fullmatch("[0-9a-f]{64}", row[key])
                        for key in ("manifest_sha256", "reduction_sha256", "scope_sha256")),
                "accepted pilot binding differs")
        if files:
            require(qualification_record(row["directory"], expected) == row, "accepted pilot evidence changed")
    return spec


def load_scope(path, verify_payloads=True):
    return validate_scope(read(path), files=verify_payloads)


def comparison_fingerprint(spec):
    validate_scope(spec)
    return fingerprint({key: value for key, value in spec.items() if key != "retirement_mode"})


def predictions(spec):
    validate_scope(spec)
    result = switching.predictions(prior_scope(spec))
    public = result["public"]
    public["candidate_trace_weight_d2h_bytes"] = public["trace_weight_d2h_bytes"]
    if spec["retirement_mode"] == "reuse_image":
        public["trace_weight_d2h_bytes"] = 0
    public["unique_parameter_image_bytes"] = spec["image_policy"]["unique_parameter_image_bytes"]
    public["mode"] = spec["retirement_mode"]
    return result


def role_mode(name):
    require(name in ORDER, "unknown diagnostic entry")
    role = name if name in {"reference", "baseline"} else "public"
    mode = "reuse_image" if name.startswith("reuse_image_") else "copy_back"
    return role, mode


def make_experiment(root, specs):
    root = Path(root).resolve()
    require(set(specs) == set(MODES), "both prospective modes required")
    identities = {comparison_fingerprint(value) for value in specs.values()}
    require(len(identities) == 1 and all(value["retirement_mode"] == key for key, value in specs.items()),
            "mode comparison changed more than the copy decision")
    scopes = {mode: dict(path=str(root / (mode + ".json")), sha256=fingerprint(specs[mode])) for mode in MODES}
    entries = []
    for name in ORDER:
        role, mode = role_mode(name)
        entries.append(dict(name=name, role=role, mode=mode, scope_path=scopes[mode]["path"],
            scope_sha256=scopes[mode]["sha256"], out=str(root / "runs" / name),
            guard=str(root / "runs" / (name + ".status.json"))))
    return dict(schema=EXPERIMENT_SCHEMA, comparison_sha256=next(iter(identities)), scopes=scopes, entries=entries)


def validate_experiment(experiment, *, files=False):
    require(isinstance(experiment, dict) and set(experiment) == {"schema", "comparison_sha256", "scopes", "entries"}
            and experiment["schema"] == EXPERIMENT_SCHEMA, "experiment schema differs")
    scopes = experiment["scopes"]
    require(isinstance(scopes, dict) and set(scopes) == set(MODES), "experiment mode scopes differ")
    paths = {}
    for mode, row in scopes.items():
        require(set(row) == {"path", "sha256"} and Path(row["path"]).is_absolute()
                and re.fullmatch("[0-9a-f]{64}", row["sha256"]), "experiment scope link differs")
        paths[mode] = Path(row["path"])
    root = paths["copy_back"].parent
    require(all(path == root / (mode + ".json") for mode, path in paths.items()), "scope roots/names differ")
    require(isinstance(experiment["comparison_sha256"], str) and re.fullmatch("[0-9a-f]{64}", experiment["comparison_sha256"]),
            "comparison identity missing")
    require(isinstance(experiment["entries"], list) and len(experiment["entries"]) == len(ORDER), "exact six-role order required")
    for name, row in zip(ORDER, experiment["entries"]):
        role, mode = role_mode(name)
        require(row == dict(name=name, role=role, mode=mode, scope_path=scopes[mode]["path"],
            scope_sha256=scopes[mode]["sha256"], out=str(root / "runs" / name),
            guard=str(root / "runs" / (name + ".status.json"))), "experiment order/role/path binding differs")
    if files:
        values = {mode: load_scope(path) for mode, path in paths.items()}
        require(make_experiment(root, values) == experiment, "sealed mode experiment changed")
    return experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--accepted-control", type=Path, required=True)
    parser.add_argument("--accepted-switching", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.capture_root.resolve()
    require(not root.exists(), "fresh diagnostic root required")
    # The prior reference is recovered from its sealed reader inputs, not an
    # assumed worktree-relative historical path.
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    verify(args.accepted_control)
    inputs = read(args.accepted_control / "inputs.json")
    references = [Path(path).parent for path in inputs if Path(path).parts[-2:] == ("reference", "manifest.json")]
    require(len(references) == 1, "prior reference link missing/ambiguous")
    control = switching.load_scope(references[0] / "protocol.json")
    require(switching.accepted_scope(control) == switching.actual.make_scope(read(args.assets)), "assets differ from accepted original roster")
    links = {"control12": qualification_record(args.accepted_control, control),
        "full200pilot": qualification_record(args.accepted_switching,
            {**switching.fixed_fields("full200pilot"), "models": control["models"],
             "asset_receipt_sha256": control["asset_receipt_sha256"], "accepted_qualification": control["accepted_qualification"]})}
    specs = {mode: make_scope(control, links, mode) for mode in MODES}
    experiment = validate_experiment(make_experiment(root, specs))
    root.mkdir(parents=True, exist_ok=False)
    for mode, spec in specs.items():
        with (root / (mode + ".json")).open("x") as stream:
            json.dump(spec, stream, indent=2, allow_nan=False)
            stream.write("\n")
    with (root / "experiment.json").open("x") as stream:
        json.dump(experiment, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(gpu_executed=False, experiment=str(root / "experiment.json"),
                         comparison_sha256=experiment["comparison_sha256"], order=list(ORDER))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
