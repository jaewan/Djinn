"""Prospective actual/small GPU scope; no Torch, CUDA, network or launch imports."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

from OSDI_Evaluation.resubmission_replay.whitebox_13b import protocol as cpu_protocol

SCHEMA = "whitebox13b-gpu/1"
ARM_SCHEMA = "whitebox13b-gpu-arm/1"
CUTS = [1, 10, 20, 30, 39]
GIB, MIB = 1024**3, 1024**2


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*MIB), b""):
            h.update(chunk)
    return h.hexdigest()


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def small_scope(snapshot=None, *, shared=False, cuts=None):
    scope = cpu_protocol.tiny_protocol()
    scope.update(schema=SCHEMA, profile="small_gpu", sequence_length=128,
                 expected_output_shape=[1, 128, 128])
    scope["model"].update(model_id=None if snapshot is None else str(Path(snapshot).resolve()),
        snapshot=None if snapshot is None else str(Path(snapshot).resolve()),
        identity_kind="local-generated")
    recipient = [1] + [3 + (7*i) % 125 for i in range(127)]
    donor = recipient[:-1] + [(recipient[-1]+1) % 128]
    scope["inputs"].update(recipient_ids=recipient, donor_ids=donor,
        attention_mask=[1]*128, position_ids=list(range(128)), construction={
            "kind": "fixed_integer_fixture", "description": "Seed7 random40layer FP16; BOS1 then3+(7*i)%125 for127 positions; donor increments last ID modulo128. No application-quality claim."})
    scope["execution"]["parameter_dtype"] = "float16"
    scope["numerical"].update(atol=0.0, rtol=0.0)
    profile = "shared_functional" if shared else "exclusive_functional"
    scope["resources"].update(host_state_capacity_bytes=64*MIB, worker_host_limit_bytes=8*GIB,
        client_host_limit_bytes=2*GIB, device_limit_bytes=4*GIB, device_headroom_bytes=4*GIB,
        evidence_limit_bytes=GIB, text_capacity_bytes=128*MIB,
        data_capacity_bytes=GIB, stack_capacity_bytes=512*MIB, ring_capacity_bytes=0,
        placement="resident", execution_profile=profile)
    scope["launch"] = {"selected_cuts": [10] if cuts is None else list(cuts),
        "execution_profile": profile, "ports": {"control": 15990, "data": 15991, "observer": 15992},
        "deadline_s": 300, "worker_env": {
            "GENIE_VMU_TEXT_RATIO": "0.98", "GENIE_VMU_DATA_RATIO": "0.015", "GENIE_VMU_STACK_RATIO": "0.005",
            "GENIE_VMU_TEXT_CAP_GB": "0.125", "GENIE_VMU_RING_THRESHOLD": "2.0",
            "GENIE_VMU_RING_BUFFER_GB": "0", "GENIE_VMU_RING_BUFFER": "false",
            "GENIE_VMU_SESSION_ARENA_MB": "1", "GENIE_VMU_OS_RESERVE_GB": "2",
            "GENIE_VMU_SAFETY_MARGIN_GB": "1", "GENIE_VMU_MIN_VIABLE_GB": "6"}}
    scope["resource_semantics"] = "observed process/CUDA peaks bounded; Text exact, Data/Stack ceilings; driver headroom checked independently, not part of own allocation limit"
    scope["checkpoint_manifest"] = {}
    scope["expected_saved_output_count"] = len(scope["launch"]["selected_cuts"])*15
    return scope


def actual_scope(prepared=None, *, cuts=None):
    scope = deepcopy(prepared) if prepared is not None else cpu_protocol.actual_protocol()
    cpu_protocol.validate_protocol(scope)
    scope["schema"] = SCHEMA
    scope["model"]["identity_kind"] = "hf-snapshot"
    scope["launch"] = {"selected_cuts": [10] if cuts is None else list(cuts),
        "execution_profile": "exclusive_functional", "ports": {"control": 15990, "data": 15991, "observer": 15992},
        "deadline_s": 900, "worker_env": None}
    scope["resource_semantics"] = small_scope()["resource_semantics"]
    scope["checkpoint_manifest"] = {}
    scope["expected_saved_output_count"] = len(scope["launch"]["selected_cuts"])*15
    return scope


def checkpoint_inventory(snapshot):
    root = Path(snapshot).resolve()
    _require(root.is_dir(), "materialized checkpoint directory required")
    inventory = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in {".json", ".safetensors", ".model"}:
            inventory[str(path.relative_to(root))] = {"size": path.stat().st_size, "sha256": digest(path)}
    _require("config.json" in inventory and any(p.endswith(".safetensors") for p in inventory),
             "config and safetensors weights required")
    return inventory


def validate_scope(scope, *, require_files=True):
    _require(type(scope) is dict and scope.get("schema") == SCHEMA, "unknown GPU scope")
    small = scope.get("profile") == "small_gpu"
    _require(small or scope.get("profile") == "actual13b", "unknown model profile")
    model, inputs, launch, resources = (scope[k] for k in ("model", "inputs", "launch", "resources"))
    expected = small_scope() if small else actual_scope()
    _require(set(scope) == set(expected), "scope fields differ")
    _require(set(model) == set(expected["model"]), "model fields differ")
    _require(fingerprint(scope["cut_counts"]) == fingerprint(CUTS)
             and fingerprint(scope["cuts_zero_based"]) == fingerprint([c-1 for c in CUTS]), "cut convention changed")
    selected = launch["selected_cuts"]
    _require(type(selected) is list and selected in ([10], CUTS) and all(type(x) is int for x in selected),
             "predeclare one-cut10 qualification or complete five-cut matrix")
    _require(scope["expected_saved_output_count"] == 15*len(selected), "output count differs")
    for key in ("submitted_revision", "execution", "sequence_length", "expected_output_shape", "numerical",
                "capture_semantics", "endpoint", "updates", "actual_model_qualified", "performance_comparison", "resource_semantics"):
        _require(fingerprint(scope[key]) == fingerprint(expected[key]), "frozen contract changed: " + key)
    for key in set(model) - {"model_id", "snapshot", "revision"}:
        _require(fingerprint(model[key]) == fingerprint(expected["model"][key]), "model geometry/identity differs: " + key)
    _require(launch["execution_profile"] in {"shared_functional", "exclusive_functional"}, "functional only")
    _require(small or launch["execution_profile"] == "exclusive_functional", "actual13B shared launch not selected")
    _require(resources["execution_profile"] == launch["execution_profile"], "resource/profile mismatch")
    _require(resources["placement"] == "resident" and resources["ring_capacity_bytes"] == 0, "resident scope required")
    if small:
        _require(fingerprint(inputs) == fingerprint(expected["inputs"]), "fixed small input fixture changed")
        fixed = expected["resources"].copy()
        fixed["execution_profile"] = launch["execution_profile"]
        _require(fingerprint(resources) == fingerprint(fixed), "small resource caps changed")
        _require(launch["worker_env"] == expected["launch"]["worker_env"], "small VMU policy changed")
        _require(model["revision"] is None and model["model_id"] == model["snapshot"], "local identity is not an HF revision")
    else:
        old = {k: deepcopy(scope[k]) for k in cpu_protocol.actual_protocol()}
        old["schema"] = cpu_protocol.SCHEMA
        old["model"].pop("identity_kind")
        old["expected_saved_output_count"] = 75
        cpu_protocol.validate_protocol(old)
        _require(model["model_id"] == cpu_protocol.ACTUAL_MODEL_ID, "actual checkpoint repository changed")
        _require(all(v is not None for v in inputs.values()), "actual inputs/tokenizer unresolved")
        _require(not cpu_protocol.resource_blockers(old), "actual resource policy unresolved or below necessary floor")
    _require(type(launch["deadline_s"]) is int and 0 < launch["deadline_s"] <= 900, "bounded launch deadline required")
    ports = launch["ports"]
    _require(set(ports) == {"control", "data", "observer"} and len(set(ports.values())) == 3
        and all(type(v) is int and 1024 <= v <= 65535 for v in ports.values()), "distinct nonprivileged ports required")
    _require(isinstance(launch["worker_env"], dict) and launch["worker_env"], "explicit worker placement policy required")
    _require(all(type(k) is str and k.startswith("GENIE_VMU_") and type(v) is str for k,v in launch["worker_env"].items()),
             "only declared VMU environment knobs allowed")
    if require_files:
        path = model["snapshot"]
        _require(type(path) is str and Path(path).is_absolute(), "absolute materialized checkpoint path required")
        _require(scope["checkpoint_manifest"] and checkpoint_inventory(path) == scope["checkpoint_manifest"],
                 "checkpoint payload identity changed or absent")
        if not small:
            from OSDI_Evaluation.resubmission_replay.whitebox_13b import prepare
            status = prepare.assess(old, verify_payloads=True)
            _require(status["prerequisites_validated"], "actual checkpoint/input preparation not qualified")
    return scope


def expected_cases(scope):
    return [f"cut-{cut:02d}" for cut in scope["launch"]["selected_cuts"]]


def vmu_policy(scope, *, total_bytes, initial_free_bytes, registration_free_bytes=None, weight_bytes=None):
    """Read-only launch inequality check, not CUDA peak or binding evidence."""
    env, r = scope["launch"]["worker_env"], scope["resources"]
    required = (
        "GENIE_VMU_TEXT_RATIO", "GENIE_VMU_DATA_RATIO", "GENIE_VMU_STACK_RATIO",
        "GENIE_VMU_TEXT_CAP_GB", "GENIE_VMU_RING_THRESHOLD", "GENIE_VMU_OS_RESERVE_GB",
        "GENIE_VMU_SAFETY_MARGIN_GB", "GENIE_VMU_MIN_VIABLE_GB")
    values = {k: float(v) for k,v in env.items() if k in required}
    _require(set(values)==set(required) and all(math.isfinite(v) and v>0 for v in values.values()), "finite positive VMU policy required")
    ratios = [values[f"GENIE_VMU_{name}_RATIO"] for name in ("TEXT", "DATA", "STACK")]
    if abs(sum(ratios)-1)>1e-6:
        ratios = [v/sum(ratios) for v in ratios]
    safe = max(0,min(total_bytes-int(values["GENIE_VMU_OS_RESERVE_GB"]*GIB),
                   initial_free_bytes-int(values["GENIE_VMU_SAFETY_MARGIN_GB"]*GIB)))
    capacities = [min(int(safe*ratios[0]),int(values["GENIE_VMU_TEXT_CAP_GB"]*GIB)),
                  int(safe*ratios[1]), int(safe*ratios[2])]
    _require(safe>=values["GENIE_VMU_MIN_VIABLE_GB"]*GIB, "VMU below minimum viable")
    _require(capacities[0]==r["text_capacity_bytes"] and capacities[1]<=r["data_capacity_bytes"]
             and capacities[2]<=r["stack_capacity_bytes"], "actual VMU budgets differ from Text/exceed Data/Stack limits")
    _require(sum(capacities)<=initial_free_bytes-r["device_headroom_bytes"], "VMU declared slabs leave insufficient peer/driver headroom")
    if weight_bytes is not None:
        _require(type(weight_bytes) is int and 0<weight_bytes<=capacities[0], "weights cannot fit declared Text")
    if registration_free_bytes is not None:
        _require(weight_bytes is not None and weight_bytes<=values["GENIE_VMU_RING_THRESHOLD"]*registration_free_bytes,
                 "primary registration would choose a ring")
    return {"safe_capacity_bytes":safe,"text_capacity_bytes":capacities[0],
        "data_capacity_bytes":capacities[1],"stack_capacity_bytes":capacities[2],
        "registration_ring_check":registration_free_bytes is not None,
        "observed_fit":False}
