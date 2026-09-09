"""Prospective R9-AG single-block, common-CPU-endpoint execution contract."""
from copy import deepcopy
from pathlib import Path
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import protocol as af

SCHEMA = "whitebox13b-timing/1"
CUTS = [1, 10, 20, 30, 39]
ARMS = ["recompute", "retained", "djinn"]
STAGES = ["capture", "donor_capture", "identity", "donor", "identity_after"]
HISTORY = ["capture", "donor_capture", "park", "restore", "identity", "donor", "identity_after", "close"]
fingerprint, digest = af.fingerprint, af.digest


def make_spec(base, reference_identity, *, mode="qualify"):
    value = dict(schema=SCHEMA, base_scope=deepcopy(base), mode=mode,
        selected_cuts=list(CUTS), arms=list(ARMS), arm_order=list(ARMS),
        warmup_cuts=[10] if mode == "pilot" else [], history=list(HISTORY), output_stages=list(STAGES),
        reference_identity=deepcopy(reference_identity),
        endpoint={"kind": "complete_cpu_fp32_tensor_received_over_socket", "shape": base["expected_output_shape"],
            "evidence_outside_episode": True, "kv_returned": False},
        semantics={"output_memoization": False, "capture": "full_forward_then_publish",
            "recompute_policy": "donor_input_equivalent_full_recompute", "whole_program_optimality": False,
            "application_necessity": False, "block_count": 1, "statistical_significance": False},
        launch={"baseline_port": 15994, "deadline_s": base["launch"]["deadline_s"]})
    return validate(value)


def validate(spec):
    if type(spec) is not dict or spec.get("schema") != SCHEMA:
        raise ValueError("unknown timing specification")
    base = spec["base_scope"]
    af.validate_scope(base, require_files=False)
    if spec["mode"] not in {"qualify", "pilot"}:
        raise ValueError("explicit qualify/pilot mode required")
    if spec["mode"] == "pilot" and base["launch"]["execution_profile"] != "exclusive_functional":
        raise ValueError("no comparative timing on shared GPU")
    expected_keys = {"schema", "base_scope", "mode", "selected_cuts", "arms", "arm_order", "warmup_cuts",
        "history", "output_stages", "reference_identity", "endpoint", "semantics", "launch"}
    if set(spec) != expected_keys:
        raise ValueError("timing fields differ")
    for key, value in (("selected_cuts", CUTS), ("arms", ARMS), ("arm_order", ARMS),
        ("warmup_cuts", [10] if spec["mode"] == "pilot" else []), ("history", HISTORY), ("output_stages", STAGES)):
        if fingerprint(spec[key]) != fingerprint(value):
            raise ValueError("fixed prospective field differs: " + key)
    if base["launch"]["selected_cuts"] != CUTS:
        raise ValueError("full matrix scope required")
    ids, donor = base["inputs"]["recipient_ids"], base["inputs"]["donor_ids"]
    if len(ids) != len(donor) or ids[:-1] != donor[:-1] or ids[-1] == donor[-1]:
        raise ValueError("donor shortcut requires identical prefix and different final token")
    ref = spec["reference_identity"]
    if set(ref) != {"native_capture", "native_manifest_sha256", "base_scope_sha256", "audit_capture", "audit_manifest_sha256"}:
        raise ValueError("explicit sealed reference/audit identity required")
    for key in ("native_capture", "audit_capture"):
        if not Path(ref[key]).is_absolute(): raise ValueError("absolute reference required")
    for key in ("native_manifest_sha256", "base_scope_sha256", "audit_manifest_sha256"):
        if type(ref[key]) is not str or len(ref[key]) != 64 or any(c not in "0123456789abcdef" for c in ref[key]):
            raise ValueError("reference digest required")
    if spec["endpoint"] != {"kind":"complete_cpu_fp32_tensor_received_over_socket", "shape":base["expected_output_shape"],
        "evidence_outside_episode":True, "kv_returned":False}:
        raise ValueError("common endpoint changed")
    if spec["semantics"] != {"output_memoization":False, "capture":"full_forward_then_publish",
        "recompute_policy":"donor_input_equivalent_full_recompute", "whole_program_optimality":False,
        "application_necessity":False, "block_count":1, "statistical_significance":False}:
        raise ValueError("selected execution semantics changed")
    if spec["launch"] != {"baseline_port":15994, "deadline_s":base["launch"]["deadline_s"]}:
        raise ValueError("bounded launch changed")
    return spec
