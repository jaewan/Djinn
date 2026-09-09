"""Prospective whitebox scope; standard library only, no launch or model loads."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re

SCHEMA = "whitebox13b-scope/1"
CUT_COUNTS = (1, 10, 20, 30, 39)
ACTUAL_MODEL_ID = "meta-llama/Llama-2-13b-hf"
TINY_MODEL_ID = "random-llama-40layer-fixture"
MIB = 1024 ** 2
GIB = 1024 ** 3
RESOURCE_BYTES = ("host_state_capacity_bytes", "worker_host_limit_bytes",
    "client_host_limit_bytes", "device_limit_bytes", "device_headroom_bytes",
    "evidence_limit_bytes", "text_capacity_bytes", "data_capacity_bytes",
    "stack_capacity_bytes", "ring_capacity_bytes")


def _base(profile):
    actual = profile == "actual13b"
    length, width, vocab = (2048, 5120, 32000) if actual else (7, 32, 128)
    ids = [1, 4, 9, 2, 8, 3, 10]
    donor = [1, 4, 9, 2, 8, 3, 11]
    resources = dict.fromkeys(RESOURCE_BYTES)
    resources.update(placement=None, execution_profile=None)
    if not actual:
        resources.update(host_state_capacity_bytes=16*MIB, worker_host_limit_bytes=4*GIB,
            client_host_limit_bytes=GIB, device_limit_bytes=0, device_headroom_bytes=0,
            evidence_limit_bytes=64*MIB, text_capacity_bytes=0, data_capacity_bytes=0,
            stack_capacity_bytes=0, ring_capacity_bytes=0,
            placement="cpu", execution_profile="cpu_structural")
    return {
        "schema": SCHEMA, "profile": profile, "submitted_revision": None,
        "model": {"model_id": ACTUAL_MODEL_ID if actual else TINY_MODEL_ID,
            "revision": None, "snapshot": None, "architecture": "llama", "layers": 40,
            "hidden_size": width, "intermediate_size": 13824 if actual else 64,
            "num_attention_heads": 40 if actual else 4,
            "num_key_value_heads": 40 if actual else 4, "vocab_size": vocab,
            "pretraining_tp": 1, "seed": None if actual else 7},
        "execution": {"parameter_dtype": "float16" if actual else "float32",
            "output_dtype": "float32", "attention": "eager", "use_cache": False,
            "batch": 1, "eval": True, "grad_enabled": False},
        "sequence_length": length,
        "inputs": {"recipient_ids": None if actual else ids,
            "donor_ids": None if actual else donor,
            "attention_mask": None if actual else [1]*length,
            "position_ids": None if actual else list(range(length)),
            "tokenizer_identity": None,
            "construction": None if actual else {"kind": "fixed_integer_fixture",
                "description": "Frozen integer IDs for random tiny weights; no tokenizer or application claim"}},
        "cut_counts": list(CUT_COUNTS), "cuts_zero_based": [v-1 for v in CUT_COUNTS],
        "expected_output_shape": [1, length, vocab],
        "expected_saved_output_count": 75,
        "numerical": {"native_repeats": 2, "atol": 0.0 if actual else 1e-6,
            "rtol": 0.0 if actual else 1e-5, "require_intervention_effect": True},
        "resources": resources,
        "capture_semantics": "full_forward_then_publish_checkpoint_not_early_stop",
        "endpoint": "complete_final_logits_materialized_on_CPU",
        "updates": ["identity", "donor_all_channels", "identity_after_patch"],
        "actual_model_qualified": False, "performance_comparison": False,
    }


def actual_protocol():
    """An unresolved actual-model scope, never a ready checkpoint declaration."""
    return _base("actual13b")


def tiny_protocol():
    return _base("tiny_cpu")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def expected_cases(scope):
    validate_protocol(scope)
    return [f"cut-{count:02d}" for count in CUT_COUNTS]


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _same(value, expected):
    # JSON/Python considers True == 1. A prospective schema must not.
    return fingerprint(value) == fingerprint(expected)


def validate_protocol(scope):
    """Validate a declared scope, allowing explicit null actual prerequisites.

    This is not checkpoint, hardware, authorization or numerical qualification.
    Return the original scope without modifying any caller-owned field.
    """
    _require(type(scope) is dict, "scope must be an object")
    profile = scope.get("profile")
    _require(profile in {"actual13b", "tiny_cpu"}, "unknown execution profile")
    base = _base(profile)
    _require(set(scope) == set(base), "scope fields differ")
    for key in set(base) - {"model", "inputs", "resources"}:
        _require(_same(scope[key], base[key]), "frozen scope differs: " + key)
    for group in ("model", "inputs", "resources"):
        _require(type(scope[group]) is dict and set(scope[group]) == set(base[group]),
                 "scope group fields differ: " + group)
    if profile == "tiny_cpu":
        _require(_same(scope, base), "tiny fixture differs from frozen structural scope")
        return scope
    model = scope["model"]
    for key in set(model) - {"revision", "snapshot"}:
        _require(_same(model[key], base["model"][key]), "actual model geometry/identity differs: " + key)
    revision = model["revision"]
    _require(revision is None or type(revision) is str and re.fullmatch(r"[0-9a-f]{40}", revision),
             "actual revision must be an immutable lower-case commit or null")
    path = model["snapshot"]
    _require(path is None or type(path) is str and bool(path) and Path(path).is_absolute(),
             "snapshot must be an explicit absolute local path or null")
    values, length, vocab = scope["inputs"], scope["sequence_length"], model["vocab_size"]
    vector_keys = ("recipient_ids", "donor_ids", "attention_mask", "position_ids")
    present = [values[k] is not None for k in vector_keys]
    _require(all(present) or not any(present), "input vectors must be jointly present or unresolved")
    if all(present):
        for key in vector_keys:
            _require(type(values[key]) is list and len(values[key]) == length
                and all(type(x) is int for x in values[key]), "exact 2048 integer inputs required: " + key)
        for key in ("recipient_ids", "donor_ids"):
            _require(all(0 <= x < vocab for x in values[key]), "token outside frozen vocabulary")
        _require(values["recipient_ids"] != values["donor_ids"], "donor and recipient IDs are identical")
        _require(values["attention_mask"] == [1]*length, "padding/masked inputs unsupported")
        _require(values["position_ids"] == list(range(length)), "position IDs differ from frozen sequence")
    construction = values["construction"]
    _require(construction is None or type(construction) is dict
             and construction.get("kind") in {"explicit_token_ids", "tokenized_text"}
             and type(construction.get("description")) is str and bool(construction["description"]),
             "input construction must be explicit or unresolved")
    if construction is not None and construction["kind"] == "tokenized_text":
        _require(all(type(construction.get(k)) is str and construction[k]
                     for k in ("recipient_text", "donor_text"))
                 and type(construction.get("tokenization_options")) is dict,
                 "text-derived IDs require both texts and exact tokenization options")
    identity = values["tokenizer_identity"]
    if identity is not None:
        _require(type(identity) is dict and set(identity) == {"model_id", "revision", "files_sha256"},
                 "tokenizer identity fields differ")
        _require(identity["model_id"] == model["model_id"] and identity["revision"] == revision
                 and revision is not None, "tokenizer revision/model differs")
        hashes = identity["files_sha256"]
        _require(type(hashes) is dict and hashes and all(type(k) is str and k and type(v) is str
                 and re.fullmatch(r"[0-9a-f]{64}", v) for k, v in hashes.items()),
                 "tokenizer file hashes required")
    resources = scope["resources"]
    for key in RESOURCE_BYTES:
        value = resources[key]
        _require(value is None or type(value) is int and value >= 0, "resource must be measured/declared integer bytes or null: " + key)
    _require(resources["placement"] in {None, "resident"}, "this packet selects resident13B; streaming requires a separate scope")
    _require(resources["execution_profile"] in {None, "exclusive_functional", "exclusive_performance"},
             "actual13B is not initially selected for the shared-functional profile")
    return scope


def geometry(scope):
    validate_protocol(scope)
    m, length = scope["model"], scope["sequence_length"]
    width, middle = m["hidden_size"], m["intermediate_size"]
    head = width // m["num_attention_heads"]
    parameters = (2*m["vocab_size"]*width + m["layers"]*(2*width*width
        + 2*width*m["num_key_value_heads"]*head + 3*width*middle + 2*width) + width)
    element_bytes = 2 if scope["execution"]["parameter_dtype"] == "float16" else 4
    output = math.prod(scope["expected_output_shape"])*4
    return {"parameter_numel": parameters, "parameter_bytes": parameters*element_bytes,
        "hidden_bytes": length*width*element_bytes,
        "minimum_checkpoint_hidden_bytes": (length+1)*width*element_bytes,
        "full_output_bytes": output,
        "saved_output_count": scope["expected_saved_output_count"],
        "minimum_saved_output_bytes": scope["expected_saved_output_count"]*output,
        "unaccounted_overheads": ["captured layer context", "temporary activations and allocator overhead",
            "source and tensor-container evidence overhead"],
        "basis": "declared geometry arithmetic, not checkpoint identity or measured allocator peak"}


def resource_blockers(scope):
    validate_protocol(scope)
    if scope["profile"] == "tiny_cpu":
        return []
    r, g = scope["resources"], geometry(scope)
    missing = ["resources." + k for k, value in r.items() if value is None]
    if missing:
        return missing
    issues = []
    floors = {"host_state_capacity_bytes": g["minimum_checkpoint_hidden_bytes"],
        "worker_host_limit_bytes": g["parameter_bytes"], "client_host_limit_bytes": g["full_output_bytes"],
        "evidence_limit_bytes": g["minimum_saved_output_bytes"], "text_capacity_bytes": g["parameter_bytes"],
        "device_headroom_bytes": 1}
    for key, floor in floors.items():
        if r[key] < floor:
            issues.append("resources." + key + ": below necessary declared-byte floor")
    if r["ring_capacity_bytes"] != 0:
        issues.append("resources.ring_capacity_bytes: resident non-streaming scope requires zero")
    lower = sum(r[k] for k in ("text_capacity_bytes", "data_capacity_bytes", "stack_capacity_bytes",
                                "device_headroom_bytes")) + g["hidden_bytes"] + g["full_output_bytes"]
    if lower > r["device_limit_bytes"]:
        issues.append("resources.device_limit_bytes: below slabs + hidden + output + headroom")
    if r["host_state_capacity_bytes"] > r["worker_host_limit_bytes"]:
        issues.append("resources.host_state_capacity_bytes: exceeds whole-worker host limit")
    return issues


def validate_tiny(scope):
    validate_protocol(scope)
    _require(scope["profile"] == "tiny_cpu", "tiny-only execution refuses actual-model scope")
    return copy.deepcopy(scope)
