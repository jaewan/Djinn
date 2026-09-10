"""Frozen original-roster P128 pilot; no GPU or model imports."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re

from OSDI_Evaluation.resubmission_replay.actual_roster import protocol as actual
from OSDI_Evaluation.resubmission_replay.forward_overhead import protocol as old_forward
from OSDI_Evaluation.resubmission_replay.switching_compare import contract as old_switch

SCHEMA = "r9aj-p128-forward/1"
KEYS = ("gpt2", "phi2", "llama7b")
PORTS = dict(control=17990, data=17991, client_control=17992,
             client_data=17993, observer=17994)
fingerprint, file_sha, require = actual.fingerprint, actual.file_sha, actual.require


def contract(identity):
    return dict(model_id=identity["model_id"], revision=identity["revision"],
        checkpoint_manifest=identity["checkpoint_manifest"], config=identity["config"],
        input_ids=[identity["forward_input_ids"]], attention_mask=[[1] * 128],
        position_ids=[list(range(128))], use_cache=True, return_dict=True,
        output_shape=[1, 128, identity["config"]["vocab_size"]],
        output_dtype=identity["output_dtype"], weight_dtype="torch.float16",
        attention="eager", evaluation_mode="eval_no_grad", generated_tokens=0)


def phases(spec, role):
    require(role in {"reference", "native", "public"}, "unknown forward role")
    if role == "reference":
        return ["oracle", "oracle"]
    return ["qualification"] if spec["stage"] == "control" else ["warmup"] * 2 + ["measured"] * 5


def owner(spec, ordinal):
    return f"r9aj-p128-{spec['model']}-{spec['mode']}-{ordinal:03d}"


def cache_root(spec):
    roots = {str(Path(row["snapshot"]).parents[2]) for row in spec["models"].values()}
    require(len(roots) == 1, "one explicit checkpoint cache required")
    return roots.pop()


def gpt2_identity(legacy, receipt):
    require(legacy == old_forward.protocol(), "existing pinned GPT2 P128 scope differs")
    require(receipt["schema"] == legacy["schema"] and receipt["ready"] is True
            and receipt["source_unchanged"] is True, "complete GPT2 asset receipt required")
    rows = receipt["checkpoint"]
    require(len(rows) == 2 and {r["name"] for r in rows} == {"config.json", "model.safetensors"},
            "GPT2 config and full weight manifest required")
    snapshot = Path(rows[0]["path"]).parent
    require(all(Path(r["path"]) == snapshot / r["name"] for r in rows)
            and snapshot.is_absolute() and snapshot.name == legacy["revision"]
            and snapshot.parent.name == "snapshots" and snapshot.parent.parent.name == "models--gpt2",
            "GPT2 immutable snapshot differs")
    cfg = json.loads((snapshot / "config.json").read_text())
    require(all(cfg.get(k) == v for k, v in dict(model_type="gpt2", n_layer=12,
        n_embd=768, n_head=12, n_positions=1024, vocab_size=50257,
        architectures=["GPT2LMHeadModel"]).items()), "GPT2 pinned geometry differs")
    row = copy.deepcopy(old_switch.MODELS["A"])
    row.update(snapshot=str(snapshot), config=cfg, forward_input_ids=list(legacy["input_ids"]),
        output_dtype="torch.float16", checkpoint_manifest={r["name"]:
            dict(size=r["bytes"], sha256=r["sha256"]) for r in rows})
    return row


def make_scope(actual_scope, legacy, receipt, *, model, stage="control", mode="instrumented",
               cache_capacity=1000, qualification=None):
    actual.validate_scope(actual_scope)
    spec = copy.deepcopy(actual_scope)
    for key in ("asset_receipt_sha256", "forward_contract", "models"):
        spec.pop(key)
    spec.update(schema=SCHEMA, profile="r9aj_forward_a40", stage=stage, model=model, mode=mode,
        trace=[], generated_tokens=0, original_overhead_roster=list(KEYS),
        actual_scope=copy.deepcopy(actual_scope), actual_scope_sha256=fingerprint(actual_scope),
        gpt2_scope=copy.deepcopy(legacy), gpt2_assets=copy.deepcopy(receipt),
        models={"gpt2": gpt2_identity(legacy, receipt)}, ports=dict(PORTS),
        cache_capacity=cache_capacity, qualification=copy.deepcopy(qualification),
        startup_deadline_s=180, registration_deadline_s=1200, client_deadline_s=1500,
        worker_exit_deadline_s=60, deadline_s=1800, disk_reserve_bytes=2 * actual.GIB,
        timing_comparison=False, publication_statistics=False,
        placement_profile="registered_resident_weights_before_warmup_auxiliary_placement_charged_to_first_forward",
        timing_profile="instrumented_contract" if mode == "instrumented" else "lean_no_input_value_reads_no_copy_wrappers",
        copy_observation="ON" if mode == "instrumented" else "UNEVALUATED",
        cache_claim="observability_estimator_only_not_admission_or_plan_driven_allocation")
    for key in ("phi2", "llama7b"):
        spec["models"][key] = dict(copy.deepcopy(actual_scope["models"][key]), output_dtype="torch.float32")
    spec["worker_environment"].update(
        DJINN_RING_TURNOVER_ALLOWED_MODELS=",".join(spec["models"][key]["model_id"] for key in KEYS),
        R9AB_OVERHEAD_DIAGNOSTIC="1")
    spec["contract_sha256"] = fingerprint(contract(spec["models"][model]))
    spec["output_disk_min_bytes"] = output_disk_min_bytes(spec)
    return validate_scope(spec)


def output_disk_min_bytes(spec):
    identity = spec["models"][spec["model"]]
    raw = 128 * identity["config"]["vocab_size"] * (2 if identity["output_dtype"] == "torch.float16" else 4)
    # Per public call: raw wire + decoded full output; metadata/source reserve
    # covers tensor-container overhead. No assumed cross-call deduplication.
    return 3 * len(phases(spec, "public")) * raw + spec["disk_reserve_bytes"]


def validate_scope(spec, files=False):
    require(spec.get("schema") == SCHEMA and spec.get("profile") == "r9aj_forward_a40", "forward scope differs")
    require(spec["model"] in KEYS and spec["stage"] in {"control", "pilot"}
            and spec["mode"] in {"instrumented", "lean"}, "unknown forward cell/mode")
    require(type(spec["cache_capacity"]) is int and spec["cache_capacity"] in {0, 1000}, "cache capacity must be 0 or default 1000")
    require(spec["original_overhead_roster"] == list(KEYS) and list(spec["models"]) == list(KEYS), "original GPT2/Phi2/Llama roster required")
    origin = actual.validate_scope(spec["actual_scope"])
    fields = (set(origin) - {"asset_receipt_sha256", "forward_contract", "models"}) | {
        "model", "mode", "original_overhead_roster", "actual_scope", "actual_scope_sha256", "gpt2_scope", "gpt2_assets",
        "models", "cache_capacity", "qualification", "startup_deadline_s", "registration_deadline_s", "client_deadline_s",
        "worker_exit_deadline_s", "disk_reserve_bytes", "publication_statistics", "placement_profile", "timing_profile",
        "copy_observation", "cache_claim", "contract_sha256", "output_disk_min_bytes"}
    require(set(spec) == fields, "unexpected/missing forward scope fields")
    require(spec["actual_scope_sha256"] == fingerprint(origin), "changed actual scope provenance")
    for key in ("phi2", "llama7b"):
        require(spec["models"][key] == dict(origin["models"][key], output_dtype="torch.float32"), "actual model/input/output drift")
    gpt = spec["models"]["gpt2"]
    require(all(gpt["config"].get(k) == v for k, v in dict(model_type="gpt2", n_layer=12,
        n_embd=768, n_head=12, n_positions=1024, vocab_size=50257,
        architectures=["GPT2LMHeadModel"]).items()), "GPT2 config geometry differs")
    require(spec["gpt2_scope"] == old_forward.protocol() and gpt["forward_input_ids"] == old_forward.INPUT_IDS
            and gpt["output_dtype"] == "torch.float16", "GPT2 original input/raw dtype differs")
    require(all(gpt[k] == v for k, v in old_switch.MODELS["A"].items()), "GPT2 model/placement geometry differs")
    require(gpt["checkpoint_manifest"] == {r["name"]: dict(size=r["bytes"], sha256=r["sha256"])
            for r in spec["gpt2_assets"]["checkpoint"]}, "GPT2 checkpoint manifest differs")
    require(spec["gpt2_assets"]["ready"] is True and spec["gpt2_assets"]["source_unchanged"] is True,
            "GPT2 assets not ready")
    snapshot = Path(gpt["snapshot"])
    asset_rows = spec["gpt2_assets"]["checkpoint"]
    require(spec["gpt2_assets"]["schema"] == old_forward.SCHEMA and len(asset_rows) == 2
            and {r["name"] for r in asset_rows} == {"config.json", "model.safetensors"}
            and snapshot.is_absolute() and snapshot.name == gpt["revision"]
            and snapshot.parent.name == "snapshots" and snapshot.parent.parent.name == "models--gpt2"
            and all(Path(r["path"]) == snapshot / r["name"] for r in asset_rows), "GPT2 asset paths/provenance differ")
    require(all(type(r["bytes"]) is int and r["bytes"] > 0 and re.fullmatch("[0-9a-f]{64}", r["sha256"])
                for r in asset_rows), "invalid GPT2 manifest member")
    for key in ("batch", "dtype", "attention", "stop_on_eos", "do_sample", "native_repeats",
                "gpu_weight_budget_bytes", "ring_capacity_bytes", "text_capacity_bytes", "host_budget_bytes",
                "host_headroom_bytes", "client_host_limit_bytes", "device_limit_bytes", "device_headroom_bytes",
                "monitor_query_timeout_s", "monitor_nominal_period_s", "atol", "rtol"):
        require(spec[key] == origin[key] and type(spec[key]) is type(origin[key]), "forward resource/numerical profile differs: " + key)
    require(spec["ports"] == PORTS and spec["trace"] == [] and spec["generated_tokens"] == 0
            and spec["timing_comparison"] is False and spec["publication_statistics"] is False, "bounded forward profile differs")
    expected_env = dict(origin["worker_environment"], R9AB_OVERHEAD_DIAGNOSTIC="1",
        DJINN_RING_TURNOVER_ALLOWED_MODELS=",".join(spec["models"][k]["model_id"] for k in KEYS))
    require(spec["worker_environment"] == expected_env, "worker environment differs")
    require([spec[k] for k in ("startup_deadline_s", "registration_deadline_s", "client_deadline_s", "worker_exit_deadline_s", "deadline_s")]
            == [180, 1200, 1500, 60, 1800], "finite setup/client/outer deadlines differ")
    require(spec["contract_sha256"] == fingerprint(contract(spec["models"][spec["model"]])), "changed model contract")
    require(spec["output_disk_min_bytes"] == output_disk_min_bytes(spec) and spec["disk_reserve_bytes"] == 2 * actual.GIB,
            "output disk budget differs")
    require(spec["timing_profile"] == ("instrumented_contract" if spec["mode"] == "instrumented" else "lean_no_input_value_reads_no_copy_wrappers")
            and spec["copy_observation"] == ("ON" if spec["mode"] == "instrumented" else "UNEVALUATED"), "instrumentation mode differs")
    require(spec["placement_profile"] == "registered_resident_weights_before_warmup_auxiliary_placement_charged_to_first_forward"
            and spec["cache_claim"] == "observability_estimator_only_not_admission_or_plan_driven_allocation", "placement/cache interpretation differs")
    link = spec["qualification"]
    require(link is None or isinstance(link, dict) and set(link) == {"path", "sha256"}
            and Path(link["path"]).is_absolute() and re.fullmatch("[0-9a-f]{64}", link["sha256"]), "qualification link differs")
    cache_root(spec)
    if files:
        for identity in spec["models"].values():
            actual.verify_model_files(identity)
    return spec


def load_scope(path, verify_payloads=True):
    return validate_scope(json.loads(Path(path).read_text()), files=verify_payloads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual-scope", type=Path, required=True)
    parser.add_argument("--gpt2-scope", type=Path, required=True, help="existing scope directory with protocol.json and summary.json")
    parser.add_argument("--model", choices=KEYS, required=True)
    parser.add_argument("--stage", choices=("control", "pilot"), default="control")
    parser.add_argument("--mode", choices=("instrumented", "lean"), default="instrumented")
    parser.add_argument("--cache-capacity", type=int, choices=(0, 1000), default=1000)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    qualification = None
    if args.qualification:
        qualification = dict(path=str(args.qualification.resolve()), sha256=file_sha(args.qualification))
    spec = make_scope(actual.load_scope(args.actual_scope, verify_payloads=False),
        json.loads((args.gpt2_scope / "protocol.json").read_text()),
        json.loads((args.gpt2_scope / "summary.json").read_text()), model=args.model,
        stage=args.stage, mode=args.mode, cache_capacity=args.cache_capacity, qualification=qualification)
    validate_scope(spec, files=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(spec, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(scope_sha256=fingerprint(spec), model=args.model,
        phases=phases(spec, "public"), output_disk_min_bytes=spec["output_disk_min_bytes"], gpu_executed=False)))


if __name__ == "__main__":
    main()
