"""Prospective, bounded R9-AB G50 switching contract; no runtime imports."""
import copy
import json
from pathlib import Path

SCHEMA = "r9ab-switching/1"
INPUT_IDS = [464, 717, 412, 6297, 286, 262, 2068, 318, 257, 3227, 13,
             198, 464, 717, 412, 6297, 286, 262, 2068, 318, 257, 3227, 13]
TRACE = ["A", "C", "A", "B", "B", "C", "A", "A", "C", "B", "C", "C"]
MODELS = {
    "A": {"model_id": "gpt2", "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
          "expected_ring_bytes": 326074368, "expected_weight_bytes": 248879616,
          "expected_aux_bytes": 12582936, "n_layer": 12, "n_embd": 768},
    "B": {"model_id": "gpt2-medium", "revision": "6dcaa7a952f72f9298047fd5137cd6e4f05f41da",
          "expected_ring_bytes": 812572672, "expected_weight_bytes": 709646336,
          "expected_aux_bytes": 25165872, "n_layer": 24, "n_embd": 1024},
    "C": {"model_id": "distilgpt2", "revision": "2290a62682d06624634c1f46a6ad5be0f47f38aa",
          "expected_ring_bytes": 241019904, "expected_weight_bytes": 163825152,
          "expected_aux_bytes": 6291468, "n_layer": 6, "n_embd": 768},
}
GPU_WEIGHT_BUDGET = 1024 ** 3
HOST_BUDGET = 8 * 1024 ** 3


def protocol():
    models = copy.deepcopy(MODELS)
    for model in models.values():
        model["input_ids"] = list(INPUT_IDS)
    return {
        "schema": SCHEMA, "models": models, "trace": list(TRACE),
        "generated_tokens": 50, "batch": 1, "dtype": "float16", "attention": "eager",
        "do_sample": False, "stop_on_eos": False, "observe_eos": True,
        "gpu_weight_budget_bytes": GPU_WEIGHT_BUDGET, "ring_capacity_bytes": GPU_WEIGHT_BUDGET,
        "host_budget_bytes": HOST_BUDGET,
        "host_limit_kind": "observed_whole_process_VmHWM_gate_not_OS_enforced_limit",
        "budget_kind": "matched_logical_weight_ceiling_not_equal_total_HBM",
        "initial_resident_models": [], "prepare_all_host_models_before_trace": True,
        "numerical_endpoint": "all_50_generated_ids_and_raw_final_step_full_vocab_logits",
        "logits_shape": [1, 1, 50257], "absolute_tolerance": 0.0, "relative_tolerance": 0.0,
        "native_repeats": 2,
        "purpose": "single_short_readiness_and_cost_observation_not_original_model_or_publication_campaign",
        "models_are_original_paper_checkpoints": False,
        "trace_is_original_zipf_sample": False,
        "worker_environment": {
            "DJINN_ENABLE_RING_TURNOVER": "1",
            "DJINN_RING_TURNOVER_ALLOWED_MODELS": "gpt2,gpt2-medium,distilgpt2",
            "GENIE_VMU_RING_THRESHOLD": "0", "GENIE_VMU_RING_BUFFER_GB": "1.0",
            "GENIE_VMU_TEXT_CAP_GB": "1.0", "DJINN_RING_REQUIRE_VMU": "1",
            "DJINN_RING_STREAMING_SLOTS": "2", "DJINN_RING_SLOT_SIZING": "exact",
            "DJINN_RING_RESIDENT_ALIASES": "separate", "DJINN_RING_RESIDENCY_POLICY": "registration",
            "DJINN_SESSION_LEASE_TIMEOUT_SECONDS": "7200", "DJINN_MODEL_REGISTRATION_TIMEOUT_S": "1200",
        },
    }


def load_protocol(path):
    value = json.loads(Path(path).read_text())
    if value != protocol():
        raise ValueError("R9AB protocol differs from the prospective bounded specification")
    return value


def footprints(arm):
    if arm not in {"djinn", "baseline"}:
        raise ValueError("unknown arm")
    field = "expected_ring_bytes" if arm == "djinn" else "expected_weight_bytes"
    return {key: value[field] for key, value in MODELS.items()}


def expected_parameter_names(key):
    base = {"transformer.wte.weight", "transformer.wpe.weight", "transformer.ln_f.weight",
            "transformer.ln_f.bias", "lm_head.weight"}
    return base | {f"transformer.h.{i}.{module}.{leaf}" for i in range(MODELS[key]["n_layer"])
                   for module in ("ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.c_fc", "mlp.c_proj")
                   for leaf in ("weight", "bias")}


def expected_buffer_inventory(key):
    return {f"transformer.h.{i}.attn.{leaf}": {
        "name": f"transformer.h.{i}.attn.{leaf}",
        "shape": [1, 1, 1024, 1024] if leaf == "bias" else [],
        "dtype": "torch.bool" if leaf == "bias" else "torch.float16",
        "bytes": 1024 ** 2 if leaf == "bias" else 2, "persistent": False}
        for i in range(MODELS[key]["n_layer"]) for leaf in ("bias", "masked_bias")}
