"""Prospective, architecture-specific replay scopes. No CUDA/model imports."""
from __future__ import annotations

import copy
import hashlib
import json
import math

SCHEMA = "r9ah-original-roster/1"
PINNED_TORCH = "2.8.0+cu128"
PINNED_TRANSFORMERS = "4.44.2"
KEYS = ("llama7b", "mistral7b", "phi2")
TRACE = ("llama7b", "phi2", "llama7b", "mistral7b", "mistral7b", "phi2",
         "llama7b", "llama7b", "phi2", "mistral7b", "phi2", "phi2")
ROSTER = {
    "llama7b": {"model_id": "meta-llama/Llama-2-7b-hf", "model_type": "llama",
        "class": "LlamaForCausalLM", "hidden_size": 4096, "intermediate_size": 11008,
        "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 32,
        "vocab_size": 32000, "max_position_embeddings": 4096},
    "mistral7b": {"model_id": "mistralai/Mistral-7B-v0.1", "model_type": "mistral",
        "class": "MistralForCausalLM", "hidden_size": 4096, "intermediate_size": 14336,
        "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
        "vocab_size": 32000, "max_position_embeddings": 32768, "sliding_window": 4096},
    "phi2": {"model_id": "microsoft/phi-2", "model_type": "phi", "class": "PhiForCausalLM",
        "hidden_size": 2560, "intermediate_size": 10240, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 32, "vocab_size": 51200,
        "max_position_embeddings": 2048, "partial_rotary_factor": 0.4, "qk_layernorm": False},
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def config_values(key, *, tiny=False):
    row = copy.deepcopy(ROSTER[key])
    row.pop("model_id")
    row.pop("class")
    row.update(tie_word_embeddings=False, use_cache=True, attention_dropout=0.0,
               bos_token_id=1, eos_token_id=2, pad_token_id=0)
    if tiny:
        row.update(hidden_size=40, intermediate_size=80 if key != "phi2" else 160,
                   num_hidden_layers=4, num_attention_heads=4,
                   num_key_value_heads=1 if key == "mistral7b" else 4,
                   vocab_size=128, max_position_embeddings=256)
        if key == "mistral7b": row["sliding_window"] = 16
    return row


def parameter_shapes(key, *, tiny=False):
    """Independent named geometry; not copied from a constructed state_dict."""
    c = config_values(key, tiny=tiny)
    h, i, v, n = (c[x] for x in ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers"))
    kv = c["num_key_value_heads"] * (h // c["num_attention_heads"])
    result = {"model.embed_tokens.weight": [v, h], "lm_head.weight": [v, h]}
    phi = key == "phi2"
    norm = "final_layernorm" if phi else "norm"
    result[f"model.{norm}.weight"] = [h]
    if phi:
        result[f"model.{norm}.bias"] = [h]
        result["lm_head.bias"] = [v]
    for layer in range(n):
        prefix = f"model.layers.{layer}."
        for name, shape in (("q_proj", [h, h]), ("k_proj", [kv, h]),
                            ("v_proj", [kv, h]), ("dense" if phi else "o_proj", [h, h])):
            result[prefix + "self_attn." + name + ".weight"] = shape
            if phi: result[prefix + "self_attn." + name + ".bias"] = [shape[0]]
        layers = (("fc1", [i, h]), ("fc2", [h, i])) if phi else (
            ("gate_proj", [i, h]), ("up_proj", [i, h]), ("down_proj", [h, i]))
        for name, shape in layers:
            result[prefix + "mlp." + name + ".weight"] = shape
            if phi: result[prefix + "mlp." + name + ".bias"] = [shape[0]]
        result[prefix + "input_layernorm.weight"] = [h]
        result[prefix + ("input_layernorm.bias" if phi else "post_attention_layernorm.weight")] = [h]
    return result


def buffer_shapes(key, *, tiny=False):
    c = config_values(key, tiny=tiny)
    d = c["hidden_size"] // c["num_attention_heads"]
    if key == "phi2": d = int(d * c["partial_rotary_factor"])
    result = {f"model.layers.{i}.self_attn.rotary_emb.inv_freq": [d // 2]
              for i in range(c["num_hidden_layers"])}
    if key == "llama7b": result["model.rotary_emb.inv_freq"] = [d // 2]
    if key == "phi2":
        for i in range(c["num_hidden_layers"]):
            for name in ("cos_cached", "sin_cached"):
                result[f"model.layers.{i}.self_attn.rotary_emb.{name}"] = [c["max_position_embeddings"], d]
    return result


def geometry(key, *, tiny=False):
    c = config_values(key, tiny=tiny)
    elements = sum(math.prod(s) for s in parameter_shapes(key, tiny=tiny).values())
    return {"parameter_numel": elements, "fp16_unique_parameter_bytes": elements * 2,
        "forward_output_shape": [1, 128, c["vocab_size"]],
        "forward_fp32_output_bytes": 128 * c["vocab_size"] * 4,
        "generation_final_shape": [1, 1, c["vocab_size"]],
        "kv_bytes_per_token_fp16": 2 * c["num_hidden_layers"] * c["num_key_value_heads"]
            * (c["hidden_size"] // c["num_attention_heads"]) * 2,
        "buffer_shapes": buffer_shapes(key, tiny=tiny),
        "geometry_kind": "selected_tiny_fixture" if tiny else "declared_expected_not_observed_checkpoint"}


def ids(length, *, vocab_size=128):
    if type(length) is not int or not 1 <= length <= 128 or vocab_size < 8:
        raise ValueError("bounded nonempty IDs required")
    return [1] + [3 + ((i * 17 + 7) % (vocab_size - 3)) for i in range(length - 1)]


def tiny_scope():
    return {"schema": SCHEMA, "profile": "tiny_structural_cpu", "seed": 7,
        "dtype": "float16", "attention": "eager", "batch": 1,
        "torch": PINNED_TORCH, "transformers": PINNED_TRANSFORMERS,
        "identity_kind": "synthetic_not_upstream_checkpoint", "original_revision_recovered": False,
        "models": {k: {"model_id": f"djinn-fixtures/r9ah-{k}", "config": config_values(k, tiny=True),
            "parameter_shapes": parameter_shapes(k, tiny=True), "geometry": geometry(k, tiny=True)} for k in KEYS},
        "inputs": {"forward_ids": ids(128), "generation_ids": ids(23),
            "origin": "predeclared_deterministic_ID_fixture_not_submitted_prompt"},
        "generation": {"actual_tokens": 50, "stop_on_eos": False, "do_sample": False,
            "num_beams": 1, "attention_mask": None, "position_ids": None,
            "endpoint": "all_50_ids_and_raw_final_step_full_logits", "cache_tokens": 72},
        "forward": {"use_cache": True, "attention_mask": "ones", "position_ids": "0..127",
            "endpoint": "complete_128_position_FP32_logits"},
        "oracle": {"atol": 0.0, "rtol": 0.0, "native_repeats": 2},
        "trace": list(TRACE), "timing_comparison": False, "gpu_launch_authorized": False,
        "actual_model_launchable": False}


def validate_tiny_scope(scope):
    if scope != tiny_scope(): raise ValueError("tiny scope differs from the prospective architecture fixture")
    return scope


def actual_scopes():
    return {k: {"schema": SCHEMA, "profile": "actual_roster", "model_id": row["model_id"],
        "revision": None, "snapshot": None, "checkpoint_manifest": None, "inputs": None,
        "resource_profile": None, "declared_geometry": geometry(k),
        "status": "NOT_LAUNCHABLE", "missing": ["immutable_checkpoint", "tokenizer_and_frozen_inputs",
            "whole_host_and_device_resource_profile", "independent_full_output_oracle",
            "public_path_architecture_qualification"], "original_revision_recovered": False,
        "tiny_tests_cannot_discharge_actual_gates": True} for k, row in ROSTER.items()}


def llama70b_requirements():
    # Declared standard80-layer/GQA geometry, not loaded checkpoint values.
    from OSDI_Evaluation.resubmission_replay.model_readiness.readiness import llama_geometry
    row = llama_geometry(80, 8192, 28672, 64, 8)
    return {**row, "model_id": "meta-llama/Llama-2-70b-hf", "revision": None,
        "status": "NOT_LAUNCHABLE", "physical_ram_is_not_a_reservation": True,
        "additional_requirements": ["complete immutable checkpoint and actual-model oracle",
            "host setup/staging policy beyond one full FP16 image", "real device ring+slot+workspace budgets",
            "observed streamed placement and provenance", "common TTFT/decode response contract"]}
