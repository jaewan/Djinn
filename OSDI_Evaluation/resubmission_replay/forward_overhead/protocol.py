"""Prospective original-overhead readiness contract; stdlib only."""
import copy
import json
import os
from pathlib import Path

SCHEMA = "r9ac-forward-overhead/2"
INPUT_IDS = [
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11, 290, 2279,
    464, 3280, 284, 1204, 11, 262, 6881, 11,
]
PORTS = {"control": 15990, "data": 15991,
         "client_control": 15992, "client_data": 15993}


def protocol():
    value = {
        "schema": SCHEMA,
        "model_id": "gpt2",
        "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        "input_ids": copy.deepcopy(INPUT_IDS), "batch": 1, "sequence": 128,
        "dtype": "float16", "attention": "eager", "use_cache": True,
        "use_generate": False, "generated_tokens": 0,
        "logits_shape": [1, 128, 50257], "logits_bytes": 128 * 50257 * 2,
        "endpoint": "complete_raw_logits_materialized_on_CPU",
        "warmup_calls": 2, "observed_calls": 3, "native_oracle_repeats_after_observations": 2,
        "absolute_tolerance": 0.0, "relative_tolerance": 0.0,
        "evaluation_mode": "eval_no_grad_not_inference_mode",
        "host_budget_bytes": 8 * 1024 ** 3,
        "host_limit_kind": "per_worker_observed_VmHWM_not_OS_enforced_or_service_aggregate",
        "worker_environment": {
            "DJINN_DEPLOYMENT_PROFILE": "model-v1",
            "DJINN_REQUEST_LIFETIME_V1": "1",
            "DJINN_SERIALIZE_GPU_EXECUTION": "1",
            "DJINN_ENABLE_RING_TURNOVER": "0", "GENIE_VMU_RING_THRESHOLD": "0.8",
            "GENIE_VMU_TEXT_CAP_GB": "1.0",
            "DJINN_SESSION_LEASE_TIMEOUT_SECONDS": "7200",
            "DJINN_MODEL_REGISTRATION_TIMEOUT_S": "1200",
        },
        "placement_profile": "configured_resident_forward_not_unconfigured_default_cost",
        "timing_scope": "instrumented_readiness_observations_not_publication_statistics",
        "cuda_event_caveat": "elapsed_stream_intervals_include_launch_gaps_not_pure_kernel_busy_time",
        "cross_packet_caveat": "different_input_and_placement_from_G50_no_causal_cross_packet_attribution",
    }
    selected = os.environ.get('DJINN_FORWARD_PROTOCOL')
    if selected is None:
        return value
    candidate = json.loads(Path(selected).read_text())
    allowed = {'microsoft/phi-2': '810d367871c1d460086d9f82db8696f2e0a0fcd0',
               'meta-llama/Llama-2-7b-hf': '01c7f73d771dfac7d292323805ebc428287df4f9'}
    if candidate.get('model_id') not in allowed or candidate.get('revision') != allowed[candidate['model_id']]:
        raise ValueError('large-forward profile must select a pinned checkpoint')
    changes = {'model_id', 'revision', 'logits_shape', 'logits_bytes', 'host_budget_bytes',
               'placement_profile', 'worker_environment'}
    if (set(candidate) != set(value) or any(candidate[k] != v for k, v in value.items() if k not in changes)
            or candidate['logits_shape'] != [1, 128, 51200 if candidate['model_id']=='microsoft/phi-2' else 32000]
            or candidate['logits_bytes'] != 4*128*candidate['logits_shape'][-1]
            or candidate['host_budget_bytes'] != 40*1024**3
            or candidate['placement_profile'] != 'resident_large_forward_a40'
            or candidate['worker_environment'] != {**value['worker_environment'],
                 'GENIE_VMU_TEXT_CAP_GB':'20.0', 'GENIE_VMU_RING_THRESHOLD':'1.0'}):
        raise ValueError('large-forward profile changes an unapproved endpoint or bound')
    return candidate


def load_protocol(path):
    value = json.loads(Path(path).read_text())
    if value != protocol():
        raise ValueError("R9AC forward protocol differs from prospective contract")
    return value


def phases(arm):
    if arm not in {"native", "public"}:
        raise ValueError("unknown forward arm")
    value = ["warmup"] * 2 + ["observation"] * 3
    return value + (["oracle"] * 2 if arm == "native" else [])


def hints(owner):
    if not isinstance(owner, str) or not owner:
        raise ValueError("explicit nonempty owner required")
    return {"use_generate": False, "session_id": owner, "epoch": 1,
            "execution_phase": "llm_prefill"}
