"""Prospective R9-AC contract. This packet is diagnosis, not publication timing."""
from copy import deepcopy

from OSDI_Evaluation.resubmission_replay.switching_compare import contract

SCHEMA = "r9ac-execution-attribution/1"
VISITS = (
    ("warmup", "production"), ("warmup", "ordinary"),
    ("timing", "production"), ("timing", "ordinary"),
    ("timing", "ordinary"), ("timing", "production"),
    ("profile", "production"), ("profile", "ordinary"),
)


def protocol():
    source = contract.protocol()
    return {"schema": SCHEMA, "model": deepcopy(source["models"]["A"]),
        "dtype": "float16", "attention": "eager", "generated_tokens": 50,
        "stop_on_eos": False, "logits_shape": [1, 1, 50257],
        "visits": [{"ordinal": n, "phase": phase, "loop": loop}
                   for n, (phase, loop) in enumerate(VISITS)],
        "production_callable": "djinn.server.hybrid_executor.run_generation_loop",
        "ordinary_callable": "switching_compare.baseline.ordinary_greedy.__wrapped__",
        "same_worker_model_stream": True, "grad_enabled": False, "inference_mode": False,
        "parameter_requires_grad_changed": False, "copy_observer": False,
        "copy_evidence": "UNEVALUATED", "runtime_source_changed": False,
        "context_spans_await": False,
        "forward_observer": "same top-level forward metadata/timestamps in every visit; no tensor references retained",
        "profile_activities": ["CPU", "CUDA"], "profile_python": "cProfile",
        "profile_record_shapes": True, "profile_with_stack": False,
        "profile_timing_is_performance_evidence": False, "publication_statistics": False,
        "supported_history": "fresh unpadded G50 -> full output -> explicit close; no continuation or mutation",
        "gpu_weight_budget_bytes": source["gpu_weight_budget_bytes"],
        "host_budget_bytes": source["host_budget_bytes"],
        "worker_environment": deepcopy(source["worker_environment"])}


def validate(value):
    if value != protocol():
        raise ValueError("R9-AC prospective protocol mismatch")
    return value


def workflow():
    return {"schema": SCHEMA, "variable": "ordinary_body", "command": "execution_mode",
        "modes": [loop == "ordinary" for _, loop in VISITS], "copy_observer_always_off": True}
