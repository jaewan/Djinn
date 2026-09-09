"""One prospective finite Zipf sample; no search over seeds or positive ratios."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from OSDI_Evaluation.resubmission_replay.switching_compare import contract

SCHEMA = "r9ad-switching-zipf-pilot/1"
SEED = 20260909
REQUESTS = 200


def protocol():
    value = contract.protocol()
    trace = random.Random(SEED).choices(["A", "B", "C"], weights=[1, .5, 1 / 3], k=REQUESTS)
    value.update(schema=SCHEMA, trace=trace,
        purpose="one_bounded_local_standin_Zipf_pilot_not_publication_statistics",
        zipf={"alpha": 1.0, "rank_order": ["A", "B", "C"], "seed": SEED,
              "sampler": "Python3.11 random.Random.choices weights1,1/2,1/3",
              "counts": dict(Counter(trace)),
              "trace_sha256": hashlib.sha256(json.dumps(trace, separators=(",", ":")).encode()).hexdigest()},
        pilot_requests=REQUESTS, publication_statistics=False, repetitions=1,
        first_kernel_use="charged_inside_trace_by_model; prepared_host_is_not_kernel_warm",
        observer_storage="append_only_copy_ledger_delta_on_wire_and_prefix_refs_on_disk",
        observer_cost="outside_each_response_and_service_cycle; entire_episode_retained",
        cpu_only_client=True, native_reuse="same_pinned_A_B_C_P23_G50_dtype_attention_exact_endpoint",
        outcome_requirement="correct_completed_comparison_not_favorable_ratio")
    value.update(public_client_timeout_seconds=900, outer_arm_timeout_seconds=1200,
        owner_namespace="r9ab-ordinal-model retained from qualified client in fresh worker",
        observer_cpu_cost="old worker totals and prefix validation scan cumulative history; not O(N) total CPU time")
    # A distinct process profile; do not accidentally inherit a diagnostic toggle.
    value["worker_environment"].update(R9AB_OVERHEAD_DIAGNOSTIC="0",
        R9AB_EXECUTION_MODE_DIAGNOSTIC="0", R9AC_EXECUTION_ATTRIBUTION="0")
    return value


def load_protocol(path):
    value = json.loads(Path(path).read_text())
    if value != protocol():
        raise ValueError("prospective single200 Zipf protocol differs")
    return value


def expected_owners(trace=None):
    trace = protocol()["trace"] if trace is None else trace
    return [f"r9ab-{index:03d}-{key}" for index, key in enumerate(trace)]


def native_compatible(native_spec):
    old = contract.protocol()
    keys = ("models", "generated_tokens", "batch", "dtype", "attention", "do_sample", "stop_on_eos",
            "logits_shape", "absolute_tolerance", "relative_tolerance", "native_repeats")
    if any(native_spec.get(key) != old[key] for key in keys):
        raise ValueError("native reference task/identity incompatible with single200 pilot")
    return True
