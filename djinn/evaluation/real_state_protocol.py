"""Evidence helpers for the prospectively frozen real-state workload protocol.

This module contains no benchmark policy and writes no artifacts.  It provides
the canonical, complete-content oracles shared by every arm so a runner cannot
quietly use a weaker check for a slower or remote mechanism.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import random
from typing import Any, Callable

import torch

from djinn.core.dtype_registry import tensor_to_bytes


ARMS = (
    "local_resident",
    "server_local_actor",
    "djinn_resident",
    "djinn_park",
    "client_checkpoint",
)
V2_ARMS = (
    "local_resident",
    "server_local_actor",
    "djinn_client_publish",
    "djinn_state_program",
    "djinn_state_program_park",
    "client_checkpoint",
)
V5_ARMS = (
    "local_resident",
    "server_local_actor",
    "djinn_client_publish",
    "djinn_state_program_batch",
    "djinn_state_program_batch_park",
    "client_checkpoint",
)
MATCHED_ACTOR_ARMS = (
    "djinn_state_program_batch",
    "matched_network_actor_batch",
)
WORKLOADS = ("gru", "kalman", "conjugate_gradient")
WORKLOAD_SEED = 2026081501
BLOCK_SEEDS = (2026081511, 2026081512, 2026081513, 2026081514, 2026081515)
SENSITIVITY_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)
SENSITIVITY_RELEASE_INTERVAL_MS = (0, 2, 10)

FROZEN_CONFIGS: dict[str, dict[str, int]] = {
    "gru": {
        "batch": 16,
        "input_width": 256,
        "hidden_width": 512,
        "steps": 128,
    },
    "kalman": {"tracks": 256, "steps": 256},
    "conjugate_gradient": {
        "width": 2048,
        "rank": 16,
        "steps": 128,
    },
}

# v2 is immutable negative evidence: its 128-step CG cell becomes non-finite.
# v3 keeps every other dimension and uses the diagnostic-safe 24-step horizon
# (residual norm ~1e-27; the first tested non-finite horizon was 40 steps).
V3_FROZEN_CONFIGS: dict[str, dict[str, int]] = {
    workload: dict(config) for workload, config in FROZEN_CONFIGS.items()
}
V3_FROZEN_CONFIGS["conjugate_gradient"]["steps"] = 24

SMOKE_CONFIGS: dict[str, dict[str, int]] = {
    "gru": {"batch": 3, "input_width": 8, "hidden_width": 16, "steps": 7},
    "kalman": {"tracks": 5, "steps": 7},
    "conjugate_gradient": {"width": 64, "rank": 4, "steps": 12},
}


def deterministic_arm_order(block_seed: int) -> tuple[str, ...]:
    """Return the frozen deterministic shuffle for one paired block."""
    if block_seed not in BLOCK_SEEDS:
        raise ValueError(f"unregistered block seed: {block_seed}")
    arms = list(ARMS)
    random.Random(block_seed).shuffle(arms)
    return tuple(arms)


def deterministic_v2_arm_order(block_seed: int) -> tuple[str, ...]:
    """Return the frozen six-arm v2 shuffle for one paired block."""
    if block_seed not in BLOCK_SEEDS:
        raise ValueError(f"unregistered block seed: {block_seed}")
    arms = list(V2_ARMS)
    random.Random(block_seed).shuffle(arms)
    return tuple(arms)


def deterministic_v5_arm_order(block_seed: int) -> tuple[str, ...]:
    """Return the frozen six-arm v5 shuffle with batched program arms."""
    if block_seed not in BLOCK_SEEDS:
        raise ValueError(f"unregistered block seed: {block_seed}")
    arms = list(V5_ARMS)
    random.Random(block_seed).shuffle(arms)
    return tuple(arms)


def deterministic_sensitivity_order(
    workload: str, block_seed: int
) -> tuple[tuple[int, int], ...]:
    """Return the prospectively frozen order of (interval_ms, batch_steps)."""
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload: {workload}")
    if block_seed not in BLOCK_SEEDS:
        raise ValueError(f"unregistered block seed: {block_seed}")
    cells = [
        (interval_ms, batch_steps)
        for interval_ms in SENSITIVITY_RELEASE_INTERVAL_MS
        for batch_steps in SENSITIVITY_BATCH_SIZES
    ]
    seed_material = (
        f"djinn-batch-arrival-v1:{workload}:{block_seed}".encode("ascii")
    )
    shuffle_seed = int.from_bytes(hashlib.sha256(seed_material).digest(), "big")
    random.Random(shuffle_seed).shuffle(cells)
    return tuple(cells)


def deterministic_matched_actor_order(
    workload: str, block_seed: int
) -> tuple[str, ...]:
    """Return the frozen two-arm order for the matched network-actor study."""
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload: {workload}")
    if block_seed not in BLOCK_SEEDS:
        raise ValueError(f"unregistered block seed: {block_seed}")
    arms = list(MATCHED_ACTOR_ARMS)
    seed_material = f"djinn-matched-actor-v1:{workload}:{block_seed}".encode("ascii")
    shuffle_seed = int.from_bytes(hashlib.sha256(seed_material).digest(), "big")
    random.Random(shuffle_seed).shuffle(arms)
    return tuple(arms)


def sensitivity_batch_segments(
    steps: int, max_batch_steps: int
) -> tuple[tuple[int, int, int], ...]:
    """Partition [0, steps) without crossing a frozen quarter boundary.

    Each tuple is ``(start, end, quarter_start)`` with an exclusive end.
    """
    if steps < 4:
        raise ValueError("sensitivity fixture requires at least four steps")
    if max_batch_steps not in SENSITIVITY_BATCH_SIZES:
        raise ValueError(f"unregistered maximum batch size: {max_batch_steps}")
    quarter_ends = sorted(
        {steps // 4, steps // 2, (3 * steps) // 4, steps}
    )
    segments: list[tuple[int, int, int]] = []
    quarter_start = 0
    for quarter_end in quarter_ends:
        start = quarter_start
        while start < quarter_end:
            end = min(start + max_batch_steps, quarter_end)
            segments.append((start, end, quarter_start))
            start = end
        quarter_start = quarter_end
    return tuple(segments)


def release_delay_ns(
    *,
    quarter_start_ns: int,
    input_offset: int,
    release_interval_ns: int,
    now_ns: int,
) -> int:
    """Return the nonnegative delay before the named input is available."""
    if input_offset < 0 or release_interval_ns < 0:
        raise ValueError("input offset and release interval must be nonnegative")
    target_ns = quarter_start_ns + input_offset * release_interval_ns
    return max(0, target_ns - now_ns)


def wait_for_release_ns(
    *,
    quarter_start_ns: int,
    input_offset: int,
    release_interval_ns: int,
    clock_ns: Callable[[], int],
    sleeper: Callable[[float], None],
) -> tuple[int, int]:
    """Wait for an input release and return requested and observed nanoseconds."""
    requested_ns = release_delay_ns(
        quarter_start_ns=quarter_start_ns,
        input_offset=input_offset,
        release_interval_ns=release_interval_ns,
        now_ns=clock_ns(),
    )
    if requested_ns == 0:
        return 0, 0
    wait_start_ns = clock_ns()
    sleeper(requested_ns / 1_000_000_000)
    return requested_ns, clock_ns() - wait_start_ns


def canonical_tensor_receipt(tensor: torch.Tensor) -> dict[str, Any]:
    """Describe and hash every byte of one tensor using the wire dtype codec."""
    if not torch.is_tensor(tensor):
        raise TypeError("canonical tensor evidence requires torch.Tensor")
    value = tensor.detach().to("cpu").contiguous()
    payload = tensor_to_bytes(value)
    all_finite = bool(
        torch.isfinite(value).all().item()
        if value.is_floating_point() or value.is_complex()
        else True
    )
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "stride": list(value.stride()),
        "layout": str(value.layout),
        "element_count": int(value.numel()),
        "serialized_tensor_bytes": len(payload),
        "all_finite": all_finite,
        "complete": all_finite,
    }


def canonical_tensor_map_receipt(
    tensors: Mapping[str, torch.Tensor],
) -> dict[str, dict[str, Any]]:
    if not tensors:
        raise ValueError("tensor-map evidence cannot be empty")
    return {
        name: canonical_tensor_receipt(tensors[name])
        for name in sorted(tensors)
    }


def tensor_maps_equal(
    actual: Mapping[str, torch.Tensor], expected: Mapping[str, torch.Tensor]
) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Apply the protocol's full torch.equal plus metadata/digest oracle."""
    names_match = set(actual) == set(expected)
    evidence: dict[str, dict[str, Any]] = {}
    for name in sorted(set(actual) | set(expected)):
        if name not in actual or name not in expected:
            evidence[name] = {
                "complete": False,
                "reason": "missing_actual" if name not in actual else "missing_expected",
            }
            continue
        actual_receipt = canonical_tensor_receipt(actual[name])
        expected_receipt = canonical_tensor_receipt(expected[name])
        equal = bool(torch.equal(actual[name].detach().cpu(), expected[name].detach().cpu()))
        actual_receipt.update(
            {
                "expected_sha256": expected_receipt["sha256"],
                "torch_equal": equal,
                "digest_matches_expected": (
                    actual_receipt["sha256"] == expected_receipt["sha256"]
                ),
            }
        )
        actual_receipt["complete"] = bool(
            equal
            and actual_receipt["sha256"] == expected_receipt["sha256"]
            and all(
                actual_receipt[field] == expected_receipt[field]
                for field in (
                    "shape",
                    "dtype",
                    "stride",
                    "layout",
                    "element_count",
                    "serialized_tensor_bytes",
                    "all_finite",
                )
            )
            and actual_receipt["all_finite"]
        )
        evidence[name] = actual_receipt
    return names_match and all(item.get("complete", False) for item in evidence.values()), evidence


def transition_chain_link(
    *,
    step: int,
    prior_digest: str,
    inputs: Mapping[str, torch.Tensor],
    state: Mapping[str, torch.Tensor],
) -> str:
    """Bind one complete intermediate publication into an ordered digest chain."""
    from djinn.core.state_transition_chain import transition_chain_link as canonical

    return canonical(step=step, prior_digest=prior_digest, inputs=inputs, state=state)


def initial_transition_digest(
    workload: str,
    *,
    config: Mapping[str, Any] | None = None,
    constants: Mapping[str, torch.Tensor] | None = None,
) -> str:
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload: {workload}")
    digest = hashlib.sha256()
    digest.update(f"djinn-real-state-chain-v1:{workload}:{WORKLOAD_SEED}".encode("ascii"))
    encoded_config = json.dumps(
        dict(config or {}), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest.update(len(encoded_config).to_bytes(8, "big"))
    digest.update(encoded_config)
    for name in sorted(constants or {}):
        value = constants[name].detach().to("cpu").contiguous()
        metadata = json.dumps(
            {"name": name, "shape": list(value.shape), "dtype": str(value.dtype)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        payload = tensor_to_bytes(value)
        digest.update(len(metadata).to_bytes(8, "big"))
        digest.update(metadata)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def summarize_paired_values(values: Sequence[float]) -> dict[str, Any]:
    """Report only endpoints justified by five trial-level observations."""
    if not values:
        raise ValueError("cannot summarize an empty trial sequence")
    ordered = sorted(float(value) for value in values)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2.0
    )
    return {
        "values": [float(value) for value in values],
        "median": median,
        "min": ordered[0],
        "max": ordered[-1],
        "independent_unit": "trial",
        "p99_reported": False,
    }


def classify_campaign(trials: Sequence[Mapping[str, Any]]) -> str:
    """Fail closed unless a complete campaign supports W1/W2.

    Differentiated-advantage classification is deliberately left to the paired
    analysis because its endpoint direction and non-regression checks require
    all arm values. This function prevents incomplete smoke data from being
    mislabeled as workload correctness.
    """
    required = {
        (workload, block_seed, arm)
        for workload in WORKLOADS
        for block_seed in BLOCK_SEEDS
        for arm in ARMS
    }
    observed = {
        (trial.get("workload"), trial.get("block_seed"), trial.get("arm"))
        for trial in trials
    }
    if observed != required:
        return "W4_incorrect_or_incomplete"
    if not all(trial.get("primary_oracles_passed") is True for trial in trials):
        return "W4_incorrect_or_incomplete"
    return "W2_correct_no_differentiated_advantage"


def classify_v2_campaign(trials: Sequence[Mapping[str, Any]]) -> str:
    """Return only completeness/correctness labels before paired analysis."""
    required = {
        (workload, block_seed, arm)
        for workload in WORKLOADS
        for block_seed in BLOCK_SEEDS
        for arm in V2_ARMS
    }
    observed = {
        (trial.get("workload"), trial.get("block_seed"), trial.get("arm"))
        for trial in trials
    }
    if observed != required:
        return "V2_W4_incorrect_or_incomplete"
    if not all(trial.get("primary_oracles_passed") is True for trial in trials):
        return "V2_W4_incorrect_or_incomplete"
    return "V2_W2_correct_no_differentiated_advantage"


def classify_v5_campaign(trials: Sequence[Mapping[str, Any]]) -> str:
    """Fail closed unless all prospectively frozen v5 trials are correct."""
    required = {
        (workload, block_seed, arm)
        for workload in WORKLOADS
        for block_seed in BLOCK_SEEDS
        for arm in V5_ARMS
    }
    observed = {
        (trial.get("workload"), trial.get("block_seed"), trial.get("arm"))
        for trial in trials
    }
    if observed != required or not all(
        trial.get("primary_oracles_passed") is True for trial in trials
    ):
        return "V5_W4_incorrect_or_incomplete"
    return "V5_W2_correct_no_differentiated_advantage"


def analyze_v2_paired(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare state programs to both byte-moving baselines without pooling blocks.

    A differentiated advantage is deliberately strict: every workload/block
    pair must improve both complete-cycle time and total logical tensor bytes at
    the client boundary against both client-publish and client-checkpoint.
    """
    if classify_v2_campaign(trials) != "V2_W2_correct_no_differentiated_advantage":
        return {"complete": False, "differentiated_advantage_supported": False}
    indexed = {
        (trial["workload"], trial["block_seed"], trial["arm"]): trial
        for trial in trials
    }

    def client_tensor_bytes(trial: Mapping[str, Any]) -> int:
        traffic = trial.get("traffic")
        if not isinstance(traffic, Mapping) or traffic.get("reconciled") is not True:
            raise ValueError("v2 paired analysis requires reconciled traffic")
        return sum(
            int(traffic[direction]["logical_tensor_payload_bytes"])
            for direction in ("client_sent", "client_received")
        )

    comparisons = []
    all_strictly_better = True
    for workload in WORKLOADS:
        for block_seed in BLOCK_SEEDS:
            program = indexed[(workload, block_seed, "djinn_state_program")]
            program_time = int(program["complete_cycle_ns"])
            program_bytes = client_tensor_bytes(program)
            for baseline_arm in ("djinn_client_publish", "client_checkpoint"):
                baseline = indexed[(workload, block_seed, baseline_arm)]
                baseline_time = int(baseline["complete_cycle_ns"])
                baseline_bytes = client_tensor_bytes(baseline)
                time_ratio = program_time / baseline_time
                byte_ratio = program_bytes / baseline_bytes
                strict = time_ratio < 1.0 and byte_ratio < 1.0
                all_strictly_better = all_strictly_better and strict
                comparisons.append(
                    {
                        "workload": workload,
                        "block_seed": block_seed,
                        "baseline": baseline_arm,
                        "complete_cycle_ratio": time_ratio,
                        "client_tensor_byte_ratio": byte_ratio,
                        "strictly_better_on_both": strict,
                    }
                )
    return {
        "complete": True,
        "comparison_count": len(comparisons),
        "comparisons": comparisons,
        "decision_rule": (
            "state_program strictly improves complete_cycle_ns and total logical "
            "client-boundary tensor bytes in every workload/block pair against "
            "both byte-moving baselines"
        ),
        "differentiated_advantage_supported": all_strictly_better,
    }


def analyze_v5_paired(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Apply the unchanged universal time-and-byte rule to batched programs."""
    if classify_v5_campaign(trials) != "V5_W2_correct_no_differentiated_advantage":
        return {"complete": False, "differentiated_advantage_supported": False}
    indexed = {
        (trial["workload"], trial["block_seed"], trial["arm"]): trial
        for trial in trials
    }

    def client_tensor_bytes(trial: Mapping[str, Any]) -> int:
        traffic = trial.get("traffic")
        if not isinstance(traffic, Mapping) or traffic.get("reconciled") is not True:
            raise ValueError("v5 paired analysis requires reconciled traffic")
        return sum(
            int(traffic[direction]["logical_tensor_payload_bytes"])
            for direction in ("client_sent", "client_received")
        )

    comparisons = []
    all_strictly_better = True
    for workload in WORKLOADS:
        for block_seed in BLOCK_SEEDS:
            program = indexed[
                (workload, block_seed, "djinn_state_program_batch")
            ]
            program_time = int(program["complete_cycle_ns"])
            program_bytes = client_tensor_bytes(program)
            for baseline_arm in ("djinn_client_publish", "client_checkpoint"):
                baseline = indexed[(workload, block_seed, baseline_arm)]
                time_ratio = program_time / int(baseline["complete_cycle_ns"])
                byte_ratio = program_bytes / client_tensor_bytes(baseline)
                strict = time_ratio < 1.0 and byte_ratio < 1.0
                all_strictly_better = all_strictly_better and strict
                comparisons.append(
                    {
                        "workload": workload,
                        "block_seed": block_seed,
                        "baseline": baseline_arm,
                        "complete_cycle_ratio": time_ratio,
                        "client_tensor_byte_ratio": byte_ratio,
                        "strictly_better_on_both": strict,
                    }
                )
    return {
        "complete": True,
        "comparison_count": len(comparisons),
        "comparisons": comparisons,
        "decision_rule": (
            "batched state program strictly improves complete_cycle_ns and total "
            "logical client-boundary tensor bytes in every workload/block pair "
            "against both byte-moving baselines"
        ),
        "differentiated_advantage_supported": all_strictly_better,
    }


def classify_sensitivity_campaign(trials: Sequence[Mapping[str, Any]]) -> str:
    """Fail closed unless every prospectively frozen sensitivity cell passes."""
    required = {
        (workload, block_seed, interval_ms, batch_steps)
        for workload in WORKLOADS
        for block_seed in BLOCK_SEEDS
        for interval_ms in SENSITIVITY_RELEASE_INTERVAL_MS
        for batch_steps in SENSITIVITY_BATCH_SIZES
    }
    observed = {
        (
            trial.get("workload"),
            trial.get("block_seed"),
            trial.get("release_interval_ms"),
            trial.get("max_batch_steps"),
        )
        for trial in trials
    }
    if observed != required or len(trials) != len(required):
        return "S1_incorrect_or_incomplete"
    if not all(trial.get("primary_oracles_passed") is True for trial in trials):
        return "S1_incorrect_or_incomplete"
    return "S2_complete_characterization"


def analyze_sensitivity_paired(
    trials: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare each larger batch with size one in the same paired block."""
    if classify_sensitivity_campaign(trials) != "S2_complete_characterization":
        return {"complete": False, "comparison_count": 0}
    indexed = {
        (
            trial["workload"],
            trial["block_seed"],
            int(trial["release_interval_ms"]),
            int(trial["max_batch_steps"]),
        ): trial
        for trial in trials
    }

    def client_tensor_bytes(trial: Mapping[str, Any]) -> int:
        traffic = trial.get("traffic")
        if not isinstance(traffic, Mapping) or traffic.get("reconciled") is not True:
            raise ValueError("sensitivity analysis requires reconciled traffic")
        return sum(
            int(traffic[direction]["logical_tensor_payload_bytes"])
            for direction in ("client_sent", "client_received")
        )

    comparisons: list[dict[str, Any]] = []
    cell_outcomes: list[dict[str, Any]] = []
    fastest_by_block: list[dict[str, Any]] = []
    for workload in WORKLOADS:
        for interval_ms in SENSITIVITY_RELEASE_INTERVAL_MS:
            for block_seed in BLOCK_SEEDS:
                baseline = indexed[(workload, block_seed, interval_ms, 1)]
                baseline_time = int(baseline["complete_cycle_ns"])
                baseline_bytes = client_tensor_bytes(baseline)
                candidates = [
                    indexed[(workload, block_seed, interval_ms, batch_steps)]
                    for batch_steps in SENSITIVITY_BATCH_SIZES
                ]
                fastest = min(candidates, key=lambda item: int(item["complete_cycle_ns"]))
                fastest_by_block.append(
                    {
                        "workload": workload,
                        "release_interval_ms": interval_ms,
                        "block_seed": block_seed,
                        "max_batch_steps": int(fastest["max_batch_steps"]),
                        "complete_cycle_ns": int(fastest["complete_cycle_ns"]),
                    }
                )
                for batch_steps in SENSITIVITY_BATCH_SIZES[1:]:
                    candidate = indexed[
                        (workload, block_seed, interval_ms, batch_steps)
                    ]
                    comparisons.append(
                        {
                            "workload": workload,
                            "release_interval_ms": interval_ms,
                            "block_seed": block_seed,
                            "max_batch_steps": batch_steps,
                            "complete_cycle_ratio": (
                                int(candidate["complete_cycle_ns"]) / baseline_time
                            ),
                            "client_tensor_byte_ratio": (
                                client_tensor_bytes(candidate) / baseline_bytes
                            ),
                        }
                    )
            for batch_steps in SENSITIVITY_BATCH_SIZES[1:]:
                cell = [
                    item
                    for item in comparisons
                    if item["workload"] == workload
                    and item["release_interval_ms"] == interval_ms
                    and item["max_batch_steps"] == batch_steps
                ]
                robust_time = all(item["complete_cycle_ratio"] < 1.0 for item in cell)
                robust_time_and_bytes = robust_time and all(
                    item["client_tensor_byte_ratio"] < 1.0 for item in cell
                )
                cell_outcomes.append(
                    {
                        "workload": workload,
                        "release_interval_ms": interval_ms,
                        "max_batch_steps": batch_steps,
                        "robust_time_improvement": robust_time,
                        "robust_time_and_byte_improvement": robust_time_and_bytes,
                    }
                )
    return {
        "complete": True,
        "comparison_count": len(comparisons),
        "comparisons": comparisons,
        "cell_outcomes": cell_outcomes,
        "fastest_by_block": fastest_by_block,
        "independent_unit": "fresh-worker trial",
        "p99_reported": False,
    }


def classify_matched_actor_campaign(
    trials: Sequence[Mapping[str, Any]],
) -> str:
    """Fail closed unless all matched actor trials are present and correct."""
    required = {
        (workload, block_seed, arm)
        for workload in WORKLOADS
        for block_seed in BLOCK_SEEDS
        for arm in MATCHED_ACTOR_ARMS
    }
    observed = {
        (trial.get("workload"), trial.get("block_seed"), trial.get("arm"))
        for trial in trials
    }
    if observed != required or len(trials) != len(required):
        return "A3_incorrect_or_incomplete"
    if not all(trial.get("primary_oracles_passed") is True for trial in trials):
        return "A3_incorrect_or_incomplete"
    return "A2_correct_no_djinn_differentiated_advantage"


def analyze_matched_actor_paired(
    trials: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Apply the prospective universal Djinn-versus-actor decision rule."""
    if (
        classify_matched_actor_campaign(trials)
        != "A2_correct_no_djinn_differentiated_advantage"
    ):
        return {"complete": False, "comparison_count": 0}
    indexed = {
        (trial["workload"], trial["block_seed"], trial["arm"]): trial
        for trial in trials
    }

    def traffic_total(trial: Mapping[str, Any], field: str) -> int:
        traffic = trial.get("traffic")
        if not isinstance(traffic, Mapping) or traffic.get("reconciled") is not True:
            raise ValueError("matched actor analysis requires reconciled traffic")
        return sum(
            int(traffic[direction][field])
            for direction in ("client_sent", "client_received")
        )

    comparisons = []
    all_strict = True
    for workload in WORKLOADS:
        for block_seed in BLOCK_SEEDS:
            djinn = indexed[(workload, block_seed, "djinn_state_program_batch")]
            actor = indexed[(workload, block_seed, "matched_network_actor_batch")]
            time_ratio = int(djinn["complete_cycle_ns"]) / int(
                actor["complete_cycle_ns"]
            )
            byte_ratio = traffic_total(
                djinn, "logical_tensor_payload_bytes"
            ) / traffic_total(actor, "logical_tensor_payload_bytes")
            frame_ratio = traffic_total(
                djinn, "serialized_frame_bytes"
            ) / traffic_total(actor, "serialized_frame_bytes")
            strict = time_ratio < 1.0 and byte_ratio < 1.0
            all_strict = all_strict and strict
            comparisons.append(
                {
                    "workload": workload,
                    "block_seed": block_seed,
                    "djinn_complete_cycle_ratio": time_ratio,
                    "djinn_logical_tensor_byte_ratio": byte_ratio,
                    "djinn_serialized_frame_byte_ratio": frame_ratio,
                    "djinn_strictly_better_on_time_and_logical_bytes": strict,
                }
            )
    return {
        "complete": True,
        "comparison_count": len(comparisons),
        "comparisons": comparisons,
        "decision_rule": (
            "Djinn strictly improves complete-cycle time and total logical client "
            "tensor bytes over the matched network actor in every workload/block"
        ),
        "djinn_differentiated_advantage_supported": all_strict,
    }
