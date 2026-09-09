"""Scientific-evidence invariants for the frozen real-state runner."""

import hashlib
import json

import torch

from djinn.evaluation.real_state_protocol import (
    ARMS,
    BLOCK_SEEDS,
    WORKLOADS,
    V2_ARMS,
    V3_FROZEN_CONFIGS,
    V5_ARMS,
    MATCHED_ACTOR_ARMS,
    SENSITIVITY_BATCH_SIZES,
    SENSITIVITY_RELEASE_INTERVAL_MS,
    canonical_tensor_receipt,
    analyze_v2_paired,
    analyze_v5_paired,
    analyze_sensitivity_paired,
    analyze_matched_actor_paired,
    classify_campaign,
    classify_v2_campaign,
    classify_v5_campaign,
    classify_sensitivity_campaign,
    classify_matched_actor_campaign,
    deterministic_arm_order,
    deterministic_v2_arm_order,
    deterministic_v5_arm_order,
    deterministic_sensitivity_order,
    deterministic_matched_actor_order,
    initial_transition_digest,
    release_delay_ns,
    sensitivity_batch_segments,
    summarize_paired_values,
    tensor_maps_equal,
    transition_chain_link,
    wait_for_release_ns,
)


def test_every_block_order_is_deterministic_complete_and_seed_specific():
    orders = [deterministic_arm_order(seed) for seed in BLOCK_SEEDS]
    assert all(set(order) == set(ARMS) and len(order) == len(ARMS) for order in orders)
    assert orders == [deterministic_arm_order(seed) for seed in BLOCK_SEEDS]
    assert len(set(orders)) > 1
    v2_orders = [deterministic_v2_arm_order(seed) for seed in BLOCK_SEEDS]
    assert all(set(order) == set(V2_ARMS) for order in v2_orders)
    assert v2_orders == [deterministic_v2_arm_order(seed) for seed in BLOCK_SEEDS]
    assert V3_FROZEN_CONFIGS["conjugate_gradient"]["steps"] == 24
    v5_orders = [deterministic_v5_arm_order(seed) for seed in BLOCK_SEEDS]
    assert all(set(order) == set(V5_ARMS) for order in v5_orders)
    assert v5_orders == [deterministic_v5_arm_order(seed) for seed in BLOCK_SEEDS]


def test_sensitivity_order_is_complete_deterministic_and_frozen():
    expected_cells = {
        (interval_ms, batch_steps)
        for interval_ms in SENSITIVITY_RELEASE_INTERVAL_MS
        for batch_steps in SENSITIVITY_BATCH_SIZES
    }
    orders = {
        f"{workload}:{seed}": deterministic_sensitivity_order(workload, seed)
        for workload in WORKLOADS
        for seed in BLOCK_SEEDS
    }
    assert all(set(order) == expected_cells for order in orders.values())
    assert len(set(orders.values())) == len(orders)
    encoded = json.dumps(orders, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == (
        "dc53febd7ced3d7cb0338be4c33b50abf32398fd2ef28a56f95f726284dbc8a6"
    )


def test_matched_actor_order_is_complete_deterministic_and_seed_specific():
    orders = [
        deterministic_matched_actor_order(workload, seed)
        for workload in WORKLOADS
        for seed in BLOCK_SEEDS
    ]
    assert all(set(order) == set(MATCHED_ACTOR_ARMS) for order in orders)
    assert orders == [
        deterministic_matched_actor_order(workload, seed)
        for workload in WORKLOADS
        for seed in BLOCK_SEEDS
    ]
    assert len(set(orders)) == 2


def test_sensitivity_segments_respect_size_and_quarter_boundaries():
    for steps in (24, 128, 256):
        quarter_ends = {steps // 4, steps // 2, 3 * steps // 4, steps}
        for max_batch_steps in SENSITIVITY_BATCH_SIZES:
            segments = sensitivity_batch_segments(steps, max_batch_steps)
            assert segments[0][0] == 0
            assert segments[-1][1] == steps
            assert all(
                0 < end - start <= max_batch_steps
                for start, end, _quarter_start in segments
            )
            assert all(
                start == 0 or any(start < boundary for boundary in quarter_ends)
                for start, _end, _quarter_start in segments
            )
            assert all(
                not any(start < boundary < end for boundary in quarter_ends)
                for start, end, _quarter_start in segments
            )
            assert all(
                left[1] == right[0]
                for left, right in zip(segments, segments[1:])
            )


def test_release_delay_enforces_availability_and_skips_overdue_waits():
    assert release_delay_ns(
        quarter_start_ns=1_000,
        input_offset=3,
        release_interval_ns=20,
        now_ns=1_040,
    ) == 20
    assert release_delay_ns(
        quarter_start_ns=1_000,
        input_offset=3,
        release_interval_ns=20,
        now_ns=1_080,
    ) == 0

    class FakeClock:
        now_ns = 1_040

        def monotonic_ns(self):
            return self.now_ns

        def sleep(self, seconds):
            self.now_ns += round(seconds * 1_000_000_000)

    clock = FakeClock()
    requested, observed = wait_for_release_ns(
        quarter_start_ns=1_000,
        input_offset=3,
        release_interval_ns=20,
        clock_ns=clock.monotonic_ns,
        sleeper=clock.sleep,
    )
    assert (requested, observed, clock.now_ns) == (20, 20, 1_060)
    requested, observed = wait_for_release_ns(
        quarter_start_ns=1_000,
        input_offset=3,
        release_interval_ns=20,
        clock_ns=clock.monotonic_ns,
        sleeper=clock.sleep,
    )
    assert (requested, observed, clock.now_ns) == (0, 0, 1_060)


def test_complete_tensor_oracle_detects_last_element_and_metadata_changes():
    expected = {"state": torch.arange(9, dtype=torch.float32).reshape(3, 3)}
    same = {"state": expected["state"].clone()}
    changed = {"state": expected["state"].clone()}
    changed["state"][-1, -1] += 1

    assert tensor_maps_equal(same, expected)[0] is True
    matched, evidence = tensor_maps_equal(changed, expected)
    assert matched is False
    assert evidence["state"]["torch_equal"] is False
    assert evidence["state"]["digest_matches_expected"] is False
    assert canonical_tensor_receipt(torch.tensor(1.0))["shape"] == []
    assert canonical_tensor_receipt(torch.tensor(float("nan")))["complete"] is False


def test_transition_chain_binds_order_inputs_and_complete_new_state():
    prior = initial_transition_digest("gru")
    inputs = {"input": torch.tensor([1.0, 2.0])}
    state = {"hidden": torch.tensor([3.0, 4.0])}
    base = transition_chain_link(step=0, prior_digest=prior, inputs=inputs, state=state)

    assert base == transition_chain_link(
        step=0, prior_digest=prior, inputs=inputs, state=state
    )
    assert base != transition_chain_link(
        step=1, prior_digest=prior, inputs=inputs, state=state
    )
    assert base != transition_chain_link(
        step=0,
        prior_digest=prior,
        inputs={"input": torch.tensor([1.0, 9.0])},
        state=state,
    )
    assert base != transition_chain_link(
        step=0,
        prior_digest=prior,
        inputs=inputs,
        state={"hidden": torch.tensor([3.0, 5.0])},
    )


def test_incomplete_campaign_cannot_receive_a_correctness_label():
    assert classify_campaign([]) == "W4_incorrect_or_incomplete"
    incomplete = [
        {
            "workload": WORKLOADS[0],
            "block_seed": BLOCK_SEEDS[0],
            "arm": ARMS[0],
            "primary_oracles_passed": True,
        }
    ]
    assert classify_campaign(incomplete) == "W4_incorrect_or_incomplete"


def test_complete_correct_campaign_gets_only_conservative_pre_analysis_label():
    trials = [
        {
            "workload": workload,
            "block_seed": block_seed,
            "arm": arm,
            "primary_oracles_passed": True,
        }
        for workload in WORKLOADS
        for block_seed in BLOCK_SEEDS
        for arm in ARMS
    ]
    assert classify_campaign(trials) == "W2_correct_no_differentiated_advantage"
    summary = summarize_paired_values([5, 1, 3, 4, 2])
    assert summary == {
        "values": [5.0, 1.0, 3.0, 4.0, 2.0],
        "median": 3.0,
        "min": 1.0,
        "max": 5.0,
        "independent_unit": "trial",
        "p99_reported": False,
    }


def test_v2_campaign_requires_all_six_arms_in_every_paired_block():
    trials = [
        {
            "workload": workload,
            "block_seed": block_seed,
            "arm": arm,
            "primary_oracles_passed": True,
        }
        for workload in WORKLOADS
        for block_seed in BLOCK_SEEDS
        for arm in V2_ARMS
    ]
    assert classify_v2_campaign(trials) == "V2_W2_correct_no_differentiated_advantage"
    assert classify_v2_campaign(trials[:-1]) == "V2_W4_incorrect_or_incomplete"

    for trial in trials:
        trial["complete_cycle_ns"] = (
            50 if trial["arm"] == "djinn_state_program" else 100
        )
        logical_bytes = 50 if trial["arm"] == "djinn_state_program" else 100
        trial["traffic"] = {
            "reconciled": True,
            "client_sent": {"logical_tensor_payload_bytes": logical_bytes},
            "client_received": {"logical_tensor_payload_bytes": logical_bytes},
        }
    analysis = analyze_v2_paired(trials)
    assert analysis["complete"] is True
    assert analysis["comparison_count"] == 30
    assert analysis["differentiated_advantage_supported"] is True

    indexed = next(
        trial
        for trial in trials
        if trial["arm"] == "djinn_state_program"
    )
    indexed["complete_cycle_ns"] = 101
    assert analyze_v2_paired(trials)["differentiated_advantage_supported"] is False


def test_v5_campaign_freezes_batch_arm_and_unchanged_universal_rule():
    trials = [
        {
            "workload": workload,
            "block_seed": block_seed,
            "arm": arm,
            "primary_oracles_passed": True,
            "complete_cycle_ns": (
                50 if arm == "djinn_state_program_batch" else 100
            ),
            "traffic": {
                "reconciled": True,
                "client_sent": {
                    "logical_tensor_payload_bytes": (
                        25 if arm == "djinn_state_program_batch" else 50
                    )
                },
                "client_received": {
                    "logical_tensor_payload_bytes": (
                        25 if arm == "djinn_state_program_batch" else 50
                    )
                },
            },
        }
        for workload in WORKLOADS
        for block_seed in BLOCK_SEEDS
        for arm in V5_ARMS
    ]
    assert classify_v5_campaign(trials) == "V5_W2_correct_no_differentiated_advantage"
    assert classify_v5_campaign(trials[:-1]) == "V5_W4_incorrect_or_incomplete"
    analysis = analyze_v5_paired(trials)
    assert analysis["complete"] is True
    assert analysis["comparison_count"] == 30
    assert analysis["differentiated_advantage_supported"] is True

    program = next(
        trial for trial in trials
        if trial["arm"] == "djinn_state_program_batch"
    )
    program["complete_cycle_ns"] = 101
    assert analyze_v5_paired(trials)["differentiated_advantage_supported"] is False


def test_sensitivity_campaign_is_complete_and_uses_paired_size_one_baseline():
    trials = [
        {
            "workload": workload,
            "block_seed": block_seed,
            "arm": "djinn_state_program_batch",
            "release_interval_ms": interval_ms,
            "max_batch_steps": batch_steps,
            "primary_oracles_passed": True,
            "complete_cycle_ns": 100 - batch_steps,
            "traffic": {
                "reconciled": True,
                "client_sent": {
                    "logical_tensor_payload_bytes": 100 - batch_steps
                },
                "client_received": {
                    "logical_tensor_payload_bytes": 100 - batch_steps
                },
            },
        }
        for workload in WORKLOADS
        for block_seed in BLOCK_SEEDS
        for interval_ms in SENSITIVITY_RELEASE_INTERVAL_MS
        for batch_steps in SENSITIVITY_BATCH_SIZES
    ]
    assert classify_sensitivity_campaign(trials) == "S2_complete_characterization"
    assert classify_sensitivity_campaign(trials[:-1]) == "S1_incorrect_or_incomplete"
    analysis = analyze_sensitivity_paired(trials)
    assert analysis["complete"] is True
    assert analysis["comparison_count"] == 270
    assert len(analysis["cell_outcomes"]) == 54
    assert len(analysis["fastest_by_block"]) == 45
    assert all(item["robust_time_improvement"] for item in analysis["cell_outcomes"])
    assert all(
        item["robust_time_and_byte_improvement"]
        for item in analysis["cell_outcomes"]
    )


def test_matched_actor_campaign_applies_universal_time_and_byte_rule():
    trials = [
        {
            "workload": workload,
            "block_seed": block_seed,
            "arm": arm,
            "primary_oracles_passed": True,
            "complete_cycle_ns": (
                50 if arm == "djinn_state_program_batch" else 100
            ),
            "traffic": {
                "reconciled": True,
                "client_sent": {
                    "logical_tensor_payload_bytes": (
                        25 if arm == "djinn_state_program_batch" else 50
                    ),
                    "serialized_frame_bytes": (
                        40 if arm == "djinn_state_program_batch" else 60
                    ),
                },
                "client_received": {
                    "logical_tensor_payload_bytes": (
                        25 if arm == "djinn_state_program_batch" else 50
                    ),
                    "serialized_frame_bytes": (
                        40 if arm == "djinn_state_program_batch" else 60
                    ),
                },
            },
        }
        for workload in WORKLOADS
        for block_seed in BLOCK_SEEDS
        for arm in MATCHED_ACTOR_ARMS
    ]
    assert classify_matched_actor_campaign(trials) == (
        "A2_correct_no_djinn_differentiated_advantage"
    )
    assert classify_matched_actor_campaign(trials[:-1]) == "A3_incorrect_or_incomplete"
    analysis = analyze_matched_actor_paired(trials)
    assert analysis["complete"] is True
    assert analysis["comparison_count"] == 15
    assert analysis["djinn_differentiated_advantage_supported"] is True
    actor = next(
        trial for trial in trials
        if trial["arm"] == "matched_network_actor_batch"
    )
    actor["complete_cycle_ns"] = 40
    assert analyze_matched_actor_paired(trials)[
        "djinn_differentiated_advantage_supported"
    ] is False
