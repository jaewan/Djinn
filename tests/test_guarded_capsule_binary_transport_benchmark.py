"""Non-outcome plants for the prospective binary transport harness."""

from __future__ import annotations

import pytest
import torch

from scripts.asplos_guarded_capsule_binary_transport_benchmark import (
    MIN_MEASURED_TRANSFERS,
    PHASE_TIMINGS,
    ReadOnlyEchoCapsule,
    _request_id,
    atomic_write_new,
    direction_denominators,
    graph_fingerprint,
    paired_arm_order,
    unavailable_phase_timings,
    validate_arm_record,
    validate_run_config,
)


def test_frozen_configuration_and_arm_order_are_enforced():
    validate_run_config(
        payload_bytes=1024, run_index=0, warmups=1,
        transfers=MIN_MEASURED_TRANSFERS,
    )
    with pytest.raises(ValueError, match="payload size"):
        validate_run_config(payload_bytes=8, run_index=0, warmups=1, transfers=20)
    with pytest.raises(ValueError, match="at least 20"):
        validate_run_config(payload_bytes=1024, run_index=0, warmups=1, transfers=19)
    assert paired_arm_order(0) == ("binary", "json_base64")
    assert paired_arm_order(1) == ("json_base64", "binary")


def test_read_only_echo_retains_no_requests_receipts_or_outputs():
    capsule = ReadOnlyEchoCapsule()
    base = torch.arange(8, dtype=torch.uint8)
    view = base[1::2]
    output, receipt = capsule.execute(base, view, request_id="fresh")
    assert output == (base, view)
    assert receipt.request_id == "fresh"
    assert receipt.replayed is False
    assert capsule.__dict__ == {}
    # A second invocation does not enter a replay path or grow retained state.
    _, second = capsule.execute(base, view, request_id="another-fresh")
    assert second.replayed is False
    assert capsule.__dict__ == {}


def test_graph_oracle_covers_values_layout_offsets_and_alias_partition():
    base = torch.arange(12, dtype=torch.uint8)
    view = base[1::2]
    expected = graph_fingerprint((base, view))
    assert expected["storage_count"] == 1
    assert expected["tensors"][1]["stride"] == [2]
    assert expected["tensors"][1]["storage_offset"] == 1
    assert graph_fingerprint((base.clone(), view.clone())) != expected
    mutated = base.clone()
    mutated[0] ^= 1
    assert graph_fingerprint((mutated, mutated[1::2])) != expected


@pytest.mark.parametrize("arm", ("binary", "json_base64"))
def test_directional_denominators_count_unique_raw_storage_in_both_directions(arm):
    base = torch.zeros(1024, dtype=torch.uint8)
    graph = (base, base[1::2])
    values = direction_denominators(
        arm=arm, request_id=_request_id(0, 0), graph=graph,
    )
    assert values["request_raw_tensor_bytes"] == 1024
    assert values["reply_raw_tensor_bytes"] == 1024
    assert values["request_manifest_bytes"] > 0
    assert values["reply_manifest_bytes"] > 0
    assert values["combined_denominator_bytes"] == (
        values["request_denominator_bytes"] + values["reply_denominator_bytes"]
    )


def _synthetic_record():
    samples = []
    for index in range(20):
        samples.append({
            "combined": {"denominator_bytes": 22, "framed_bytes": 28},
            "correct": True,
            "receipt_replayed": False,
            "reply": {"denominator_bytes": 11, "framed_bytes": 14},
            "request": {"denominator_bytes": 11, "framed_bytes": 14},
            "request_id": _request_id(0, index),
        })
    return {"samples": samples}


def test_record_gate_rejects_replay_reused_ids_and_one_way_denominator_bug():
    record = _synthetic_record()
    validate_arm_record(record, expected_transfers=20)
    record["samples"][1]["request_id"] = record["samples"][0]["request_id"]
    with pytest.raises(ValueError, match="fresh"):
        validate_arm_record(record, expected_transfers=20)
    record = _synthetic_record()
    record["samples"][0]["receipt_replayed"] = True
    with pytest.raises(ValueError, match="replay"):
        validate_arm_record(record, expected_transfers=20)
    record = _synthetic_record()
    record["samples"][0]["combined"]["denominator_bytes"] = 11
    with pytest.raises(ValueError, match="both directions"):
        validate_arm_record(record, expected_transfers=20)


def test_internal_phases_are_explicitly_unavailable_not_aggregate_estimates():
    phases = unavailable_phase_timings()
    assert set(phases) == set(PHASE_TIMINGS)
    assert set(phases.values()) == {"UNAVAILABLE"}


def test_atomic_publication_refuses_to_replace_prior_evidence(tmp_path):
    destination = tmp_path / "raw.json"
    atomic_write_new(destination, {"run": 1})
    assert destination.read_text().endswith("\n")
    with pytest.raises(FileExistsError):
        atomic_write_new(destination, {"run": 2})
    assert '"run": 1' in destination.read_text()
    assert not list(tmp_path.glob("*.tmp-*"))
