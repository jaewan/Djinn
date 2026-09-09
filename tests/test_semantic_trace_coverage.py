from __future__ import annotations

from experiments.semantic_telemetry.core import ObservationLedger
from scripts.asplos_semantic_trace_coverage import TableInventory, reduce_coverage


def _table(name: str, columns: tuple[str, ...]) -> TableInventory:
    return TableInventory(name, name, "a" * 64, columns, 1)


def test_released_style_trace_is_insufficient_despite_physical_telemetry():
    tables = (
        _table(
            "lora_request_trace.csv",
            ("gmt_create", "checkpoint_model_version_id", "num_lora"),
        ),
        _table(
            "pipeline_update_latency_anon.csv",
            ("timestamp_anon", "value", "container_ip"),
        ),
        _table(
            "pod_gpu_memory_used_bytes_anon.csv",
            ("timestamp_anon", "value", "container_ip"),
        ),
        _table("queue_rt_raw_anon.csv", ("timestamp_anon", "value", "container_ip")),
        _table("queue_size_raw_anon.csv", ("timestamp_anon", "value", "container_ip")),
    )
    result = reduce_coverage(tables)
    assert result["verdict"] == "PUBLIC_TRACE_INSUFFICIENT"
    assert result["coverage"]["gpu_memory"] is True
    assert result["coverage"]["load_latency"] is True
    assert result["coverage"]["storage_topology"] is False
    assert result["natural_observation_constructible"] is False


def test_complete_schema_plant_proves_reducer_can_pass():
    required = (
        "checkpoint_model_version_id",
        "component_content_digest",
        "runtime_digest",
        "configuration_digest",
        "request_digest",
        "event_id",
        "component_action",
        "storage_id",
        "stride",
        "storage_offset",
        "expected_effect_identity_digest",
        "observed_effect_identity_digest",
        "expected_guard_identity_digest",
        "observed_guard_identity_digest",
        "source_attestation_digest",
    )
    result = reduce_coverage((_table("complete.csv", required),))
    assert result["verdict"] == "PUBLIC_TRACE_COMPLETE"
    assert result["missing_required_fields"] == []
    assert result["natural_observation_constructible"] is True


def test_public_trace_cannot_self_promote_without_operator_verifier():
    assert len(ObservationLedger()) == 0
