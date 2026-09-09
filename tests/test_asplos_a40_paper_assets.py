import csv
import json
from pathlib import Path

import pytest

from scripts.asplos_a40_paper_assets import _percentile, write_assets


def _fixture_data():
    return {
        "client_boundary": {
            "client_bytes": 1047279528,
            "server_bytes": 7066923082,
            "server_to_client_ratio": 6.74788620712922,
            "client_cuda_devices": 0,
            "client_server_imports": 0,
            "cold_start_trials": 20,
            "cold_start_completed": 20,
            "cold_start_ms": [1200.0 + index for index in range(20)],
            "cold_start_median_ms": 1209.5,
            "cold_start_p95_ms": 1218.05,
            "phase_medians_ms": {"import_ms": 995.0, "connect_ms": 150.0, "ghost_create_ms": 3.7, "first_op_ms": 71.0},
            "trial_success_cp95": [0.8315665, 1.0],
        },
        "applications": {
            "activation_intervention": {"status": "supported", "trial_units": 1, "identity_error": 0.0, "capture_error": 0.0, "cross_prompt_error": 0.071358, "top5_equal": True, "path_proof": "worker handle"},
            "explicit_state_transform": {"status": "supported", "trial_units": 1, "round_results_checked": 15, "all_correct": True, "path_proof": "phase signal"},
            "clip_retrieval": {"status": "unsupported_fail_closed", "trial_units": 1, "local_finite": True, "remote_outcome": "refused", "path_proof": "before registration"},
        },
        "state_baselines": {
            "resident": {"trials": 5, "restore_ms": 0.003, "resume_ms": 459.648, "wall_seconds": 15.232, "idle_state_mib": 64.0, "client_bytes": 67108864},
            "djinn_park": {"trials": 5, "restore_ms": 12.739, "resume_ms": 450.420, "wall_seconds": 14.797, "idle_state_mib": 0.0, "client_bytes": 67108864},
            "client_offload": {"trials": 5, "restore_ms": 684.536, "resume_ms": 1128.583, "wall_seconds": 21.853, "idle_state_mib": 0.0, "client_bytes": 738197504},
        },
        "fleet": {
            "supported_n": 34, "trials": 20, "successful_trials": 20, "clients": 680, "checkpoints": 7480,
            "trial_success_cp95": [0.8315665, 1.0], "turn_p95_ms": [3500.0] * 20,
            "resume_p95_ms": [971.0] * 20, "queue_p95_ms": [23.6] * 20,
            "min_hbm_free_bytes": [5865603072] * 20, "max_parked_host_bytes": [6688972800] * 20,
            "max_concurrent_swapped": [28] * 20, "overload_n": 55, "overload_clients": 55,
            "overload_typed_rejections": 55, "overload_reason": "physical_hbm_reservation",
            "overload_worker_survived": True, "overload_cleanup": True,
        },
        "sources": [],
    }


def test_percentile_matches_linear_interpolation():
    assert _percentile(range(1, 21), 0.95) == pytest.approx(19.05)


def test_write_assets_is_exclusive_and_records_narrow_claims(tmp_path):
    output = tmp_path / "paper-assets"
    write_assets(output, _fixture_data())

    aggregate = json.loads((output / "aggregates.json").read_text())
    assert aggregate["fleet"]["supported_n"] == 34
    assert aggregate["fleet"]["overload_reason"] == "physical_hbm_reservation"
    assert aggregate["state_baselines"]["djinn_park"]["idle_state_mib"] == 0.0
    with (output / "table_client_boundary.csv").open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["server_to_client_ratio"] == "6.748"
    assert row["cold_start_median_ms"] == "1209.500"
    assert row["cold_start_p95_ms"] == "1218.050"

    with (output / "table_state_baselines.csv").open(newline="") as stream:
        state_rows = {row["arm"]: row for row in csv.DictReader(stream)}
    assert state_rows["resident"]["idle_state_mib"] == "64.0"
    assert state_rows["djinn_park"]["idle_state_mib"] == "0.0"
    assert state_rows["djinn_park"]["restore_ms"] == "12.739"
    assert state_rows["client_offload"]["restore_ms"] == "684.536"

    with (output / "table_fleet_envelope.csv").open(newline="") as stream:
        fleet_row = next(csv.DictReader(stream))
    assert fleet_row["successful_trials"] == "20"
    assert fleet_row["checkpoints"] == "7480"
    assert fleet_row["typed_rejections"] == "55"
    assert fleet_row["overload_reason"] == "physical_hbm_reservation"

    application_table = (output / "table_applications.csv").read_text()
    assert "activation_intervention,supported" in application_table
    assert "clip_retrieval,unsupported_fail_closed" in application_table
    assert "declared PyTorch subset" not in (output / "fig_cpu_client_cold_start.svg").read_text()
    assert (output / "manifest.sha256").is_file()

    with pytest.raises(FileExistsError):
        write_assets(output, _fixture_data())
