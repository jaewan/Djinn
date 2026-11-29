import json

from OSDI_Evaluation.shared_tensor import reduce_profile


def test_profile_summary_uses_local_durations():
    rows = [
        {"worker_handle_ms": 2.0, "exchange_ms": 5.0},
        {"worker_handle_ms": 4.0, "exchange_ms": 9.0},
    ]
    summary = reduce_profile.summarize(rows)
    assert summary["worker_handle_ms"] == {
        "median_ms": 2.0, "p99_ms": 4.0, "mean_ms": 3.0
    }
    assert summary["exchange_ms"] == {
        "median_ms": 5.0, "p99_ms": 9.0, "mean_ms": 7.0
    }


def test_profile_reducer_joins_split_host_directories(tmp_path):
    client, server = tmp_path / "client", tmp_path / "server"
    client.mkdir()
    server.mkdir()
    identity = dict(tag="measured", op="group", session_id="s", sequence=3)
    (client / "client-1.jsonl").write_text(json.dumps(dict(
        identity, component="client", exchange_ms=8.0)) + "\n")
    (server / "supervisor-2.jsonl").write_text(json.dumps(dict(
        identity, component="supervisor", supervisor_total_ms=7.0,
        supervisor_backend_response_ms=5.0)) + "\n")
    (server / "worker-3.jsonl").write_text(json.dumps(dict(
        identity, component="worker", worker_handle_ms=4.0,
        worker_gpu_guard_wait_ms=1.0)) + "\n")

    result = reduce_profile.reduce_profiles([client, server])
    assert result["complete_requests"] == 1
    assert result["incomplete_requests"] == []
    assert result["rows"][0]["worker_to_supervisor_residual_ms"] == 1.0
    assert result["rows"][0]["client_outside_supervisor_ms"] == 1.0
