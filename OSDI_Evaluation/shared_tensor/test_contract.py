import pytest
import torch
from pathlib import Path
from multiprocessing.reduction import ForkingPickler

from OSDI_Evaluation.shared_tensor.run import (
    add_measured_traffic, central_contract_sha256, expected_vmu_text_bytes,
    freeze_source, inputs,
    program, summarize,
    worker_contract_sha256,
    CentralChannel,
    local_gpu_observation,
)


@pytest.mark.parametrize("kind", ["elementwise", "inplace_add", "mm"])
def test_persistent_private_updates_and_immutable_weight(kind):
    x, w = inputs(torch, 16, 3, kind)
    initial, immutable = x.clone(), w.clone()
    for step in range(10):
        program(torch, x, w, kind)
        assert torch.equal(x, initial + step + 1)
        assert torch.equal(w, immutable)


def test_failures_and_never_dispatched_work_stay_in_denominator():
    rows = [dict(client=0, turn=0, due=10, dispatched=12, completed=12.1, exact=True),
            dict(client=1, turn=0, due=10, error="refused")]
    result = summarize(rows, clients=2, turns=3, slo=1)
    assert result["offered"] == 6
    assert result["missing"] == 4
    assert result["exact_completed"] == 1
    assert result["slo_completed"] == 0  # Must include dispatch delay.
    assert result["latency_endpoint"] == "response_received"
    assert result["phase_recorded"] == 0
    assert result["p99_seconds"] == pytest.approx(2.1)
    assert result["per_client"] == [1, 0]
    assert result["per_client_slo"] == [0, 0]
    assert result["client_dispatch_lag_p99_seconds"] == 2
    assert result["client_observed_rpc_p99_seconds"] == pytest.approx(.1)


def test_bad_outputs_are_not_useful_completions():
    result = summarize([dict(client=0, turn=0, due=1, completed=1.1, exact=False)], 1, 1, 1)
    assert result["exact_completed"] == result["slo_completed"] == 0


def test_dormant_clients_retain_state_without_inflating_offered_work():
    rows = [dict(client=2, turn=0, due=1, completed=1.1, exact=True),
            dict(client=3, turn=0, due=1, completed=1.2, exact=True)]
    result = summarize(rows, clients=4, turns=1, slo=1, dormant_clients=2)
    assert result["offered"] == result["recorded"] == result["exact_completed"] == 2
    assert result["per_client"] == [0, 0, 1, 1]
    with pytest.raises(ValueError):
        summarize([dict(rows[0], client=0)], 4, 1, 1, dormant_clients=2)


def test_measured_traffic_requires_every_client_and_uses_useful_denominator():
    summary = {"exact_completed": 2}
    events = [
        dict(event="finished", measured_bytes_sent=10, measured_bytes_received=90),
        dict(event="finished", measured_bytes_sent=20, measured_bytes_received=80),
    ]
    result = add_measured_traffic(summary, events, clients=2)
    assert result["measured_bytes_sent"] == 30
    assert result["measured_bytes_received"] == 170
    assert result["measured_bytes_per_useful_completion"] == 100
    incomplete = add_measured_traffic({"exact_completed": 1}, events[:1], clients=2)
    assert incomplete["measured_bytes_sent"] is None


def test_central_channel_counts_the_actual_connection_frames():
    class Data:
        def __init__(self):
            self.sent = None
        def send_bytes(self, payload):
            self.sent = bytes(payload)
        def recv_bytes(self):
            return b"result"
        def close(self):
            pass
    data = Data()
    channel = CentralChannel(None, data)
    channel.send(("open", 3))
    assert ForkingPickler.loads(data.sent) == ("open", 3)
    assert channel.recv_bytes() == b"result"
    assert channel.traffic_snapshot() == {
        "bytes_sent": len(data.sent) + 4,
        "bytes_received": len(b"result") + 4,
    }


def test_duplicate_or_foreign_outcomes_are_invalid():
    row = dict(client=0, turn=0, due=1, completed=2, exact=True)
    with pytest.raises(ValueError):
        summarize([row, row], 1, 1, 1)
    with pytest.raises(ValueError):
        summarize([dict(row, client=1)], 1, 1, 1)


def test_terminal_phase_latency_is_separate_from_response_latency():
    row = dict(client=0, turn=0, due=1, completed=2, park_completed=4,
               exact=True)
    result = summarize([row], 1, 1, 2)
    assert result["slo_completed"] == 1
    assert result["phase_slo_completed"] == 0
    assert result["p50_seconds"] == 1
    assert result["phase_p50_seconds"] == 3


def test_central_contract_excludes_schedule_but_includes_worker_inputs():
    config = dict(clients=2, size=16, kind="inplace_add", device="cpu",
                  host_bytes=1024, private_weights=False, turns=1,
                  gpu_budget_mib=0, gpu_reserve_mib=64)
    identity = central_contract_sha256(config)
    assert central_contract_sha256(dict(config, turns=99)) == identity
    assert central_contract_sha256(dict(config, size=32)) != identity
    assert central_contract_sha256(dict(config, gpu_budget_mib=1024)) != identity
    assert central_contract_sha256(dict(config, matched_onboarding=True)) != identity
    assert central_contract_sha256(
        dict(config, shared_capability_onboarding=True)
    ) != identity


def test_central_channel_counts_matched_onboarding_payload():
    class Data:
        def __init__(self):
            self.sent = None
        def send_bytes(self, payload):
            self.sent = bytes(payload)
        def recv_bytes(self):
            return b"opened"
        def close(self):
            pass
    data = Data()
    channel = CentralChannel(None, data)
    command = ("open_upload", 1, (2, 2), b"x" * 16, b"w" * 16)
    channel.send(command)
    assert ForkingPickler.loads(data.sent) == command
    assert channel.traffic_snapshot()["bytes_sent"] >= 32 + 4


def test_central_capability_control_sends_only_private_payload_after_publication():
    class Data:
        def __init__(self):
            self.sent = None
        def send_bytes(self, payload):
            self.sent = bytes(payload)
        def close(self):
            pass
    data = Data()
    channel = CentralChannel(None, data)
    command = ("open_attach_shared", 1, (2, 2), b"x" * 16)
    channel.send(command)
    assert ForkingPickler.loads(data.sent) == command
    assert b"w" * 16 not in data.sent


def test_external_worker_contract_covers_limits_and_pressure():
    config = dict(device="cuda:0", session_bytes=16, worker_bytes=64, host_bytes=128,
                  gpu_budget_mib=0, gpu_reserve_mib=64, lazy_vmu_text=True,
                  profile=False, lease_seconds=30.0, lease_monitor_seconds=5.0)
    identity = worker_contract_sha256(config)
    assert worker_contract_sha256(dict(config, gpu_budget_mib=1024)) != identity
    assert worker_contract_sha256(dict(config, host_bytes=256)) != identity
    assert worker_contract_sha256(dict(config, deployment_profile="managed-tensor-v1")) != identity


def test_gpu_free_client_records_missing_local_gpu_tool(monkeypatch):
    from OSDI_Evaluation.shared_tensor import run

    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi unavailable on GPU-free client")

    monkeypatch.setattr(run.subprocess, "run", missing)
    result = local_gpu_observation()
    assert result["available"] is False
    assert result["scope"] == "client_host_only"
    assert result["remote_worker_evidence"] is False
    assert "unavailable" in result["observation"]["error"]


def test_external_profile_default_preserves_owned_compatibility(tmp_path):
    from OSDI_Evaluation.shared_tensor.run import argument_parser, experiment_config

    parser = argument_parser()
    owned = parser.parse_args(["--output", str(tmp_path)])
    external = parser.parse_args([
        "--output", str(tmp_path), "--arms", "djinn",
        "--djinn-address", "worker.example:5556",
    ])
    assert experiment_config(owned)["deployment_profile"] == "compatibility"
    assert experiment_config(external)["deployment_profile"] == "managed-tensor-v1"


def test_managed_client_requires_profile_during_open(monkeypatch):
    from types import SimpleNamespace
    from OSDI_Evaluation.shared_tensor import run
    from djinn.frontend.core import remote_tensor_rpc

    calls, events = [], []

    def refuse(address, **kwargs):
        calls.append((address, kwargs))
        raise RuntimeError("profile probe refused before upload")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(remote_tensor_rpc, "RemoteTensorSession", refuse)
    config = dict(sequential_admission=False, size=2, kind="elementwise",
                  rpc_timeout=30, session_bytes=16 * 1024**2,
                  deployment_profile="managed-tensor-v1")
    run.client(0, "djinn", config, None,
               SimpleNamespace(put=events.append), "remote.example:5556")
    assert calls == [("remote.example:5556", dict(
        timeout=30, expected_max_bytes=16 * 1024**2,
        expected_profile="managed-tensor-v1"))]
    assert any(event.get("event") == "fatal" and
               "before upload" in event["error"] for event in events)


def test_pressure_text_expectation_matches_selected_placement():
    assert expected_vmu_text_bytes({"lazy_vmu_text": True}) == 0
    assert expected_vmu_text_bytes({"lazy_vmu_text": False}) == 256 * 1024**2


def test_source_freeze_excludes_generated_bytecode(tmp_path):
    root = tmp_path / "root"
    experiment = root / "OSDI_Evaluation" / "shared_tensor"
    (root / "djinn").mkdir(parents=True)
    experiment.mkdir(parents=True)
    (root / "djinn" / "runtime.py").write_text("runtime = 1\n")
    (experiment / "contract.py").write_text("contract = 1\n")
    (experiment / "PLAN.md").write_text("contract\n")
    (experiment / "generated.pyc").write_bytes(b"machine-specific")
    qualification = root / "OSDI_Evaluation" / "remote_tensor"
    qualification.mkdir()
    (qualification / "qualify_residency.py").write_text("qualify = 1\n")
    (qualification / "cross_host_demo.py").write_text("demo = 1\n")
    output = tmp_path / "output"
    output.mkdir()
    frozen = freeze_source(root, output)
    assert not any(Path(name).suffix == ".pyc" for name in frozen)
    assert set(frozen) == {
        "djinn/runtime.py",
        "OSDI_Evaluation/shared_tensor/contract.py",
        "OSDI_Evaluation/shared_tensor/PLAN.md",
        "OSDI_Evaluation/remote_tensor/qualify_residency.py",
        "OSDI_Evaluation/remote_tensor/cross_host_demo.py",
    }
