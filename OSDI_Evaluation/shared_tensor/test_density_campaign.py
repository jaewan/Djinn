from OSDI_Evaluation.shared_tensor.density_campaign import (
    aggregate_median, classify_outcome, local_command, make_plan,
)
from OSDI_Evaluation.shared_tensor.cross_host_campaign import (
    client_command, server_command,
)


def test_density_plan_is_prospective_counterbalanced_and_bounded():
    plan = make_plan("source", repetitions=3)
    remote = [item for item in plan["acquisitions"]
              if item["deployment"] == "cross_host"]
    controls = [item for item in plan["acquisitions"]
                if item["deployment"] == "local_capacity_control"]
    assert len(remote) == 3 * 8 * 2
    assert len(controls) == 6
    assert {item["arm"] for item in remote} == {"djinn", "central_tcp"}
    assert {item["arm"] for item in controls} == {"independent"}
    first = [item["arm"] for item in remote
             if item["repeat"] == 0 and item["workload"] == "state_4m_n8"]
    second = [item["arm"] for item in remote
              if item["repeat"] == 1 and item["workload"] == "state_4m_n8"]
    assert first == ["djinn", "central_tcp"]
    assert second == ["central_tcp", "djinn"]
    for item in remote:
        cfg = item["config"]
        assert cfg["sequential_admission"]
        assert cfg["clients"] - cfg["idle_clients"] == 4
        assert cfg["dormant_clients"] == cfg["idle_clients"]
        assert cfg["survivor_check"] and cfg["survivor_count"] == 1
        assert cfg["gpu_budget_mib"] - cfg["gpu_reserve_mib"] == 962


def test_density_launches_preserve_limits_and_placement(tmp_path):
    plan = make_plan("source", repetitions=1)
    djinn = next(item for item in plan["acquisitions"]
                 if item["deployment"] == "cross_host" and item["arm"] == "djinn")
    ready = dict(source_manifest_sha256="source", contract_sha256="contract")
    server = server_command(djinn, tmp_path/"server", "127.0.0.1", 1234)
    client = client_command(djinn, tmp_path/"client", "127.0.0.1:1234", ready)
    assert "--lazy-vmu-text" in server
    assert "--sequential-admission" in client
    assert client[client.index("--dormant-clients") + 1] == str(
        djinn["config"]["clients"] - 4)
    assert client[client.index("--idle-clients") + 1] == str(
        djinn["config"]["clients"] - 4)
    control = next(item for item in plan["acquisitions"]
                   if item["deployment"] == "local_capacity_control")
    command = local_command(control, tmp_path/"control")
    assert command[command.index("--arms") + 1] == "independent"
    assert "--sequential-admission" in command


def test_density_capacity_classifier_covers_each_expected_boundary():
    assert classify_outcome(True, "") == "pass"
    assert classify_outcome(False, "CUDA error: out of memory") == "capacity_refusal"
    assert classify_outcome(False, "native pinned host quota") == "capacity_refusal"
    assert classify_outcome(False, "HOST_PAYLOAD_LIMIT: need more bytes") == "capacity_refusal"
    assert classify_outcome(
        False, "remote lease renewal is uncertain or invalid"
    ) == "lease_failure"
    assert classify_outcome(False, "connection reset") == "unclassified_failure"


def test_repetition_median_interpolates_two_counterbalanced_runs():
    assert aggregate_median([6.0, 8.0]) == 7.0
    assert aggregate_median([]) is None
