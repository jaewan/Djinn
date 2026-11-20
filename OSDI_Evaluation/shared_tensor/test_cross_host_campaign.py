import hashlib
import json

import pytest

from OSDI_Evaluation.shared_tensor.cross_host_campaign import (
    SCHEMA, client_command, make_plan, reduce_campaign, server_command,
)
from OSDI_Evaluation.shared_tensor.run import argument_parser, experiment_config


def test_campaign_round_trips_every_real_client_parser_config(tmp_path):
    plan = make_plan("source", repetitions=1)
    ready = dict(source_manifest_sha256="source", contract_sha256="contract")
    for item in plan["acquisitions"]:
        command = client_command(item, tmp_path / item["id"], "127.0.0.1:1234", ready)
        args = argument_parser().parse_args(command[4:])
        assert experiment_config(args) == item["config"]
        assert item["config"]["deployment_profile"] == "managed-tensor-v1"


def test_plan_is_counterbalanced_and_separates_diagnostics():
    plan = make_plan("source", repetitions=2)
    primary = [item for item in plan["acquisitions"] if not item["diagnostic"]]
    diagnostic = [item for item in plan["acquisitions"] if item["diagnostic"]]
    assert len(primary) == 2 * 5 * 2
    assert len(diagnostic) == 3
    first = [item["arm"] for item in primary
             if item["repeat"] == 0 and item["workload"] == "fine_16k"]
    second = [item["arm"] for item in primary
              if item["repeat"] == 1 and item["workload"] == "fine_16k"]
    assert first == ["djinn", "central_tcp"]
    assert second == ["central_tcp", "djinn"]
    assert all(item["config"]["profile"] for item in diagnostic)
    compute = next(item for item in primary
                   if item["workload"] == "compute_16m" and item["arm"] == "djinn")
    tensor_bytes = compute["config"]["size"] ** 2 * 4
    # The admitted group retains x, w, mm, bias-add, and relu until cleanup.
    assert compute["config"]["session_bytes"] >= 5 * tensor_bytes
    # Admission may reserve all client groups before the serialized GPU guard
    # drains them: one shared w plus x and three private outputs per client.
    required_worker = tensor_bytes + compute["config"]["clients"] * 4 * tensor_bytes
    assert compute["config"]["worker_bytes"] >= required_worker


def test_commands_keep_pressure_server_owned_and_hash_checked(tmp_path):
    plan = make_plan("source", repetitions=1)
    item = next(item for item in plan["acquisitions"]
                if item["workload"] == "mixed_16m_pressure"
                and item["arm"] == "djinn")
    server = server_command(item, tmp_path / "server", "127.0.0.1", 1234)
    assert server[server.index("--gpu-budget-mib") + 1] == "1026"
    ready = dict(source_manifest_sha256="source", contract_sha256="contract")
    client = client_command(item, tmp_path / "client", "127.0.0.1:1234", ready)
    assert client[client.index("--gpu-budget-mib") + 1] == "1026"
    assert client[client.index("--worker-contract-sha256") + 1] == "contract"


def test_matched_onboarding_reaches_both_central_endpoints(tmp_path):
    plan = make_plan("source", repetitions=1)
    item = next(item for item in plan["acquisitions"] if item["arm"] == "central_tcp")
    item["config"]["matched_onboarding"] = True
    server = server_command(item, tmp_path / "server", "127.0.0.1", 1234)
    assert "--matched-onboarding" in server
    ready = dict(source_manifest_sha256="source", contract_sha256="contract")
    client = client_command(item, tmp_path / "client", "127.0.0.1:1234", ready)
    assert "--matched-onboarding" in client


def test_capability_onboarding_reaches_server_and_client(tmp_path):
    plan = make_plan("source", repetitions=1)
    item = next(item for item in plan["acquisitions"] if item["arm"] == "central_tcp")
    item["config"].update(
        matched_onboarding=True, shared_capability_onboarding=True
    )
    server = server_command(item, tmp_path / "server", "127.0.0.1", 1234)
    ready = dict(source_manifest_sha256="source", contract_sha256="contract")
    client = client_command(item, tmp_path / "client", "127.0.0.1:1234", ready)
    assert "--shared-capability-onboarding" in server
    assert "--shared-capability-onboarding" in client


def _synthetic_campaign(tmp_path, *, complete=True):
    source = {"example.py": "digest"}
    source_bytes = json.dumps(source, indent=2).encode()
    manifest = hashlib.sha256(source_bytes).hexdigest()
    plan = make_plan(manifest, repetitions=1)
    item = next(item for item in plan["acquisitions"] if not item["diagnostic"])
    plan["acquisitions"] = [item]
    plan["workload_order"] = [item["workload"]]
    plan_path = tmp_path / "campaign.json"
    plan_path.write_text(json.dumps(plan))
    base = tmp_path / "artifacts" / item["id"]
    client, server = base / "client", base / "server"
    arm = client / item["arm"]
    arm.mkdir(parents=True)
    server.mkdir()
    for side in (client, server):
        (side / "source.json").write_bytes(source_bytes)
        (side / "network.json").write_text("{}")
    (client / "status.json").write_text(json.dumps(
        dict(passed=True, source_unchanged=True)))
    (server / "status.json").write_text(json.dumps(
        dict(ready=True, source_unchanged=True, completed=True)))
    (client / "plan.json").write_text(json.dumps(dict(
        config=item["config"], arms=[item["arm"]],
        deployment=dict(contract_sha256="contract"))))
    (server / "worker_config.json").write_text(json.dumps(dict(
        source_manifest_sha256=manifest, contract_sha256="contract")))
    summary = dict(
        offered=2, exact_completed=2, slo_completed=2,
        p50_seconds=.1, p99_seconds=.2,
        client_observed_rpc_p50_seconds=.05,
        phase_recorded=2, phase_slo_completed=2,
        per_client=[1, 1], per_client_slo=[1, 1],
        per_client_p99_seconds=[.1, .2],
        measured_bytes_sent=20, measured_bytes_received=180,
    )
    (arm / "report.json").write_text(json.dumps(dict(passed=True, summary=summary)))
    if not complete:
        (server / "network.json").unlink()
    return plan_path, tmp_path / "artifacts"


def test_reducer_requires_complete_artifacts_and_reports_bytes(tmp_path):
    plan, artifacts = _synthetic_campaign(tmp_path)
    result = reduce_campaign(plan, artifacts, tmp_path / "reduced")
    assert result["complete"]
    assert result["aggregate"][0]["measured_bytes_per_useful_completion"] == 100
    assert result["aggregate"][0]["maximum_client_p99_seconds"] == .2
    assert (tmp_path / "reduced" / "TABLE.md").exists()


def test_reducer_rejects_missing_cross_host_evidence(tmp_path):
    plan, artifacts = _synthetic_campaign(tmp_path, complete=False)
    output = tmp_path / "reduced"
    with pytest.raises(RuntimeError, match="audit retained"):
        reduce_campaign(plan, artifacts, output)
    audit = json.loads((output / "summary.json").read_text())
    assert not audit["complete"] and audit["problems"]


def test_new_campaign_requires_fixed_exact_delivery():
    policy = make_plan("source", repetitions=1)["post_primary_faults"]
    assert policy["require_delivery"] is True
    assert policy["delay_seconds"] == 3
    assert policy["receipt_timeout_seconds"] == 30
    assert policy["control_timeout_seconds"] == 2
    assert policy["teardown_timeout_seconds"] == 10


def test_existing_campaign_without_delivery_policy_stays_legacy(tmp_path):
    from OSDI_Evaluation.shared_tensor.cross_host_campaign import _load_plan
    plan = make_plan("source", repetitions=1)
    del plan["post_primary_faults"]["require_delivery"]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    assert "require_delivery" not in _load_plan(path)["post_primary_faults"]
    plan["post_primary_faults"]["require_delivery"] = "yes"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="boolean"):
        _load_plan(path)


def test_fault_command_and_runbook_make_legacy_and_strict_policy_explicit(tmp_path):
    from OSDI_Evaluation.shared_tensor.cross_host_campaign import fault_command, write_runbook
    plan = make_plan("source", repetitions=1)
    command = fault_command(plan, tmp_path / "faults", "127.0.0.1:1234")
    assert "--require-delivery" in command and "--no-require-delivery" not in command
    assert command[command.index("--delay-seconds") + 1] == "3"
    del plan["post_primary_faults"]["require_delivery"]
    command = fault_command(plan, tmp_path / "faults", "127.0.0.1:1234")
    assert "--no-require-delivery" in command and "--require-delivery" not in command
    output = tmp_path / "RUNBOOK.md"
    write_runbook(plan, tmp_path / "campaign.json", output)
    assert "--no-require-delivery" in output.read_text()


@pytest.mark.parametrize("field,value", [
    ("delay_seconds", 4), ("receipt_timeout_seconds", 31),
    ("control_timeout_seconds", 3), ("teardown_timeout_seconds", 11),
    ("delay_seconds", "3"), ("control_timeout_seconds", True),
    ("require_delivery", "yes"), ("require_delivery", 1), ("require_delivery", None),
])
def test_strict_policy_drift_refused_by_loader_and_command(tmp_path, field, value):
    from OSDI_Evaluation.shared_tensor.cross_host_campaign import _load_plan, fault_command
    plan = make_plan("source", repetitions=1)
    plan["post_primary_faults"][field] = value
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    for operation in (lambda: _load_plan(path),
                      lambda: fault_command(plan, tmp_path / "faults", "127.0.0.1:1234")):
        with pytest.raises(ValueError, match="strict delivery|boolean"):
            operation()


def test_missing_strict_timings_use_fixed_defaults_and_legacy_values_are_unchanged(tmp_path):
    from OSDI_Evaluation.shared_tensor.cross_host_campaign import _load_plan, fault_command
    plan = make_plan("source", repetitions=1)
    for field in ("delay_seconds", "receipt_timeout_seconds", "control_timeout_seconds", "teardown_timeout_seconds"):
        del plan["post_primary_faults"][field]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    loaded = _load_plan(path)
    command = fault_command(loaded, tmp_path / "faults", "127.0.0.1:1234")
    assert command[command.index("--delay-seconds") + 1] == "3"
    del plan["post_primary_faults"]["require_delivery"]
    plan["post_primary_faults"].update(delay_seconds=7, receipt_timeout_seconds=999)
    path.write_text(json.dumps(plan))
    loaded = _load_plan(path)
    command = fault_command(loaded, tmp_path / "faults", "127.0.0.1:1234")
    assert "--no-require-delivery" in command
    assert command[command.index("--delay-seconds") + 1] == "7"
    assert loaded["post_primary_faults"]["receipt_timeout_seconds"] == 999
