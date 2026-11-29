"""Equal-obligation complete-turn metrics and distinct remote route variants."""
import json
import shutil

from OSDI_Evaluation.shared_tensor.run import summarize, warmup_placement_bytes
from OSDI_Evaluation.shared_tensor.cross_host_campaign import client_command, reduce_campaign
from OSDI_Evaluation.shared_tensor.test_cross_host_campaign import _synthetic_campaign
from tests.test_remote_tensor_rpc import worker  # noqa: F401


def test_complete_turn_includes_retirement_and_terminal_placement():
    common = dict(client=0, turn=0, due=0., dispatched=1., exact=True,
                  cleanup_completed=3., park_completed=4.)
    legacy = summarize([dict(common, completed=2.)], 1, 1, 10)
    fused = summarize([dict(common, completed=3.)], 1, 1, 10)
    assert legacy["client_observed_rpc_p50_seconds"] == 1
    assert fused["client_observed_rpc_p50_seconds"] == 2
    assert legacy["client_complete_turn_p50_seconds"] == fused["client_complete_turn_p50_seconds"] == 3


def test_retain_warmup_preserves_active_state_and_flag_forwarding(tmp_path):
    config = dict(size=64, clients=4, idle_clients=2, private_weights=False,
                  atomic_phase=False, retain_phase=True)
    assert warmup_placement_bytes(config, "djinn") == (5 * 64 * 64 * 4, 0)
    path, _ = _synthetic_campaign(tmp_path)
    item = json.loads(path.read_text())["acquisitions"][0]
    item["config"]["retain_phase"] = True
    command = client_command(item, tmp_path / "client", "127.0.0.1:1",
                             dict(source_manifest_sha256="source", contract_sha256="contract"))
    assert "--retain-phase" in command


def test_reducer_never_pools_legacy_and_retained_phase(tmp_path):
    path, artifacts = _synthetic_campaign(tmp_path)
    plan = json.loads(path.read_text())
    old = plan["acquisitions"][0]
    new = dict(old, id=old["id"] + "_retain", sequence=1,
               config=dict(old["config"], retain_phase=True))
    plan["acquisitions"].append(new)
    path.write_text(json.dumps(plan))
    shutil.copytree(artifacts / old["id"], artifacts / new["id"])
    client_path = artifacts / new["id"] / "client" / "plan.json"
    client = json.loads(client_path.read_text())
    client["config"] = new["config"]
    client_path.write_text(json.dumps(client))
    result = reduce_campaign(path, artifacts, tmp_path / "reduced")
    assert result["complete"]
    assert {row["arm"] for row in result["aggregate"]} == {"djinn", "djinn_retain"}
    assert all(row["repetitions"] == 1 for row in result["aggregate"])


def test_retained_phase_committed_reply_loss_is_counted_without_replay(worker):
    from OSDI_Evaluation.shared_tensor.cross_host_faults import ambiguous_group
    result = ambiguous_group(worker.address, 16 * 1024**2, retained_phase=True)
    assert result["mode"] == "ambiguous_retain"
    assert result["upstream_phase_attempts"] == 1
    assert result["upstream_group_attempts"] == result["upstream_execute_attempts"] == 0
    assert result["followup_locally_refused"] and not result["replayed"]
    assert result["remaining_tensor_bytes"] == 0
