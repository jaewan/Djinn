"""Omission and non-vacuity plants for the v1.1 raw runner/finalizer."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from djinn.server.guarded_semantic_capsule import GuardedSemanticCapsule
from scripts.asplos_guarded_capsule_mutable_memory import (
    audit_native_effects,
    capsule_accounting,
    exact_write_closure,
)
from scripts.asplos_guarded_capsule_mutable_memory_finalize import (
    ARM_ORDERS,
    BOUNDARIES,
    PROTOCOL_COMMIT,
    SCHEMA,
    finalize,
    validate_records,
)
from scripts.asplos_guarded_capsule_mutable_memory_campaign import (
    absolute_executable,
    _atomic_json,
    campaign_plan,
    create_output_directory,
)
from scripts.asplos_guarded_capsule_mutable_memory_run import _native_inventory


def test_virtualenv_executable_path_is_not_dereferenced(tmp_path):
    target = tmp_path / "system-python"
    target.write_text("")
    venv_python = tmp_path / "venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(target)
    assert absolute_executable(venv_python) == venv_python.absolute()
    assert absolute_executable(venv_python) != target


def _metadata(run_uuid):
    return {
        "schema": SCHEMA, "protocol_commit": PROTOCOL_COMMIT,
        "base_protocol_commit": "9963008",
        "run_uuid": run_uuid, "pid": 100,
        "process_start_ticks": 1000,
        "environment": {
            "distribution_digest": "env", "git_head": "implementation",
            "executable": "/word/python",
        },
        "gpu": {"uuid": "GPU-test", "other_compute_processes": []},
        "gpu_lock": {"held_for_complete_cuda_lifetime": True},
        "campaign": {
            "uuid": "campaign", "launch_index": -1,
            "start_utc": "2026-08-21T00:00:00+00:00",
            "parent_pid": 50, "parent_process_start_ticks": 500,
            "word_python": "/word/python", "resnet_python": "/resnet/python",
        },
    }


def _snapshot(phase, allocated=500, maximum=2000):
    return {
        "phase": phase, "allocated": allocated, "max_allocated": maximum,
        "reserved": maximum + 100, "max_reserved": maximum + 200,
        "nvml": {
            "available": True, "device_total": 10_000,
            "device_used": 2_000, "process_used": 1_500,
        },
        "nvml_process_observation": {"other_compute_processes": []},
        "pinned_memory": "UNAVAILABLE_NO_PUBLIC_PROCESS_COUNTER",
        "rss_current_bytes": 100, "rss_peak_bytes": 200,
    }


def _memory_record(arm, repetition, run_uuid):
    order = ARM_ORDERS[repetition % len(ARM_ORDERS)]
    allocated = {"native": 900, "capsule_clear": 1000, "capsule_retain": 1900}[arm]
    inactive = 1000 if arm == "capsule_retain" else 0
    snapshots = [
        _snapshot("before_construction"), _snapshot("after_construction"),
        _snapshot("after_construction_peak_reset"),
        _snapshot("after_warmup_before_peak_reset"),
        _snapshot("after_warmup_peak_reset", allocated=500, maximum=500),
        _snapshot("after_replay_probe_receipts_retained"),
    ]
    boundaries = []
    for index in range(BOUNDARIES):
        peak_increment = 1500
        accounted_increment = 1500
        boundaries.append({
            "index": index, "before": _snapshot(f"b{index}", allocated=allocated),
            "after": _snapshot(f"a{index}", allocated=allocated, maximum=2000),
            "peak_incremental_allocated": peak_increment,
            "accounted_incremental_union_bytes": accounted_increment,
            "residual_bytes": 0,
            "absolute_residual_fraction_of_max_allocated": 0.0,
            **({} if arm == "native" else {
                "guard_digest": "guard", "effect_signature": "effect",
                "changed": ["parameter:weight"],
            }),
            "retained": {"inventory": {
                "unique_storage_count": 3,
                "storages": [{}, {}, {}],
                "category_unique_bytes": {
                    "active_parameter": 1000, "inactive_grad": inactive,
                },
            }},
        })
    replay = {"supported": False} if arm == "native" else {
        "supported": True, "replayed": True, "output_equal": True,
        "disposition": "NO_ACK_CLEANUP_API_RECEIPTS_RETAINED",
    }
    return {
        **_metadata(run_uuid), "record_type": "word_lm_memory", "arm": arm,
        "repetition": repetition, "order_position": order.index(arm),
        "warmups": 2, "measured_boundaries": BOUNDARIES,
        "boundaries": boundaries, "snapshots": snapshots,
        "after_destruction": _snapshot("after_destruction"),
        "input_digests": [{"data": "d", "target": "t"}] * BOUNDARIES,
        "oracle": {"same": True}, "replay": replay,
        "losses": [1.0] * BOUNDARIES,
        "application_binds": {"source": "same"},
    }


def _observed_closure(ratio):
    return {
        "D_obs_bytes": int(1000 * ratio), "S_bytes": 1000,
        "D_obs_over_S": ratio, "logical_writes": ["parameter:head"],
        "schema_writes": ["parameter:head"],
        "byte_oracle_only_writes": ["buffer:bn.running_mean"],
        "scope": "OBSERVED_LOWER_BOUND_NOT_MAY_WRITE_PROOF",
    }


def complete_records():
    records = [{
        **_metadata("word-effect"), "record_type": "word_lm_effect_gate",
        "characterization": {"observed_closure": _observed_closure(1.0)},
    }]
    for repetition in range(5):
        records.append({
            **_metadata(f"resnet-{repetition}"),
            "record_type": "resnet18_effect_gate", "repetition": repetition,
            "warmup_audits": [{}, {}],
            "audits": [{"characterization": {
                "observed_closure": _observed_closure(0.01),
            }}] * BOUNDARIES,
            "closure_stable": True,
            "capsule_probe": {"refused": True, "exception": "CapsuleEffectMismatch"},
            "body_source_digest": "body",
            "capsule_identity": {"program_digest": "p", "guard_digest": "g", "runtime_digest": "r"},
        })
        for arm in ("native", "capsule_clear", "capsule_retain"):
            records.append(_memory_record(arm, repetition, f"{arm}-{repetition}"))
    for pid, record in enumerate(records, start=100):
        record["pid"] = pid
        record["process_start_ticks"] = 1000 + pid
        if record["record_type"] == "word_lm_effect_gate":
            launch_index = 0
        elif record["record_type"] == "word_lm_memory":
            launch_index = (
                1 + record["repetition"] * 3
                + ARM_ORDERS[record["repetition"] % 3].index(record["arm"])
            )
        else:
            launch_index = 16 + record["repetition"]
            record["environment"]["executable"] = "/resnet/python"
        record["campaign"]["launch_index"] = launch_index
    return records


def test_finalizer_reads_same_commit_ablation_but_never_authorizes_selective_slots():
    result = finalize(complete_records())
    assert result["word_lm"]["inactive_gradient_release_pass"] is True
    assert result["word_lm"]["dense_observed_lower_bound"] is True
    assert result["resnet18"]["interpretation"] == "OBSERVED_LOWER_BOUND"
    assert result["resnet18"]["selective_slot_authorized"] is False
    assert result["resnet18"]["authorization_blockers"]


def test_three_arm_order_rotates_every_position():
    records = complete_records()
    memory = [item for item in records if item.get("record_type") == "word_lm_memory"]
    for repetition in range(5):
        observed = {
            item["arm"]: item["order_position"]
            for item in memory if item["repetition"] == repetition
        }
        assert observed == {
            arm: ARM_ORDERS[repetition % 3].index(arm)
            for arm in ("native", "capsule_clear", "capsule_retain")
        }
    assert {ARM_ORDERS[index].index("native") for index in range(3)} == {0, 1, 2}


@pytest.mark.parametrize("plant", [
    "metadata", "lock", "competitor", "snapshot", "replay", "residual", "denominator",
    "nonfinite", "duplicate_run", "sequence",
])
def test_finalizer_omission_plants(plant):
    records = complete_records()
    target = next(item for item in records if item.get("arm") == "capsule_clear")
    if plant == "metadata":
        del target["environment"]["distribution_digest"]
    elif plant == "lock":
        target["gpu_lock"]["held_for_complete_cuda_lifetime"] = False
    elif plant == "competitor":
        target["gpu"]["other_compute_processes"] = [999]
    elif plant == "snapshot":
        target["snapshots"] = target["snapshots"][:-1]
    elif plant == "replay":
        del target["replay"]["disposition"]
    elif plant == "residual":
        target["boundaries"][0]["residual_bytes"] = 1
    elif plant == "denominator":
        target["boundaries"][0]["absolute_residual_fraction_of_max_allocated"] = 0.25
    elif plant == "nonfinite":
        target["boundaries"][0]["elapsed_ns"] = math.inf
    elif plant == "duplicate_run":
        records[1]["run_uuid"] = records[0]["run_uuid"]
    elif plant == "sequence":
        records[0]["campaign"]["launch_index"] = 7
    with pytest.raises(ValueError):
        validate_records(records)


def branch_body(module, state, switch):
    del module
    if bool(switch.item()):
        state["value"].add_(1)
    return state["value"].clone()


def test_observed_closure_is_not_mislabeled_as_may_write_closure():
    closures = []
    for switch in (0, 1):
        module = torch.nn.Identity()
        state = {"value": torch.zeros(4)}
        _, operations, changed = audit_native_effects(
            module, state, branch_body, (torch.tensor(switch),),
        )
        closures.append(exact_write_closure(
            module, state, operations, changed_logical_state=changed,
        ))
    assert closures[0]["exact"] is True and closures[0]["D_over_S"] == 0
    assert closures[1]["exact"] is True and closures[1]["D_over_S"] == 1


def gradient_body(module, state, value):
    del state
    module.zero_grad(set_to_none=True)
    loss = module(value).sum()
    loss.backward()
    with torch.no_grad():
        module.weight.add_(module.weight.grad, alpha=-0.01)
    return loss.detach()


def test_same_commit_gradient_ablation_is_nonvacuous_after_two_commits():
    reports = {}
    for retain in (False, True):
        capsule = GuardedSemanticCapsule(
            module=torch.nn.Linear(4, 2, bias=False), persistent_state={},
            body=gradient_body, example_inputs=(torch.ones(1, 4),),
            certified_no_external_effects=True,
            retain_inactive_gradients_for_ablation=retain,
        )
        for index in range(2):
            capsule.execute(torch.ones(1, 4), request_id=f"grad-{index}")
        reports[retain] = capsule_accounting(capsule)["inventory"]["category_unique_bytes"]
    assert reports[False].get("inactive_grad", 0) == 0
    assert reports[True]["inactive_grad"] > 0


def test_native_inventory_executes_and_reports_derived_aliases_without_capsule():
    model = torch.nn.LSTM(3, 4)
    state = {"hidden": torch.zeros(1, 1, 4)}
    report = _native_inventory(model, state, torch.zeros(2, 1, dtype=torch.long))
    categories = report["inventory"]["category_unique_bytes"]
    assert categories["committed_parameter"] > 0
    assert categories["derived_rnn_flat_weight_alias"] > 0


def test_orchestrator_plan_is_the_frozen_actual_sequence():
    plan = campaign_plan()
    assert len(plan) == 21
    assert [item["launch_index"] for item in plan] == list(range(21))
    assert plan[0]["record"] == "word_lm_effect_gate"
    assert [item.get("arm") for item in plan[1:4]] == list(ARM_ORDERS[0])
    assert [item.get("arm") for item in plan[4:7]] == list(ARM_ORDERS[1])
    assert all(item["record"] == "resnet18_effect_gate" for item in plan[16:])
    assert all(item["python_role"] == "resnet" for item in plan[16:])


def test_campaign_directory_is_exclusive_and_json_publication_is_atomic(tmp_path):
    output = tmp_path / "campaign"
    create_output_directory(output)
    with pytest.raises(FileExistsError):
        create_output_directory(output)
    destination = output / "record.json"
    _atomic_json(destination, {"complete": True})
    assert destination.read_text().endswith("\n")
    assert not list(output.glob(".record.json.*"))
