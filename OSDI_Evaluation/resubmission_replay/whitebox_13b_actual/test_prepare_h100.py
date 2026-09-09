"""CPU refusal and runtime-capacity checks for the explicit H100 preparation."""
from copy import deepcopy

import pytest

from . import prepare_actual as prepare, protocol


def profile(tmp_path):
    return {"schema":prepare.H100_PROFILE_SCHEMA,
            "gpu":{"name":"NVIDIA H100 80GB HBM3", "uuid":"GPU-fixture",
                   "total_bytes":81559*protocol.MIB, "free_bytes":81000*protocol.MIB,
                   "mig_mode":"Disabled"},
            "host":{"ram_total_bytes":200*protocol.GIB, "ram_available_bytes":100*protocol.GIB},
            "storage":{"path":str(tmp_path), "free_bytes":200*protocol.GIB}}


def test_h100_policy_bounds_runtime_even_when_free_memory_rises(tmp_path):
    p = profile(tmp_path)
    env, measured = prepare.h100_policy(p)
    assert measured["text_capacity_bytes"] == 26*protocol.GIB
    assert not measured["observed_fit"]
    scope = {"launch":{"worker_env":env}, "resources":{
        "text_capacity_bytes":26*protocol.GIB, "data_capacity_bytes":3*protocol.GIB,
        "stack_capacity_bytes":2*protocol.GIB, "device_headroom_bytes":4*protocol.GIB}}
    total_upper = p["gpu"]["total_bytes"] + protocol.MIB - 1
    for free in (42*protocol.GIB, p["gpu"]["free_bytes"], total_upper):
        result = protocol.vmu_policy(scope,total_bytes=total_upper,initial_free_bytes=free)
        assert result["data_capacity_bytes"] <= 3*protocol.GIB
        assert result["stack_capacity_bytes"] <= 2*protocol.GIB
        assert result["text_capacity_bytes"] == 26*protocol.GIB


@pytest.mark.parametrize("section,key,value",[
    ("gpu","name","NVIDIA A40"), ("gpu","uuid","MIG-fixture"),
    ("gpu","mig_mode","Enabled"), ("gpu","total_bytes",40*protocol.GIB),
    ("gpu","free_bytes",10*protocol.GIB), ("gpu","free_bytes",True),
    ("gpu","free_bytes",41*protocol.GIB),
    ("host","ram_available_bytes",71*protocol.GIB),
    ("storage","free_bytes",95*protocol.GIB), ("storage","path","relative")])
def test_inadequate_or_other_hardware_refuses(tmp_path,section,key,value):
    p = profile(tmp_path)
    p[section][key] = value
    with pytest.raises(ValueError):
        prepare.h100_policy(p)


def test_live_identity_and_capacity_rechecked(tmp_path,monkeypatch):
    p = profile(tmp_path)
    live = deepcopy(p)
    monkeypatch.setattr(prepare,"observe_h100",lambda uuid,path:live)
    assert prepare.validate_h100_profile(p,tmp_path/"capture")[0] == live
    live["gpu"]["uuid"] = "GPU-other"
    with pytest.raises(ValueError,match="live GPU differs"):
        prepare.validate_h100_profile(p,tmp_path/"capture")
    live["gpu"]["uuid"] = p["gpu"]["uuid"]
    live["host"]["ram_available_bytes"] = 10*protocol.GIB
    with pytest.raises(ValueError,match="host RAM"):
        prepare.validate_h100_profile(p,tmp_path/"capture")


def test_output_on_unprofiled_storage_refuses(tmp_path):
    with pytest.raises(ValueError,match="below the profiled"):
        prepare.validate_h100_profile(profile(tmp_path),tmp_path.parent/"other-output")
