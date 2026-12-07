import pytest

from runners import paper_config as pc


def test_worker_env_sets_named_v1_profile_and_guard():
    env = pc.worker_env()
    assert env["DJINN_DEPLOYMENT_PROFILE"] == "model-v1" and env["DJINN_REQUEST_LIFETIME_V1"] == "1"
    assert env["DJINN_REQUIRE_NAMED_PROFILE"] == "1" and env["DJINN_REMOTE_TENSOR"] == "0"
    with pytest.raises(ValueError):
        pc.worker_env("compatibility")


def test_profile_is_recorded_and_checked():
    caps = {"deployment_profile": {"schema": "djinn.deployment-profile/1", "name": "model-v1",
                                   "request_lifetime_v1": True, "serialized_gpu": True, "routes": {}}}
    manifest = pc.record_profile({}, caps)
    assert pc.check_profile(manifest) == "model-v1" and "routes" not in manifest["deployment_profile"]
    for bad in ({}, {"deployment_profile": {"name": "compatibility", "request_lifetime_v1": False}},
                {"deployment_profile": {"name": "model-v1", "request_lifetime_v1": False}}):
        with pytest.raises(ValueError):
            pc.check_profile(pc.record_profile({}, bad) if "deployment_profile" in bad else bad)
