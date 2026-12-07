"""Paper-run configuration for the Djinn worker (ARCHITECTURE_20261130 step 1).

Every Djinn run in the evaluation uses the V1 request path under a named
deployment profile. worker_env() sets that, plus DJINN_REQUIRE_NAMED_PROFILE=1
so the worker refuses to start on the compatibility (legacy) profile.
record_profile() stores what the worker actually reports in the run
manifest; check_profile() is the stop condition: a run whose worker did not
report a named profile with V1 is invalid.
"""
NAMED = ("model-v1", "managed-tensor-v1")


def worker_env(profile="model-v1", base=None):
    """Environment additions for a paper-run worker."""
    if profile not in NAMED:
        raise ValueError(f"paper runs use a named profile, not {profile!r}")
    env = dict(base or {})
    env.update(DJINN_DEPLOYMENT_PROFILE=profile, DJINN_REQUEST_LIFETIME_V1="1",
               DJINN_SERIALIZE_GPU_EXECUTION="1", DJINN_REQUIRE_NAMED_PROFILE="1")
    if profile == "model-v1":
        env["DJINN_REMOTE_TENSOR"] = "0"
    return env


def record_profile(manifest, capabilities):
    """Copy the worker's reported deployment profile into the run manifest.

    ``capabilities`` is the worker's GET_CAPABILITIES reply; its
    'deployment_profile' entry is DeploymentProfile.manifest()
    (server.py:3736; schema djinn.deployment-profile/1).
    """
    profile = capabilities.get("deployment_profile") or {}
    manifest["deployment_profile"] = {k: profile.get(k) for k in
                                      ("schema", "name", "request_lifetime_v1", "serialized_gpu")}
    if "serving_profile" in profile:
        manifest["deployment_profile"].update(serving_profile=profile["serving_profile"],
                                              placement_settings=profile["placement_settings"])
        for feature in ("capture_preparation", "preparation_limits", "idle_kv_placement"):
            if feature in profile:
                manifest["deployment_profile"][feature] = profile[feature]
    return manifest


def check_profile(manifest):
    """Raise unless the run's worker reported a named profile with V1 (stop condition)."""
    profile = manifest.get("deployment_profile") or {}
    if profile.get("name") not in NAMED or profile.get("request_lifetime_v1") is not True:
        raise ValueError(f"invalid paper run: worker profile {profile!r} is not a named V1 profile")
    return profile["name"]
