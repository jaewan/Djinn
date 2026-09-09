"""Plants for protocol v1.2's identity requirements.

Each plant removes or violates one guarantee and REQUIRES the service to refuse.
A guarantee with no failing plant counts as unverified, and an unverified
load-bearing row forces `indeterminate`.
"""
import json, os, sys
import ray
import ray.cloudpickle as cloudpickle
sys.path.insert(0, os.path.dirname(__file__))
from ray_tensor_service import (ConfigurationMismatch, RequestIdentityConflict,
                                StaleGenerationError, TensorService)
from ray_client_facade import RemoteSession

ray.init(address="auto", namespace="lt-plants", logging_level="ERROR")
rep = {}

def prog_a(ctx):
    t = ctx["torch"]; return t.ones(4, 4, device="cuda", dtype=ctx["dtype"]) * ctx["inputs"]["k"]
def prog_b(ctx):
    t = ctx["torch"]; return t.zeros(4, 4, device="cuda", dtype=ctx["dtype"]) + ctx["inputs"]["k"]

svc = TensorService.options(name="plant-svc", get_if_exists=True).remote(dtype="float16")
sid = "plant-session"
opened = ray.get(svc.open_session.remote(sid))
gen = opened["generation"]

# --- P1: request id reused with different content must be refused -----------
ray.get(svc.execute.remote(sid, gen, "dup", cloudpickle.dumps(prog_a), None, {"k": 1.0}))
try:
    ray.get(svc.execute.remote(sid, gen, "dup", cloudpickle.dumps(prog_b), None, {"k": 1.0}))
    rep["P1_different_program_refused"] = False
except Exception as e:
    rep["P1_different_program_refused"] = "RequestIdentityConflict" in str(type(e.cause if hasattr(e,'cause') else e)) or "RequestIdentityConflict" in str(e)
try:
    ray.get(svc.execute.remote(sid, gen, "dup", cloudpickle.dumps(prog_a), None, {"k": 2.0}))
    rep["P1_different_input_refused"] = False
except Exception as e:
    rep["P1_different_input_refused"] = "RequestIdentityConflict" in str(e)
# genuine retry must still replay
same = ray.get(svc.execute.remote(sid, gen, "dup", cloudpickle.dumps(prog_a), None, {"k": 1.0}))
rep["P1_genuine_retry_still_replays"] = "value" in same

# --- P3: reopen without closing; handles adopt, old generation refused -------
h = ray.get(svc.execute.remote(sid, gen, "mk", cloudpickle.dumps(prog_a), None, {"k": 3.0},
                               None, True))
hid = h["handles"]["result"]
gen2 = ray.get(svc.open_session.remote(
    sid, 300.0, opened["adoption_token"]))["generation"]
def use(ctx):
    return ctx["handles"][ctx["inputs"]["h"]] * 2
adopted = ray.get(svc.execute.remote(sid, gen2, "use", cloudpickle.dumps(use), [hid],
                                     {"h": hid}, None, False, 300.0, 300.0, 300.0,
                                     {hid: 0}))
rep["P3_new_generation_adopts_handles"] = "value" in adopted
try:
    ray.get(svc.execute.remote(sid, gen, "old", cloudpickle.dumps(prog_a), None, {"k": 1.0}))
    rep["P3_old_generation_refused"] = False
except Exception as e:
    rep["P3_old_generation_refused"] = "StaleGeneration" in str(e)

# --- P2: stale client may not close a newer incarnation ----------------------
try:
    ray.get(svc.close_session.remote(sid, gen))     # gen is now stale
    rep["P2_stale_close_refused"] = False
except Exception as e:
    rep["P2_stale_close_refused"] = "StaleGeneration" in str(e)
still = ray.get(svc.execute.remote(sid, gen2, "after", cloudpickle.dumps(prog_a), None, {"k": 1.0}))
rep["P2_newer_session_still_usable"] = "value" in still
ray.get(svc.close_session.remote(sid, gen2))

# --- P5: attaching with a mismatched dtype must be refused -------------------
try:
    RemoteSession(name="plant-svc", dtype="bfloat16", namespace="lt-plants")
    rep["P5_dtype_mismatch_refused"] = False
except ConfigurationMismatch:
    rep["P5_dtype_mismatch_refused"] = True
except Exception as e:
    rep["P5_dtype_mismatch_refused"] = f"other: {type(e).__name__}"

rep["all_passed"] = all(v is True for k, v in rep.items() if k != "all_passed")
print("PLANTS=" + json.dumps(rep), flush=True)
