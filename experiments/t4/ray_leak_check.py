"""Verify the Ray arm returns no activation contents to the client.

The T4 claim is that request B references server-resident state with no egress.
That claim is only sound if the actor's *return values* also carry no tensor
content -- through a plain field, a nested structure, or a Ray ObjectRef the
client could dereference.
"""
import json, os, pickle, sys, ray
sys.path.insert(0, os.path.dirname(__file__))
from ray_actor_arm import InterventionActor

ray.init(address="auto", namespace="t4leak", logging_level="ERROR")
actor = InterventionActor.options(name="leak-actor", get_if_exists=True).remote()
sid = "leak-session"
gen = ray.get(actor.open_session.remote(sid))
cap = ray.get(actor.capture.remote(sid, gen, "r1", [464, 27882, 8765, 318, 5140, 287, 262, 1748, 286], 3))
pat = ray.get(actor.patch.remote(sid, gen, "r2", [464, 46066, 274, 68, 388, 318, 5140, 287, 262], 3, cap["state_id"]))

def scan(obj, path="root", found=None):
    found = found if found is not None else []
    t = type(obj).__name__
    if t in ("Tensor", "ObjectRef", "ndarray"):
        found.append((path, t))
    if isinstance(obj, dict):
        for k, v in obj.items(): scan(v, f"{path}.{k}", found)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj): scan(v, f"{path}[{i}]", found)
    return found

rep = {
    "capture_return": {k: str(v) for k, v in cap.items()},
    "patch_return": {k: str(v) for k, v in pat.items()},
    "capture_bytes_serialized": len(pickle.dumps(cap)),
    "patch_bytes_serialized": len(pickle.dumps(pat)),
    "tensor_or_objectref_in_returns": scan(cap) + scan(pat),
    "activation_bytes_if_it_had_been_returned": 1 * 9 * 768 * 2,
}
ray.get(actor.close_session.remote(sid))
print("LEAK_REPORT=" + json.dumps(rep), flush=True)
