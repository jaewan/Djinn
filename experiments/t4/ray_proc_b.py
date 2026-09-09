"""T4 Ray, process B: fresh process reconnects by name and uses A's state."""
import json, os, sys, ray
sys.path.insert(0, os.path.dirname(__file__))

ray.init(address="auto", namespace="t4", logging_level="ERROR")
actor = ray.get_actor("t4-actor", namespace="t4")
a = json.loads(os.environ["T4_A_REPORT"])
sid, gen, state_id = os.environ["T4_SESSION"], a["generation"], a["state_id"]
rep = {}

# Adaptive use: B references server-resident state from A. No egress.
res = ray.get(actor.patch.remote(sid, gen, "req-B-1",
                                 json.loads(os.environ["T4_CORRUPT"]), 3, state_id))
rep["adopted"] = True
rep["patched_top1"] = res["top1"]

# Idempotent retry returns the first outcome.
res2 = ray.get(actor.patch.remote(sid, gen, "req-B-1",
                                  json.loads(os.environ["T4_CORRUPT"]), 3, state_id))
rep["retry_replayed"] = bool(res2.get("replayed"))

# Foreign session must be refused.
try:
    ray.get(actor.open_session.remote("t4-foreign"))
    ray.get(actor.patch.remote("t4-foreign", 1, "req-F-1",
                               json.loads(os.environ["T4_CORRUPT"]), 3, state_id))
    rep["foreign_refused"] = False
except Exception as exc:
    rep["foreign_refused"] = True
    rep["foreign_error"] = type(exc).__cause__.__class__.__name__ if exc.__cause__ else type(exc).__name__

# Stale generation must be refused.
try:
    ray.get(actor.patch.remote(sid, gen - 1, "req-S-1",
                               json.loads(os.environ["T4_CORRUPT"]), 3, state_id))
    rep["stale_generation_refused"] = False
except Exception as exc:
    rep["stale_generation_refused"] = True

# Nonexistent state must be refused.
try:
    ray.get(actor.patch.remote(sid, gen, "req-N-1",
                               json.loads(os.environ["T4_CORRUPT"]), 3, "act-does-not-exist"))
    rep["stale_state_refused"] = False
except Exception:
    rep["stale_state_refused"] = True

rep["inventory_before_cleanup"] = ray.get(actor.inventory.remote())
rep["released"] = ray.get(actor.close_session.remote(sid))
rep["inventory_after_cleanup"] = ray.get(actor.inventory.remote())
print("B_REPORT=" + json.dumps(rep), flush=True)
