"""T4 Ray, process A: open session, capture, observe, exit without releasing."""
import json, os, sys, ray
sys.path.insert(0, os.path.dirname(__file__))
from ray_actor_arm import InterventionActor

ray.init(address="auto", namespace="t4", logging_level="ERROR")
actor = InterventionActor.options(name="t4-actor", lifetime="detached",
                                  get_if_exists=True).remote()
sid = os.environ["T4_SESSION"]
gen = ray.get(actor.open_session.remote(sid))
res = ray.get(actor.capture.remote(sid, gen, "req-A-1",
                                   json.loads(os.environ["T4_PROMPT"]), 3))
print("A_REPORT=" + json.dumps({"generation": gen, **res}), flush=True)
