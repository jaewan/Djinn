#!/usr/bin/env python3
"""H-LT1 sealed pass, Ray arm. Protocol v1.3 controlling."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
LT = Path(__file__).resolve().parents[1] / "experiments" / "lt"
sys.path.insert(0, str(LT))
import ray
from inputs import make, digests
import arm_ray as A

def main() -> int:
    out = Path(sys.argv[sys.argv.index("--report") + 1]); out.mkdir(parents=True, exist_ok=True)
    # Ship the arm modules to Ray workers; without this the actor cannot
    # import ray_tensor_service.
    ray.init(address="auto", namespace="hlt1", logging_level="ERROR",
             runtime_env={"working_dir": str(LT)})
    d = make()
    rep = {"protocol": "v1.3", "arm": "ray", "input_digests": digests(d),
           "results": {}, "unsupported": {}}
    s = A.ray_connect(dtype="float32", namespace="hlt1")
    for name, fn in (("P1", lambda: A.ray_p1(s, d)),
                     ("P2", lambda: A.ray_p2(s, d)),
                     ("P3", lambda: A.ray_p3(s, d)),
                     ("P4_reps0", lambda: A.ray_p4(s, d, 0)),
                     ("P4_reps3", lambda: A.ray_p4(s, d, 3)),
                     ("P5", lambda: A.ray_p5(s, d))):
        try:
            rep["results"][name] = fn()
        except Exception as exc:
            rep["unsupported"][name] = {"type": type(exc).__name__, "message": str(exc)[:400]}
    s.close()
    (out / "ray_arm.json").write_text(json.dumps(rep, indent=2, sort_keys=True))
    print(json.dumps({k: v for k, v in rep.items() if k != "input_digests"}, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
