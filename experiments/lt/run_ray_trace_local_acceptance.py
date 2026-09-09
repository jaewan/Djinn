"""Pre-confirmatory local real-Ray/A40 acceptance; never a performance run."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import ray
import ray.cloudpickle as cloudpickle

from ray_tensor_service import TensorService


def gpu_program(ctx):
    torch = ctx["torch"]
    value = ctx["inputs"]["x"].to(torch.float32)
    return {"nested": [value.cuda() + 1], "scalar": float(value.sum())}


def main() -> int:
    context = ray.init(num_gpus=1, namespace="ray-trace-local-acceptance", logging_level="ERROR")
    actor = TensorService.options(name="acceptance-actor").remote(
        dtype="float32", component_capacity_bytes=8 * 1024**2,
        component_loader_kind="synthetic_tensor", component_guard_mode="validation")
    description = ray.get(actor.describe.remote())
    opened = ray.get(actor.open_session.remote("acceptance"))
    import torch
    result = ray.get(actor.execute.remote(
        "acceptance", opened["generation"], "gpu", cloudpickle.dumps(gpu_program),
        None, {"x": torch.arange(4.0)}, None, False, 30.0, 30.0, 30.0, {}))
    value = result["value"]
    snapshot = ray.get(actor.resource_snapshot.remote(True))
    child_code = r'''
import json, os, sys
import ray
ray.init(address=os.environ["RAY_ADDRESS"], namespace="ray-trace-local-acceptance",
         logging_level="ERROR")
from ray_client_facade import RemoteSession
before = "torch" not in sys.modules
def scalar(ctx):
    return ctx["inputs"]["x"] + 1
session = RemoteSession(name="acceptance-actor", dtype="float32",
    component_capacity_bytes=8 * 1024**2, component_loader_kind="synthetic_tensor",
    component_guard_mode="validation")
value = session.run(scalar, x=4)
after = "torch" not in sys.modules
if "torch" in sys.modules:
    import torch
    gpu_free = torch.cuda.device_count() == 0 and not torch.cuda.is_initialized()
else:
    gpu_free = True
session.close()
print("CLIENT=" + json.dumps({"before": before, "after": after,
                              "gpu_free": gpu_free, "value": value}))
'''
    child_env = dict(os.environ)
    child_env["RAY_ADDRESS"] = context.address_info["address"]
    child_env["PYTHONPATH"] = str(os.path.dirname(__file__))
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child = subprocess.run([sys.executable, "-c", child_code], env=child_env,
                           check=True, text=True, capture_output=True)
    client_line = next(line for line in child.stdout.splitlines() if line.startswith("CLIENT="))
    client = json.loads(client_line.removeprefix("CLIENT="))
    report = {
        "ray_version": ray.__version__, "torch_version": torch.__version__,
        "driver_pid": os.getpid(), "actor_device": description["device"],
        "distinct_actor_process": description["actor_pid"] != os.getpid(),
        "ray_assigned_gpu": bool(description["ray_accelerator_ids"].get("GPU")),
        "nested_result_cpu": value["nested"][0].device.type == "cpu",
        "gpu_result_correct": value["nested"][0].tolist() == [1.0, 2.0, 3.0, 4.0],
        "hbm_observed": snapshot["hbm"]["device_total_bytes"] > 0,
        "logical_both_directions": (
            result["receipt"]["logical_request_bytes"] > 0
            and result["receipt"]["logical_reply_bytes"] > 0),
        "transport_wire_unknown_not_zero": (
            result["receipt"]["transport_wire_request_bytes"] is None
            and result["receipt"]["transport_wire_reply_bytes"] is None),
        "programs": snapshot["stats"]["programs"],
        "fresh_client_gpu_free": client["before"] is True and client["gpu_free"] is True
                                 and client["value"] == 5,
        "fresh_client_detail": client,
        "component_digest_fixture": hashlib.sha256(b"synthetic").hexdigest(),
    }
    report["all_local_ray_gpu_checks_passed"] = all(
        value is True for key, value in report.items()
        if key not in {"ray_version", "torch_version", "driver_pid", "actor_device",
                       "programs", "component_digest_fixture", "fresh_client_detail"}) and report["programs"] == 1
    print(json.dumps(report, sort_keys=True, indent=2))
    ray.shutdown()
    return 0 if report["all_local_ray_gpu_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
