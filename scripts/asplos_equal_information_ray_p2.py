#!/usr/bin/env python3
"""One frozen separate-process Djinn/Ray P2 comparison repetition."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LT = ROOT / "experiments" / "lt"
for path in (ROOT, LT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def ray_seed(ctx):
    return {"base": ctx["inputs"]["base"], "delta": ctx["inputs"]["delta"]}


def ray_p2(ctx):
    base, delta = ctx["handles"].values()
    k = ctx["inputs"]["k"]
    view = base.t().narrow(0, 1, k)
    view.add_(delta)
    return {"shape": list(view.shape), "stride": list(view.stride())}


def ray_read(ctx):
    base, delta = ctx["handles"].values()
    return {"base": base, "delta": delta}


def _djinn_worker(conn, size: int) -> None:
    import torch
    from djinn.server.storage_graph_m0 import StorageGraphM0Worker
    from djinn.server.storage_graph_m0_rpc import StorageGraphM0Server
    from experiments.lt import programs as P

    worker = StorageGraphM0Worker(device="cuda:0", worker_generation=51)
    base = torch.zeros(size, size, device="cuda:0")
    delta = torch.zeros(2, size, device="cuda:0")
    spec = worker.register_program(
        name="equal-info-p2", implementation=P.p2_view_mutation,
        example_args=(base, delta, 2), certified_no_external_effects=True,
    )
    server = StorageGraphM0Server(worker)
    server.start()
    conn.send({
        "address": list(server.address), "pid": os.getpid(),
        "program_digest": spec.digest, "schema_version": spec.schema_version,
        "device": str(worker.device),
    })
    try:
        conn.recv()
    finally:
        server.close()
        worker.close()


def _client(config: dict) -> dict:
    import ray
    import torch
    from djinn.server.storage_graph_m0_rpc import StorageGraphM0Client

    ray.init(address=config["ray_address"], namespace=config["namespace"],
             logging_level="ERROR")
    actor = ray.get_actor(config["actor_name"], namespace=config["namespace"])
    client = StorageGraphM0Client(*config["djinn_address"], timeout=60, persistent=True)
    rng = random.Random(config["seed"])
    raw = []
    djinn = dict(config["djinn_description"])
    ray_versions = dict(config["ray_versions"])
    handles = list(config["ray_handles"])
    for pair in range(config["warmup"] + config["trials"]):
        order = ["djinn", "ray"]
        rng.shuffle(order)
        for arm in order:
            started = time.perf_counter_ns()
            if arm == "djinn":
                request = {
                    "session_id": config["djinn_session"],
                    "graph_id": djinn["graph_id"],
                    "continuation_id": djinn["continuation_id"],
                    "request_id": f"equal-d-{config['seed']}-{pair}",
                    "program_digest": config["djinn_program_digest"],
                    "schema_version": config["djinn_schema_version"],
                    "worker_generation": djinn["worker_generation"],
                    "session_epoch": 1,
                    "expected_physical_versions": djinn["physical_versions"],
                    "expected_logical_versions": djinn["logical_versions"],
                    "expected_continuation_digest": djinn["continuation_digest"],
                    "output_mode": "resident",
                    "args": [{"tensor": "base"}, {"tensor": "delta"}, 2],
                }
                receipt = client.execute(request)
                djinn["physical_versions"] = dict(receipt["versions"])
                djinn["logical_versions"] = dict(receipt["logical_versions_after"])
                djinn["continuation_digest"] = receipt["continuation_digest"]
                payload_bytes = len(receipt["output_payload"])
                detail = {
                    "staged_unique_bytes": receipt["staged_unique_bytes"],
                    "hashed_unique_bytes": receipt["hashed_unique_bytes"],
                    "authority_device": receipt["authority_device"],
                }
            else:
                result = ray.get(actor.execute_registered.remote(
                    config["ray_session"], config["ray_generation"],
                    f"equal-r-{config['seed']}-{pair}",
                    config["ray_program_digest"], handles, {"k": 2}, None,
                    False, 300.0, 300.0, 300.0, ray_versions, [handles[0]],
                ))
                receipt = result["receipt"]
                ray_versions.update(receipt["resulting_handle_versions"])
                payload_bytes = 0
                detail = {
                    "declared_writable_handles": receipt["declared_writable_handles"],
                    "staging_primitive": receipt["staging_primitive"],
                    "staged_unique_bytes": receipt["staged_unique_bytes"],
                    "staged_unique_storages": receipt["staged_unique_storages"],
                    "staging_ns": receipt["staging_ns"],
                    "logical_request_bytes": receipt["logical_request_bytes"],
                    "logical_reply_bytes": receipt["logical_reply_bytes"],
                }
            elapsed = time.perf_counter_ns() - started
            if pair >= config["warmup"]:
                raw.append({
                    "pair": pair - config["warmup"], "order": order,
                    "arm": arm, "boundary_ns": elapsed,
                    "tensor_payload_bytes": payload_bytes, "detail": detail,
                })
    client.close()
    ray.shutdown()
    summaries = {}
    for arm in ("djinn", "ray"):
        values = [row["boundary_ns"] for row in raw if row["arm"] == arm]
        summaries[arm] = {
            "median_ns": int(statistics.median(values)),
            "min_ns": min(values), "max_ns": max(values),
        }
    return {
        "pid": os.getpid(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_initialized": torch.cuda.is_initialized(),
        "summaries": summaries, "raw": raw,
        "djinn_final": djinn, "ray_final_versions": ray_versions,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-config", type=Path)
    parser.add_argument("--size", type=int, choices=(512, 1024))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.client_config:
        print(json.dumps(_client(json.loads(args.client_config.read_text())), sort_keys=True))
        return 0
    if None in (args.size, args.seed, args.output):
        raise SystemExit("size, seed and output are required")
    if args.warmup != 3 or args.trials != 30:
        raise SystemExit("frozen protocol requires 3 warmups and 30 trials")

    import ray
    import ray.cloudpickle as cloudpickle
    import torch
    from djinn.core.continuation_bundle import build_continuation, restore_continuation
    from djinn.server.storage_graph_m0_rpc import StorageGraphM0Client
    from experiments.lt.ray_tensor_service import TensorService
    from experiments.lt import programs as P

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    djinn_process = ctx.Process(target=_djinn_worker, args=(child, args.size))
    djinn_process.start()
    djinn_info = parent.recv()
    namespace = f"equal-info-{args.seed}-{uuid.uuid4().hex[:8]}"
    actor_name = f"equal-info-actor-{args.seed}"
    worker_pythonpath = os.pathsep.join((
        str(ROOT), str(LT), os.environ.get("PYTHONPATH", ""),
    ))
    ray_context = ray.init(
        num_gpus=1, namespace=namespace, logging_level="ERROR",
        runtime_env={"env_vars": {"PYTHONPATH": worker_pythonpath}},
    )
    actor = TensorService.options(name=actor_name).remote(
        dtype="float32", component_capacity_bytes=8 * 1024**2,
        component_loader_kind="synthetic_tensor", component_guard_mode="trusted_sync")
    try:
        generator = torch.Generator().manual_seed(args.seed)
        base = torch.randn(args.size, args.size, generator=generator)
        delta = torch.randn(2, args.size, generator=generator)
        djinn_client = StorageGraphM0Client(*djinn_info["address"], timeout=60, persistent=True)
        djinn_session = f"equal-d-{args.seed}"
        djinn_client.open_session(session_id=djinn_session, epoch=1)
        bundle = build_continuation(
            session_id=djinn_session, continuation_id="equal-p2",
            tensors={"base": base, "delta": delta},
        )
        djinn_description = djinn_client.seed(
            session_id=djinn_session, epoch=1, continuation_id="equal-p2",
            bundle=bundle, publication_mode="storage_native",
        )

        ray_session = f"equal-r-{args.seed}"
        opened = ray.get(actor.open_session.remote(ray_session))
        seeded = ray.get(actor.execute.remote(
            ray_session, opened["generation"], "seed", cloudpickle.dumps(ray_seed),
            None, {"base": base, "delta": delta}, None, True,
            300.0, 300.0, 300.0, {}, [],
        ))
        handles = [seeded["handles"]["base"], seeded["handles"]["delta"]]
        versions = {handle: seeded["handle_versions"][handle] for handle in handles}
        program_digest = ray.get(actor.register_program.remote(cloudpickle.dumps(ray_p2)))

        config = {
            "ray_address": ray_context.address_info["address"],
            "namespace": namespace, "actor_name": actor_name,
            "ray_session": ray_session, "ray_generation": opened["generation"],
            "ray_handles": handles, "ray_versions": versions,
            "ray_program_digest": program_digest,
            "djinn_address": djinn_info["address"], "djinn_session": djinn_session,
            "djinn_description": djinn_description,
            "djinn_program_digest": djinn_info["program_digest"],
            "djinn_schema_version": djinn_info["schema_version"],
            "seed": args.seed, "warmup": args.warmup, "trials": args.trials,
        }
        with tempfile.TemporaryDirectory(prefix="djinn-equal-info-") as temp:
            config_path = Path(temp) / "config.json"
            config_path.write_text(json.dumps(config, sort_keys=True))
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(LT), env.get("PYTHONPATH", "")))
            child_run = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()),
                 "--client-config", str(config_path)],
                env=env, text=True, capture_output=True, check=True,
            )
        client_report = json.loads(child_run.stdout.splitlines()[-1])

        read_digest = ray.get(actor.register_program.remote(cloudpickle.dumps(ray_read)))
        ray_values = ray.get(actor.execute_registered.remote(
            ray_session, opened["generation"], "read-final", read_digest,
            handles, {}, None, False, 300.0, 300.0, 300.0,
            client_report["ray_final_versions"], [],
        ))["value"]
        djinn_bundle, _ = djinn_client.read(
            graph_id=djinn_description["graph_id"], session_id=djinn_session,
        )
        djinn_values, _ = restore_continuation(djinn_bundle, device="cpu")
        expected_base, expected_delta = base.clone(), delta.clone()
        for _ in range(args.warmup + args.trials):
            P.p2_view_mutation(expected_base, expected_delta, 2)
        correct = {
            "djinn": torch.equal(djinn_values["base"], expected_base) and
                     torch.equal(djinn_values["delta"], expected_delta),
            "ray": torch.equal(ray_values["base"], expected_base) and
                   torch.equal(ray_values["delta"], expected_delta),
        }
        actor_description = ray.get(actor.describe.remote())
        result = {
            "schema": "djinn.equal-information-ray-p2/run-v1",
            "size": args.size, "seed": args.seed,
            "correct": correct,
            "client": client_report,
            "djinn_worker": djinn_info,
            "ray_actor": actor_description,
            "distinct_processes": len({os.getpid(), client_report["pid"],
                                        djinn_info["pid"], actor_description["actor_pid"]}) == 4,
            "ray_over_djinn": (client_report["summaries"]["ray"]["median_ns"] /
                               client_report["summaries"]["djinn"]["median_ns"]),
            "scope": "single-host separate-process A40; no physical-network claim",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
        djinn_client.close_session(session_id=djinn_session, epoch=1)
        djinn_client.close()
        ray.get(actor.close_session.remote(ray_session, opened["generation"]))
    finally:
        ray.kill(actor, no_restart=True)
        ray.shutdown()
        parent.send("stop")
        djinn_process.join(timeout=15)
        if djinn_process.is_alive():
            djinn_process.terminate()
            djinn_process.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
