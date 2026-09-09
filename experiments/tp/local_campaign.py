"""LOCAL_LOOPBACK Tensor Process equal-information campaign runner.

Apples-to-apples latency arms:
  Djinn 0x1E/0x1F  — spawned CUDA worker, CPU client, persistent TCP
  EI TCP           — same layout + SecureSerializer frames; shared Text/2D;
                     no Djinn lineage/CAS/fat receipts (protocol substitute)

Secondary / diagnostic:
  Ray actor        — mailbox RPC (not transport-matched)
  Explicit in-proc — lower bound (full wall-clock execute, not GPU-only slice)

Not a paper result. Label: LOCAL_LOOPBACK.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from djinn.core.coordinator import CoordinatorConfig, DjinnCoordinator
from djinn.core.secure_serializer import SecureSerializer
from experiments.tp.equal_information_explicit import ExplicitTensorProcessArm
from experiments.tp.equal_information_tcp import TensorProcessTcpClient
from tests.test_compiler_selective_capsule import TinyFrozenBackbone


def _read_ready(path: Path) -> dict[str, str]:
    return dict(
        line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if line
    )


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")


def _pstdev(values: list[float]) -> float:
    return float(statistics.pstdev(values)) if len(values) > 1 else 0.0


def _ranges_overlap(a: list[float], b: list[float]) -> bool:
    if not a or not b:
        return True
    return not (max(a) < min(b) or max(b) < min(a))


def _host_batch(program: str, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    if program == "tiny":
        return torch.randn(8, 4), torch.randint(0, 2, (8,))
    return torch.randn(2, 3, 64, 64), torch.tensor([2, 7])


def _estimate_djinn_execute_wire_bytes(
    *,
    inputs: torch.Tensor,
    target: torch.Tensor,
    response: dict,
) -> tuple[int, int]:
    """Framed size estimate: 1B type + 8B len + SecureSerializer body."""
    concrete = inputs.detach().to("cpu").contiguous()
    req_body = SecureSerializer.serialize_request(
        {
            "type": "TENSOR_PROCESS_EXECUTE",
            "inputs": {"0": concrete},
            "target": target.detach().to("cpu").contiguous(),
        }
    )
    resp_body = SecureSerializer.serialize_response(dict(response))
    return 9 + len(req_body), 9 + len(resp_body)


def _timing_summary(times: list[float]) -> dict:
    return {
        "median_s": _median(times),
        "mean_s": float(statistics.mean(times)) if times else float("nan"),
        "pstdev_s": _pstdev(times),
        "min_s": float(min(times)) if times else float("nan"),
        "max_s": float(max(times)) if times else float("nan"),
        "n": len(times),
        "samples_s": list(times),
    }


def _decide(
    djinn_times: list[float],
    other_times: list[float],
    *,
    other_name: str,
) -> dict[str, object]:
    djinn_m = _median(djinn_times)
    other_m = _median(other_times)
    overlap = _ranges_overlap(djinn_times, other_times)
    if not (djinn_m > 0 and other_m > 0):
        decision = "PRACTICALLY_INCONCLUSIVE"
    elif overlap:
        decision = "PRACTICALLY_INCONCLUSIVE"
    else:
        ratio = other_m / djinn_m
        if ratio >= 1.10:
            decision = "DJINN_FASTER"
        elif ratio <= 0.90:
            decision = f"{other_name}_FASTER"
        else:
            decision = "PRACTICALLY_INCONCLUSIVE"
    return {
        "decision": decision,
        "djinn_median_s": djinn_m,
        "other_median_s": other_m,
        "median_ratio_other_over_djinn": (
            (other_m / djinn_m) if djinn_m > 0 else float("nan")
        ),
        "ranges_overlap": overlap,
    }


async def _djinn_campaign(
    *,
    address: str,
    ready: dict[str, str],
    program: str,
    n_sessions: int,
    steady_steps: int,
    seed: int,
) -> dict:
    inputs, target = _host_batch(program, seed)
    client = DjinnCoordinator(CoordinatorConfig(node_id="tp-ei-client", server_address=address))
    report = await client._query_remote_capabilities()
    client._worker_capabilities[client.workers.default_worker_id] = report

    adopted = {}
    versions = {}
    for index in range(n_sessions):
        session_id = f"djinn-{index}"
        result = await client.adopt_remote_tensor_process(
            session_id=session_id,
            session_epoch=1,
            certificate_identity_digest=ready["certificate_identity_digest"],
            text_artifact_digest=ready["text_artifact_digest"],
            request_id=f"adopt-{session_id}",
        )
        adopted[session_id] = result
        versions[session_id] = dict(result["logical_data_versions"])

    text_tokens = adopted["djinn-0"]["text_storage_tokens"]
    capture_times: list[float] = []
    steady_times: list[float] = []
    wire_req = 0
    wire_resp = 0
    session_id = "djinn-0"
    for step in range(2):
        t0 = time.perf_counter()
        out = await client.execute_remote_tensor_process(
            session_id=session_id,
            session_epoch=1,
            certificate_identity_digest=ready["certificate_identity_digest"],
            text_artifact_digest=ready["text_artifact_digest"],
            graph_id=adopted[session_id]["graph_id"],
            continuation_id=adopted[session_id]["continuation_id"],
            request_id=f"cap-{step}",
            expected_logical_data_versions=versions[session_id],
            inputs=inputs,
            target=target,
        )
        capture_times.append(time.perf_counter() - t0)
        versions[session_id] = dict(out["logical_data_versions"])
    for step in range(steady_steps):
        t0 = time.perf_counter()
        out = await client.execute_remote_tensor_process(
            session_id=session_id,
            session_epoch=1,
            certificate_identity_digest=ready["certificate_identity_digest"],
            text_artifact_digest=ready["text_artifact_digest"],
            graph_id=adopted[session_id]["graph_id"],
            continuation_id=adopted[session_id]["continuation_id"],
            request_id=f"steady-{step}",
            expected_logical_data_versions=versions[session_id],
            inputs=inputs,
            target=target,
        )
        steady_times.append(time.perf_counter() - t0)
        versions[session_id] = dict(out["logical_data_versions"])
        req_n, resp_n = _estimate_djinn_execute_wire_bytes(
            inputs=inputs, target=target, response=out,
        )
        wire_req += req_n
        wire_resp += resp_n

    await client.stop()
    timing = _timing_summary(steady_times)
    return {
        "arm": "djinn_tp",
        "n_sessions": n_sessions,
        "unique_text_tokens": len(set(text_tokens.values())),
        "text_storage_tokens": text_tokens,
        "R_bytes": int(ready["R_bytes"]),
        "D_bytes": int(ready["D_bytes"]),
        "expected_steady_bytes": int(ready["R_bytes"]) + 2 * n_sessions * int(ready["D_bytes"]),
        "capture_step_s_median": _median(capture_times),
        "steady_step_s_median": timing["median_s"],
        "capture_steps": capture_times,
        "steady_steps": steady_times,
        "steady_timing": timing,
        "channel": "persistent_0x1E_0x1F",
        "wire_steady_request_bytes": wire_req,
        "wire_steady_response_bytes": wire_resp,
        "wire_steady_bytes": wire_req + wire_resp,
        "wire_bytes_note": "estimated framed SecureSerializer size (1+8+body)",
        "worker_generation": report.get("worker_generation"),
        "worker_process_epoch": report.get("worker_process_epoch"),
        "measurement": "client_wall_rtt",
    }


def _explicit_campaign(
    *,
    program: str,
    n_sessions: int,
    steady_steps: int,
    seed: int,
) -> dict:
    """In-process lower bound: full execute wall clock (stage+install+compute)."""
    device = torch.device("cuda:0")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    arm = ExplicitTensorProcessArm(device=device)
    if program == "tiny":
        module = TinyFrozenBackbone().to(device).train()
        inputs = torch.randn(8, 4, device=device)
        target = torch.randint(0, 2, (8,), device=device)
    else:
        if "lzma" not in sys.modules:
            import types
            stub = types.ModuleType("lzma")
            stub.open = lambda *a, **k: None
            sys.modules["lzma"] = stub
        import torchvision
        module = torchvision.models.resnet18(weights=None).to(device).train()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        module.fc = torch.nn.Linear(module.fc.in_features, 10, device=device)
        inputs = torch.randn(2, 3, 64, 64, device=device)
        target = torch.tensor([2, 7], device=device)
    arm.deploy_module(module, (inputs,), target)
    for index in range(n_sessions):
        arm.adopt(f"ex-{index}")
    inv = arm.physical_inventory()
    capture_times: list[float] = []
    steady_times: list[float] = []
    session_id = "ex-0"
    for _step in range(2):
        t0 = time.perf_counter()
        arm.execute(session_id, (inputs,), target)
        capture_times.append(time.perf_counter() - t0)
    for _step in range(steady_steps):
        t0 = time.perf_counter()
        arm.execute(session_id, (inputs,), target)
        steady_times.append(time.perf_counter() - t0)
    timing = _timing_summary(steady_times)
    return {
        "arm": "explicit_native",
        "n_sessions": n_sessions,
        "unique_text_tokens": inv["unique_text_tokens"],
        "R_bytes": inv["R_bytes"],
        "D_bytes": inv["D_bytes"],
        "physical_state_bytes": inv["physical_state_bytes"],
        "expected_steady_bytes": inv["expected_steady_bytes"],
        "capture_step_s_median": _median(capture_times),
        "steady_step_s_median": timing["median_s"],
        "capture_steps": capture_times,
        "steady_steps": steady_times,
        "steady_timing": timing,
        "channel": "in_process",
        "measurement": "full_execute_wall_clock",
        "role": "lower_bound_not_transport_matched",
    }


def _tcp_campaign(
    *,
    address: str,
    ready: dict[str, str],
    program: str,
    n_sessions: int,
    steady_steps: int,
    seed: int,
    arm: str = "ei_tcp",
    role: str = "transport_matched_substitute",
    session_prefix: str = "tcp",
) -> dict:
    inputs, target = _host_batch(program, seed)
    client = TensorProcessTcpClient(address)
    try:
        for index in range(n_sessions):
            client.adopt(f"{session_prefix}-{index}")
        inv = client.physical_inventory()
        capture_times: list[float] = []
        capture_executors: list[str] = []
        steady_times: list[float] = []
        steady_executors: list[str] = []
        session_id = f"{session_prefix}-0"
        for _step in range(2):
            t0 = time.perf_counter()
            out = client.execute(session_id, (inputs,), target)
            capture_times.append(time.perf_counter() - t0)
            capture_executors.append(str(out.get("executor")))
        for _step in range(steady_steps):
            t0 = time.perf_counter()
            out = client.execute(session_id, (inputs,), target, count_steady=True)
            steady_times.append(time.perf_counter() - t0)
            steady_executors.append(str(out.get("executor")))
        timing = _timing_summary(steady_times)
        return {
            "arm": arm,
            "n_sessions": n_sessions,
            "unique_text_tokens": inv["unique_text_tokens"],
            "R_bytes": inv["R_bytes"],
            "D_bytes": inv["D_bytes"],
            "physical_state_bytes": inv["physical_state_bytes"],
            "expected_steady_bytes": inv["expected_steady_bytes"],
            "capture_step_s_median": _median(capture_times),
            "steady_step_s_median": timing["median_s"],
            "capture_steps": capture_times,
            "steady_steps": steady_times,
            "steady_timing": timing,
            "capture_executors": capture_executors,
            "steady_executors": steady_executors,
            "channel": ready.get("channel", "ei_tcp_secure_serializer"),
            "wire_steady_request_bytes": client.wire_steady_request_bytes,
            "wire_steady_response_bytes": client.wire_steady_response_bytes,
            "wire_steady_bytes": (
                client.wire_steady_request_bytes + client.wire_steady_response_bytes
            ),
            "measurement": "client_wall_rtt",
            "role": role,
            "ready_R_bytes": int(ready["R_bytes"]),
            "ready_D_bytes": int(ready["D_bytes"]),
        }
    finally:
        client.close()


def _ray_campaign(
    *,
    program: str,
    n_sessions: int,
    steady_steps: int,
    seed: int,
) -> dict:
    from experiments.tp.equal_information_ray import TensorProcessRayClient
    import ray

    inputs, target = _host_batch(program, seed)
    client = TensorProcessRayClient()
    try:
        deployed = client.deploy(program, seed=seed)
        for index in range(n_sessions):
            client.adopt(f"ray-{index}")
        inv = client.physical_inventory()
        capture_times: list[float] = []
        steady_times: list[float] = []
        session_id = "ray-0"
        for _step in range(2):
            t0 = time.perf_counter()
            client.execute(session_id, (inputs,), target)
            capture_times.append(time.perf_counter() - t0)
        for _step in range(steady_steps):
            t0 = time.perf_counter()
            client.execute(session_id, (inputs,), target)
            steady_times.append(time.perf_counter() - t0)
        timing = _timing_summary(steady_times)
        return {
            "arm": "ray_explicit",
            "n_sessions": n_sessions,
            "unique_text_tokens": inv["unique_text_tokens"],
            "R_bytes": inv["R_bytes"],
            "D_bytes": inv["D_bytes"],
            "physical_state_bytes": inv["physical_state_bytes"],
            "expected_steady_bytes": inv["expected_steady_bytes"],
            "capture_step_s_median": _median(capture_times),
            "steady_step_s_median": timing["median_s"],
            "capture_steps": capture_times,
            "steady_steps": steady_times,
            "steady_timing": timing,
            "channel": "ray_actor",
            "measurement": "client_wall_rtt",
            "role": "mailbox_not_transport_matched",
            "deployed_R_bytes": deployed["R_bytes"],
            "deployed_D_bytes": deployed["D_bytes"],
        }
    finally:
        client.shutdown()
        if ray.is_initialized():
            ray.shutdown()


def _spawn_ready_worker(cmd: list[str], ready_path: Path, *, cwd: str) -> subprocess.Popen:
    if ready_path.exists():
        ready_path.unlink()
    worker = subprocess.Popen(
        cmd,
        cwd=cwd,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")},
    )
    for _ in range(600):
        if ready_path.exists():
            return worker
        if worker.poll() is not None:
            raise RuntimeError(f"worker exited early with {worker.returncode}")
        time.sleep(0.1)
    worker.kill()
    raise RuntimeError("worker ready timeout")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--program", choices=("tiny", "resnet18"), default="tiny")
    parser.add_argument("--n-sessions", type=int, default=4)
    parser.add_argument("--steady-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument(
        "--arms",
        choices=(
            "tcp", "tcp+graph", "tcp+ray", "tcp+explicit", "all", "ray", "explicit",
        ),
        default="all",
        help="tcp = transport-matched eager; tcp+graph adds CUDA-graph TCP; ray/explicit secondary",
    )
    args = parser.parse_args()

    artifact = args.artifact_dir
    artifact.mkdir(parents=True, exist_ok=True)
    want_tcp = args.arms in ("tcp", "tcp+graph", "tcp+ray", "tcp+explicit", "all")
    want_graph = args.arms in ("tcp+graph", "all")
    want_ray = args.arms in ("tcp+ray", "all", "ray")
    want_explicit = args.arms in ("tcp+explicit", "all", "explicit")

    # --- Djinn production worker ---
    djinn_ready = artifact / "djinn.worker.ready"
    djinn_worker = _spawn_ready_worker(
        [
            sys.executable,
            str(ROOT / "experiments/tp/spawned_tp_worker.py"),
            "--ready-file", str(djinn_ready),
            "--program", args.program,
            "--seed", str(args.seed),
        ],
        djinn_ready,
        cwd=str(ROOT),
    )
    try:
        ready = _read_ready(djinn_ready)
        djinn = asyncio.run(
            _djinn_campaign(
                address=ready["address"],
                ready=ready,
                program=args.program,
                n_sessions=args.n_sessions,
                steady_steps=args.steady_steps,
                seed=args.seed,
            )
        )
    finally:
        if djinn_ready.exists():
            djinn_ready.unlink()
        djinn_worker.wait(timeout=60)

    payload: dict = {
        "schema": "djinn.tensor-process-equal-information-local/v2",
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "fairness": {
            "primary_latency_arm": "ei_tcp",
            "matched": [
                "CPU client",
                "spawned CUDA worker process",
                "127.0.0.1 TCP",
                "SecureSerializer tensor codec",
                "client wall-clock RTT",
                "same host batch shapes",
            ],
            "intentionally_unmatched": [
                "Djinn lineage admit / CAS (product contract)",
                "CUDA graph replay vs eager native on ei_tcp (matched on ei_tcp_graph)",
            ],
            "decision_rule": (
                "PRACTICALLY_INCONCLUSIVE if steady sample ranges overlap; "
                "else 10% median band vs primary arm"
            ),
        },
        "program": args.program,
        "n_sessions": args.n_sessions,
        "steady_steps": args.steady_steps,
        "seed": args.seed,
        "djinn": djinn,
    }
    memory_ok = True

    if want_tcp:
        tcp_ready = artifact / "tcp.worker.ready"
        tcp_worker = _spawn_ready_worker(
            [
                sys.executable,
                str(ROOT / "experiments/tp/spawned_ei_tcp_worker.py"),
                "--ready-file", str(tcp_ready),
                "--program", args.program,
                "--seed", str(args.seed),
            ],
            tcp_ready,
            cwd=str(ROOT),
        )
        try:
            tcp_meta = _read_ready(tcp_ready)
            tcp_result = _tcp_campaign(
                address=tcp_meta["address"],
                ready=tcp_meta,
                program=args.program,
                n_sessions=args.n_sessions,
                steady_steps=args.steady_steps,
                seed=args.seed,
            )
        finally:
            if tcp_ready.exists():
                tcp_ready.unlink()
            tcp_worker.wait(timeout=60)
        payload["ei_tcp"] = tcp_result
        vs_tcp = _decide(
            djinn["steady_steps"],
            tcp_result["steady_steps"],
            other_name="EI_TCP",
        )
        payload["steady_step_decision_vs_tcp"] = vs_tcp
        payload["steady_step_decision"] = vs_tcp["decision"]
        memory_ok = memory_ok and (
            djinn["unique_text_tokens"] == tcp_result["unique_text_tokens"]
            and tcp_result["physical_state_bytes"] == tcp_result["expected_steady_bytes"]
        )

    if want_graph:
        graph_ready = artifact / "tcp_graph.worker.ready"
        graph_worker = _spawn_ready_worker(
            [
                sys.executable,
                str(ROOT / "experiments/tp/spawned_ei_tcp_worker.py"),
                "--ready-file", str(graph_ready),
                "--program", args.program,
                "--seed", str(args.seed),
                "--cuda-graphs",
            ],
            graph_ready,
            cwd=str(ROOT),
        )
        try:
            graph_meta = _read_ready(graph_ready)
            graph_result = _tcp_campaign(
                address=graph_meta["address"],
                ready=graph_meta,
                program=args.program,
                n_sessions=args.n_sessions,
                steady_steps=args.steady_steps,
                seed=args.seed,
                arm="ei_tcp_graph",
                role="transport_and_executor_matched_substitute",
                session_prefix="tcpg",
            )
        finally:
            if graph_ready.exists():
                graph_ready.unlink()
            graph_worker.wait(timeout=60)
        payload["ei_tcp_graph"] = graph_result
        payload["steady_step_decision_vs_tcp_graph"] = _decide(
            djinn["steady_steps"],
            graph_result["steady_steps"],
            other_name="EI_TCP_GRAPH",
        )
        memory_ok = memory_ok and (
            djinn["unique_text_tokens"] == graph_result["unique_text_tokens"]
            and graph_result["physical_state_bytes"] == graph_result["expected_steady_bytes"]
        )

    if want_explicit:
        explicit = _explicit_campaign(
            program=args.program,
            n_sessions=args.n_sessions,
            steady_steps=args.steady_steps,
            seed=args.seed,
        )
        payload["explicit"] = explicit
        payload["steady_step_decision_vs_explicit"] = _decide(
            djinn["steady_steps"],
            explicit["steady_steps"],
            other_name="EXPLICIT",
        )
        memory_ok = memory_ok and (
            djinn["unique_text_tokens"] == explicit["unique_text_tokens"]
            and explicit["physical_state_bytes"] == explicit["expected_steady_bytes"]
        )

    if want_ray:
        ray_result = _ray_campaign(
            program=args.program,
            n_sessions=args.n_sessions,
            steady_steps=args.steady_steps,
            seed=args.seed,
        )
        payload["ray"] = ray_result
        payload["steady_step_decision_vs_ray"] = _decide(
            djinn["steady_steps"],
            ray_result["steady_steps"],
            other_name="RAY",
        )
        memory_ok = memory_ok and (
            djinn["unique_text_tokens"] == ray_result["unique_text_tokens"]
            and ray_result["physical_state_bytes"] == ray_result["expected_steady_bytes"]
        )
        if "steady_step_decision" not in payload:
            payload["steady_step_decision"] = payload["steady_step_decision_vs_ray"]["decision"]

    if "steady_step_decision" not in payload and "steady_step_decision_vs_explicit" in payload:
        payload["steady_step_decision"] = payload["steady_step_decision_vs_explicit"]["decision"]

    payload["memory_ok"] = memory_ok
    (artifact / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
