"""B4 AdaBN campaign: Phase 0 isolation, then Phase 1 capacity.

Protocol: experiments/asplos_tensor_process_b4_adabn_campaign_protocol_v1.md
Not a paper result until a stop rule has not fired. LOCAL_LOOPBACK.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from djinn.server.compiler_selective_capsule import _state_items, _storage_token
from experiments.tp.capacity_crash import (
    _cuda_mem,
    _is_oom,
    djinn_adopt,
    djinn_execute,
    make_runtime,
)
from experiments.tp.contribution_residue import _cpu_clone, _djinn_live, _tokens, bn_names
from experiments.tp.equal_information_explicit import ExplicitTensorProcessArm

SEED = 20260821
BUDGET_BYTES = 40 * 1024 ** 3
ISOLATION_STEPS = 4
CAPACITY_NS = (1, 8, 16, 32, 48, 64, 80, 87, 96, 112)
SHIFT_A = 2.5
SHIFT_B = -2.5
LR = 0.01


def _stub_lzma() -> None:
    if "lzma" not in sys.modules:
        stub = types.ModuleType("lzma")
        stub.open = lambda *args, **kwargs: None
        sys.modules["lzma"] = stub


def build_wrn(device: torch.device) -> tuple[torch.nn.Module, torch.Tensor]:
    _stub_lzma()
    import torchvision

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    module = torchvision.models.wide_resnet101_2(weights=None).to(device)
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    module.fc = torch.nn.Linear(module.fc.in_features, 10, device=device)
    module.train()
    target = torch.tensor([2, 7], device=device)
    return module, target


def session_batch(device: torch.device, session: str, step: int) -> torch.Tensor:
    torch.manual_seed(SEED + (0 if session == "A" else 10_000) + step)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED + (0 if session == "A" else 10_000) + step)
    batch = torch.randn(2, 3, 224, 224, device=device)
    shift = SHIFT_A if session == "A" else SHIFT_B
    return batch + shift


def native_step(module: torch.nn.Module, inputs: torch.Tensor, target: torch.Tensor) -> None:
    output = module(inputs)
    loss = F.cross_entropy(output, target)
    params = [module.fc.bias, module.fc.weight]
    gradients = torch.autograd.grad(loss, params)
    with torch.no_grad():
        for parameter, gradient in zip(params, gradients):
            parameter.copy_(parameter - LR * gradient)


def _equal(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> bool:
    if set(left) != set(right):
        return False
    return all(torch.equal(left[name], right[name]) for name in left)


def _max_abs(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> float:
    names = set(left) & set(right)
    if not names:
        return float("nan")
    return max(
        float((left[name].float() - right[name].float()).abs().max().item())
        for name in names
    )


def _differing_names(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor],
) -> list[str]:
    names = sorted(set(left) | set(right))
    differing: list[str] = []
    for name in names:
        if name not in left or name not in right:
            differing.append(name)
            continue
        if not torch.equal(left[name], right[name]):
            differing.append(name)
    return differing


def _isolated_native(
    seed_module: torch.nn.Module,
    target: torch.Tensor,
    batches: list[torch.Tensor],
    names: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    native = copy.deepcopy(seed_module).train()
    for batch in batches:
        native_step(native, batch, target)
    state, _kinds = _state_items(native)
    return _cpu_clone(state, names)


def _ei_arm(*, device: torch.device, share_text: bool, policy: str) -> ExplicitTensorProcessArm:
    return ExplicitTensorProcessArm(
        device=device,
        share_text=share_text,
        enable_replay=True,
        writable_policy=policy,
        learning_rate=LR,
    )


def _phase0_ei(
    *,
    seed_module: torch.nn.Module,
    target: torch.Tensor,
    batches_a: list[torch.Tensor],
    batches_b: list[torch.Tensor],
    policy: str,
    device: torch.device,
) -> dict[str, Any]:
    arm = _ei_arm(device=device, share_text=True, policy=policy)
    example = batches_a[0]
    arm.deploy_module(copy.deepcopy(seed_module), (example,), target)
    arm.adopt("A")
    arm.adopt("B")
    buffers = bn_names(list(arm._r_names) + list(arm._d_names))
    tokens_a_before = _tokens(arm.live_state("A"), buffers)
    tokens_b_before = _tokens(arm.live_state("B"), buffers)
    for step, (batch_a, batch_b) in enumerate(zip(batches_a, batches_b)):
        arm.execute("A", (batch_a,), target, request_id=f"A-{step}")
        arm.execute("B", (batch_b,), target, request_id=f"B-{step}")
    live_b = _cpu_clone(arm.live_state("B"), buffers)
    isolated = _isolated_native(seed_module, target, batches_b, buffers)
    inventory = arm.physical_inventory()
    differing = _differing_names(live_b, isolated)
    result = {
        "writable_policy": policy,
        "n_BUFFER_MUTATION": len(buffers),
        "bn_tokens_identical": tokens_a_before == tokens_b_before and bool(tokens_a_before),
        "bytes_match_isolated_B": _equal(live_b, isolated),
        "max_abs_vs_isolated": _max_abs(live_b, isolated),
        "n_differing_names": len(differing),
        "differing_sample": differing[:12],
        "bn1.running_mean_live0": float(live_b["bn1.running_mean"].flatten()[0]),
        "bn1.running_mean_isolated0": float(isolated["bn1.running_mean"].flatten()[0]),
        "num_batches_tracked_live": int(live_b["bn1.num_batches_tracked"].item()),
        "num_batches_tracked_isolated": int(isolated["bn1.num_batches_tracked"].item()),
        "unique_text_tokens": inventory["unique_text_tokens"],
        "R_bytes": inventory["R_bytes"],
        "D_bytes": inventory["D_bytes"],
    }
    del arm
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _phase0_djinn(
    *,
    seed_module: torch.nn.Module,
    target: torch.Tensor,
    batches_a: list[torch.Tensor],
    batches_b: list[torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    runtime, sessions = make_runtime(device)
    try:
        example = batches_a[0]
        deployed = runtime.deploy_module(copy.deepcopy(seed_module), (example,), target)
        adopted_a = djinn_adopt(runtime, sessions, session_id="A", deployed=deployed)
        adopted_b = djinn_adopt(runtime, sessions, session_id="B", deployed=deployed)
        live_b0 = _djinn_live(runtime, "B")
        buffers = bn_names(live_b0)
        tokens_a = _tokens(_djinn_live(runtime, "A"), buffers)
        tokens_b = _tokens(live_b0, buffers)
        versions_a = dict(adopted_a["logical_data_versions"])
        versions_b = dict(adopted_b["logical_data_versions"])
        for step, (batch_a, batch_b) in enumerate(zip(batches_a, batches_b)):
            ack_a = djinn_execute(
                runtime, session_id="A", deployed=deployed, adopted=adopted_a,
                versions=versions_a, request_id=f"A-{step}",
                inputs=(batch_a,), target=target,
            )
            versions_a = dict(ack_a["logical_data_versions"])
            ack_b = djinn_execute(
                runtime, session_id="B", deployed=deployed, adopted=adopted_b,
                versions=versions_b, request_id=f"B-{step}",
                inputs=(batch_b,), target=target,
            )
            versions_b = dict(ack_b["logical_data_versions"])
        live_b = _cpu_clone(_djinn_live(runtime, "B"), buffers)
        isolated = _isolated_native(seed_module, target, batches_b, buffers)
        differing = _differing_names(live_b, isolated)
        inventory = runtime.physical_inventory()
        return {
            "n_BUFFER_MUTATION": len(buffers),
            "bn_tokens_identical": tokens_a == tokens_b and bool(tokens_a),
            "bytes_match_isolated_B": _equal(live_b, isolated),
            "max_abs_vs_isolated": _max_abs(live_b, isolated),
            "n_differing_names": len(differing),
            "differing_sample": differing[:12],
            "bn1.running_mean_live0": float(live_b["bn1.running_mean"].flatten()[0]),
            "bn1.running_mean_isolated0": float(isolated["bn1.running_mean"].flatten()[0]),
            "num_batches_tracked_live": int(live_b["bn1.num_batches_tracked"].item()),
            "num_batches_tracked_isolated": int(isolated["bn1.num_batches_tracked"].item()),
            "unique_text_tokens": inventory["unique_text_tokens"],
            "R_bytes": inventory["R_bytes"],
            "D_bytes": inventory["D_bytes"],
            "mutation_witness": deployed.get("mutation_witness"),
        }
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def phase0(device: torch.device) -> dict[str, Any]:
    seed_module, target = build_wrn(device)
    batches_a = [session_batch(device, "A", step) for step in range(ISOLATION_STEPS)]
    batches_b = [session_batch(device, "B", step) for step in range(ISOLATION_STEPS)]
    djinn = _phase0_djinn(
        seed_module=seed_module, target=target,
        batches_a=batches_a, batches_b=batches_b, device=device,
    )
    ei_cert = _phase0_ei(
        seed_module=seed_module, target=target,
        batches_a=batches_a, batches_b=batches_b,
        policy="certificate", device=device,
    )
    ei_trainable = _phase0_ei(
        seed_module=seed_module, target=target,
        batches_a=batches_a, batches_b=batches_b,
        policy="trainable", device=device,
    )
    djinn_ok = (
        djinn["bytes_match_isolated_B"]
        and not djinn["bn_tokens_identical"]
        and djinn["num_batches_tracked_live"] == ISOLATION_STEPS
    )
    cert_ok = (
        ei_cert["bytes_match_isolated_B"]
        and not ei_cert["bn_tokens_identical"]
        and ei_cert["num_batches_tracked_live"] == ISOLATION_STEPS
    )
    trainable_gap = (
        not ei_trainable["bytes_match_isolated_B"]
        and ei_trainable["bn_tokens_identical"]
        and ei_trainable["num_batches_tracked_live"] != ei_trainable["num_batches_tracked_isolated"]
    )
    if not djinn_ok or not cert_ok:
        decision = "STOP_ISOLATION"
    elif not trainable_gap:
        decision = "DEFER_NOT_CONSEQUENTIAL"
    else:
        decision = "PORTABILITY_TIE"
    return {
        "schema": "djinn.tensor-process-b4-adabn/v1",
        "phase": 0,
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "program": "wide_resnet101_2",
        "seed": SEED,
        "isolation_steps": ISOLATION_STEPS,
        "djinn": djinn,
        "ei_cert": ei_cert,
        "ei_trainable": ei_trainable,
        "decision": decision,
    }


def _snapshot(inventory: dict[str, Any], device: torch.device, n: int) -> dict[str, Any]:
    mem = _cuda_mem(device)
    n_sessions = inventory.get("N_sessions", n)
    r_bytes = int(inventory["R_bytes"])
    d_bytes = int(inventory["D_bytes"])
    return {
        "N": n,
        "N_sessions": n_sessions,
        "unique_text_tokens": inventory["unique_text_tokens"],
        "physical_state_bytes": inventory["physical_state_bytes"],
        "expected_steady_bytes": inventory.get("expected_steady_bytes"),
        "R_bytes": r_bytes,
        "D_bytes": d_bytes,
        "shared_formula_bytes": r_bytes + 2 * n * d_bytes,
        "unshared_formula_bytes": n * r_bytes + 2 * n * d_bytes,
        "cuda_allocated": mem["allocated"],
        "cuda_reserved": mem["reserved"],
        "oom": False,
    }


def _run_capacity_arm(
    *,
    name: str,
    device: torch.device,
    adopt_one: Callable[[int], None],
    inventory: Callable[[], dict[str, Any]],
    execute_pair: Callable[[int], None] | None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    adopted = 0
    stopped = "completed"
    for n in CAPACITY_NS:
        try:
            while adopted < n:
                adopt_one(adopted)
                adopted += 1
            if n >= 8 and execute_pair is not None:
                execute_pair(n)
            row = _snapshot(inventory(), device, n)
            row["matches_expected"] = (
                row["physical_state_bytes"] == row["expected_steady_bytes"]
            )
            rows.append(row)
            print(json.dumps({"arm": name, "ok": True, **{
                k: row[k] for k in (
                    "N", "unique_text_tokens", "physical_state_bytes",
                    "unshared_formula_bytes", "shared_formula_bytes",
                    "cuda_allocated",
                )
            }}), flush=True)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            row = _snapshot(inventory(), device, n)
            row["oom"] = True
            row["stop_n"] = n
            row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            stopped = "oom"
            print(json.dumps({"arm": name, "oom": True, "N": n, "error": str(exc)}), flush=True)
            break
    return {"arm": name, "stopped": stopped, "rows": rows}


def phase1(device: torch.device) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    seed_module, target = build_wrn(device)
    example = session_batch(device, "A", 0)

    runtime, sessions = make_runtime(device)
    try:
        deployed = runtime.deploy_module(copy.deepcopy(seed_module), (example,), target)
        adopted: dict[int, dict[str, Any]] = {}
        versions: dict[int, dict[str, int]] = {}

        def adopt_djinn(index: int) -> None:
            result = djinn_adopt(
                runtime, sessions, session_id=f"cap-{index}", deployed=deployed,
            )
            adopted[index] = result
            versions[index] = dict(result["logical_data_versions"])

        def exec_pair_djinn(n: int) -> None:
            if 0 not in adopted or 1 not in adopted:
                return
            batch = session_batch(device, "A", 0)
            ack = djinn_execute(
                runtime, session_id="cap-0", deployed=deployed, adopted=adopted[0],
                versions=versions[0], request_id=f"cap-shadow-0-n{n}",
                inputs=(batch,), target=target,
            )
            versions[0] = dict(ack["logical_data_versions"])
            ack = djinn_execute(
                runtime, session_id="cap-1", deployed=deployed, adopted=adopted[1],
                versions=versions[1], request_id=f"cap-shadow-1-n{n}",
                inputs=(session_batch(device, "B", 0),), target=target,
            )
            versions[1] = dict(ack["logical_data_versions"])

        arms["djinn"] = _run_capacity_arm(
            name="djinn_shared",
            device=device,
            adopt_one=adopt_djinn,
            inventory=runtime.physical_inventory,
            execute_pair=exec_pair_djinn,
        )
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for share, policy, key in (
        (True, "certificate", "ei_cert"),
        (True, "trainable", "ei_trainable"),
        (False, "certificate", "clone"),
    ):
        module = copy.deepcopy(seed_module)
        arm = _ei_arm(device=device, share_text=share, policy=policy)
        arm.deploy_module(module, (example,), target)

        def adopt_ei(index: int, ei_arm: ExplicitTensorProcessArm = arm) -> None:
            ei_arm.adopt(f"cap-{index}")

        def exec_pair_ei(n: int, ei_arm: ExplicitTensorProcessArm = arm) -> None:
            if "cap-0" not in ei_arm._sessions or "cap-1" not in ei_arm._sessions:
                return
            ei_arm.execute(
                "cap-0", (session_batch(device, "A", 0),), target,
                request_id=f"cap-shadow-0-n{n}",
            )
            ei_arm.execute(
                "cap-1", (session_batch(device, "B", 0),), target,
                request_id=f"cap-shadow-1-n{n}",
            )

        try:
            arms[key] = _run_capacity_arm(
                name=key,
                device=device,
                adopt_one=adopt_ei,
                inventory=arm.physical_inventory,
                execute_pair=exec_pair_ei,
            )
        finally:
            for session_id in list(arm._sessions):
                arm.close_session(session_id)
            del arm
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    shared_rows = [row for row in arms["djinn"]["rows"] if not row.get("oom")]
    bind_n = None
    for row in arms["clone"]["rows"]:
        n = int(row["N"])
        unshared = int(row["unshared_formula_bytes"])
        shared_match = next((item for item in shared_rows if item["N"] == n), None)
        shared_ok = (
            shared_match is not None
            and int(shared_match["shared_formula_bytes"]) <= BUDGET_BYTES
        )
        if unshared > BUDGET_BYTES and shared_ok:
            bind_n = n
            break
    if bind_n is None:
        decision = "DEFER_NO_BIND"
    else:
        decision = "BIND"
    return {
        "schema": "djinn.tensor-process-b4-adabn/v1",
        "phase": 1,
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "program": "wide_resnet101_2",
        "seed": SEED,
        "budget_bytes": BUDGET_BYTES,
        "grid": list(CAPACITY_NS),
        "arms": arms,
        "bind_n": bind_n,
        "decision": decision,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("0", "1", "all"), default="0")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    phases = ("0", "1") if args.phase == "all" else (args.phase,)
    for phase in phases:
        if phase == "0":
            payload = phase0(device)
            path = args.artifact_dir / "phase0_isolation.json"
        else:
            payload = phase1(device)
            path = args.artifact_dir / "phase1_capacity.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps({
            "phase": payload["phase"],
            "decision": payload["decision"],
            "path": str(path),
        }), flush=True)
        if payload["decision"] in {
            "STOP_ISOLATION", "DEFER_NOT_CONSEQUENTIAL", "DEFER_NO_BIND",
        } and phase == "0":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
