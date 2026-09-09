"""EI-all-buffers closeout on the B4 AdaBN WRN fixture.

Protocol: experiments/asplos_tensor_process_ei_all_buffers_protocol_v1.md
Not a paper result. LOCAL_LOOPBACK. Not two-host. Not a model hunt.
functional_call is omitted: same D policy as named_buffers ∪ requires_grad.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.tp.b4_adabn_campaign import (
    SEED,
    _cuda_mem,
    _ei_arm,
    _is_oom,
    _phase0_djinn,
    _phase0_ei,
    build_wrn,
    djinn_adopt,
    djinn_execute,
    make_runtime,
    session_batch,
)
from experiments.tp.equal_information_explicit import ExplicitTensorProcessArm

CAPACITY_NS = (1, 8, 16)
ISOLATION_STEPS = 4


def _d_names_from_module(module: torch.nn.Module) -> set[str]:
    trainable = {
        name for name, tensor in module.named_parameters() if tensor.requires_grad
    }
    buffers = {name for name, _tensor in module.named_buffers()}
    return trainable | buffers


def census(device: torch.device) -> dict[str, Any]:
    seed_module, target = build_wrn(device)
    example = session_batch(device, "A", 0)
    policy_names = sorted(_d_names_from_module(seed_module))

    runtime, sessions = make_runtime(device)
    try:
        deployed = runtime.deploy_module(copy.deepcopy(seed_module), (example,), target)
        digest = deployed["certificate_identity_digest"]
        capsule = runtime._programs[digest].capsule
        djinn_d = sorted(capsule._d_names)
        djinn_r = sorted(capsule._r_names)
        djinn_bytes = {
            "R_bytes": int(deployed["r_bytes"]),
            "D_bytes": int(deployed["d_bytes"]),
        }
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    arm = _ei_arm(device=device, share_text=True, policy="all_buffers")
    info = arm.deploy_module(copy.deepcopy(seed_module), (example,), target)
    all_buffers = {
        "d_names": list(arm._d_names),
        "r_names": list(arm._r_names),
        "R_bytes": int(info["R_bytes"]),
        "D_bytes": int(info["D_bytes"]),
        "certificate_digest": info["certificate_identity_digest"],
        "digest_is_policy_label": info["certificate_identity_digest"] == "all-buffers-policy",
        "writable_policy": info["writable_policy"],
    }
    del arm
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    d_equal = set(djinn_d) == set(all_buffers["d_names"]) == set(policy_names)
    return {
        "schema": "djinn.tensor-process-ei-all-buffers/v1",
        "phase": "census",
        "program": "wide_resnet101_2",
        "seed": SEED,
        "n_policy_d_names": len(policy_names),
        "n_djinn_d_names": len(djinn_d),
        "n_all_buffers_d_names": len(all_buffers["d_names"]),
        "d_names_equal": d_equal,
        "d_only_djinn": sorted(set(djinn_d) - set(all_buffers["d_names"]))[:12],
        "d_only_all_buffers": sorted(set(all_buffers["d_names"]) - set(djinn_d))[:12],
        "D_bytes_delta": int(all_buffers["D_bytes"]) - int(djinn_bytes["D_bytes"]),
        "R_bytes_delta": int(all_buffers["R_bytes"]) - int(djinn_bytes["R_bytes"]),
        "djinn": {**djinn_bytes, "n_d_names": len(djinn_d), "n_r_names": len(djinn_r)},
        "all_buffers": all_buffers,
        "all_buffers_digest_is_policy_label": all_buffers["digest_is_policy_label"],
        "functional_call": "omitted",
    }


def isolation(device: torch.device) -> dict[str, Any]:
    seed_module, target = build_wrn(device)
    batches_a = [session_batch(device, "A", step) for step in range(ISOLATION_STEPS)]
    batches_b = [session_batch(device, "B", step) for step in range(ISOLATION_STEPS)]
    djinn = _phase0_djinn(
        seed_module=seed_module, target=target,
        batches_a=batches_a, batches_b=batches_b, device=device,
    )
    ei_all = _phase0_ei(
        seed_module=seed_module, target=target,
        batches_a=batches_a, batches_b=batches_b,
        policy="all_buffers", device=device,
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
    all_ok = (
        ei_all["bytes_match_isolated_B"]
        and not ei_all["bn_tokens_identical"]
        and ei_all["num_batches_tracked_live"] == ISOLATION_STEPS
    )
    trainable_gap = (
        not ei_trainable["bytes_match_isolated_B"]
        and ei_trainable["bn_tokens_identical"]
        and ei_trainable["num_batches_tracked_live"]
        != ei_trainable["num_batches_tracked_isolated"]
    )
    return {
        "schema": "djinn.tensor-process-ei-all-buffers/v1",
        "phase": 0,
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "program": "wide_resnet101_2",
        "seed": SEED,
        "isolation_steps": ISOLATION_STEPS,
        "djinn": djinn,
        "ei_all_buffers": ei_all,
        "ei_trainable": ei_trainable,
        "djinn_ok": djinn_ok,
        "all_buffers_ok": all_ok,
        "trainable_gap": trainable_gap,
    }


def _snapshot(inventory: dict[str, Any], device: torch.device, n: int) -> dict[str, Any]:
    mem = _cuda_mem(device)
    r_bytes = int(inventory["R_bytes"])
    d_bytes = int(inventory["D_bytes"])
    return {
        "N": n,
        "N_sessions": inventory.get("N_sessions", n),
        "unique_text_tokens": inventory["unique_text_tokens"],
        "physical_state_bytes": inventory["physical_state_bytes"],
        "expected_steady_bytes": inventory.get("expected_steady_bytes"),
        "R_bytes": r_bytes,
        "D_bytes": d_bytes,
        "shared_formula_bytes": r_bytes + 2 * n * d_bytes,
        "cuda_allocated": mem["allocated"],
        "cuda_reserved": mem["reserved"],
        "oom": False,
    }


def _run_shared_capacity(
    *,
    name: str,
    device: torch.device,
    adopt_one: Callable[[int], None],
    inventory: Callable[[], dict[str, Any]],
    execute_pair: Callable[[int], None],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    adopted = 0
    stopped = "completed"
    for n in CAPACITY_NS:
        try:
            while adopted < n:
                adopt_one(adopted)
                adopted += 1
            if n >= 8:
                execute_pair(n)
            row = _snapshot(inventory(), device, n)
            rows.append(row)
            print(json.dumps({
                "arm": name, "ok": True, "N": n,
                "physical_state_bytes": row["physical_state_bytes"],
                "shared_formula_bytes": row["shared_formula_bytes"],
                "D_bytes": row["D_bytes"],
                "cuda_allocated": row["cuda_allocated"],
            }), flush=True)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            row = _snapshot(inventory(), device, n)
            row["oom"] = True
            row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            stopped = "oom"
            print(json.dumps({"arm": name, "oom": True, "N": n, "error": str(exc)}), flush=True)
            break
    return {"arm": name, "stopped": stopped, "rows": rows}


def capacity(device: torch.device) -> dict[str, Any]:
    seed_module, target = build_wrn(device)
    example = session_batch(device, "A", 0)
    arms: dict[str, Any] = {}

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
            ack = djinn_execute(
                runtime, session_id="cap-0", deployed=deployed, adopted=adopted[0],
                versions=versions[0], request_id=f"ab-shadow-0-n{n}",
                inputs=(session_batch(device, "A", 0),), target=target,
            )
            versions[0] = dict(ack["logical_data_versions"])
            ack = djinn_execute(
                runtime, session_id="cap-1", deployed=deployed, adopted=adopted[1],
                versions=versions[1], request_id=f"ab-shadow-1-n{n}",
                inputs=(session_batch(device, "B", 0),), target=target,
            )
            versions[1] = dict(ack["logical_data_versions"])

        arms["djinn"] = _run_shared_capacity(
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

    arm = _ei_arm(device=device, share_text=True, policy="all_buffers")
    arm.deploy_module(copy.deepcopy(seed_module), (example,), target)

    def adopt_ei(index: int, ei_arm: ExplicitTensorProcessArm = arm) -> None:
        ei_arm.adopt(f"cap-{index}")

    def exec_pair_ei(n: int, ei_arm: ExplicitTensorProcessArm = arm) -> None:
        if "cap-0" not in ei_arm._sessions or "cap-1" not in ei_arm._sessions:
            return
        ei_arm.execute(
            "cap-0", (session_batch(device, "A", 0),), target,
            request_id=f"ab-shadow-0-n{n}",
        )
        ei_arm.execute(
            "cap-1", (session_batch(device, "B", 0),), target,
            request_id=f"ab-shadow-1-n{n}",
        )

    try:
        arms["ei_all_buffers"] = _run_shared_capacity(
            name="ei_all_buffers",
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

    djinn_rows = {int(row["N"]): row for row in arms["djinn"]["rows"]}
    ei_rows = {int(row["N"]): row for row in arms["ei_all_buffers"]["rows"]}
    slope: list[dict[str, Any]] = []
    for n in CAPACITY_NS:
        left = djinn_rows.get(n)
        right = ei_rows.get(n)
        if left is None or right is None:
            continue
        slope.append({
            "N": n,
            "djinn_physical_state_bytes": left["physical_state_bytes"],
            "all_buffers_physical_state_bytes": right["physical_state_bytes"],
            "D_bytes_equal": int(left["D_bytes"]) == int(right["D_bytes"]),
            "shared_formula_equal": (
                int(left["shared_formula_bytes"]) == int(right["shared_formula_bytes"])
            ),
            "oom": bool(left.get("oom") or right.get("oom")),
        })
    return {
        "schema": "djinn.tensor-process-ei-all-buffers/v1",
        "phase": 1,
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "program": "wide_resnet101_2",
        "seed": SEED,
        "grid": list(CAPACITY_NS),
        "arms": arms,
        "slope": slope,
        "clone_contrast_run": False,
    }


def decide(census_payload: dict[str, Any], iso: dict[str, Any], cap: dict[str, Any]) -> str:
    if not iso["djinn_ok"] or not iso["all_buffers_ok"]:
        return "STOP_ISOLATION"
    if not iso["trainable_gap"]:
        return "EI_TRAINABLE_SAFE"
    if (
        not census_payload["d_names_equal"]
        or int(census_payload["D_bytes_delta"]) != 0
        or int(census_payload["R_bytes_delta"]) != 0
    ):
        return "ALL_BUFFERS_D_DELTA"
    if not all(
        row["D_bytes_equal"] and row["shared_formula_equal"] and not row["oom"]
        for row in cap["slope"]
    ):
        return "ALL_BUFFERS_D_DELTA"
    return "ALL_BUFFERS_TIE"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    census_payload = census(device)
    (args.artifact_dir / "census.json").write_text(
        json.dumps(census_payload, indent=2), encoding="utf-8",
    )
    print(json.dumps({
        "phase": "census",
        "d_names_equal": census_payload["d_names_equal"],
        "D_bytes_delta": census_payload["D_bytes_delta"],
        "R_bytes_delta": census_payload["R_bytes_delta"],
    }), flush=True)

    iso = isolation(device)
    (args.artifact_dir / "isolation.json").write_text(
        json.dumps(iso, indent=2), encoding="utf-8",
    )
    print(json.dumps({
        "phase": 0,
        "djinn_ok": iso["djinn_ok"],
        "all_buffers_ok": iso["all_buffers_ok"],
        "trainable_gap": iso["trainable_gap"],
    }), flush=True)

    cap = capacity(device)
    (args.artifact_dir / "capacity.json").write_text(
        json.dumps(cap, indent=2), encoding="utf-8",
    )
    print(json.dumps({"phase": 1, "slope": cap["slope"]}), flush=True)

    decision = decide(census_payload, iso, cap)
    summary = {
        "schema": "djinn.tensor-process-ei-all-buffers/v1",
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "decision": decision,
        "functional_call": "omitted",
        "two_host": False,
    }
    (args.artifact_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )
    print(json.dumps({"decision": decision}), flush=True)
    return 0 if decision in {"ALL_BUFFERS_TIE", "ALL_BUFFERS_D_DELTA"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
