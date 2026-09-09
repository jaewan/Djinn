"""Contribution-grade substitute residue campaigns.

EI-cert: capsule D/R + request_id replay.
EI-trainable: D = requires_grad only; BN stays on shared Text; replay on.

Not a paper result. Protocol:
`experiments/asplos_tensor_process_contribution_residue_protocol_v1.md`.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from djinn.server.compiler_selective_capsule import _storage_token
from experiments.tp.capacity_crash import (
    _native_k_state,
    _states_close,
    build_program,
    crash_goodput,
    djinn_adopt,
    djinn_execute,
    make_runtime,
)
from experiments.tp.equal_information_explicit import ExplicitTensorProcessArm
from djinn.server.tensor_process_runtime import TensorProcessRuntime


def bn_names(names: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        name for name in names
        if name.endswith("running_mean")
        or name.endswith("running_var")
        or name.endswith("num_batches_tracked")
    )


def _cpu_clone(state: Mapping[str, torch.Tensor], names: tuple[str, ...]) -> dict[str, torch.Tensor]:
    return {
        name: state[name].detach().to("cpu").contiguous().clone()
        for name in names
        if name in state
    }


def _tokens(state: Mapping[str, torch.Tensor], names: tuple[str, ...]) -> dict[str, int]:
    return {
        name: _storage_token(state[name])
        for name in names
        if name in state
    }


def _djinn_live(runtime: TensorProcessRuntime, session_id: str) -> dict[str, torch.Tensor]:
    binding = runtime._bindings[session_id]
    graph = runtime.graph._graph(binding.graph_id, session_id)
    return dict(graph.live_tensors)


def _true_r_names(r_names: tuple[str, ...], buffer_names: tuple[str, ...]) -> tuple[str, ...]:
    buffers = set(buffer_names)
    return tuple(name for name in r_names if name not in buffers)


def _ack_loss_ei(
    *,
    program: str,
    device: torch.device,
    seed: int,
    intended_steps: int,
    ack_loss_rate: float,
    retry_mask: list[bool],
    enable_replay: bool,
    writable_policy: str,
) -> dict[str, Any]:
    module, inputs, target = build_program(program, device, seed)
    arm = ExplicitTensorProcessArm(
        device=device,
        share_text=True,
        enable_replay=enable_replay,
        writable_policy=writable_policy,
    )
    deployed = arm.deploy_module(copy.deepcopy(module), (inputs,), target)
    arm.adopt("ackloss")
    t0 = time.perf_counter()
    replays = 0
    for step, retry in enumerate(retry_mask):
        request_id = f"step-{step}"
        first = arm.execute(
            "ackloss", (inputs,), target, request_id=request_id,
        )
        assert first.get("replayed") is False
        if retry:
            second = arm.execute(
                "ackloss", (inputs,), target, request_id=request_id,
            )
            if enable_replay:
                assert second.get("replayed") is True
                replays += 1
    wall = time.perf_counter() - t0
    versions = arm._sessions["ackloss"].versions
    version_sum = int(sum(versions.values()) / max(len(versions), 1))
    native = _native_k_state(module, inputs, target, intended_steps, tuple(arm._d_names))
    match = _states_close(
        {
            name: arm.live_state("ackloss")[name].detach().to("cpu").contiguous().clone()
            for name in arm._d_names
        },
        native,
    )
    extra = version_sum - intended_steps
    return {
        "writable_policy": writable_policy,
        "enable_replay": enable_replay,
        "d_names": list(deployed["d_names"]),
        "wall_s": wall,
        "replays": replays,
        "committed_version_per_name": version_sum,
        "matches_native_K": match,
        "extra_applies": extra,
        "correct_commits_per_s": (
            intended_steps / wall if match and wall > 0 else 0.0
        ),
    }


def replay_tie_campaign(
    *,
    program: str,
    device: torch.device,
    seed: int,
    intended_steps: int,
    ack_loss_rate: float,
) -> dict[str, Any]:
    rng = random.Random(seed)
    retry_mask = [rng.random() < ack_loss_rate for _ in range(intended_steps)]
    djinn = crash_goodput(
        program=program,
        device=device,
        seed=seed,
        intended_steps=intended_steps,
        ack_loss_rate=ack_loss_rate,
    )
    ei_cert = _ack_loss_ei(
        program=program,
        device=device,
        seed=seed,
        intended_steps=intended_steps,
        ack_loss_rate=ack_loss_rate,
        retry_mask=retry_mask,
        enable_replay=True,
        writable_policy="certificate",
    )
    if not djinn["djinn"]["matches_native_K"] or djinn["djinn"]["extra_applies"] != 0:
        decision = "STOP"
    elif not ei_cert["matches_native_K"] or ei_cert["extra_applies"] != 0:
        decision = "STOP_EI_CERT_REPLAY"
    else:
        decision = "REPLAY_TIE"
    return {
        "schema": "djinn.tensor-process-contribution-residue/v1",
        "campaign": "replay_tie",
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "program": program,
        "seed": seed,
        "intended_steps": intended_steps,
        "ack_loss_rate": ack_loss_rate,
        "retries": int(sum(retry_mask)),
        "djinn": djinn["djinn"],
        "ei_cert": ei_cert,
        "decision": decision,
    }


def _isolation_ei(
    *,
    program: str,
    device: torch.device,
    seed: int,
    writable_policy: str,
) -> dict[str, Any]:
    module, inputs, target = build_program(program, device, seed)
    arm = ExplicitTensorProcessArm(
        device=device,
        share_text=True,
        enable_replay=True,
        writable_policy=writable_policy,
    )
    deployed = arm.deploy_module(copy.deepcopy(module), (inputs,), target)
    arm.adopt("A")
    arm.adopt("B")
    buffers = bn_names(list(arm._r_names) + list(arm._d_names))
    true_r = _true_r_names(arm._r_names, buffers)
    before = _cpu_clone(arm.live_state("B"), buffers)
    before_r = _cpu_clone(arm.live_state("B"), true_r)
    tokens_a = _tokens(arm.live_state("A"), buffers)
    tokens_b = _tokens(arm.live_state("B"), buffers)
    arm.execute("A", (inputs,), target, request_id="iso-a")
    after = _cpu_clone(arm.live_state("B"), buffers)
    after_r = _cpu_clone(arm.live_state("B"), true_r)
    unchanged = _states_close(after, before) if before else True
    r_unchanged = _states_close(after_r, before_r) if before_r else True
    return {
        "writable_policy": writable_policy,
        "d_names": list(deployed["d_names"]),
        "bn_names": list(buffers),
        "b_bn_unchanged": unchanged,
        "a_text_r_unchanged": r_unchanged,
        "bn_tokens_shared_across_sessions": tokens_a == tokens_b and bool(tokens_a),
        "unique_text_tokens": arm.physical_inventory()["unique_text_tokens"],
    }


def _isolation_djinn(
    *,
    program: str,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    runtime, sessions = make_runtime(device)
    try:
        module, inputs, target = build_program(program, device, seed)
        deployed = runtime.deploy_module(copy.deepcopy(module), (inputs,), target)
        adopted_a = djinn_adopt(
            runtime, sessions, session_id="A", deployed=deployed,
        )
        djinn_adopt(runtime, sessions, session_id="B", deployed=deployed)
        live_b = _djinn_live(runtime, "B")
        buffers = bn_names(live_b)
        program_obj = runtime._programs[deployed["certificate_identity_digest"]]
        true_r = tuple(program_obj.capsule._r_names)
        before = _cpu_clone(live_b, buffers)
        before_r = _cpu_clone(live_b, true_r)
        tokens_a = _tokens(_djinn_live(runtime, "A"), buffers)
        tokens_b = _tokens(live_b, buffers)
        djinn_execute(
            runtime, session_id="A", deployed=deployed, adopted=adopted_a,
            versions=adopted_a["logical_data_versions"],
            request_id="iso-a", inputs=(inputs,), target=target,
        )
        after_live = _djinn_live(runtime, "B")
        after = _cpu_clone(after_live, buffers)
        after_r = _cpu_clone(after_live, true_r)
        inventory = runtime.physical_inventory()
        return {
            "b_bn_unchanged": _states_close(after, before),
            "a_text_r_unchanged": _states_close(after_r, before_r),
            "bn_tokens_shared_across_sessions": tokens_a == tokens_b and bool(tokens_a),
            "unique_text_tokens": inventory["unique_text_tokens"],
            "d_names": list(program_obj.capsule._d_names),
            "bn_names": list(buffers),
        }
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def isolation_campaign(
    *,
    program: str,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    djinn = _isolation_djinn(program=program, device=device, seed=seed)
    ei_cert = _isolation_ei(
        program=program, device=device, seed=seed, writable_policy="certificate",
    )
    ei_trainable = _isolation_ei(
        program=program, device=device, seed=seed, writable_policy="trainable",
    )
    if not djinn["b_bn_unchanged"] or not ei_cert["b_bn_unchanged"]:
        decision = "STOP_ISOLATION"
    elif (
        ei_trainable["b_bn_unchanged"]
        or not ei_trainable["bn_tokens_shared_across_sessions"]
    ):
        decision = "RESIDUE_ABSENT"
    elif (
        not djinn["bn_tokens_shared_across_sessions"]
        and not ei_cert["bn_tokens_shared_across_sessions"]
        and djinn["a_text_r_unchanged"]
        and ei_cert["a_text_r_unchanged"]
        and ei_trainable["a_text_r_unchanged"]
        and not ei_trainable["b_bn_unchanged"]
    ):
        decision = "RESIDUE_PRESENT"
    else:
        decision = "INDETERMINATE"
    return {
        "schema": "djinn.tensor-process-contribution-residue/v1",
        "campaign": "bn_isolation",
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "program": program,
        "seed": seed,
        "djinn": djinn,
        "ei_cert": ei_cert,
        "ei_trainable": ei_trainable,
        "decision": decision,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", choices=("replay-tie", "isolation", "both"))
    parser.add_argument("--program", choices=("tiny", "resnet18"), default="tiny")
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--intended-steps", type=int, default=0)
    parser.add_argument("--ack-loss-rate", type=float, default=0.5)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    artifact = args.artifact_dir
    artifact.mkdir(parents=True, exist_ok=True)
    intended = args.intended_steps or (32 if args.program == "tiny" else 8)
    if args.campaign in ("replay-tie", "both"):
        payload = replay_tie_campaign(
            program=args.program,
            device=device,
            seed=args.seed,
            intended_steps=intended,
            ack_loss_rate=args.ack_loss_rate,
        )
        (artifact / "replay_tie.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8",
        )
        print(json.dumps({"campaign": "replay_tie", "decision": payload["decision"]}))
    if args.campaign in ("isolation", "both"):
        payload = isolation_campaign(
            program=args.program, device=device, seed=args.seed,
        )
        (artifact / "isolation.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8",
        )
        print(json.dumps({"campaign": "bn_isolation", "decision": payload["decision"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
