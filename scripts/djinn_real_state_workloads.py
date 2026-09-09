#!/usr/bin/env python3
"""Run immutable matched-arm trials for the frozen real-state protocol.

The default is a reduced diagnostic smoke, never a paper result. Frozen profiles
select the prospectively frozen sizes, seeds, five paired blocks, and 250 ms
IO_WAIT boundaries. Each remote trial receives a fresh Djinn worker process and
separate endpoint traffic ledgers.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, suppress
from dataclasses import dataclass
import json
import importlib.util
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Callable
import uuid

import torch

from djinn.core.state_transition import state_transition_digest
from djinn.evaluation.real_state_protocol import (
    ARMS,
    BLOCK_SEEDS,
    FROZEN_CONFIGS,
    SMOKE_CONFIGS,
    V3_FROZEN_CONFIGS,
    V5_ARMS,
    MATCHED_ACTOR_ARMS,
    SENSITIVITY_BATCH_SIZES,
    SENSITIVITY_RELEASE_INTERVAL_MS,
    WORKLOADS,
    WORKLOAD_SEED,
    V2_ARMS,
    analyze_v2_paired,
    analyze_v5_paired,
    analyze_sensitivity_paired,
    analyze_matched_actor_paired,
    canonical_tensor_map_receipt,
    classify_campaign,
    classify_v2_campaign,
    classify_v5_campaign,
    classify_sensitivity_campaign,
    classify_matched_actor_campaign,
    deterministic_arm_order,
    deterministic_v2_arm_order,
    deterministic_v5_arm_order,
    deterministic_sensitivity_order,
    deterministic_matched_actor_order,
    initial_transition_digest,
    sensitivity_batch_segments,
    tensor_maps_equal,
    transition_chain_link,
    wait_for_release_ns,
)
from djinn.evaluation.state_program_workloads import state_program_spec
from djinn.server.persistent_state_store import PersistentStateStore


REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_PROGRAM_BATCH_ARMS = {
    "djinn_state_program_batch",
    "djinn_state_program_batch_park",
}
NETWORK_ACTOR_ARMS = {"matched_network_actor_batch"}
STATE_PROGRAM_ARMS = {
    "djinn_state_program",
    "djinn_state_program_park",
    *STATE_PROGRAM_BATCH_ARMS,
}


def _is_frozen(profile: str) -> bool:
    return profile in {
        "frozen", "v2_frozen", "v3_frozen", "v4_frozen", "v5_frozen",
        "sensitivity_frozen", "actor_frozen",
    }


def _is_sensitivity(profile: str) -> bool:
    return profile in {
        "sensitivity_smoke", "sensitivity_gate", "sensitivity_frozen"
    }


def _is_matched_actor(profile: str) -> bool:
    return profile in {"actor_smoke", "actor_gate", "actor_frozen"}


def _is_v2(profile: str) -> bool:
    return profile in {
        "v2_smoke",
        "v2_frozen",
        "v3_smoke",
        "v3_frozen",
        "v4_smoke",
        "v4_frozen",
        "v4_gate",
        "v5_smoke",
        "v5_frozen",
        "v5_gate",
    }


def _config_for(profile: str, workload: str) -> dict[str, int]:
    if profile in {
        "v3_frozen", "v4_frozen", "v4_gate", "v5_frozen", "v5_gate",
        "sensitivity_gate", "sensitivity_frozen", "actor_gate", "actor_frozen",
    }:
        return V3_FROZEN_CONFIGS[workload]
    if _is_frozen(profile):
        return FROZEN_CONFIGS[workload]
    return SMOKE_CONFIGS[workload]


@dataclass
class PreparedWorkload:
    name: str
    config: dict[str, int]
    initial: dict[str, torch.Tensor]
    constants: dict[str, torch.Tensor]
    step_inputs: list[dict[str, torch.Tensor]]
    transition: Callable[[dict[str, torch.Tensor], dict[str, torch.Tensor]], dict[str, torch.Tensor]]


def _configure_numeric_contract() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def _prepare(workload: str, config: dict[str, int], device: torch.device) -> PreparedWorkload:
    generator = torch.Generator().manual_seed(WORKLOAD_SEED)
    if workload == "gru":
        batch = config["batch"]
        input_width = config["input_width"]
        hidden_width = config["hidden_width"]
        inputs = torch.randn(
            config["steps"], batch, input_width, generator=generator
        ).to(device)
        constants = {
            "weight_ih": torch.randn(
                3 * hidden_width, input_width, generator=generator
            ).to(device),
            "weight_hh": torch.randn(
                3 * hidden_width, hidden_width, generator=generator
            ).to(device),
            "bias_ih": torch.randn(3 * hidden_width, generator=generator).to(device),
            "bias_hh": torch.randn(3 * hidden_width, generator=generator).to(device),
        }

        def transition(state, step_input):
            return {
                "hidden": torch._VF.gru_cell(
                    step_input["input"],
                    state["hidden"],
                    constants["weight_ih"],
                    constants["weight_hh"],
                    constants["bias_ih"],
                    constants["bias_hh"],
                )
            }

        return PreparedWorkload(
            workload,
            config,
            {"hidden": torch.zeros(batch, hidden_width, device=device)},
            constants,
            [{"input": value} for value in inputs],
            transition,
        )

    if workload == "kalman":
        tracks = config["tracks"]
        measurements = torch.randn(
            config["steps"], tracks, 2, generator=generator
        ).to(device)
        dt = 0.1
        constants = {
            "transition_matrix": torch.tensor(
                [
                    [1.0, 0.0, dt, 0.0],
                    [0.0, 1.0, 0.0, dt],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                device=device,
            ),
            "observation": torch.tensor(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                device=device,
            ),
            "process_noise": torch.eye(4, device=device) * 0.01,
            "measurement_noise": torch.eye(2, device=device) * 0.05,
            "identity": torch.eye(4, device=device).expand(tracks, 4, 4),
        }

        def transition(state, step_input):
            matrix = constants["transition_matrix"]
            observation = constants["observation"]
            predicted_state = state["state"] @ matrix.T
            predicted_covariance = (
                matrix @ state["covariance"] @ matrix.T
                + constants["process_noise"]
            )
            innovation = step_input["measurement"] - predicted_state @ observation.T
            innovation_covariance = (
                observation @ predicted_covariance @ observation.T
                + constants["measurement_noise"]
            )
            gain = predicted_covariance @ observation.T @ torch.linalg.inv(
                innovation_covariance
            )
            return {
                "state": predicted_state
                + (gain @ innovation.unsqueeze(-1)).squeeze(-1),
                "covariance": (
                    constants["identity"] - gain @ observation
                )
                @ predicted_covariance,
            }

        return PreparedWorkload(
            workload,
            config,
            {
                "state": torch.zeros(tracks, 4, device=device),
                "covariance": torch.eye(4, device=device)
                .expand(tracks, 4, 4)
                .clone(),
            },
            constants,
            [{"measurement": value} for value in measurements],
            transition,
        )

    if workload == "conjugate_gradient":
        width = config["width"]
        rank = config["rank"]
        diagonal = (torch.rand(width, generator=generator) + 1.0).to(device)
        low_rank = (
            torch.randn(width, rank, generator=generator) / width**0.5
        ).to(device)
        target = torch.randn(width, generator=generator).to(device)
        constants = {"diagonal": diagonal, "low_rank": low_rank, "target": target}

        def matrix_vector(value):
            return diagonal * value + low_rank @ (low_rank.T @ value)

        initial_x = torch.zeros(width, device=device)
        residual = target - matrix_vector(initial_x)

        def transition(state, _step_input):
            product = matrix_vector(state["direction"])
            alpha = state["residual_norm"] / torch.dot(state["direction"], product)
            next_x = state["x"] + alpha * state["direction"]
            next_residual = state["residual"] - alpha * product
            next_norm = torch.dot(next_residual, next_residual)
            beta = next_norm / state["residual_norm"]
            return {
                "x": next_x,
                "residual": next_residual,
                "direction": next_residual + beta * state["direction"],
                "residual_norm": next_norm,
            }

        return PreparedWorkload(
            workload,
            config,
            {
                "x": initial_x,
                "residual": residual,
                "direction": residual.clone(),
                "residual_norm": torch.dot(residual, residual),
            },
            constants,
            [
                {"iteration": torch.tensor(step, dtype=torch.int64, device=device)}
                for step in range(config["steps"])
            ],
            transition,
        )
    raise ValueError(f"unknown workload: {workload}")


def _initial_chain(prepared: PreparedWorkload) -> str:
    return initial_transition_digest(
        prepared.name,
        config=prepared.config,
        constants=prepared.constants,
    )


def _run_reference(prepared: PreparedWorkload) -> tuple[dict[str, torch.Tensor], list[str]]:
    state = {name: value.clone() for name, value in prepared.initial.items()}
    chain = _initial_chain(prepared)
    links = []
    with torch.inference_mode():
        for step, step_input in enumerate(prepared.step_inputs):
            state = prepared.transition(state, step_input)
            chain = transition_chain_link(
                step=step, prior_digest=chain, inputs=step_input, state=state
            )
            links.append(chain)
    if prepared.initial[next(iter(prepared.initial))].is_cuda:
        torch.cuda.synchronize(prepared.initial[next(iter(prepared.initial))].device)
    return {name: value.cpu() for name, value in state.items()}, links


def _write_reference(
    path: Path,
    tensors: dict[str, torch.Tensor],
    transition_chain: list[str],
    initial: dict[str, torch.Tensor],
) -> None:
    from djinn.core.secure_serializer import SecureSerializer

    path.write_bytes(
        SecureSerializer.serialize_response(
            {
                "tensors": tensors,
                "transition_chain": transition_chain,
                "initial": {
                    name: value.detach().cpu() for name, value in initial.items()
                },
            }
        )
    )


def _read_reference(
    path: Path,
) -> tuple[dict[str, torch.Tensor], list[str], dict[str, torch.Tensor]]:
    from djinn.core.secure_serializer import SecureSerializer

    decoded = SecureSerializer.deserialize_response(path.read_bytes())
    tensors = decoded.get("tensors")
    transition_chain = decoded.get("transition_chain")
    initial = decoded.get("initial")
    if not isinstance(tensors, dict) or not tensors or not all(
        torch.is_tensor(value) for value in tensors.values()
    ):
        raise ValueError("reference artifact has invalid tensors")
    if not isinstance(transition_chain, list) or not transition_chain or not all(
        isinstance(value, str) and len(value) == 64 for value in transition_chain
    ):
        raise ValueError("reference artifact has invalid transition chain")
    if not isinstance(initial, dict) or not initial or not all(
        torch.is_tensor(value) for value in initial.values()
    ):
        raise ValueError("reference artifact has invalid canonical initial state")
    return tensors, transition_chain, initial


def run_reference(args: argparse.Namespace) -> int:
    _configure_numeric_contract()
    if not torch.cuda.is_available():
        raise RuntimeError("reference generation requires CUDA")
    config = _config_for(args.profile, args.workload)
    prepared = _prepare(args.workload, dict(config), torch.device("cuda:0"))
    tensors, transition_chain = _run_reference(prepared)
    _write_reference(Path(args.output), tensors, transition_chain, prepared.initial)
    return 0


def _quarter_boundaries(steps: int) -> set[int]:
    return {steps // 4 - 1, steps // 2 - 1, (3 * steps) // 4 - 1}


def _run_local_or_actor(
    prepared: PreparedWorkload,
    *,
    arm: str,
    idle_seconds: float,
) -> dict[str, Any]:
    device = prepared.initial[next(iter(prepared.initial))].device
    latencies = []
    chain = _initial_chain(prepared)
    links = []
    boundaries = _quarter_boundaries(len(prepared.step_inputs))
    start_ns = time.perf_counter_ns()
    if arm == "local_resident":
        state = {name: value.clone() for name, value in prepared.initial.items()}
        with torch.inference_mode():
            for step, step_input in enumerate(prepared.step_inputs):
                transition_start = time.perf_counter_ns()
                state = prepared.transition(state, step_input)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                latencies.append(time.perf_counter_ns() - transition_start)
                chain = transition_chain_link(
                    step=step, prior_digest=chain, inputs=step_input, state=state
                )
                links.append(chain)
                if step in boundaries:
                    time.sleep(idle_seconds)
        versions = {name: len(prepared.step_inputs) for name in state}
        cleanup = True
    else:
        store = PersistentStateStore(device=device, session_manager=None)
        session_id = "server-local-actor"
        entries = {
            name: store.persist(
                state_id=name, session_id=session_id, tensor=value
            )
            for name, value in prepared.initial.items()
        }
        with torch.inference_mode():
            for step, step_input in enumerate(prepared.step_inputs):
                transition_start = time.perf_counter_ns()
                with ExitStack() as borrows:
                    state = {
                        name: borrows.enter_context(
                            store.borrow_for_execution(
                                state_id=name, session_id=session_id
                            )
                        )
                        for name in sorted(entries)
                    }
                    replacements = prepared.transition(state, step_input)
                expected_versions = {
                    name: entries[name].version for name in entries
                }
                transition_id = f"{prepared.name}-{step}"
                receipt = store.compare_and_swap_many(
                    session_id=session_id,
                    updates={
                        name: (entries[name].version, replacements[name])
                        for name in entries
                    },
                    transition_id=transition_id,
                    transition_digest=state_transition_digest(
                        session_id=session_id,
                        transition_id=transition_id,
                        expected_versions=expected_versions,
                        tensors=replacements,
                    ),
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                latencies.append(time.perf_counter_ns() - transition_start)
                chain = transition_chain_link(
                    step=step,
                    prior_digest=chain,
                    inputs=step_input,
                    state=replacements,
                )
                links.append(chain)
                if step in boundaries:
                    time.sleep(idle_seconds)
                for name in entries:
                    entries[name].version = receipt["versions"][name]
        state = {}
        versions = {}
        for name in entries:
            state[name], versions[name] = store.read_versioned(
                state_id=name, session_id=session_id
            )
        released = store.release_session(session_id)
        cleanup = released == len(entries) and store.stats()["entries"] == 0
    total_ns = time.perf_counter_ns() - start_ns
    return {
        "tensors": {name: value.cpu() for name, value in state.items()},
        "versions": versions,
        "transition_chain": links,
        "transition_latency_ns": latencies,
        "complete_cycle_ns": total_ns,
        "cleanup_passed": cleanup,
    }


def _run_remote(
    prepared: PreparedWorkload,
    *,
    arm: str,
    idle_seconds: float,
    session_id: str,
) -> dict[str, Any]:
    import djinn

    device = prepared.initial[next(iter(prepared.initial))].device
    boundaries = _quarter_boundaries(len(prepared.step_inputs))
    latencies = []
    chain = _initial_chain(prepared)
    links = []
    checkpoint_generations = 0
    retry_oracle = {"attempted": False, "replayed": False, "collision_typed": False}
    start_ns = time.perf_counter_ns()
    with djinn.session(session_id=session_id, epoch=0):
        handles = {
            name: djinn.persist(value.cpu(), name=f"{prepared.name}-{name}")
            for name, value in prepared.initial.items()
        }
        with torch.inference_mode():
            for step, step_input in enumerate(prepared.step_inputs):
                transition_start = time.perf_counter_ns()
                state = {
                    name: handle.read().to(device)
                    for name, handle in handles.items()
                }
                replacements = prepared.transition(state, step_input)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                expected_versions = {
                    name: handle.version for name, handle in handles.items()
                }
                transition_id = f"{session_id}-{step}"
                djinn.commit_state_transition(
                    {handles[name]: replacements[name] for name in handles},
                    transition_id=transition_id,
                )
                if step == 0:
                    from djinn.backend.runtime.blocking_async_bridge import (
                        run_coroutine_blocking,
                    )
                    from djinn.core.persistent_state import _require_coordinator
                    from djinn.errors import StateTransitionCollisionError

                    coordinator = _require_coordinator()
                    updates = {
                        handles[name].state_id: (
                            expected_versions[name], replacements[name].cpu()
                        )
                        for name in handles
                    }
                    replay = run_coroutine_blocking(
                        coordinator.compare_and_swap_remote_states(
                            session_id=session_id,
                            updates=updates,
                            transition_id=transition_id,
                            epoch=0,
                        )
                    )
                    retry_oracle["attempted"] = True
                    retry_oracle["replayed"] = replay.get("replayed") is True
                    changed = {
                        state_id: (version, tensor.clone())
                        for state_id, (version, tensor) in updates.items()
                    }
                    first_state_id = sorted(changed)[0]
                    version, changed_tensor = changed[first_state_id]
                    changed_tensor.view(-1)[0] += 1
                    changed[first_state_id] = (version, changed_tensor)
                    try:
                        run_coroutine_blocking(
                            coordinator.compare_and_swap_remote_states(
                                session_id=session_id,
                                updates=changed,
                                transition_id=transition_id,
                                epoch=0,
                            )
                        )
                    except StateTransitionCollisionError:
                        retry_oracle["collision_typed"] = True
                latencies.append(time.perf_counter_ns() - transition_start)
                chain = transition_chain_link(
                    step=step,
                    prior_digest=chain,
                    inputs=step_input,
                    state=replacements,
                )
                links.append(chain)
                if step in boundaries:
                    if arm == "djinn_park":
                        djinn.signal_phase("IO_WAIT")
                    elif arm == "client_checkpoint":
                        carried = {
                            name: handle.read() for name, handle in handles.items()
                        }
                        for handle in handles.values():
                            handle.close()
                    time.sleep(idle_seconds)
                    if arm == "djinn_park":
                        djinn.signal_phase("COMPUTE")
                    elif arm == "client_checkpoint":
                        checkpoint_generations += 1
                        handles = {
                            name: djinn.persist(
                                value, name=f"{prepared.name}-{name}-checkpoint"
                            )
                            for name, value in carried.items()
                        }
        tensors = {name: handle.read() for name, handle in handles.items()}
        versions = {name: handle.version for name, handle in handles.items()}
        for handle in handles.values():
            handle.close()
        cleanup = all(handle.is_closed for handle in handles.values())
    return {
        "tensors": tensors,
        "versions": versions,
        "transition_chain": links,
        "transition_latency_ns": latencies,
        "complete_cycle_ns": time.perf_counter_ns() - start_ns,
        "cleanup_passed": cleanup,
        "checkpoint_generations": checkpoint_generations,
        "retry_oracle": retry_oracle,
    }


def _transition_resident_tensors(
    prepared: PreparedWorkload,
) -> tuple[Any, dict[str, torch.Tensor]]:
    """Return exactly the tensors referenced by the frozen transition."""
    spec = state_program_spec(prepared.name)
    resident_names = set(spec.state_inputs.values())
    resident = {
        name: value
        for name, value in {**prepared.initial, **prepared.constants}.items()
        if name in resident_names
    }
    if set(resident) != resident_names:
        raise ValueError("state-program spec references unavailable resident state")
    return spec, resident


def _run_remote_state_program(
    prepared: PreparedWorkload,
    *,
    arm: str,
    idle_seconds: float,
    session_id: str,
) -> dict[str, Any]:
    """Run the transition DAG on worker-resident state from a CPU-only client."""
    import djinn
    from djinn.backend.runtime.blocking_async_bridge import run_coroutine_blocking
    from djinn.core.persistent_state import _require_coordinator
    from djinn.errors import StateTransitionCollisionError

    if prepared.initial[next(iter(prepared.initial))].device.type != "cpu":
        raise ValueError("state-program evidence client must be CPU-only")
    spec, resident = _transition_resident_tensors(prepared)
    resident_names = set(resident)

    evolving = set(spec.state_outputs)
    constant_names = resident_names - evolving
    boundaries = _quarter_boundaries(len(prepared.step_inputs))
    chain = _initial_chain(prepared)
    links: list[str] = []
    latencies: list[int] = []
    server_execute_ns: list[int] = []
    server_resource_receipts: list[dict[str, Any]] = []
    retry_oracle = {"attempted": False, "replayed": False, "collision_typed": False}
    start_ns = time.perf_counter_ns()
    with djinn.session(session_id=session_id, epoch=0):
        handles = {
            name: djinn.persist(value, name=f"{prepared.name}-{name}")
            for name, value in resident.items()
        }
        for step, step_input in enumerate(prepared.step_inputs):
            ordinary = {
                tensor_id: step_input[name]
                for tensor_id, name in spec.ordinary_inputs.items()
            }
            expected_versions = {
                handle.state_id: handle.version for handle in handles.values()
            }
            transition_id = f"{session_id}-{step}"
            transition_start = time.perf_counter_ns()
            receipt = djinn.execute_state_program(
                state_inputs={
                    tensor_id: handles[name]
                    for tensor_id, name in spec.state_inputs.items()
                },
                input_tensors=ordinary,
                operations=spec.operations,
                state_outputs={
                    handles[name]: tensor_id
                    for name, tensor_id in spec.state_outputs.items()
                },
                transition_id=transition_id,
                chain_step=step,
                prior_chain_digest=chain,
                chain_input_names=dict(spec.ordinary_inputs),
                chain_state_names={handles[name]: name for name in spec.state_outputs},
            )
            latencies.append(time.perf_counter_ns() - transition_start)
            server_execute_ns.append(int(receipt["server_execute_ns"]))
            server_resource_receipts.append(dict(receipt["server_resource_receipt"]))
            observed_chain = receipt.get("transition_chain_digest")
            if not isinstance(observed_chain, str):
                raise RuntimeError("worker omitted transition-chain receipt")
            links.append(observed_chain)

            if step == 0:
                coordinator = _require_coordinator()
                low_level = dict(
                    session_id=session_id,
                    epoch=0,
                    transition_id=transition_id,
                    expected_versions=expected_versions,
                    state_inputs={
                        tensor_id: handles[name].state_id
                        for tensor_id, name in spec.state_inputs.items()
                    },
                    input_tensors=ordinary,
                    operations=spec.operations,
                    state_outputs={
                        handles[name].state_id: tensor_id
                        for name, tensor_id in spec.state_outputs.items()
                    },
                    chain_step=step,
                    prior_chain_digest=chain,
                    chain_input_names=dict(spec.ordinary_inputs),
                    chain_state_names={
                        handles[name].state_id: name for name in spec.state_outputs
                    },
                )
                replay = run_coroutine_blocking(
                    coordinator.execute_remote_state_program(**low_level)
                )
                retry_oracle["attempted"] = True
                retry_oracle["replayed"] = replay.get("replayed") is True
                changed = {key: value.clone() for key, value in ordinary.items()}
                first_id = sorted(changed)[0]
                changed_tensor = changed[first_id]
                changed_tensor.view(-1)[0] += 1
                low_level["input_tensors"] = changed
                try:
                    run_coroutine_blocking(
                        coordinator.execute_remote_state_program(**low_level)
                    )
                except StateTransitionCollisionError:
                    retry_oracle["collision_typed"] = True

            chain = observed_chain
            if step in boundaries:
                if arm == "djinn_state_program_park":
                    djinn.signal_phase("IO_WAIT")
                time.sleep(idle_seconds)
                if arm == "djinn_state_program_park":
                    djinn.signal_phase("COMPUTE")

        tensors = {name: handles[name].read() for name in evolving}
        versions = {name: handles[name].version for name in evolving}
        constant_versions = {name: handles[name].version for name in constant_names}
        for handle in handles.values():
            handle.close()
        cleanup = all(handle.is_closed for handle in handles.values())

    resident_tensor_bytes = sum(
        value.numel() * value.element_size() for value in resident.values()
    )
    return {
        "tensors": tensors,
        "versions": versions,
        "constant_versions": constant_versions,
        "transition_chain": links,
        "transition_latency_ns": latencies,
        "server_execute_ns": server_execute_ns,
        "server_resource_receipts": server_resource_receipts,
        "complete_cycle_ns": time.perf_counter_ns() - start_ns,
        "cleanup_passed": cleanup,
        "checkpoint_generations": 0,
        "retry_oracle": retry_oracle,
        "logical_resident_tensor_bytes": resident_tensor_bytes,
        "client_cuda_visible": bool(torch.cuda.is_available()),
    }


def _run_remote_state_program_batch(
    prepared: PreparedWorkload,
    *,
    arm: str,
    idle_seconds: float,
    session_id: str,
    max_batch_steps: int | None = None,
    release_interval_ms: int = 0,
) -> dict[str, Any]:
    """Run replay-safe batches without crossing the real I/O boundaries."""
    import djinn
    from djinn.backend.runtime.blocking_async_bridge import run_coroutine_blocking
    from djinn.core.persistent_state import _require_coordinator
    from djinn.errors import StateTransitionCollisionError

    if prepared.initial[next(iter(prepared.initial))].device.type != "cpu":
        raise ValueError("batched state-program evidence client must be CPU-only")
    spec, resident = _transition_resident_tensors(prepared)
    resident_names = set(resident)
    evolving = set(spec.state_outputs)
    constant_names = resident_names - evolving
    boundaries = _quarter_boundaries(len(prepared.step_inputs))
    if max_batch_steps is None:
        batch_segments = tuple(
            (start, end, start)
            for start, end in zip(
                (0, *sorted(boundary + 1 for boundary in boundaries)),
                sorted({boundary + 1 for boundary in boundaries} | {len(prepared.step_inputs)}),
            )
        )
    else:
        batch_segments = sensitivity_batch_segments(
            len(prepared.step_inputs), max_batch_steps
        )
    release_interval_ns = int(release_interval_ms) * 1_000_000
    chain = _initial_chain(prepared)
    links: list[str] = []
    batch_latencies: list[int] = []
    server_execute_ns: list[int] = []
    server_resource_receipts: list[dict[str, Any]] = []
    retry_oracle = {"attempted": False, "replayed": False, "collision_typed": False}
    first_batch_kwargs = None
    batch_sizes: list[int] = []
    release_wait_requested_ns = 0
    release_wait_observed_ns = 0
    start_ns = time.perf_counter_ns()
    with djinn.session(session_id=session_id, epoch=0):
        handles = {
            name: djinn.persist(value, name=f"{prepared.name}-{name}")
            for name, value in resident.items()
        }
        coordinator = _require_coordinator()
        current_quarter_start = -1
        quarter_release_start_ns = 0
        for start, end, quarter_start in batch_segments:
            if quarter_start != current_quarter_start:
                current_quarter_start = quarter_start
                quarter_release_start_ns = time.monotonic_ns()
            predicted_versions = {
                handle.state_id: handle.version for handle in handles.values()
            }
            steps = []
            for step_index in range(start, end):
                ordinary = {
                    tensor_id: prepared.step_inputs[step_index][name]
                    for tensor_id, name in spec.ordinary_inputs.items()
                }
                steps.append(
                    {
                        "transition_id": f"{session_id}-{step_index}",
                        "expected_versions": dict(predicted_versions),
                        "input_tensors": ordinary,
                        "chain_step": step_index,
                    }
                )
                for name in evolving:
                    predicted_versions[handles[name].state_id] += 1
            batch_kwargs = dict(
                session_id=session_id,
                epoch=0,
                state_inputs={
                    tensor_id: handles[name].state_id
                    for tensor_id, name in spec.state_inputs.items()
                },
                operations=spec.operations,
                state_outputs={
                    handles[name].state_id: tensor_id
                    for name, tensor_id in spec.state_outputs.items()
                },
                steps=steps,
                prior_chain_digest=chain,
                chain_input_names=dict(spec.ordinary_inputs),
                chain_state_names={
                    handles[name].state_id: name for name in spec.state_outputs
                },
            )
            requested_ns, observed_ns = wait_for_release_ns(
                quarter_start_ns=quarter_release_start_ns,
                input_offset=end - 1 - quarter_start,
                release_interval_ns=release_interval_ns,
                clock_ns=time.monotonic_ns,
                sleeper=time.sleep,
            )
            release_wait_requested_ns += requested_ns
            release_wait_observed_ns += observed_ns
            batch_start = time.perf_counter_ns()
            receipt = run_coroutine_blocking(
                coordinator.execute_remote_state_program_batch(**batch_kwargs)
            )
            batch_latencies.append(time.perf_counter_ns() - batch_start)
            batch_sizes.append(end - start)
            step_receipts = receipt.get("receipts", [])
            if len(step_receipts) != end - start:
                raise RuntimeError("worker returned an incomplete state-program batch")
            for step_receipt in step_receipts:
                observed_chain = step_receipt.get("transition_chain_digest")
                if not isinstance(observed_chain, str):
                    raise RuntimeError("worker omitted batched transition-chain receipt")
                links.append(observed_chain)
                chain = observed_chain
                server_execute_ns.append(int(step_receipt["server_execute_ns"]))
                server_resource_receipts.append(
                    dict(step_receipt["server_resource_receipt"])
                )
            for name in evolving:
                handles[name]._version = int(receipt["versions"][handles[name].state_id])
            if first_batch_kwargs is None:
                first_batch_kwargs = batch_kwargs
            if end - 1 in boundaries:
                if arm == "djinn_state_program_batch_park":
                    djinn.signal_phase("IO_WAIT")
                time.sleep(idle_seconds)
                if arm == "djinn_state_program_batch_park":
                    djinn.signal_phase("COMPUTE")

        if first_batch_kwargs is None:
            raise RuntimeError("state-program batch fixture produced no steps")
        replay = run_coroutine_blocking(
            coordinator.execute_remote_state_program_batch(**first_batch_kwargs)
        )
        retry_oracle["attempted"] = True
        retry_oracle["replayed"] = replay.get("replayed_steps") == len(
            first_batch_kwargs["steps"]
        )
        changed_kwargs = dict(first_batch_kwargs)
        changed_steps = [dict(step) for step in first_batch_kwargs["steps"]]
        changed_steps[0] = dict(changed_steps[0])
        changed_inputs = {
            key: value.clone() for key, value in changed_steps[0]["input_tensors"].items()
        }
        first_id = sorted(changed_inputs)[0]
        changed_inputs[first_id].view(-1)[0] += 1
        changed_steps[0]["input_tensors"] = changed_inputs
        changed_kwargs["steps"] = changed_steps
        try:
            run_coroutine_blocking(
                coordinator.execute_remote_state_program_batch(**changed_kwargs)
            )
        except StateTransitionCollisionError:
            retry_oracle["collision_typed"] = True

        tensors = {name: handles[name].read() for name in evolving}
        versions = {name: handles[name].version for name in evolving}
        constant_versions = {name: handles[name].version for name in constant_names}
        for handle in handles.values():
            handle.close()
        cleanup = all(handle.is_closed for handle in handles.values())

    return {
        "tensors": tensors,
        "versions": versions,
        "constant_versions": constant_versions,
        "transition_chain": links,
        "transition_latency_ns": batch_latencies,
        "transition_latency_semantics": "one end-to-end latency per continuation batch",
        "batch_count": len(batch_latencies),
        "batch_sizes": batch_sizes,
        "max_batch_steps": max_batch_steps,
        "release_interval_ms": release_interval_ms,
        "release_wait_requested_ns": release_wait_requested_ns,
        "release_wait_observed_ns": release_wait_observed_ns,
        "server_execute_ns": server_execute_ns,
        "server_resource_receipts": server_resource_receipts,
        "complete_cycle_ns": time.perf_counter_ns() - start_ns,
        "cleanup_passed": cleanup,
        "checkpoint_generations": 0,
        "retry_oracle": retry_oracle,
        "logical_resident_tensor_bytes": sum(
            value.numel() * value.element_size() for value in resident.values()
        ),
        "client_cuda_visible": bool(torch.cuda.is_available()),
    }


def _run_matched_network_actor_batch(
    prepared: PreparedWorkload,
    *,
    idle_seconds: float,
    session_id: str,
    server_address: str,
) -> dict[str, Any]:
    """Run the same quarter batches through an independent fixed actor."""
    from djinn.evaluation.matched_network_actor import (
        ACTOR_BATCH,
        ACTOR_CLOSE,
        ACTOR_INIT,
        ActorTransitionCollisionError,
        EVOLVING_NAMES,
        MatchedActorClient,
    )

    if prepared.initial[next(iter(prepared.initial))].device.type != "cpu":
        raise ValueError("matched actor evidence client must be CPU-only")
    host, port_text = server_address.split(":")
    client = MatchedActorClient(host, int(port_text))
    evolving = set(EVOLVING_NAMES[prepared.name])
    _spec, resident = _transition_resident_tensors(prepared)
    boundaries = _quarter_boundaries(len(prepared.step_inputs))
    segment_ends = sorted(
        {boundary + 1 for boundary in boundaries} | {len(prepared.step_inputs)}
    )
    chain = _initial_chain(prepared)
    links: list[str] = []
    latencies: list[int] = []
    server_execute_ns: list[int] = []
    server_resource_receipts: list[dict[str, Any]] = []
    retry_oracle = {"attempted": False, "replayed": False, "collision_typed": False}
    first_batch_request: dict[str, Any] | None = None
    start_ns = time.perf_counter_ns()
    try:
        init = client.request(
            ACTOR_INIT,
            {
                "type": "MATCHED_ACTOR_INIT",
                "_request_id": str(uuid.uuid4()),
                "session_id": session_id,
                "workload": prepared.name,
                "tensors": resident,
                "initial_chain_digest": chain,
            },
        )
        versions = {name: int(init["versions"][name]) for name in evolving}
        start = 0
        for end in segment_ends:
            predicted_versions = dict(versions)
            steps = []
            flat_inputs = {}
            for batch_index, step_index in enumerate(range(start, end)):
                step_input = prepared.step_inputs[step_index]
                for name, value in step_input.items():
                    flat_inputs[f"{batch_index}:{name}"] = value
                steps.append(
                    {
                        "transition_id": f"{session_id}-{step_index}",
                        "expected_versions": dict(predicted_versions),
                        "chain_step": step_index,
                        "input_names": sorted(step_input),
                    }
                )
                for name in predicted_versions:
                    predicted_versions[name] += 1
            request = {
                "type": "MATCHED_ACTOR_BATCH",
                "_request_id": str(uuid.uuid4()),
                "session_id": session_id,
                "steps": steps,
                "input_tensors": flat_inputs,
                "prior_chain_digest": chain,
            }
            transition_start = time.perf_counter_ns()
            receipt = client.request(ACTOR_BATCH, request)
            latencies.append(time.perf_counter_ns() - transition_start)
            step_receipts = receipt.get("receipts", [])
            if len(step_receipts) != end - start:
                raise RuntimeError("actor returned an incomplete batch")
            for step_receipt in step_receipts:
                observed_chain = step_receipt.get("transition_chain_digest")
                if not isinstance(observed_chain, str):
                    raise RuntimeError("actor omitted transition-chain receipt")
                links.append(observed_chain)
                chain = observed_chain
                server_execute_ns.append(int(step_receipt["server_execute_ns"]))
                server_resource_receipts.append(
                    dict(step_receipt["server_resource_receipt"])
                )
            versions = {
                name: int(receipt["versions"][name]) for name in evolving
            }
            if first_batch_request is None:
                first_batch_request = request
            if end - 1 in boundaries:
                time.sleep(idle_seconds)
            start = end

        if first_batch_request is None:
            raise RuntimeError("matched actor fixture produced no steps")
        replay_request = dict(first_batch_request)
        replay_request["_request_id"] = str(uuid.uuid4())
        replay = client.request(ACTOR_BATCH, replay_request)
        retry_oracle["attempted"] = True
        retry_oracle["replayed"] = replay.get("replayed_steps") == len(
            first_batch_request["steps"]
        )
        changed_request = dict(first_batch_request)
        changed_request["_request_id"] = str(uuid.uuid4())
        changed_inputs = {
            name: value.clone()
            for name, value in first_batch_request["input_tensors"].items()
        }
        first_name = sorted(changed_inputs)[0]
        changed_inputs[first_name].view(-1)[0] += 1
        changed_request["input_tensors"] = changed_inputs
        try:
            client.request(ACTOR_BATCH, changed_request)
        except ActorTransitionCollisionError:
            retry_oracle["collision_typed"] = True

        closed = client.request(
            ACTOR_CLOSE,
            {
                "type": "MATCHED_ACTOR_CLOSE",
                "_request_id": str(uuid.uuid4()),
                "session_id": session_id,
            },
        )
        tensors = dict(closed["tensors"])
        versions = {name: int(closed["versions"][name]) for name in evolving}
        constant_versions = {
            name: int(version)
            for name, version in closed["constant_versions"].items()
        }
        cleanup = int(closed.get("entries", -1)) == 0
    finally:
        client.close_transport()
    return {
        "tensors": tensors,
        "versions": versions,
        "constant_versions": constant_versions,
        "transition_chain": links,
        "transition_latency_ns": latencies,
        "transition_latency_semantics": "one end-to-end latency per actor batch",
        "batch_count": len(latencies),
        "server_execute_ns": server_execute_ns,
        "server_resource_receipts": server_resource_receipts,
        "complete_cycle_ns": time.perf_counter_ns() - start_ns,
        "cleanup_passed": cleanup,
        "checkpoint_generations": 0,
        "retry_oracle": retry_oracle,
        "logical_resident_tensor_bytes": sum(
            value.numel() * value.element_size() for value in resident.values()
        ),
        "client_cuda_visible": bool(torch.cuda.is_available()),
    }


def run_trial(args: argparse.Namespace) -> int:
    _configure_numeric_contract()
    state_program_arm = args.arm in STATE_PROGRAM_ARMS
    network_actor_arm = args.arm in NETWORK_ACTOR_ARMS
    isolated_remote_arm = state_program_arm or network_actor_arm
    if not isolated_remote_arm and not torch.cuda.is_available():
        raise RuntimeError("non-state-program real-state trials require CUDA")
    if isolated_remote_arm and torch.cuda.is_available():
        raise RuntimeError("remote evidence client isolation requires CUDA to be hidden")
    device = torch.device("cpu" if isolated_remote_arm else "cuda:0")
    config = _config_for(args.profile, args.workload)
    prepared = _prepare(args.workload, dict(config), device)
    if args.reference_file:
        reference, reference_chain, canonical_initial = _read_reference(
            Path(args.reference_file)
        )
        prepared.initial = {
            name: value.to(device) for name, value in canonical_initial.items()
        }
    else:
        reference, reference_chain = _run_reference(prepared)
    if network_actor_arm:
        if not args.server_address:
            raise RuntimeError("matched actor trial requires a server address")
        actual = _run_matched_network_actor_batch(
            prepared,
            idle_seconds=args.idle_seconds,
            session_id=args.trial_id,
            server_address=args.server_address,
        )
    elif args.arm in {"local_resident", "server_local_actor"}:
        actual = _run_local_or_actor(
            prepared, arm=args.arm, idle_seconds=args.idle_seconds
        )
    else:
        import djinn

        djinn.init(server_address=args.server_address, auto_connect=True)
        if state_program_arm:
            runner = (
                _run_remote_state_program_batch
                if args.arm in STATE_PROGRAM_BATCH_ARMS
                else _run_remote_state_program
            )
            actual = runner(
                prepared, arm=args.arm, idle_seconds=args.idle_seconds,
                session_id=args.trial_id,
                **(
                    {
                        "max_batch_steps": args.max_batch_steps,
                        "release_interval_ms": args.release_interval_ms,
                    }
                    if args.arm in STATE_PROGRAM_BATCH_ARMS
                    else {}
                ),
            )
        else:
            legacy_arm = (
                "djinn_resident"
                if args.arm == "djinn_client_publish"
                else args.arm
            )
            actual = _run_remote(
                prepared,
                arm=legacy_arm,
                idle_seconds=args.idle_seconds,
                session_id=args.trial_id,
            )
    outputs_match, output_evidence = tensor_maps_equal(actual.pop("tensors"), reference)
    chain_matches = actual["transition_chain"] == reference_chain
    expected_versions = {
        name: config["steps"] for name in reference
    }
    # A checkpoint arm creates a new state generation at each boundary, so its
    # worker-local version counter is expected to restart. The digest chain is
    # the cross-generation logical-version oracle.
    versions_match = (
        actual["versions"] == expected_versions
        if args.arm != "client_checkpoint"
        else actual["checkpoint_generations"] == 3
    )
    constants_match = all(
        version == 0 for version in actual.get("constant_versions", {}).values()
    )
    report = {
        "schema_version": 1,
        "evidence_class": (
            "frozen_comparative_trial"
            if _is_frozen(args.profile)
            else "diagnostic_smoke_not_comparative_evidence"
        ),
        "workload": args.workload,
        "arm": args.arm,
        "block_seed": args.block_seed,
        "trial_id": args.trial_id,
        "config": config,
        "workload_seed": WORKLOAD_SEED,
        "client_device": str(device),
        "worker_device": (
            torch.cuda.get_device_name(0)
            if not isolated_remote_arm else "remote_cuda:0"
        ),
        "torch_version": torch.__version__,
        "output_evidence": output_evidence,
        "final_output_receipts": canonical_tensor_map_receipt(reference),
        "transition_chain_final": actual["transition_chain"][-1],
        "transition_chain_links": len(actual["transition_chain"]),
        "transition_chain_matches_reference": chain_matches,
        "versions": actual["versions"],
        "versions_match_contract": versions_match,
        "constant_versions_match_contract": constants_match,
        "outputs_match_reference": outputs_match,
        **{key: value for key, value in actual.items() if key != "transition_chain"},
    }
    report["primary_oracles_passed"] = bool(
        outputs_match
        and chain_matches
        and versions_match
        and constants_match
        and actual["cleanup_passed"]
        and (
            args.arm in {"local_resident", "server_local_actor"}
            or all(actual["retry_oracle"].values())
        )
    )
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["primary_oracles_passed"] else 3


async def run_server(args: argparse.Namespace) -> int:
    from djinn.server.persistent_state_store import get_persistent_state_store
    from djinn.server.server import DjinnServer, ServerConfig

    server = DjinnServer(
        ServerConfig(
            node_id=f"real-state-{args.trial_id}",
            control_port=args.control_port,
            data_port=args.data_port,
        )
    )
    if not await server.start():
        return 2
    Path(args.ready_file).write_text("ready\n")
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stopped.set)
    await stopped.wait()
    stats = get_persistent_state_store().stats()
    await server.stop()
    Path(args.server_final).write_text(json.dumps(stats, indent=2, sort_keys=True))
    return 0


async def run_actor_server(args: argparse.Namespace) -> int:
    from djinn.evaluation.matched_network_actor import serve_actor

    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stopped.set)
    actor_task = asyncio.create_task(
        serve_actor(
            host="127.0.0.1",
            port=args.data_port,
            ready_file=Path(args.ready_file),
            final_file=Path(args.server_final),
        )
    )
    stop_task = asyncio.create_task(stopped.wait())
    done, _pending = await asyncio.wait(
        {actor_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
    )
    if actor_task in done:
        stop_task.cancel()
        with suppress(asyncio.CancelledError):
            await stop_task
        await actor_task
        return 0
    actor_task.cancel()
    with suppress(asyncio.CancelledError):
        await actor_task
    return 0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(path: Path, process: subprocess.Popen, timeout: float = 180.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        if process.poll() is not None:
            return False
        time.sleep(0.05)
    return False


def _run_one_orchestrated_trial(
    *,
    root: Path,
    profile: str,
    workload: str,
    block_seed: int,
    arm: str,
    idle_seconds: float,
    reference_file: Path,
    max_batch_steps: int | None = None,
    release_interval_ms: int = 0,
) -> dict[str, Any]:
    sensitivity_suffix = (
        f"-release{release_interval_ms}ms-batch{max_batch_steps}"
        if max_batch_steps is not None
        else ""
    )
    trial_id = f"{profile}-{workload}-{block_seed}-{arm}{sensitivity_suffix}"
    trial_dir = root / trial_id
    trial_dir.mkdir()
    output = trial_dir / "trial.json"
    common = [
        sys.executable,
        str(Path(__file__).resolve()),
        "trial",
        "--profile",
        profile,
        "--workload",
        workload,
        "--arm",
        arm,
        "--block-seed",
        str(block_seed),
        "--trial-id",
        trial_id,
        "--idle-seconds",
        str(idle_seconds),
        "--output",
        str(output),
        "--reference-file",
        str(reference_file),
    ]
    if max_batch_steps is not None:
        common.extend(
            [
                "--max-batch-steps",
                str(max_batch_steps),
                "--release-interval-ms",
                str(release_interval_ms),
            ]
        )
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(REPO_ROOT),
            "PYTHONUNBUFFERED": "1",
            "CUDA_VISIBLE_DEVICES": "0",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
    if arm in {"local_resident", "server_local_actor"}:
        with (trial_dir / "trial.log").open("w") as log:
            completed = subprocess.run(
                common, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        if not output.exists():
            return {"trial_id": trial_id, "primary_oracles_passed": False, "returncode": completed.returncode}
        return json.loads(output.read_text())

    control_port, data_port = _free_port(), _free_port()
    ready = trial_dir / "server.ready"
    server_final = trial_dir / "server_final.json"
    server_env = dict(env)
    server_env["DJINN_TRAFFIC_RECEIPTS_PATH"] = str(trial_dir / "server_traffic.jsonl")
    if arm in NETWORK_ACTOR_ARMS:
        server_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "actor-server",
            "--data-port",
            str(data_port),
            "--ready-file",
            str(ready),
            "--server-final",
            str(server_final),
        ]
    else:
        server_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "server",
            "--trial-id",
            trial_id,
            "--control-port",
            str(control_port),
            "--data-port",
            str(data_port),
            "--ready-file",
            str(ready),
            "--server-final",
            str(server_final),
        ]
    with (trial_dir / "server.log").open("w") as server_log:
        server = subprocess.Popen(
            server_cmd,
            cwd=REPO_ROOT,
            env=server_env,
            stdout=server_log,
            stderr=subprocess.STDOUT,
        )
        try:
            if not _wait_ready(ready, server):
                return {"trial_id": trial_id, "primary_oracles_passed": False, "reason": "server_not_ready"}
            client_env = dict(env)
            if arm in STATE_PROGRAM_ARMS or arm in NETWORK_ACTOR_ARMS:
                client_env["CUDA_VISIBLE_DEVICES"] = ""
            client_env["DJINN_TRAFFIC_RECEIPTS_PATH"] = str(trial_dir / "client_traffic.jsonl")
            with (trial_dir / "trial.log").open("w") as trial_log:
                completed = subprocess.run(
                    common + ["--server-address", f"127.0.0.1:{data_port}"],
                    cwd=REPO_ROOT,
                    env=client_env,
                    stdout=trial_log,
                    stderr=subprocess.STDOUT,
                )
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=10)
    if not output.exists():
        return {"trial_id": trial_id, "primary_oracles_passed": False, "returncode": completed.returncode}
    report = json.loads(output.read_text())
    traffic_spec = importlib.util.spec_from_file_location(
        "asplos_state_baselines_for_real_state",
        REPO_ROOT / "scripts" / "asplos_state_baselines.py",
    )
    if traffic_spec is None or traffic_spec.loader is None:
        raise RuntimeError("could not load canonical traffic reconciler")
    traffic_module = importlib.util.module_from_spec(traffic_spec)
    traffic_spec.loader.exec_module(traffic_module)

    traffic = traffic_module.reconcile_traffic(
        traffic_module._load_traffic_receipts(trial_dir / "client_traffic.jsonl"),
        traffic_module._load_traffic_receipts(trial_dir / "server_traffic.jsonl"),
    )
    report["traffic"] = traffic
    report["traffic_reconciled"] = traffic["reconciled"]
    report["primary_oracles_passed"] = bool(
        report["primary_oracles_passed"] and traffic["reconciled"]
    )
    if server_final.exists():
        final_stats = json.loads(server_final.read_text())
        report["server_cleanup"] = final_stats
        report["server_cleanup_passed"] = final_stats.get("entries") == 0
        report["primary_oracles_passed"] = bool(
            report["primary_oracles_passed"] and report["server_cleanup_passed"]
        )
        output.write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def _generate_reference_artifact(
    *, root: Path, profile: str, workload: str
) -> Path:
    output = root / f"reference-{workload}.bin"
    log_path = root / f"reference-{workload}.log"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "reference",
        "--profile",
        profile,
        "--workload",
        workload,
        "--output",
        str(output),
    ]
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(REPO_ROOT),
            "CUDA_VISIBLE_DEVICES": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
    with log_path.open("w") as log:
        completed = subprocess.run(
            command, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    if completed.returncode != 0 or not output.exists():
        raise RuntimeError(f"reference generation failed for {workload}")
    return output


def run_orchestrator(args: argparse.Namespace) -> int:
    root = Path(args.report).resolve()
    root.mkdir(parents=True, exist_ok=False)
    workloads = WORKLOADS if args.workload == "all" else (args.workload,)
    seeds = BLOCK_SEEDS if _is_frozen(args.profile) else BLOCK_SEEDS[: args.blocks]
    idle_seconds = (
        0.25
        if _is_frozen(args.profile)
        or args.profile in {"sensitivity_gate", "actor_gate"}
        else args.idle_seconds
    )
    if _is_matched_actor(args.profile):
        order_function = deterministic_matched_actor_order
        classifier = classify_matched_actor_campaign
    elif _is_sensitivity(args.profile):
        order_function = None
        classifier = classify_sensitivity_campaign
    elif args.profile.startswith("v5_"):
        order_function = deterministic_v5_arm_order
        classifier = classify_v5_campaign
    elif _is_v2(args.profile):
        order_function = deterministic_v2_arm_order
        classifier = classify_v2_campaign
    else:
        order_function = deterministic_arm_order
        classifier = classify_campaign
    trials = []
    for workload in workloads:
        reference_file = _generate_reference_artifact(
            root=root, profile=args.profile, workload=workload
        )
        for block_seed in seeds:
            if _is_sensitivity(args.profile):
                cells = deterministic_sensitivity_order(workload, block_seed)
                if args.release_interval_ms is not None:
                    cells = tuple(
                        cell for cell in cells
                        if cell[0] == args.release_interval_ms
                    )
                if args.max_batch_steps is not None:
                    cells = tuple(
                        cell for cell in cells
                        if cell[1] == args.max_batch_steps
                    )
                for release_interval_ms, max_batch_steps in cells:
                    trials.append(
                        _run_one_orchestrated_trial(
                            root=root,
                            profile=args.profile,
                            workload=workload,
                            block_seed=block_seed,
                            arm="djinn_state_program_batch",
                            idle_seconds=idle_seconds,
                            reference_file=reference_file,
                            max_batch_steps=max_batch_steps,
                            release_interval_ms=release_interval_ms,
                        )
                    )
                    (root / "campaign.inprogress.json").write_text(
                        json.dumps({"trials": trials}, indent=2, sort_keys=True)
                    )
                continue
            if _is_matched_actor(args.profile):
                order = deterministic_matched_actor_order(workload, block_seed)
            else:
                order = (
                    (args.arm,)
                    if args.arm in STATE_PROGRAM_BATCH_ARMS
                    else order_function(block_seed)
                )
            for arm in order:
                if args.arm != "all" and arm != args.arm:
                    continue
                trials.append(
                    _run_one_orchestrated_trial(
                        root=root,
                        profile=args.profile,
                        workload=workload,
                        block_seed=block_seed,
                        arm=arm,
                        idle_seconds=idle_seconds,
                        reference_file=reference_file,
                    )
                )
                (root / "campaign.inprogress.json").write_text(
                    json.dumps({"trials": trials}, indent=2, sort_keys=True)
                )
    if args.profile == "actor_smoke":
        classification = (
            "A_diagnostic_smoke_passed"
            if trials and all(
                trial.get("primary_oracles_passed") is True for trial in trials
            )
            else "A_diagnostic_smoke_failed"
        )
    elif args.profile == "actor_gate":
        expected = len(workloads) * len(seeds) * len(MATCHED_ACTOR_ARMS)
        classification = (
            "A0_gate_passed"
            if len(trials) == expected
            and all(trial.get("primary_oracles_passed") is True for trial in trials)
            else "A0_gate_failed"
        )
    elif args.profile == "sensitivity_smoke":
        classification = (
            "S_diagnostic_smoke_passed"
            if trials and all(
                trial.get("primary_oracles_passed") is True for trial in trials
            )
            else "S_diagnostic_smoke_failed"
        )
    elif args.profile == "sensitivity_gate":
        gate_expected = len(workloads) * len(seeds) * len(
            SENSITIVITY_BATCH_SIZES
        ) * len(SENSITIVITY_RELEASE_INTERVAL_MS)
        classification = (
            "S0_gate_passed"
            if len(trials) == gate_expected
            and all(trial.get("primary_oracles_passed") is True for trial in trials)
            else "S0_gate_failed"
        )
    else:
        classification = classifier(trials)
    summary = {
        "schema_version": 1,
        "profile": args.profile,
        "classification": classification,
        "trial_count": len(trials),
        "all_attempts_retained": True,
        "trials": trials,
    }
    if args.profile == "sensitivity_frozen":
        summary["paired_analysis"] = analyze_sensitivity_paired(trials)
    if args.profile == "actor_frozen":
        summary["paired_analysis"] = analyze_matched_actor_paired(trials)
        if summary["paired_analysis"].get(
            "djinn_differentiated_advantage_supported"
        ) is True:
            summary["classification"] = "A1_djinn_differentiated_advantage"
    if _is_v2(args.profile):
        paired_analysis = (
            analyze_v5_paired(trials)
            if args.profile.startswith("v5_")
            else analyze_v2_paired(trials)
        )
        summary["paired_analysis"] = paired_analysis
        if paired_analysis.get("differentiated_advantage_supported") is True:
            summary["classification"] = (
                "V5_W1_correct_differentiated_advantage"
                if args.profile.startswith("v5_")
                else "V2_W1_correct_differentiated_advantage"
            )
        if args.profile.startswith(("v3_", "v4_")):
            summary["classification"] = summary["classification"].replace(
                "V2_", args.profile[:2].upper() + "_", 1
            )
    (root / "campaign.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if all(trial.get("primary_oracles_passed") for trial in trials) else 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="role", required=True)
    orchestrator = subparsers.add_parser("run")
    orchestrator.add_argument("--report", required=True)
    profiles = (
        "smoke",
        "frozen",
        "v2_smoke",
        "v2_frozen",
        "v3_smoke",
        "v3_frozen",
        "v4_smoke",
        "v4_frozen",
        "v4_gate",
        "v5_smoke",
        "v5_frozen",
        "v5_gate",
        "sensitivity_smoke",
        "sensitivity_gate",
        "sensitivity_frozen",
        "actor_smoke",
        "actor_gate",
        "actor_frozen",
    )
    all_arms = tuple(
        dict.fromkeys(
            (*ARMS, *V2_ARMS, *V5_ARMS, *MATCHED_ACTOR_ARMS,
             *STATE_PROGRAM_BATCH_ARMS)
        )
    )
    orchestrator.add_argument("--profile", choices=profiles, default="smoke")
    orchestrator.add_argument("--workload", choices=("all", *WORKLOADS), default="all")
    orchestrator.add_argument("--arm", choices=("all", *all_arms), default="all")
    orchestrator.add_argument("--blocks", type=int, choices=range(1, 6), default=1)
    orchestrator.add_argument("--idle-seconds", type=float, default=0.01)
    orchestrator.add_argument(
        "--max-batch-steps", type=int, choices=SENSITIVITY_BATCH_SIZES,
        default=None,
    )
    orchestrator.add_argument(
        "--release-interval-ms", type=int,
        choices=SENSITIVITY_RELEASE_INTERVAL_MS, default=None,
    )

    trial = subparsers.add_parser("trial")
    trial.add_argument("--profile", choices=profiles, required=True)
    trial.add_argument("--workload", choices=WORKLOADS, required=True)
    trial.add_argument("--arm", choices=all_arms, required=True)
    trial.add_argument("--block-seed", type=int, required=True)
    trial.add_argument("--trial-id", required=True)
    trial.add_argument("--idle-seconds", type=float, required=True)
    trial.add_argument("--output", required=True)
    trial.add_argument("--server-address", default=None)
    trial.add_argument("--reference-file", default=None)
    trial.add_argument(
        "--max-batch-steps", type=int, choices=SENSITIVITY_BATCH_SIZES,
        default=None,
    )
    trial.add_argument(
        "--release-interval-ms", type=int,
        choices=SENSITIVITY_RELEASE_INTERVAL_MS, default=0,
    )

    reference = subparsers.add_parser("reference")
    reference.add_argument("--profile", choices=profiles, required=True)
    reference.add_argument("--workload", choices=WORKLOADS, required=True)
    reference.add_argument("--output", required=True)

    server = subparsers.add_parser("server")
    server.add_argument("--trial-id", required=True)
    server.add_argument("--control-port", type=int, required=True)
    server.add_argument("--data-port", type=int, required=True)
    server.add_argument("--ready-file", required=True)
    server.add_argument("--server-final", required=True)
    actor_server = subparsers.add_parser("actor-server")
    actor_server.add_argument("--data-port", type=int, required=True)
    actor_server.add_argument("--ready-file", required=True)
    actor_server.add_argument("--server-final", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.role == "run":
        return run_orchestrator(args)
    if args.role == "trial":
        return run_trial(args)
    if args.role == "reference":
        return run_reference(args)
    if args.role == "actor-server":
        return asyncio.run(run_actor_server(args))
    return asyncio.run(run_server(args))


if __name__ == "__main__":
    raise SystemExit(main())
