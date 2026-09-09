#!/usr/bin/env python3
"""One-process raw runner for protocol 9963008 (no aggregation or verdicts)."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib.metadata
import inspect
import json
import sys
import os
import resource
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from djinn.server.guarded_semantic_capsule import (
    CapsuleEffectMismatch,
    GuardedSemanticCapsule,
)
from experiments.g4.workloads import BPTT, build_word_lm
from experiments.guarded_capsule_word_lm import word_lm_native_transaction
from scripts.asplos_guarded_capsule_mutable_memory import (
    PROTOCOL_COMMIT,
    TensorBinding,
    audit_native_effects,
    capsule_accounting,
    characterize_dense_word_lm,
    characterize_frozen_resnet18_closure,
    cuda_snapshot,
    dense_word_lm_availability,
    derived_layout_bindings,
    gradient_bindings,
    module_bindings,
    storage_inventory,
    tensor_tree_bindings,
    torchvision_resnet18_availability,
    build_frozen_resnet18,
)

SCHEMA = "djinn.mutable-memory.raw/v1"
MEASUREMENT_PROTOCOL_COMMIT = "5331a9a"
SEED = 2026082101
WARMUPS = 2
BOUNDARIES = 20
RESNET_AUDITS = WARMUPS + BOUNDARIES
GPU_LOCK = Path("/tmp/djinn-gpu0.lock")
ARM_ORDERS = (
    ("capsule_clear", "capsule_retain", "native"),
    ("capsule_retain", "native", "capsule_clear"),
    ("native", "capsule_clear", "capsule_retain"),
)


def _process_start_ticks(pid: int) -> int:
    # /proc/<pid>/stat field 22. Parenthesized comm may contain spaces, so split
    # only after the final ')'. The first remaining field is field 3.
    payload = Path(f"/proc/{pid}/stat").read_text()
    remainder = payload[payload.rfind(")") + 2:].split()
    return int(remainder[19])


class GpuLock:
    def __enter__(self):
        self.file = GPU_LOCK.open("a+")
        try:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.file.close()
            raise RuntimeError(f"failed to acquire repository GPU lock {GPU_LOCK}") from error
        return self

    def __exit__(self, *_):
        fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
        self.file.close()


def _environment_identity() -> dict[str, Any]:
    distributions = sorted(
        f"{item.metadata.get('Name', '')}=={item.version}"
        for item in importlib.metadata.distributions()
    )
    freeze = "\n".join(distributions)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        text=True, capture_output=True,
    ).stdout.strip()
    return {
        "python": sys.version, "executable": sys.executable,
        "torch": torch.__version__, "distribution_digest": hashlib.sha256(freeze.encode()).hexdigest(),
        "git_head": head,
    }


def _gpu_identity_and_competitors() -> dict[str, Any]:
    import pynvml
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        return {
            "uuid": str(pynvml.nvmlDeviceGetUUID(handle)),
            "name": str(pynvml.nvmlDeviceGetName(handle)),
            "compute_processes": [
                {"pid": int(item.pid), "used_gpu_memory": int(item.usedGpuMemory)}
                for item in processes
            ],
            "other_compute_processes": [
                int(item.pid) for item in processes if int(item.pid) != os.getpid()
            ],
        }
    finally:
        pynvml.nvmlShutdown()


def _tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    payload = value.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def _state_oracle(module: torch.nn.Module, persistent: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    tensors = {
        **{f"parameter:{name}": value for name, value in module.named_parameters(remove_duplicate=False)},
        **{f"buffer:{name}": value for name, value in module.named_buffers(remove_duplicate=False)},
        **{f"state:{name}": value for name, value in persistent.items()},
    }
    groups: dict[tuple[str, int], int] = {}
    rows = []
    for name, tensor in sorted(tensors.items()):
        token = (str(tensor.device), int(tensor.untyped_storage()._cdata))
        group = groups.setdefault(token, len(groups))
        rows.append({
            "name": name, "digest": _tensor_digest(tensor), "alias_group": group,
            "dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "stride": list(tensor.stride()), "offset": int(tensor.storage_offset()),
            "storage_nbytes": int(tensor.untyped_storage().nbytes()),
        })
    return {"tensors": rows}


def _native_inventory(model, persistent, train_data, output=None) -> dict[str, Any]:
    bindings = module_bindings(model, prefix="committed")
    bindings.extend(gradient_bindings(model, category="active_grad"))
    bindings.extend(tensor_tree_bindings(
        persistent, prefix="persistent", category="committed_persistent",
    ))
    bindings.extend(tensor_tree_bindings(
        train_data, prefix="application_input", category="application_input",
    ))
    derived, _ = derived_layout_bindings(model)
    bindings.extend(derived)
    if output is not None:
        bindings.extend(tensor_tree_bindings(
            output, prefix="returned", category="returned_output",
        ))
    return {"inventory": storage_inventory(bindings), "replay_entries": 0}


def _capsule_retained(capsule, train_data, output=None) -> dict[str, Any]:
    active, inactive = capsule._active, 1 - capsule._active
    bindings = module_bindings(capsule._slots[active], prefix="active")
    bindings.extend(module_bindings(capsule._slots[inactive], prefix="inactive"))
    bindings.extend(gradient_bindings(capsule._slots[active], category="active_grad"))
    bindings.extend(gradient_bindings(capsule._slots[inactive], category="inactive_grad"))
    bindings.extend(tensor_tree_bindings(
        capsule._persistent[active], prefix="active:persistent", category="active_persistent",
    ))
    bindings.extend(tensor_tree_bindings(
        capsule._persistent[inactive], prefix="inactive:persistent", category="inactive_persistent",
    ))
    for request_id, (_, _, replay_output) in capsule._receipts.items():
        bindings.extend(tensor_tree_bindings(
            replay_output, prefix=f"replay:{request_id}", category="replay_output",
        ))
    if output is not None:
        bindings.extend(tensor_tree_bindings(
            output, prefix="returned", category="returned_output",
        ))
    bindings.extend(tensor_tree_bindings(
        train_data, prefix="application_input", category="application_input",
    ))
    derived, _ = derived_layout_bindings(capsule._slots[active])
    bindings.extend(derived)
    return {
        "active_slot": active, "inventory": storage_inventory(bindings),
        "replay_entries": len(capsule._receipts),
        "replay_output_bytes_counter": int(capsule._replay_output_bytes),
        "accounting_operation": "one physical-storage union across every live category",
    }


def _phase(phase: str) -> dict[str, Any]:
    value = cuda_snapshot("cuda:0", phase=phase)
    status = Path("/proc/self/status").read_text()
    current_rss = next(
        int(line.split()[1]) * 1024 for line in status.splitlines()
        if line.startswith("VmRSS:")
    )
    value.update({
        "rss_current_bytes": current_rss,
        "rss_peak_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        "pinned_memory": "UNAVAILABLE_NO_PUBLIC_PROCESS_COUNTER",
        "nvml_process_observation": _gpu_identity_and_competitors(),
    })
    return value


def _boundary_record(index: int, before: dict[str, Any], after: dict[str, Any],
                     elapsed_ns: int, inventory: dict[str, Any],
                     post_warmup_allocated: int, post_warmup_accounted: int,
                     **extra) -> dict[str, Any]:
    peak_increment = after["max_allocated"] - post_warmup_allocated
    accounted_increment = (
        inventory["inventory"]["unique_storage_bytes"] - post_warmup_accounted
    )
    residual = peak_increment - accounted_increment
    return {
        "index": index, "before": before, "after": after,
        "elapsed_ns": elapsed_ns, "retained": inventory,
        "peak_incremental_allocated": peak_increment,
        "accounted_incremental_union_bytes": accounted_increment,
        "residual_bytes": residual,
        "absolute_residual_fraction_of_max_allocated": (
            abs(residual) / after["max_allocated"] if after["max_allocated"] else 0.0
        ),
        **extra,
    }


def _word_inputs(workload, step: int):
    index = step * BPTT
    data = workload.train_data[index:index + BPTT]
    target = workload.train_data[index + 1:index + BPTT + 1].reshape(-1)
    return data, target


def _observed_characterization(characterization: dict[str, Any]) -> dict[str, Any]:
    value = dict(characterization)
    closure = dict(value.pop("closure"))
    closure["D_obs_bytes"] = closure.pop("D_bytes")
    closure["D_obs_over_S"] = closure.pop("D_over_S")
    closure["scope"] = "OBSERVED_LOWER_BOUND_NOT_MAY_WRITE_PROOF"
    value.pop("dense_lower_bound_eligible", None)
    value.pop("selective_slot_authorized_by_accounting", None)
    value["observed_closure"] = closure
    return value


def word_lm_effect_gate() -> dict[str, Any]:
    workload = build_word_lm(torch.device("cuda:0"), warm_up=False)
    state = {"hidden": workload.hidden[0], "cell": workload.hidden[1]}
    data, target = _word_inputs(workload, 0)
    output, operations, changed = audit_native_effects(
        workload.model, state, word_lm_native_transaction, (data, target),
    )
    capsule = GuardedSemanticCapsule(
        module=workload.model, persistent_state=state,
        body=word_lm_native_transaction, example_inputs=(data, target),
        certified_no_external_effects=True, carry_rng=True,
    )
    characterization = _observed_characterization(
        characterize_dense_word_lm(capsule, operations, changed)
    )
    return {
        "record_type": "word_lm_effect_gate",
        "loss": float(output), "operation_count": len(operations),
        "changed": list(changed), "characterization": characterization,
        "application_binds": workload.binds,
    }


def word_lm_memory(arm: str, repetition: int, order_position: int) -> dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    snapshots = [_phase("before_construction")]
    workload = build_word_lm(torch.device("cuda:0"), warm_up=False)
    state = {"hidden": workload.hidden[0], "cell": workload.hidden[1]}
    capsule = None
    if arm != "native":
        data, target = _word_inputs(workload, 0)
        capsule = GuardedSemanticCapsule(
            module=workload.model, persistent_state=state,
            body=word_lm_native_transaction, example_inputs=(data, target),
            certified_no_external_effects=True, carry_rng=True,
            allow_guard_variants=True, enable_cached_write_fast_path=True,
            certified_static_tensor_control_flow=True,
            retain_inactive_gradients_for_ablation=(arm == "capsule_retain"),
        )
    snapshots.append(_phase("after_construction"))
    torch.cuda.reset_peak_memory_stats()
    snapshots.append(_phase("after_construction_peak_reset"))
    losses: list[float] = []
    records = []
    last_output = None
    last_receipt = None
    input_digests = []
    # Excluded warm-ups establish caches and both private-slot histories.
    for step in range(WARMUPS):
        data, target = _word_inputs(workload, step)
        if capsule is None:
            last_output = word_lm_native_transaction(workload.model, state, data, target)
        else:
            last_output, last_receipt = capsule.execute(
                data, target, request_id=f"word-lm-{step}",
            )
        torch.cuda.synchronize()
    post_warmup_inventory = (
        _native_inventory(workload.model, state, workload.train_data, last_output)
        if capsule is None else _capsule_retained(capsule, workload.train_data, last_output)
    )
    snapshots.append(_phase("after_warmup_before_peak_reset"))
    torch.cuda.reset_peak_memory_stats()
    post_warmup = _phase("after_warmup_peak_reset")
    snapshots.append(post_warmup)
    post_warmup_accounted = post_warmup_inventory["inventory"]["unique_storage_bytes"]
    for measured in range(BOUNDARIES):
        step = WARMUPS + measured
        data, target = _word_inputs(workload, step)
        input_digests.append({
            "data": _tensor_digest(data), "target": _tensor_digest(target),
        })
        before = _phase(f"boundary_{measured}_before")
        started = time.perf_counter_ns()
        if capsule is None:
            last_output = word_lm_native_transaction(workload.model, state, data, target)
        else:
            last_output, last_receipt = capsule.execute(
                data, target, request_id=f"word-lm-{step}",
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter_ns() - started
        after = _phase(f"boundary_{measured}_after")
        losses.append(float(last_output))
        retained = (
            _native_inventory(workload.model, state, workload.train_data, last_output)
            if capsule is None else _capsule_retained(capsule, workload.train_data, last_output)
        )
        receipt_fields = {}
        if last_receipt is not None:
            receipt_fields = {
                "staged_module_bytes": last_receipt.staged_module_bytes,
                "staged_persistent_bytes": last_receipt.staged_persistent_bytes,
                "changed": list(last_receipt.changed),
                "operation_count": len(last_receipt.operations),
                "effect_signature": last_receipt.effect_signature,
                "guard_digest": last_receipt.guard_digest,
                "evidence_class": last_receipt.evidence_class,
            }
        records.append(_boundary_record(
            measured, before, after, elapsed, retained,
            post_warmup_allocated=post_warmup["allocated"],
            post_warmup_accounted=post_warmup_accounted,
            **receipt_fields,
        ))
    replay = {"supported": capsule is not None}
    if capsule is not None and last_receipt is not None:
        replay_output, replay_receipt = capsule.execute(
            *_word_inputs(workload, WARMUPS + BOUNDARIES - 1),
            request_id=last_receipt.request_id,
        )
        replay = {
            "supported": True, "replayed": replay_receipt.replayed,
            "output_equal": torch.equal(replay_output, last_output),
            "ack_cleanup_api_available": False,
            "receipt_entries_after_replay": len(capsule._receipts),
            "disposition": "NO_ACK_CLEANUP_API_RECEIPTS_RETAINED",
        }
        del replay_output
    snapshots.append(_phase("after_replay_probe_receipts_retained"))
    authoritative_model = workload.model if capsule is None else capsule.module
    authoritative_state = state if capsule is None else capsule.persistent_state
    oracle = _state_oracle(authoritative_model, authoritative_state)
    result = {
        "record_type": "word_lm_memory", "arm": arm,
        "repetition": repetition, "order_position": order_position,
        "warmups": WARMUPS, "measured_boundaries": BOUNDARIES,
        "losses": losses, "boundaries": records, "snapshots": snapshots,
        "replay": replay, "oracle": oracle, "application_binds": workload.binds,
        "post_warmup_inventory": post_warmup_inventory,
        "input_digests": input_digests,
        "gradient_ablation": (
            "not_applicable" if arm == "native"
            else ("retain_inactive" if arm == "capsule_retain" else "clear_inactive")
        ),
    }
    del authoritative_model, authoritative_state, data, target
    del last_output, last_receipt, capsule, state, workload
    gc.collect()
    torch.cuda.empty_cache()
    result["after_destruction"] = _phase("after_destruction")
    return result


def _resnet_body(model, state, images, targets):
    del state
    model.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(model(images), targets)
    loss.backward()
    with torch.no_grad():
        model.fc.weight.add_(model.fc.weight.grad, alpha=-0.01)
        model.fc.bias.add_(model.fc.bias.grad, alpha=-0.01)
    return loss.detach()


def resnet_effect_gate(repetition: int) -> dict[str, Any]:
    availability = torchvision_resnet18_availability()
    process_seed = SEED + repetition
    torch.manual_seed(process_seed)
    torch.cuda.manual_seed_all(process_seed)
    model = build_frozen_resnet18("cuda:0", pretrained=False)
    generator = torch.Generator(device="cuda").manual_seed(process_seed)
    audits = []
    operation_sets = []
    warmup_audits = []
    for index in range(RESNET_AUDITS):
        images = torch.randn(4, 3, 224, 224, device="cuda", generator=generator)
        targets = torch.tensor([0, 1, index % 2, (index + 1) % 2], device="cuda")
        output, operations, changed = audit_native_effects(
            model, {}, _resnet_body, (images, targets),
        )
        characterization = _observed_characterization(
            characterize_frozen_resnet18_closure(model, operations, changed)
        )
        operation_sets.append((
            tuple(characterization["observed_closure"]["logical_writes"]),
            tuple(characterization["observed_closure"]["schema_writes"]),
            tuple(characterization["observed_closure"]["byte_oracle_only_writes"]),
        ))
        row = {
            "index": index - WARMUPS, "loss": float(output),
            "operation_count": len(operations),
            "changed": list(changed), "characterization": characterization,
            "input_digest": {
                "images": _tensor_digest(images), "targets": _tensor_digest(targets),
            },
        }
        (warmup_audits if index < WARMUPS else audits).append(row)
    capsule_model = build_frozen_resnet18("cuda:0", pretrained=False)
    capsule = GuardedSemanticCapsule(
        module=capsule_model, persistent_state={}, body=_resnet_body,
        example_inputs=(images, targets), certified_no_external_effects=True,
    )
    refusal: dict[str, Any]
    try:
        capsule.execute(images, targets, request_id="resnet-refusal-probe")
    except CapsuleEffectMismatch as error:
        refusal = {
            "refused": True, "exception": type(error).__name__, "message": str(error),
        }
    else:
        refusal = {"refused": False}
    return {
        "record_type": "resnet18_effect_gate", "seed": process_seed,
        "repetition": repetition, "warmups": WARMUPS,
        "measured_boundaries": BOUNDARIES,
        "random_initialized": True, "application_quality_claim_permitted": False,
        "availability": availability, "warmup_audits": warmup_audits, "audits": audits,
        "closure_stable": len(set(operation_sets)) == 1,
        "capsule_probe": refusal,
        "body_source_digest": hashlib.sha256(
            inspect.getsource(_resnet_body).encode()
        ).hexdigest(),
        "data_dependent_python_tensor_control_flow": False,
        "coverage_scope": "FROZEN_BODY_RUNTIME_SHAPE_LAYOUT_AND_22_OBSERVATIONS",
        "capsule_identity": {
            "program_digest": capsule.program_digest,
            "guard_digest": capsule.guard_digest,
            "runtime_digest": capsule.runtime_digest,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", required=True, choices=[
        "word_lm_effect_gate", "word_lm_native_memory",
        "word_lm_capsule_clear_memory", "word_lm_capsule_retain_memory",
        "resnet18_effect_gate",
    ])
    parser.add_argument("--repetition", type=int, default=0)
    parser.add_argument("--order-position", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--campaign-uuid", required=True)
    parser.add_argument("--launch-index", required=True, type=int)
    parser.add_argument("--campaign-start-utc", required=True)
    parser.add_argument("--campaign-parent-pid", required=True, type=int)
    parser.add_argument("--campaign-parent-start-ticks", required=True, type=int)
    parser.add_argument("--campaign-word-python", required=True)
    parser.add_argument("--campaign-resnet-python", required=True)
    args = parser.parse_args()
    if args.repetition < 0:
        parser.error("repetition must be non-negative")
    if os.getppid() != args.campaign_parent_pid:
        parser.error("campaign parent PID does not match the launching process")
    if _process_start_ticks(os.getppid()) != args.campaign_parent_start_ticks:
        parser.error("campaign parent process-start identity mismatch")
    with GpuLock():
        if not torch.cuda.is_available():
            raise RuntimeError("the frozen campaign requires CUDA")
        common = {
            "schema": SCHEMA,
            "protocol_commit": MEASUREMENT_PROTOCOL_COMMIT,
            "base_protocol_commit": PROTOCOL_COMMIT,
            "torch_version": torch.__version__, "seed": SEED,
            "run_uuid": str(uuid.uuid4()), "pid": os.getpid(),
            "process_start_ticks": _process_start_ticks(os.getpid()),
            "campaign": {
                "uuid": args.campaign_uuid, "launch_index": args.launch_index,
                "start_utc": args.campaign_start_utc,
                "parent_pid": args.campaign_parent_pid,
                "parent_process_start_ticks": args.campaign_parent_start_ticks,
                "word_python": str(Path(args.campaign_word_python).resolve()),
                "resnet_python": str(Path(args.campaign_resnet_python).resolve()),
            },
            "gpu_lock": {"path": str(GPU_LOCK), "held_for_complete_cuda_lifetime": True},
            "environment": _environment_identity(),
            "gpu": _gpu_identity_and_competitors(),
            "availability": {
                "word_lm": dense_word_lm_availability(),
                "resnet18": torchvision_resnet18_availability(),
            },
        }
        if args.record == "word_lm_effect_gate":
            body = word_lm_effect_gate()
        elif args.record == "resnet18_effect_gate":
            body = resnet_effect_gate(args.repetition)
        else:
            arm = {
                "word_lm_native_memory": "native",
                "word_lm_capsule_clear_memory": "capsule_clear",
                "word_lm_capsule_retain_memory": "capsule_retain",
            }[args.record]
            expected_position = ARM_ORDERS[args.repetition % len(ARM_ORDERS)].index(arm)
            if args.order_position != expected_position:
                parser.error(
                    f"repetition {args.repetition} requires {arm} at order position "
                    f"{expected_position}"
                )
            body = word_lm_memory(arm, args.repetition, args.order_position)
        result = {**common, **body}
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
