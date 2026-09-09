#!/usr/bin/env python3
"""Raw accounting primitives for the frozen guarded-capsule memory protocol.

This module deliberately does not compute confirmatory medians or decisions.
One future driver invocation is one independent-process raw record; aggregation
belongs in a separately frozen finalizer.  The helpers here count physical
storages, never tensor ``numel()``, so views and aliases cannot inflate totals.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlparse

import torch
from torch.utils import _pytree as pytree

# Direct ``python scripts/...`` execution otherwise places only ``scripts/`` on
# sys.path and silently makes the pinned workload look unavailable.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from djinn.server.guarded_semantic_capsule import (
    GuardedSemanticCapsule,
    NativeEffectRecorder,
    NativeOperationEffect,
)

PROTOCOL_COMMIT = "9963008"
EXPECTED_TORCHVISION = "0.23.0+cu128"
RESNET_CANDIDATE_ENV = Path("../.venv-six-natural-2d0a544")


@dataclass(frozen=True)
class TensorBinding:
    name: str
    category: str
    tensor: torch.Tensor


def storage_key(tensor: torch.Tensor) -> tuple[str, int]:
    return str(tensor.device), int(tensor.untyped_storage()._cdata)


def tensor_tree_bindings(value: Any, *, prefix: str, category: str) -> list[TensorBinding]:
    leaves, _ = pytree.tree_flatten(value)
    return [
        TensorBinding(f"{prefix}:{index}", category, leaf)
        for index, leaf in enumerate(leaves) if torch.is_tensor(leaf)
    ]


def module_bindings(module: torch.nn.Module, *, prefix: str) -> list[TensorBinding]:
    parameter_category = f"{prefix}_parameter"
    buffer_category = f"{prefix}_buffer"
    result = [
        TensorBinding(f"{prefix}:parameter:{name}", parameter_category, tensor)
        for name, tensor in module.named_parameters(remove_duplicate=False)
    ]
    result.extend(
        TensorBinding(f"{prefix}:buffer:{name}", buffer_category, tensor)
        for name, tensor in module.named_buffers(remove_duplicate=False)
    )
    return result


def gradient_bindings(module: torch.nn.Module, *, category: str) -> list[TensorBinding]:
    return [
        TensorBinding(f"grad:{name}", category, parameter.grad)
        for name, parameter in module.named_parameters(remove_duplicate=False)
        if parameter.grad is not None
    ]


def optimizer_bindings(optimizer: Any) -> list[TensorBinding]:
    state = getattr(optimizer, "state", optimizer if optimizer is not None else {})
    return tensor_tree_bindings(state, prefix="optimizer", category="optimizer")


def storage_inventory(bindings: Iterable[TensorBinding]) -> dict[str, Any]:
    """Return auditable alias groups and union/category unique byte counts."""
    groups: dict[tuple[str, int], dict[str, Any]] = {}
    for binding in bindings:
        tensor = binding.tensor
        key = storage_key(tensor)
        row = groups.setdefault(key, {
            "device": key[0], "storage_token": key[1],
            "storage_nbytes": int(tensor.untyped_storage().nbytes()),
            "names": [], "categories": [],
        })
        if row["storage_nbytes"] != int(tensor.untyped_storage().nbytes()):
            raise AssertionError("one storage token reported inconsistent extents")
        row["names"].append(binding.name)
        row["categories"].append(binding.category)
    rows = []
    category_keys: dict[str, set[tuple[str, int]]] = {}
    for key, row in sorted(groups.items()):
        row["names"] = sorted(set(row["names"]))
        row["categories"] = sorted(set(row["categories"]))
        rows.append(row)
        for category in row["categories"]:
            category_keys.setdefault(category, set()).add(key)
    return {
        "unique_storage_bytes": sum(row["storage_nbytes"] for row in rows),
        "unique_storage_count": len(rows),
        # Category totals are unique within a category. They need not sum to the
        # union when a derived/cache view aliases authoritative model storage.
        "category_unique_bytes": {
            category: sum(groups[key]["storage_nbytes"] for key in keys)
            for category, keys in sorted(category_keys.items())
        },
        "storages": rows,
    }


def logical_authority_bindings(
    module: torch.nn.Module,
    persistent: Mapping[str, torch.Tensor],
    optimizer: Any = None,
) -> tuple[list[TensorBinding], dict[str, torch.Tensor]]:
    bindings: list[TensorBinding] = []
    logical: dict[str, torch.Tensor] = {}
    for name, tensor in module.named_parameters(remove_duplicate=False):
        logical[f"parameter:{name}"] = tensor
        bindings.append(TensorBinding(f"parameter:{name}", "parameter", tensor))
    for name, tensor in module.named_buffers(remove_duplicate=False):
        logical[f"buffer:{name}"] = tensor
        bindings.append(TensorBinding(f"buffer:{name}", "buffer", tensor))
    for name, tensor in persistent.items():
        logical[f"state:{name}"] = tensor
        bindings.append(TensorBinding(f"state:{name}", "persistent", tensor))
    # Optimizer tensors are included in S. An optimizer integrated into the
    # capsule must expose the same logical names in its effect recorder before
    # its writes can be admitted into an exact D.
    bindings.extend(optimizer_bindings(optimizer))
    return bindings, logical


def exact_write_closure(
    module: torch.nn.Module,
    persistent: Mapping[str, torch.Tensor],
    operations: Sequence[NativeOperationEffect],
    optimizer: Any = None,
    changed_logical_state: Sequence[str] = (),
) -> dict[str, Any]:
    authority, logical = logical_authority_bindings(module, persistent, optimizer)
    schema_writes = {
        name for operation in operations for name in operation.authoritative_writes
    }
    writes = sorted(schema_writes | set(changed_logical_state))
    unknown = sorted(set(writes) - set(logical))
    s_inventory = storage_inventory(authority)
    d_inventory = storage_inventory(
        TensorBinding(name, "writable", logical[name]) for name in writes if name in logical
    )
    s_bytes = int(s_inventory["unique_storage_bytes"])
    d_bytes = int(d_inventory["unique_storage_bytes"])
    return {
        "S_bytes": s_bytes, "D_bytes": d_bytes,
        "D_over_S": (d_bytes / s_bytes if s_bytes else 0.0),
        "logical_writes": writes, "unknown_logical_writes": unknown,
        "schema_writes": sorted(schema_writes),
        "byte_oracle_only_writes": sorted(set(changed_logical_state) - schema_writes),
        "exact": not unknown,
        "S_inventory": s_inventory, "D_inventory": d_inventory,
    }


def characterize_dense_word_lm(
    capsule: GuardedSemanticCapsule,
    operations: Sequence[NativeOperationEffect],
    changed_logical_state: Sequence[str],
) -> dict[str, Any]:
    closure = exact_write_closure(
        capsule.module, capsule.persistent_state, operations,
        optimizer=None, changed_logical_state=changed_logical_state,
    )
    return {
        "application": "pinned_pytorch_word_lm_cudnn_manual_sgd",
        "optimizer_state_bytes": 0,
        "closure": closure,
        "dense_lower_bound_eligible": bool(
            closure["exact"] and closure["D_over_S"] >= 0.95
        ),
    }


def characterize_frozen_resnet18_closure(
    model: torch.nn.Module,
    operations: Sequence[NativeOperationEffect],
    changed_logical_state: Sequence[str],
) -> dict[str, Any]:
    closure = exact_write_closure(
        model, {}, operations, changed_logical_state=changed_logical_state,
    )
    trainable = {
        f"parameter:{name}" for name, value in model.named_parameters()
        if value.requires_grad
    }
    buffer_writes = sorted(
        name for name in closure["logical_writes"] if name.startswith("buffer:")
    )
    return {
        "application": "torchvision_resnet18_frozen_backbone_transfer_learning",
        "closure": closure,
        "trainable_parameters": sorted(trainable),
        "consequential_buffer_writes": buffer_writes,
        "requires_grad_rule_misses_write": bool(buffer_writes),
        "selective_slot_authorized_by_accounting": bool(
            closure["exact"] and closure["D_over_S"] <= 0.10 and buffer_writes
        ),
    }


def audit_native_effects(
    module: torch.nn.Module,
    persistent: Mapping[str, torch.Tensor],
    body: Any,
    inputs: Sequence[Any],
    *,
    carry_rng: bool = True,
) -> tuple[Any, tuple[NativeOperationEffect, ...], tuple[str, ...]]:
    """Execute one characterization transaction with schema and byte oracles.

    This is intentionally a mutating native audit. Callers must construct a
    disposable model/state. The byte oracle is necessary because backend-owned
    updates such as BatchNorm running statistics are not marked writable in the
    public ATen schema on the pinned runtime.
    """
    _, logical = logical_authority_bindings(module, persistent)
    before = {
        name: (
            tensor.detach().clone(), str(tensor.dtype), tuple(tensor.shape),
            tuple(tensor.stride()), int(tensor.storage_offset()),
        )
        for name, tensor in logical.items()
    }
    recorder = NativeEffectRecorder(
        logical, carry_rng=carry_rng, refuse_authoritative_rebind=True,
    )
    with recorder:
        output = body(module, persistent, *inputs)
    changed = []
    for name, tensor in logical.items():
        old, dtype, shape, stride, offset = before[name]
        if (
            str(tensor.dtype) != dtype or tuple(tensor.shape) != shape
            or tuple(tensor.stride()) != stride
            or int(tensor.storage_offset()) != offset
            or not torch.equal(tensor.detach(), old)
        ):
            changed.append(name)
    return output, tuple(recorder.operations), tuple(sorted(changed))


def derived_layout_bindings(module: torch.nn.Module) -> tuple[list[TensorBinding], list[str]]:
    """Report only known, inspectable derived tensor layouts; never estimate."""
    bindings: list[TensorBinding] = []
    notes: list[str] = []
    for module_name, child in module.named_modules():
        flat = getattr(child, "_flat_weights", None)
        if flat is not None:
            for index, tensor in enumerate(flat):
                if torch.is_tensor(tensor):
                    bindings.append(TensorBinding(
                        f"derived:{module_name}:_flat_weights:{index}",
                        "derived_rnn_flat_weight_alias", tensor,
                    ))
            notes.append(
                f"{module_name or '<root>'}._flat_weights alias topology is observable; "
                "it is not evidence of a separately allocated cuDNN pack"
            )
    if not notes:
        notes.append("no supported derived tensor layout is observable")
    return bindings, notes


def capsule_accounting(
    capsule: GuardedSemanticCapsule,
    *, returned_output: Any = None,
    optimizer: Any = None,
) -> dict[str, Any]:
    active, inactive = capsule._active, 1 - capsule._active
    bindings: list[TensorBinding] = []
    bindings.extend(module_bindings(capsule._slots[active], prefix="active"))
    bindings.extend(module_bindings(capsule._slots[inactive], prefix="inactive"))
    bindings.extend(gradient_bindings(capsule._slots[active], category="active_grad"))
    bindings.extend(gradient_bindings(capsule._slots[inactive], category="inactive_grad"))
    bindings.extend(tensor_tree_bindings(
        capsule._persistent[active], prefix="active:persistent", category="active_persistent",
    ))
    bindings.extend(tensor_tree_bindings(
        capsule._persistent[inactive], prefix="inactive:persistent", category="inactive_persistent",
    ))
    bindings.extend(optimizer_bindings(optimizer))
    for request_id, (_, _, replay_output) in capsule._receipts.items():
        bindings.extend(tensor_tree_bindings(
            replay_output, prefix=f"replay:{request_id}", category="replay_output",
        ))
    if returned_output is not None:
        bindings.extend(tensor_tree_bindings(
            returned_output, prefix="returned", category="returned_output",
        ))
    derived, derived_notes = derived_layout_bindings(capsule._slots[active])
    bindings.extend(derived)
    inventory = storage_inventory(bindings)
    return {
        "active_slot": active,
        "inventory": inventory,
        "replay_entries": len(capsule._receipts),
        "replay_output_bytes_counter": int(capsule._replay_output_bytes),
        "derived_notes": derived_notes,
    }


def cuda_snapshot(
    device: torch.device | str = "cuda:0", *, phase: str | None = None,
) -> dict[str, Any]:
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        result = {"available": False, "reason": "CUDA unavailable"}
        if phase is not None:
            result["phase"] = phase
        return result
    torch.cuda.synchronize(device)
    result: dict[str, Any] = {
        "available": True, "device": str(device),
        "allocated": int(torch.cuda.memory_allocated(device)),
        "max_allocated": int(torch.cuda.max_memory_allocated(device)),
        "reserved": int(torch.cuda.memory_reserved(device)),
        "max_reserved": int(torch.cuda.max_memory_reserved(device)),
        "nvml": {"available": False},
    }
    if phase is not None:
        result["phase"] = phase
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            index = device.index if device.index is not None else torch.cuda.current_device()
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            process_used = sum(
                int(process.usedGpuMemory) for process in processes
                if int(process.pid) == os.getpid()
                and getattr(process, "usedGpuMemory", None) is not None
            )
            result["nvml"] = {
                "available": True, "device_index": index,
                "device_total": int(memory.total),
                "device_used": int(memory.used),
                "process_used": process_used,
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception as error:  # NVML is descriptive, not an execution gate.
        result["nvml"] = {
            "available": False,
            "error": f"{type(error).__name__}: {error}",
        }
    return result


def unexplained_residual(
    *, allocated_now: int, allocated_baseline: int, accounted_incremental: int,
) -> dict[str, Any]:
    allocator_incremental = max(0, int(allocated_now) - int(allocated_baseline))
    residual = allocator_incremental - int(accounted_incremental)
    return {
        "allocator_incremental": allocator_incremental,
        "accounted_incremental": int(accounted_incremental),
        "unexplained_residual": residual,
        "absolute_fraction_of_allocated": (
            abs(residual) / int(allocated_now) if allocated_now else 0.0
        ),
    }


def torchvision_resnet18_availability() -> dict[str, Any]:
    spec = importlib.util.find_spec("torchvision")
    if spec is None:
        return {
            "torchvision_available": False,
            "requirement": "torchvision>=0.19.0",
            "expected_revision": EXPECTED_TORCHVISION,
            "pretrained_weights_cached": False,
            "isolated_candidate_env": isolated_resnet_environment(),
        }
    try:
        import torchvision
        from torchvision.models import ResNet18_Weights
        weights = ResNet18_Weights.DEFAULT
        filename = Path(urlparse(weights.url).path).name
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / filename
        return {
            "torchvision_available": True,
            "torchvision_version": torchvision.__version__,
            "expected_revision": EXPECTED_TORCHVISION,
            "revision_matches": torchvision.__version__ == EXPECTED_TORCHVISION,
            "weights": str(weights), "weights_url": weights.url,
            "checkpoint": str(checkpoint),
            "pretrained_weights_cached": checkpoint.is_file(),
            "isolated_candidate_env": isolated_resnet_environment(),
        }
    except Exception as error:
        return {
            "torchvision_available": False,
            "import_error": f"{type(error).__name__}: {error}",
            "pretrained_weights_cached": False,
            "expected_revision": EXPECTED_TORCHVISION,
            "isolated_candidate_env": isolated_resnet_environment(),
        }


def isolated_resnet_environment() -> dict[str, Any]:
    root = RESNET_CANDIDATE_ENV.resolve()
    site_packages = root / "lib" / "python3.11" / "site-packages"
    distributions = sorted(path.name for path in site_packages.glob("torchvision-*.dist-info"))
    return {
        "path": str(root),
        "python_exists": (root / "bin" / "python").is_file(),
        "torchvision_distributions": distributions,
        "expected_distribution_present": any("0.23.0+cu128" in name for name in distributions),
        "note": "candidate isolated environment; this harness does not mutate it",
    }


def dense_word_lm_availability() -> dict[str, Any]:
    try:
        from experiments.g4.workloads import WORD_LM_ROOT
        required = [
            WORD_LM_ROOT / "model.py", WORD_LM_ROOT / "data.py",
            WORD_LM_ROOT / "data" / "wikitext-2" / "train.txt",
        ]
        return {
            "source_root": str(WORD_LM_ROOT),
            "required_files_present": all(path.is_file() for path in required),
            "required_files": {str(path): path.is_file() for path in required},
            "cuda_available": torch.cuda.is_available(),
            "cudnn_available": torch.backends.cudnn.is_available(),
            "torch_version": torch.__version__,
        }
    except Exception as error:
        return {"required_files_present": False, "error": f"{type(error).__name__}: {error}"}


def build_frozen_resnet18(device: torch.device | str, *, pretrained: bool) -> torch.nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18
    availability = torchvision_resnet18_availability()
    if pretrained and not availability.get("pretrained_weights_cached", False):
        raise FileNotFoundError("pretrained ResNet-18 weights are not locally cached")
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.train()
    return model.to(device)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--availability-only", action="store_true",
        help="report dependency/cache availability; never executes a study arm",
    )
    args = parser.parse_args()
    if not args.availability_only:
        parser.error(
            "confirmatory execution is intentionally not enabled in this accounting slice"
        )
    print(json.dumps({
        "status": "AVAILABILITY_ONLY_NOT_A_CONFIRMATORY_RESULT",
        "protocol_commit": PROTOCOL_COMMIT,
        "dense_word_lm": dense_word_lm_availability(),
        "resnet18": torchvision_resnet18_availability(),
    }, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
