"""B3 export-only application probes. Not a capacity campaign. Not a paper result.

Protocol: experiments/asplos_tensor_process_b3_application_probe_protocol_v1.md
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from djinn.server.compiler_selective_capsule import (
    CompilerSelectiveCapsule,
    FunctionalCrossEntropy,
    FunctionalSGD,
)

BUDGET_BYTES = 40 * 1024 ** 3
SEED = 20260821
PRIOR_HARNESS_MAX_N = 768  # ResNet-18 capacity campaign; not a new sweep.
TRUSTED = {
    "certified_no_external_effects": True,
    "certified_worker_owned_inputs": True,
}
CANDIDATES = (
    "resnet18",
    "resnet50",
    "wide_resnet101_2",
    "efficientnet_b3",
    "efficientnet_b7",
)


def _stub_lzma() -> None:
    if "lzma" not in sys.modules:
        stub = types.ModuleType("lzma")
        stub.open = lambda *args, **kwargs: None
        sys.modules["lzma"] = stub


def _replace_head(module: torch.nn.Module, device: torch.device) -> None:
    if hasattr(module, "fc") and isinstance(module.fc, torch.nn.Linear):
        module.fc = torch.nn.Linear(module.fc.in_features, 10, device=device)
        return
    if hasattr(module, "classifier"):
        classifier = module.classifier
        if isinstance(classifier, torch.nn.Sequential) and isinstance(
            classifier[-1], torch.nn.Linear,
        ):
            last = classifier[-1]
            classifier[-1] = torch.nn.Linear(last.in_features, 10, device=device)
            return
        if isinstance(classifier, torch.nn.Linear):
            module.classifier = torch.nn.Linear(
                classifier.in_features, 10, device=device,
            )
            return
    raise RuntimeError(f"unsupported classifier layout: {type(module)}")


def build_trunk(name: str, device: torch.device, *, eval_mode: bool) -> tuple[
    torch.nn.Module, tuple[torch.Tensor, ...], torch.Tensor,
]:
    _stub_lzma()
    import torchvision

    constructor: Callable[..., torch.nn.Module] = {
        "resnet18": torchvision.models.resnet18,
        "resnet50": torchvision.models.resnet50,
        "wide_resnet101_2": torchvision.models.wide_resnet101_2,
        "efficientnet_b3": torchvision.models.efficientnet_b3,
        "efficientnet_b7": torchvision.models.efficientnet_b7,
    }[name]
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    module = constructor(weights=None).to(device)
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    _replace_head(module, device)
    module.train(not eval_mode)
    inputs = torch.randn(2, 3, 224, 224, device=device)
    target = torch.tensor([2, 7], device=device)
    return module, (inputs,), target


def _probe_one(
    name: str, device: torch.device, *, eval_mode: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    module, inputs, target = build_trunk(name, device, eval_mode=eval_mode)
    n_bn = sum(
        1 for submodule in module.modules()
        if type(submodule).__name__.startswith("BatchNorm")
    )
    capsule = CompilerSelectiveCapsule(
        module=module,
        example_inputs=inputs,
        example_target=target,
        loss_fn=FunctionalCrossEntropy(),
        optimizer=FunctionalSGD(0.01),
        **TRUSTED,
    )
    accounting = capsule.physical_accounting()
    r_bytes = int(accounting["R_bytes"])
    d_bytes = int(accounting["D_bytes"])
    n_for_r = int(math.ceil(BUDGET_BYTES / r_bytes)) if r_bytes else None
    shared = None
    unshared = None
    if n_for_r is not None:
        shared = r_bytes + 2 * n_for_r * d_bytes
        unshared = n_for_r * r_bytes + 2 * n_for_r * d_bytes
    mutations = list(capsule.certificate.mutation_targets)
    row = {
        "name": name,
        "eval_mode": eval_mode,
        "mutation_witness": capsule.certificate.mutation_witness,
        "n_BUFFER_MUTATION": len(mutations),
        "mutation_name_sample": mutations[:12],
        "trainable": list(capsule.certificate.trainable_targets),
        "n_batchnorm_modules": n_bn,
        "r_groups": len(capsule.certificate.r_groups),
        "d_groups": len(capsule.certificate.d_groups),
        "R_bytes": r_bytes,
        "D_bytes": d_bytes,
        "N_for_40GiB_R": n_for_r,
        "shared_at_that_N": shared,
        "unshared_at_that_N": unshared,
        "clone_binds": bool(unshared is not None and unshared > BUDGET_BYTES),
        "shared_fits": bool(shared is not None and shared <= BUDGET_BYTES),
        "n_exceeds_prior_harness": bool(
            n_for_r is not None and n_for_r > PRIOR_HARNESS_MAX_N
        ),
        "ineligible_reference": name == "resnet18",
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
    del capsule, module, inputs, target
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    args.artifact.parent.mkdir(parents=True, exist_ok=True)

    def persist(decision: str | None = None) -> dict[str, Any]:
        eligible = [
            row for row in rows
            if not row["eval_mode"]
            and not row["ineligible_reference"]
            and row["mutation_witness"] == "present"
            and row["clone_binds"]
            and row["shared_fits"]
        ]
        eval_absent = {
            row["name"] for row in rows
            if row["eval_mode"] and row["mutation_witness"] == "absent"
        }
        if decision is None:
            if not eligible:
                decision = "B3_NO_BIND"
            elif any(row["name"] in eval_absent for row in eligible):
                decision = "POLICY_SAFE_IF_EVAL"
            else:
                decision = "B3_ELIGIBLE_TRAIN_AND_EVAL"
        payload = {
            "schema": "djinn.tensor-process-b3-probe/v1",
            "label": "LOCAL_LOOPBACK",
            "not_a_paper_result": True,
            "not_a_capacity_campaign": True,
            "device": str(device),
            "budget_bytes": BUDGET_BYTES,
            "seed": SEED,
            "prior_harness_max_N": PRIOR_HARNESS_MAX_N,
            "rows": rows,
            "errors": errors,
            "eligible_train": [row["name"] for row in eligible],
            "decision": decision,
        }
        args.artifact.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    persist("IN_PROGRESS")
    for name in CANDIDATES:
        for eval_mode in (False, True):
            label = f"{name}/{'eval' if eval_mode else 'train'}"
            try:
                row = _probe_one(name, device, eval_mode=eval_mode)
                rows.append(row)
                print(json.dumps({"ok": label, **{
                    k: row[k] for k in (
                        "mutation_witness", "n_BUFFER_MUTATION", "R_bytes",
                        "D_bytes", "N_for_40GiB_R", "clone_binds", "shared_fits",
                        "n_exceeds_prior_harness", "elapsed_s",
                    )
                }}), flush=True)
            except Exception as exc:
                errors.append({
                    "name": name, "eval_mode": eval_mode,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(json.dumps({"fail": label, "error": str(exc)}), flush=True)
            persist("IN_PROGRESS")
    payload = persist()
    print(json.dumps({
        "decision": payload["decision"],
        "eligible_train": payload["eligible_train"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
