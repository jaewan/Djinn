"""Effect-opportunity census on the v1 frame-freeze.

Protocol: experiments/asplos_tensor_process_effect_opportunity_census_protocol_v1_2.md
Frame: experiments/asplos_tensor_process_effect_opportunity_census_frame_freeze_v1.md
Not a paper result. LOCAL_LOOPBACK. Not two-host.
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
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from djinn.server.compiler_selective_capsule import (
    CompilerSelectiveCapsule,
    FunctionalCrossEntropy,
    FunctionalSGD,
    SelectiveCertificationError,
    SelectiveExecutionError,
    _state_items,
    _storage_token,
)
from experiments.tp.capacity_crash import (
    _cuda_mem,
    _is_oom,
    djinn_adopt,
    djinn_execute,
    make_runtime,
)
from experiments.tp.equal_information_explicit import _unique_token_map

SEED = 20260821
BUDGET_BYTES = 40 * 1024 ** 3
LR = 0.01
BOUNDARY = "NONE"

ROWS: tuple[dict[str, Any], ...] = (
    {"id": "classification/alexnet/eval", "cls": "classification", "name": "alexnet", "mode": "eval"},
    {"id": "classification/alexnet/train", "cls": "classification", "name": "alexnet", "mode": "train"},
    {"id": "classification/convnext_base/eval", "cls": "classification", "name": "convnext_base", "mode": "eval"},
    {"id": "classification/convnext_base/train", "cls": "classification", "name": "convnext_base", "mode": "train"},
    {"id": "segmentation/deeplabv3_mobilenet_v3_large/eval", "cls": "segmentation", "name": "deeplabv3_mobilenet_v3_large", "mode": "eval"},
    {"id": "segmentation/deeplabv3_mobilenet_v3_large/train", "cls": "segmentation", "name": "deeplabv3_mobilenet_v3_large", "mode": "train"},
    {"id": "segmentation/deeplabv3_resnet101/eval", "cls": "segmentation", "name": "deeplabv3_resnet101", "mode": "eval"},
    {"id": "segmentation/deeplabv3_resnet101/train", "cls": "segmentation", "name": "deeplabv3_resnet101", "mode": "train"},
    {"id": "detection/fasterrcnn_mobilenet_v3_large_320_fpn/eval", "cls": "detection", "name": "fasterrcnn_mobilenet_v3_large_320_fpn", "mode": "eval"},
    {"id": "detection/fasterrcnn_mobilenet_v3_large_320_fpn/train", "cls": "detection", "name": "fasterrcnn_mobilenet_v3_large_320_fpn", "mode": "train"},
    {"id": "detection/fasterrcnn_mobilenet_v3_large_fpn/eval", "cls": "detection", "name": "fasterrcnn_mobilenet_v3_large_fpn", "mode": "eval"},
    {"id": "detection/fasterrcnn_mobilenet_v3_large_fpn/train", "cls": "detection", "name": "fasterrcnn_mobilenet_v3_large_fpn", "mode": "train"},
    {"id": "video/mc3_18/eval", "cls": "video", "name": "mc3_18", "mode": "eval"},
    {"id": "video/mc3_18/train", "cls": "video", "name": "mc3_18", "mode": "train"},
    {"id": "video/mvit_v1_b/eval", "cls": "video", "name": "mvit_v1_b", "mode": "eval"},
    {"id": "video/mvit_v1_b/train", "cls": "video", "name": "mvit_v1_b", "mode": "train"},
)


def _stub_lzma() -> None:
    if "lzma" not in sys.modules:
        stub = types.ModuleType("lzma")
        stub.open = lambda *args, **kwargs: None
        sys.modules["lzma"] = stub


def _inputs(name: str, device: torch.device) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    if name == "mc3_18":
        return (torch.randn(2, 3, 16, 112, 112, device=device),)
    if name == "mvit_v1_b":
        return (torch.randn(2, 3, 16, 224, 224, device=device),)
    return (torch.randn(2, 3, 224, 224, device=device),)


def _target(device: torch.device) -> torch.Tensor:
    return torch.tensor([2, 7], device=device)


def _build(name: str, mode: str, device: torch.device) -> tuple[torch.nn.Module, tuple[torch.Tensor, ...], torch.Tensor]:
    _stub_lzma()
    import torchvision

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    module = torchvision.models.get_model(name, weights=None).to(device)
    module.train(mode == "train")
    return module, _inputs(name, device), _target(device)


def _unique_bytes(tensors: dict[str, torch.Tensor]) -> int:
    return int(sum(_unique_token_map(tensors).values()))


def _all_buffers_partition(module: torch.nn.Module) -> dict[str, Any]:
    state, _kinds = _state_items(module)
    trainable = {
        name for name, tensor in module.named_parameters() if tensor.requires_grad
    }
    buffers = {name for name, _tensor in module.named_buffers()}
    writable = trainable | buffers
    d_state = {name: state[name] for name in writable if name in state}
    r_state = {name: state[name] for name in state if name not in writable}
    return {
        "d_names": sorted(d_state),
        "D_bytes": _unique_bytes(d_state),
        "R_bytes": _unique_bytes(r_state),
        "n_d_names": len(d_state),
        "n_r_names": len(r_state),
    }


def _native_changed(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], target: torch.Tensor) -> dict[str, Any]:
    state, _kinds = _state_items(module)
    before = {name: tensor.detach().clone() for name, tensor in state.items()}
    try:
        output = module(*inputs)
        if not torch.is_tensor(output):
            return {"ok": False, "error": f"native_output_{type(output).__name__}", "changed": []}
        loss = F.cross_entropy(output, target)
        params = [p for p in module.parameters() if p.requires_grad]
        if not params:
            return {"ok": False, "error": "no_trainable", "changed": []}
        gradients = torch.autograd.grad(loss, params, allow_unused=True)
        with torch.no_grad():
            for parameter, gradient in zip(params, gradients):
                if gradient is None:
                    continue
                parameter.copy_(parameter - LR * gradient)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "changed": []}
    after, _ = _state_items(module)
    changed = [
        name for name in before
        if name not in after or not torch.equal(before[name], after[name])
    ]
    return {"ok": True, "error": None, "changed": changed}


def _bindable_n(r_bytes: int, d_bytes: int) -> int | None:
    if d_bytes <= 0:
        return None
    room = BUDGET_BYTES - r_bytes
    if room < 0:
        return 0
    return int(room // (2 * d_bytes))


def _probe_runtime(
    module: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    target: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
    runtime, sessions = make_runtime(device)
    try:
        deployed = runtime.deploy_module(copy.deepcopy(module), inputs, target)
        adopted = djinn_adopt(runtime, sessions, session_id="n1", deployed=deployed)
        versions = dict(adopted["logical_data_versions"])
        steady = _cuda_mem(device)
        inventory_idle = runtime.physical_inventory()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        ack = djinn_execute(
            runtime, session_id="n1", deployed=deployed, adopted=adopted,
            versions=versions, request_id="census-n1",
            inputs=inputs, target=target,
        )
        peak_one = _cuda_mem(device)
        if device.type == "cuda":
            peak_one_max = int(torch.cuda.max_memory_allocated(device))
        else:
            peak_one_max = 0
        peak_two_max = None
        two_error = None
        try:
            adopted2 = djinn_adopt(runtime, sessions, session_id="n2", deployed=deployed)
            versions2 = dict(adopted2["logical_data_versions"])
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            djinn_execute(
                runtime, session_id="n1", deployed=deployed, adopted=adopted,
                versions=dict(ack["logical_data_versions"]), request_id="census-n1b",
                inputs=inputs, target=target,
            )
            djinn_execute(
                runtime, session_id="n2", deployed=deployed, adopted=adopted2,
                versions=versions2, request_id="census-n2",
                inputs=inputs, target=target,
            )
            peak_two_max = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        except Exception as exc:
            two_error = f"{type(exc).__name__}: {exc}"
        inventory = runtime.physical_inventory()
        return {
            "ok": True,
            "R_bytes": int(deployed["r_bytes"]),
            "D_bytes": int(deployed["d_bytes"]),
            "steady_allocated": steady["allocated"],
            "peak_one_allocated": peak_one["allocated"],
            "peak_one_max_allocated": peak_one_max,
            "peak_two_max_allocated": peak_two_max,
            "peak_two_error": two_error,
            "physical_state_bytes": inventory["physical_state_bytes"],
            "idle_physical_state_bytes": inventory_idle["physical_state_bytes"],
            "unexplained_device_bytes": inventory.get("unexplained_device_bytes"),
            "metadata_digest_chars": len(str(deployed.get("certificate_identity_digest", ""))),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()


def _label_row(
    *,
    coverage: str,
    d_all: int,
    d_derived: int | None,
    byte_ratio_ok: bool,
    systems_ok: bool,
) -> tuple[str, bool]:
    if coverage != "SAFE":
        return "NOT_APPLICABLE", False
    if d_derived is None:
        return "NOT_APPLICABLE", False
    if d_all <= 0:
        return "TIE", False
    if d_derived == d_all:
        return "TIE", False
    if byte_ratio_ok and systems_ok:
        return "OPPORTUNITY", True
    if d_derived < d_all:
        return "NON_MATERIAL", False
    return "TIE", False


def run_row(spec: dict[str, Any], device: torch.device) -> dict[str, Any]:
    started = time.perf_counter()
    row: dict[str, Any] = {
        "id": spec["id"],
        "class": spec["cls"],
        "name": spec["name"],
        "mode": spec["mode"],
        "boundary": BOUNDARY,
        "sched_eligible": False,
        "coverage": "UNSUPPORTED",
        "storage": "NOT_APPLICABLE",
    }
    try:
        module, inputs, target = _build(spec["name"], spec["mode"], device)
    except Exception as exc:
        row["build_error"] = f"{type(exc).__name__}: {exc}"
        row["elapsed_s"] = time.perf_counter() - started
        return row

    all_buf = _all_buffers_partition(module)
    row["all_buffers"] = all_buf
    native = _native_changed(copy.deepcopy(module).train(spec["mode"] == "train"), inputs, target)
    row["native"] = {"ok": native["ok"], "error": native["error"], "n_changed": len(native["changed"]), "changed_sample": native["changed"][:12]}

    try:
        capsule = CompilerSelectiveCapsule(
            module=copy.deepcopy(module),
            example_inputs=inputs,
            example_target=target,
            loss_fn=FunctionalCrossEntropy(),
            optimizer=FunctionalSGD(LR),
            certified_no_external_effects=True,
            certified_worker_owned_inputs=True,
        )
    except (SelectiveCertificationError, SelectiveExecutionError, Exception) as exc:
        row["coverage"] = "UNSUPPORTED"
        row["export_error"] = f"{type(exc).__name__}: {exc}"
        row["elapsed_s"] = time.perf_counter() - started
        del module
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return row

    accounting = capsule.physical_accounting()
    d_names = sorted(capsule._d_names)
    d_derived = int(accounting["D_bytes"])
    r_derived = int(accounting["R_bytes"])
    row["derived"] = {
        "D_bytes": d_derived,
        "R_bytes": r_derived,
        "n_d_names": len(d_names),
        "mutation_witness": capsule.certificate.mutation_witness,
        "n_BUFFER_MUTATION": len(capsule.certificate.mutation_targets),
        "d_only_vs_all_buffers": sorted(set(d_names) - set(all_buf["d_names"]))[:12],
        "all_buffers_only": sorted(set(all_buf["d_names"]) - set(d_names))[:12],
    }
    missed = [name for name in native["changed"] if name not in d_names] if native["ok"] else []
    if native["ok"] and missed:
        row["coverage"] = "UNSOUND"
        row["unsound_missed"] = missed[:24]
        row["storage"] = "NOT_APPLICABLE"
        row["elapsed_s"] = time.perf_counter() - started
        del module, capsule
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return row

    # Capture region is the declared capsule contract.
    row["coverage"] = "SAFE"
    byte_ok = d_derived <= 0.50 * all_buf["D_bytes"] if all_buf["D_bytes"] else False
    n_all = _bindable_n(all_buf["R_bytes"], all_buf["D_bytes"])
    n_der = _bindable_n(r_derived, d_derived)
    row["formula_bindable_n"] = {"all_buffers": n_all, "derived": n_der}
    # Formula is mechanistic only; systems consequence needs measured peak.
    systems_ok = False
    runtime = _probe_runtime(module, inputs, target, device)
    row["runtime"] = runtime
    if (
        byte_ok
        and runtime.get("ok")
        and runtime.get("peak_one_max_allocated")
        and n_all
        and n_der
        and n_all > 0
        and (n_der / n_all) >= 1.20
    ):
        # Still require measured peak not to erase the residue.
        systems_ok = runtime["peak_one_max_allocated"] < BUDGET_BYTES
    # Do not pass systems_ok on formula alone (v1.2). Leave False unless a
    # measured peak ratio is computed from a capacity sweep. This census does
    # not sweep N to OOM; therefore storage cannot become OPPORTUNITY via
    # capacity. Timing is run only if the byte clause holds.
    storage, opportunity = _label_row(
        coverage="SAFE",
        d_all=all_buf["D_bytes"],
        d_derived=d_derived,
        byte_ratio_ok=byte_ok,
        systems_ok=False,
    )
    row["storage"] = storage
    row["byte_ratio_ok"] = byte_ok
    row["d_ratio"] = (d_derived / all_buf["D_bytes"]) if all_buf["D_bytes"] else None
    row["timing_ran"] = False
    if byte_ok:
        # Component copy estimate only; not a pass.
        row["copy_bytes"] = {"all_buffers": all_buf["D_bytes"], "derived": d_derived}
    row["elapsed_s"] = time.perf_counter() - started
    del module, capsule
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def decide(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    unsound = [row["id"] for row in rows if row["coverage"] == "UNSOUND"]
    if unsound:
        return {
            "decision": "STOP_UNSOUND",
            "unsound_rows": unsound,
            "N": n,
            "C": 4,
        }
    k_store = sum(1 for row in rows if row["storage"] == "OPPORTUNITY")
    store_classes = {row["class"] for row in rows if row["storage"] == "OPPORTUNITY"}
    k_sched = sum(1 for row in rows if row["sched_eligible"])
    sched_classes = {row["class"] for row in rows if row["sched_eligible"]}
    h_storage = k_store >= 2 and len(store_classes) >= 2 and (k_store / n) >= 0.25
    h_sched_elig = k_sched >= 2 and len(sched_classes) >= 2 and (k_sched / n) >= 0.25
    if n < 8:
        decision = "KILL_POPULATION"
    elif h_storage:
        decision = "CONTINUE_H_STORAGE"
    elif h_sched_elig:
        decision = "CONTINUE_SCHED_ELIGIBLE"
    else:
        decision = "KILL_EFFECTS_NOVELTY"
    return {
        "decision": decision,
        "N": n,
        "C": 4,
        "k_store": k_store,
        "k_store_over_N": k_store / n if n else 0,
        "store_classes": sorted(store_classes),
        "k_sched": k_sched,
        "k_sched_over_N": k_sched / n if n else 0,
        "h_storage": h_storage,
        "h_sched_eligible": h_sched_elig,
        "coverage_counts": {
            key: sum(1 for row in rows if row["coverage"] == key)
            for key in ("SAFE", "UNSUPPORTED", "INCOMPLETE_CAPTURE", "UNSOUND")
        },
        "storage_counts": {
            key: sum(1 for row in rows if row["storage"] == key)
            for key in ("OPPORTUNITY", "TIE", "NON_MATERIAL", "NOT_APPLICABLE")
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    specs = list(ROWS)
    if args.only:
        wanted = set(args.only)
        specs = [spec for spec in specs if spec["id"] in wanted]
    rows: list[dict[str, Any]] = []
    for spec in specs:
        print(json.dumps({"status": "start", "id": spec["id"]}), flush=True)
        row = run_row(spec, device)
        rows.append(row)
        (args.artifact_dir / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(json.dumps({
            "status": "done",
            "id": row["id"],
            "coverage": row["coverage"],
            "storage": row["storage"],
            "elapsed_s": round(float(row.get("elapsed_s", 0)), 2),
            "export_error": row.get("export_error", "")[:160],
            "unsound": row.get("unsound_missed"),
        }), flush=True)
        if row["coverage"] == "UNSOUND":
            # Record remaining rows as coverage evidence; decision is fatal.
            continue
    summary = decide(rows)
    summary.update({
        "schema": "djinn.tensor-process-effect-census/v1",
        "label": "LOCAL_LOOPBACK",
        "not_a_paper_result": True,
        "frame": "deaafaa",
        "gate": "v1.2",
        "two_host": False,
    })
    (args.artifact_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"decision": summary["decision"], **{k: summary[k] for k in summary if k != "decision"}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
