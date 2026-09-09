"""C0 export-only QAT observer probe. Not a capacity campaign. Not a paper result.

Protocol: experiments/asplos_tensor_process_c0_qat_observer_probe_protocol_v1.md
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from djinn.server.compiler_selective_capsule import (
    CompilerSelectiveCapsule,
    FunctionalCrossEntropy,
    FunctionalSGD,
    SelectiveCertificationError,
)

SEED = 20260821
TRUSTED = {
    "certified_no_external_effects": True,
    "certified_worker_owned_inputs": True,
}
STAT_SUFFIXES = ("min_val", "max_val", "histogram")


def _stub_lzma() -> None:
    if "lzma" not in sys.modules:
        stub = types.ModuleType("lzma")
        stub.open = lambda *args, **kwargs: None
        sys.modules["lzma"] = stub


class TinyConvHead(nn.Module):
    """One conv, optional observer/fakequant, trainable 10-way head. No BatchNorm."""

    def __init__(
        self,
        *,
        observer: nn.Module | None = None,
        fakequant: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.observer = observer
        self.fakequant = fakequant
        self.fc = nn.Linear(8, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.observer is not None:
            x = self.observer(x)
        if self.fakequant is not None:
            x = self.fakequant(x)
        x = x.mean(dim=(2, 3))
        return self.fc(x)


def _observer_stat_buffers(module: nn.Module) -> list[str]:
    names = []
    for name, _tensor in module.named_buffers():
        if name == "observer" or name == "fakequant":
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in STAT_SUFFIXES or name.endswith(STAT_SUFFIXES):
            names.append(name)
    return names


def _freeze_except_head(module: nn.Module) -> None:
    for name, parameter in module.named_parameters():
        parameter.requires_grad_(name == "fc.weight" or name == "fc.bias")


def _seed(device: torch.device) -> None:
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)


def _example_batch(device: torch.device) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    inputs = torch.randn(2, 3, 16, 16, device=device)
    target = torch.tensor([2, 7], device=device)
    return (inputs,), target


def build_candidate(name: str, device: torch.device) -> tuple[nn.Module, str]:
    """Return (module, eval_or_disable tag). May raise on prepare/construct."""
    from torch.ao.quantization.fake_quantize import FakeQuantize, disable_observer
    from torch.ao.quantization.observer import (
        HistogramObserver,
        MinMaxObserver,
        MovingAverageMinMaxObserver,
    )

    _seed(device)
    if name == "tiny_plain":
        module = TinyConvHead()
        _freeze_except_head(module)
        module.train()
        return module.to(device), "control"

    if name == "tiny_minmax_calibrate":
        module = TinyConvHead(observer=MinMaxObserver())
        _freeze_except_head(module)
        module.train()
        return module.to(device), "calibrate"
    if name == "tiny_minmax_eval":
        module = TinyConvHead(observer=MinMaxObserver())
        _freeze_except_head(module)
        module.eval()
        return module.to(device), "eval"

    if name == "tiny_ma_minmax_calibrate":
        module = TinyConvHead(observer=MovingAverageMinMaxObserver())
        _freeze_except_head(module)
        module.train()
        return module.to(device), "calibrate"

    if name == "tiny_histogram_calibrate":
        module = TinyConvHead(observer=HistogramObserver())
        _freeze_except_head(module)
        module.train()
        return module.to(device), "calibrate"

    if name.startswith("tiny_fakequant_"):
        fakequant = FakeQuantize(
            observer=MinMaxObserver, quant_min=0, quant_max=255,
        )
        module = TinyConvHead(fakequant=fakequant)
        _freeze_except_head(module)
        module.to(device)
        if name == "tiny_fakequant_calibrate":
            module.train()
            return module, "calibrate"
        if name == "tiny_fakequant_eval":
            module.eval()
            return module, "eval"
        if name == "tiny_fakequant_observers_disabled":
            module.train()
            module.apply(disable_observer)
            return module, "observers_disabled"
        raise ValueError(name)

    if name.startswith("tiny_prepare_qat_"):
        from torch.ao.quantization import get_default_qat_qconfig, prepare_qat

        module = TinyConvHead()
        module.train()
        module.qconfig = get_default_qat_qconfig()
        prepared = prepare_qat(module, inplace=False)
        _freeze_except_head(prepared)
        prepared.to(device)
        if name == "tiny_prepare_qat_calibrate":
            prepared.train()
            return prepared, "calibrate"
        if name == "tiny_prepare_qat_eval":
            prepared.eval()
            return prepared, "eval"
        if name == "tiny_prepare_qat_observers_disabled":
            prepared.train()
            prepared.apply(disable_observer)
            return prepared, "observers_disabled"
        raise ValueError(name)

    raise ValueError(f"unknown candidate {name}")


CANDIDATES = (
    "tiny_plain",
    "tiny_minmax_calibrate",
    "tiny_minmax_eval",
    "tiny_ma_minmax_calibrate",
    "tiny_histogram_calibrate",
    "tiny_fakequant_calibrate",
    "tiny_fakequant_eval",
    "tiny_fakequant_observers_disabled",
    "tiny_prepare_qat_calibrate",
    "tiny_prepare_qat_eval",
    "tiny_prepare_qat_observers_disabled",
)


def _family(name: str) -> str:
    for prefix in (
        "tiny_prepare_qat",
        "tiny_fakequant",
        "tiny_minmax",
        "tiny_ma_minmax",
        "tiny_histogram",
        "tiny_plain",
    ):
        if name.startswith(prefix):
            return prefix
    return name


def _probe_one(name: str, device: torch.device) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        module, eval_or_disable = build_candidate(name, device)
    except Exception as exc:
        return {
            "name": name,
            "admitted": False,
            "error": f"{type(exc).__name__}: {exc}",
            "mutation_witness": "",
            "n_BUFFER_MUTATION": None,
            "mutation_name_sample": [],
            "observer_stat_buffers": [],
            "observer_stats_in_mutations": [],
            "observers_land": "",
            "trainable": [],
            "R_bytes": None,
            "D_bytes": None,
            "eval_or_disable": "",
            "device": str(device),
            "elapsed_s": round(time.perf_counter() - started, 3),
            "row_label": "",
            "phase": "construct",
        }

    stat_buffers = _observer_stat_buffers(module)
    inputs, target = _example_batch(device)
    try:
        capsule = CompilerSelectiveCapsule(
            module=module,
            example_inputs=inputs,
            example_target=target,
            loss_fn=FunctionalCrossEntropy(),
            optimizer=FunctionalSGD(0.01),
            **TRUSTED,
        )
    except SelectiveCertificationError as exc:
        row = {
            "name": name,
            "admitted": False,
            "error": f"SelectiveCertificationError: {exc}",
            "mutation_witness": "",
            "n_BUFFER_MUTATION": None,
            "mutation_name_sample": [],
            "observer_stat_buffers": stat_buffers,
            "observer_stats_in_mutations": [],
            "observers_land": "",
            "trainable": [],
            "R_bytes": None,
            "D_bytes": None,
            "eval_or_disable": eval_or_disable,
            "device": str(device),
            "elapsed_s": round(time.perf_counter() - started, 3),
            "row_label": "C0_REFUSE",
            "phase": "certify",
        }
        del module, inputs, target
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return row
    except Exception as exc:
        row = {
            "name": name,
            "admitted": False,
            "error": f"{type(exc).__name__}: {exc}",
            "mutation_witness": "",
            "n_BUFFER_MUTATION": None,
            "mutation_name_sample": [],
            "observer_stat_buffers": stat_buffers,
            "observer_stats_in_mutations": [],
            "observers_land": "",
            "trainable": [],
            "R_bytes": None,
            "D_bytes": None,
            "eval_or_disable": eval_or_disable,
            "device": str(device),
            "elapsed_s": round(time.perf_counter() - started, 3),
            "row_label": "C0_REFUSE",
            "phase": "certify",
        }
        del module, inputs, target
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return row

    accounting = capsule.physical_accounting()
    mutations = list(capsule.certificate.mutation_targets)
    stats_in = [item for item in stat_buffers if item in mutations]
    if stats_in:
        land = "D"
    elif stat_buffers:
        land = "R"
    else:
        land = "none"
    row = {
        "name": name,
        "admitted": True,
        "error": "",
        "mutation_witness": capsule.certificate.mutation_witness,
        "n_BUFFER_MUTATION": len(mutations),
        "mutation_name_sample": mutations[:12],
        "observer_stat_buffers": stat_buffers,
        "observer_stats_in_mutations": stats_in,
        "observers_land": land,
        "trainable": list(capsule.certificate.trainable_targets),
        "R_bytes": int(accounting["R_bytes"]),
        "D_bytes": int(accounting["D_bytes"]),
        "eval_or_disable": eval_or_disable,
        "device": str(device),
        "elapsed_s": round(time.perf_counter() - started, 3),
        "row_label": "",
        "phase": "certify",
    }
    del capsule, module, inputs, target
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def _overall_decision(rows: list[dict[str, Any]]) -> str:
    calibrate = [
        row for row in rows
        if row.get("eval_or_disable") == "calibrate"
    ]
    if any(row.get("row_label") == "C0_OBSERVERS_IN_D" for row in calibrate):
        return "C0_OBSERVERS_IN_D"
    constructed = [row for row in calibrate if row.get("eval_or_disable") == "calibrate"]
    if constructed and all(
        row.get("row_label") == "C0_NOT_IN_GRAPH" for row in constructed
    ):
        return "C0_NOT_IN_GRAPH"
    if constructed and all(
        row.get("row_label") == "C0_REFUSE" or not row.get("admitted")
        for row in constructed
    ):
        return "C0_REFUSE"
    if not constructed:
        return "C0_REFUSE"
    return "C0_REFUSE"


def _assign_row_labels(rows: list[dict[str, Any]]) -> None:
    calibrate_in_d = {
        _family(row["name"])
        for row in rows
        if row.get("eval_or_disable") == "calibrate"
        and row.get("admitted")
        and row.get("observers_land") == "D"
    }
    for row in rows:
        if row.get("row_label") == "C0_REFUSE":
            continue
        if not row.get("admitted"):
            if row.get("phase") == "construct":
                row["row_label"] = ""
            else:
                row["row_label"] = "C0_REFUSE"
            continue
        land = row.get("observers_land") or ""
        tag = row.get("eval_or_disable") or ""
        if tag == "control":
            row["row_label"] = "CONTROL"
            continue
        if land == "D":
            row["row_label"] = "C0_OBSERVERS_IN_D"
            continue
        disabled_escape = (
            tag in {"eval", "observers_disabled"}
            and _family(row["name"]) in calibrate_in_d
            and land in {"R", "none"}
        )
        if disabled_escape:
            row["row_label"] = "C0_POLICY_SAFE_IF_DISABLED"
            continue
        if land in {"R", "none"}:
            row["row_label"] = "C0_NOT_IN_GRAPH"
            continue
        row["row_label"] = ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    _stub_lzma()

    def persist(decision: str | None = None) -> dict[str, Any]:
        labeled = [dict(row) for row in rows]
        _assign_row_labels(labeled)
        payload = {
            "schema": "djinn.tensor-process-c0-qat-observer-probe/v1",
            "label": "LOCAL_LOOPBACK",
            "not_a_paper_result": True,
            "not_a_capacity_campaign": True,
            "b4_authorized": False,
            "torch": torch.__version__,
            "device": str(device),
            "seed": SEED,
            "pinned_classes": {
                "MinMaxObserver": "torch.ao.quantization.observer.MinMaxObserver",
                "MovingAverageMinMaxObserver": (
                    "torch.ao.quantization.observer.MovingAverageMinMaxObserver"
                ),
                "HistogramObserver": "torch.ao.quantization.observer.HistogramObserver",
                "FakeQuantize": "torch.ao.quantization.fake_quantize.FakeQuantize",
                "FusedMovingAvgObsFakeQuantize": (
                    "torch.ao.quantization.fake_quantize.FusedMovingAvgObsFakeQuantize"
                ),
            },
            "rows": labeled,
            "decision": decision if decision is not None else _overall_decision(labeled),
        }
        args.artifact.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    persist("IN_PROGRESS")
    for name in CANDIDATES:
        row = _probe_one(name, device)
        rows.append(row)
        print(json.dumps({
            "row": name,
            "admitted": row["admitted"],
            "error": row["error"][:240] if row["error"] else "",
            "mutation_witness": row["mutation_witness"],
            "n_BUFFER_MUTATION": row["n_BUFFER_MUTATION"],
            "observers_land": row["observers_land"],
            "observer_stats_in_mutations": row["observer_stats_in_mutations"],
            "R_bytes": row["R_bytes"],
            "D_bytes": row["D_bytes"],
            "elapsed_s": row["elapsed_s"],
        }), flush=True)
        persist("IN_PROGRESS")
    payload = persist()
    print(json.dumps({
        "decision": payload["decision"],
        "device": payload["device"],
        "n_rows": len(payload["rows"]),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
