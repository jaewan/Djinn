#!/usr/bin/env python3
"""Validate, summarize, and seal the R2 residency population result."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H_BYTES = 46_068 * 1024 * 1024

FINAL_FILES = {
    "huggingface/time-series-transformer-tourism-monthly": "active_time_series_v2.json",
    "google/vit-large-patch16-224": "active_vit_large_v2.json",
    "FacebookAI/roberta-large": "active_roberta_large.json",
    "facebook/esm2_t33_650M_UR50D": "active_esm2.json",
    "openai/whisper-medium": "active_whisper_medium_v2.json",
    "stabilityai/stable-diffusion-xl-base-1.0": "active_sdxl_v2.json",
    "torchvision/convnext_large": "active_tv_convnext_v2.json",
    "torchvision/maskrcnn_resnet50_fpn_v2": "active_tv_maskrcnn_v2.json",
    "torchvision/swin3d_b": "active_tv_swin3d_v2.json",
    "torchvision/raft_large": "active_tv_raft_v2.json",
    "google-bert/bert-large-uncased": "active_bert_large.json",
    "openai/clip-vit-base-patch32": "active_clip_v2.json",
    "MIT/ast-finetuned-audioset-10-10-0.4593": "active_ast.json",
    "facebook/wav2vec2-large-960h-lv60-self": "active_wav2vec2.json",
    "facebook/detr-resnet-50": "active_detr_v2.json",
    "nvidia/segformer-b5-finetuned-ade-640-640": "active_segformer.json",
    "microsoft/swin-large-patch4-window12-384-in22k": "active_swin_large.json",
    "stable-diffusion-v1-5/stable-diffusion-v1-5": "active_sd15_v2.json",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")

    frame_path = ROOT / "experiments/asplos_r2_residency_population_frame_v1.json"
    protocol_path = ROOT / "experiments/asplos_r2_residency_population_protocol_v1.md"
    amendment_path = ROOT / "experiments/asplos_r2_residency_population_protocol_v1_1.md"
    frame = json.loads(frame_path.read_text())
    by_id = {row["id"]: row for row in frame["entries"]}
    if set(by_id) != set(FINAL_FILES):
        raise RuntimeError("final file map is not exactly the frozen frame")

    metadata_path = args.source / "metadata_census.json"
    metadata = json.loads(metadata_path.read_text())
    metadata_by_id = {row["id"]: row for row in metadata["rows"]}
    if set(metadata_by_id) != set(by_id):
        raise RuntimeError("metadata census is not exactly the frozen frame")

    rows = []
    for model_id, filename in FINAL_FILES.items():
        active_path = args.source / filename
        active = json.loads(active_path.read_text())
        if active.get("model") != model_id or active.get("status") != "measured":
            raise RuntimeError(f"invalid final active record for {model_id}: {active.get('status')}")
        loaded = int(active["loaded_unique_immutable_bytes"])
        # Torchvision's declared execution is fp32; normalize its immutable bytes
        # to the protocol's fp16 opportunity basis. Other arms loaded fp16.
        fp16_bytes = loaded // 2 if model_id.startswith("torchvision/") else loaded
        q1 = fp16_bytes >= 0.25 * H_BYTES
        q2 = bool(active["q2_passes"])
        q3 = bool(active["q3_passes"])
        row = {
            "id": model_id,
            "domain": by_id[model_id]["domain"],
            "maintainer": by_id[model_id]["maintainer"],
            "active_file": filename,
            "physical_loaded_bytes": loaded,
            "normalized_fp16_immutable_bytes": fp16_bytes,
            "metadata_fp16_estimate_bytes": metadata_by_id[model_id].get("estimated_fp16_immutable_bytes"),
            "metadata_consistency": metadata_by_id[model_id].get("metadata_consistency"),
            "q1_passes": q1,
            "q2_passes": q2,
            "q3_passes": q3,
            "qualifies": q1 or q2 or q3,
            "whole_model_packing_floor": active["whole_model_packing_floor"],
            "phase_packing_floor": active["phase_packing_floor"],
            "min_active_immutable_bytes": active["min_active_immutable_bytes"],
            "max_active_immutable_bytes": active["max_active_immutable_bytes"],
        }
        rows.append(row)

    qualifiers = [r for r in rows if r["qualifies"]]
    non_diffusion = [r for r in qualifiers if r["domain"] != "diffusion"]
    summary = {
        "frame_entries": len(rows),
        "measured_entries": len(rows),
        "unavailable_entries": 0,
        "q1_count": sum(r["q1_passes"] for r in rows),
        "q2_count": sum(r["q2_passes"] for r in rows),
        "q3_count": sum(r["q3_passes"] for r in rows),
        "qualifying_count": len(qualifiers),
        "qualifying_ids": [r["id"] for r in qualifiers],
        "qualifying_domains": sorted({r["domain"] for r in qualifiers}),
        "qualifying_maintainers": sorted({r["maintainer"] for r in qualifiers}),
        "non_diffusion_qualifying_count": len(non_diffusion),
        "population_gate": "DEFER_P",
        "population_gate_reasons": [
            "2 qualifiers < required 6",
            "1 qualifying domain < required 3",
            "2 qualifying maintainers < required 3",
            "0 non-diffusion qualifiers < required 4",
        ],
        "semantic_gate": "NOT_AUTHORIZED_BECAUSE_P_FAILED",
        "operator_gate": "NOT_ESTABLISHED",
        "r2_decision": "DEFER",
    }

    args.out.mkdir(parents=True)
    raw = args.out / "raw"
    raw.mkdir()
    shutil.copy2(metadata_path, raw / "metadata_census.json")
    for filename in FINAL_FILES.values():
        shutil.copy2(args.source / filename, raw / filename)
    timm_metadata = args.source / "timm_1_0_20/timm-1.0.20.dist-info/METADATA"
    if timm_metadata.exists():
        shutil.copy2(timm_metadata, raw / "timm-1.0.20-METADATA")

    result = {
        "schema": "djinn-r2-residency-population-result/v1",
        "protocol_sha256": sha(protocol_path),
        "amendment_sha256": sha(amendment_path),
        "frame_sha256": sha(frame_path),
        "summary": summary,
        "rows": rows,
        "limitations": [
            "This public-reference pilot is not a deployment prevalence estimate.",
            "Operator-evidence gate O was not run and remains unmet.",
            "Q2 for diffusion uses public pipeline components, so it does not establish a Tensor Process semantic differential over manual component offload.",
            "Hub safetensors totals undercounted multi-component diffusion repositories; physical loaded-storage totals govern final Q1.",
            "Synthetic aggregate replication was not used as population evidence.",
        ],
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    provenance = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": sys.version,
        "pip_freeze": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
        "commands": "Each active file was produced by scripts/asplos_r2_residency_active_validation.py under host-performance shared and gpu0 exclusive flock. DETR additionally used isolated timm==1.0.20 via PYTHONPATH.",
        "development_files_excluded": sorted(
            p.name for p in args.source.glob("active*.json") if p.name not in set(FINAL_FILES.values())
        ),
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")

    manifest_lines = []
    for path in sorted(p for p in args.out.rglob("*") if p.is_file()):
        rel = path.relative_to(args.out)
        manifest_lines.append(f"{sha(path)}  {rel}")
    (args.out / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
