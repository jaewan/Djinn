"""Independent final-output/endpoint reduction from saved tensors and traces.

No production suffix, adapter, capture or comparison helper is imported. Recheck
tensor contents, shapes, finiteness, endpoint work, case coverage and cleanup;
do not trust a precomputed PASS flag. This is not a timing or parking reducer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ARCHITECTURES = ("gpt2", "llama", "opt")
STAGES = ("native", "native_repeat", "native_patch", "capture", "retained_capture",
          "resume_identity", "retained_identity", "resume_patch", "retained_patch", "resume_identity_after_patch")
FULL = ("native", "native_repeat", "native_patch", "capture", "retained_capture")
IDENTITY = ("native_repeat", "capture", "retained_capture", "resume_identity", "retained_identity", "resume_identity_after_patch")


def reduce_report(report, load_payload):
    import torch
    expected = {f"{a}:{s}:{c}" for a in ARCHITECTURES for s in (7, 19) for c in (1, 2, 3)}
    rows = report.get("rows", [])
    checks = {
        "schema": report.get("schema") == "original-whitebox-endpoint/1",
        "completed": report.get("completed") is True and "error" not in report,
        "scope_not_promoted": all(report.get(k) is False for k in ("performance_comparison", "original_checkpoint_qualified",
                                  "public_path_qualified", "physical_reclamation_qualified")),
        "case_coverage": len(rows) == len(expected) and {r.get("case_id") for r in rows} == expected
                         and set(report.get("expected_cases", [])) == expected,
        "pinned_adapter": report.get("environment", {}).get("transformers") == "4.44.2",
        "precision": report.get("environment", {}).get("dtype") == "float32",
        "cpu_scope": report.get("environment", {}).get("device") in ("cpu", "cuda") and
            (report["environment"]["device"] != "cpu" or report["environment"].get("cuda_initialized") is False),
    }
    details = []
    for row in rows:
        result = {"case_id": row.get("case_id"), "checks": {}}
        c = result["checks"]
        try:
            kind, seed, count = row["architecture"], row["seed"], row["cut_count"]
            c["identity"] = kind in ARCHITECTURES and seed in (7, 19) and type(count) is int and count in (1, 2, 3) and row["case_id"] == f"{kind}:{seed}:{count}"
            c["cut_mapping"] = row["cut_zero_based"] == count - 1 and row["layer_count"] == 3
            c["input_geometry"] = row["input_ids"] == [1, 4, 9, 2, 8, 3, 10] and row["donor_ids"] == [1, 4, 9, 2, 8, 3, 11]
            c["endpoint"] = row["endpoint"] == "complete_model_logits" and row["transport"] == "in_process_component"
            c["geometry_declaration"] = row["expected_output_shape"] == [1, 7, 128]
            payload = load_payload(row)
            c["all_outputs_present"] = set(payload) == set(STAGES)
            for stage in STAGES:
                value = payload.get(stage)
                c["tensor_" + stage] = torch.is_tensor(value) and tuple(value.shape) == (1, 7, 128) and value.dtype == torch.float32 and bool(torch.isfinite(value).all())
            # Never broadcast differently shaped or non-finite outputs.
            valid = all(c["tensor_" + stage] for stage in STAGES)
            c["native_deterministic"] = valid and torch.equal(payload["native"], payload["native_repeat"])
            for stage in IDENTITY:
                c["identity_" + stage] = valid and bool(torch.allclose(payload[stage], payload["native"], atol=1e-6, rtol=1e-5))
            for stage in ("resume_patch", "retained_patch"):
                c["patch_" + stage] = valid and bool(torch.allclose(payload[stage], payload["native_patch"], atol=1e-6, rtol=1e-5))
            c["intervention_discriminates"] = valid and not torch.allclose(payload["native"], payload["native_patch"], atol=1e-6, rtol=1e-5)
            tail = ["final_norm"] + (["project_out"] if kind == "opt" else []) + ["lm_head"]
            for stage in STAGES:
                wanted = [f"block:{i}" for i in range(0 if stage in FULL else count, 3)] + tail
                c["work_" + stage] = row["visits"].get(stage) == wanted
            c["cleanup"] = row["cleanup"] == {"store_entries": 0, "records": 0, "baseline_states": 0}
        except Exception as exc:
            c["readable_complete_case"] = False
            result["error"] = repr(exc)
        result["qualified"] = bool(c) and all(c.values())
        details.append(result)
    return {"schema": "original-whitebox-endpoint-reduction/1", "checks": checks,
            "rows": details, "qualified": all(checks.values()) and bool(details) and all(r["qualified"] for r in details),
            "claim": "current tiny-model component endpoint qualification only",
            "limits": ["no public client/worker", "no measured GPU reclamation", "no timing", "no original checkpoint qualification"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", type=Path)
    args = ap.parse_args()
    import torch
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    verify(args.capture)
    report = json.loads((args.capture / "report.json").read_text())
    def load(row):
        path = (args.capture / row["tensor_file"]).resolve()
        if not path.is_relative_to(args.capture.resolve()):
            raise ValueError("escaping tensor path")
        return torch.load(path, map_location="cpu", weights_only=True)
    result = reduce_report(report, load)
    print(json.dumps(result, indent=2))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
