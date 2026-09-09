"""Capture the existing independent GPU-pair reducer; never alter acquisitions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as reduction
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import support


def run(native, public, native_guard, public_guard, out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("saved-data audit requires hidden CUDA and -B")
    import torch
    from OSDI_Evaluation.resubmission_continuation.evidence import seal, verify
    if torch.cuda.is_initialized():
        raise RuntimeError("saved-data audit must not initialize CUDA")
    native, public, native_guard, public_guard, out = map(Path, (native, public, native_guard, public_guard, out))
    extras = [Path(__file__), native_guard, public_guard]
    for guard in (native_guard, public_guard):
        extras.append(guard.with_name(guard.name.removesuffix(".status.json") + ".census.jsonl"))
    for capture in (native, public):
        extras.extend(capture / name for name in ("manifest.json", "scope.json", "source_manifest.json"))
    support.snapshot(out, extra=extras)
    result = None
    completion = {"accepted": False, "failure": None, "gpu_executed": False}
    try:
        result = reduction.evaluate(native, public, native_guard=native_guard, public_guard=public_guard)
        support.write_json(out / "reduction.json", result)
        if result["accepted"]:
            n = support.read_json(native / "result.json")
            p = support.read_json(public / "report.json")
            manifest = verify(native)
            rows = []
            for nr, pr in zip(n["rows"], p["rows"]):
                values = [reduction.load_sealed_output(native, "native_retained", nr["outputs"][stage], manifest)
                          for stage in ("native_identity_1", "native_identity_2", "native_donor_1")]
                rows.append({"cut_count": nr["cut_count"], "full_output_shape": list(values[0].shape),
                    "native_repeat_max_abs": float((values[0] - values[1]).abs().max()),
                    "intervention_max_abs": float((values[0] - values[2]).abs().max()),
                    "retained_parked_host_bytes": nr["states"]["retained"]["parked"]["all_owned_host_bytes"],
                    "retained_host_bytes_after_restore": nr["states"]["retained"]["restored"]["authoritative_host_bytes"],
                    "public_prepark_device_bytes": pr["states"]["captured"]["unique_device_storage_bytes"],
                    "public_parked_device_bytes": pr["states"]["parked"]["unique_device_storage_bytes"],
                    "public_parked_host_bytes": pr["states"]["parked"]["unique_host_storage_bytes"],
                    "public_host_bytes_after_restore": pr["states"]["restored"]["unique_host_storage_bytes"],
                    "public_closed_tensor_refs": pr["states"]["closed"]["all_observed_tensor_refs"]})
                del values
            final = support.read_json(public / "worker_final.json")
            support.write_json(out / "summary.json", {"native_capture": str(native.resolve()),
                "public_capture": str(public.resolve()), "scope_sha256": n["scope_sha256"],
                "native_manifest_sha256": reduction.file_digest(native / "manifest.json"),
                "public_manifest_sha256": reduction.file_digest(public / "manifest.json"),
                "reader_sha256": reduction.file_digest(reduction.__file__), "rows": rows,
                "actual_one_cut_qualified": result["actual_one_cut_qualified"],
                "actual_model_qualified": result["actual_model_qualified"],
                "small_gpu_qualified": result["small_gpu_qualified"],
                "performance_comparison": False, "native_final": n["final"],
                "public_final_resources": final["resources"], "public_client_resources": p["memory"],
                "public_final_store": final["store"], "public_live_sessions": final["live_sessions"],
                "public_retained_lease_metadata": final["session_leases"]})
            completion["accepted"] = True
    except BaseException as exc:
        completion["failure"] = {"error": repr(exc), "traceback": traceback.format_exc()}
    finally:
        boundary = support.source_boundary(out)
        support.write_json(out / "source_boundary.json", boundary)
        completion["source_unchanged"] = boundary["unchanged"]
        completion["accepted"] &= boundary["unchanged"] and not torch.cuda.is_initialized()
        support.write_json(out / "completion.json", completion)
        seal(out)
        verify(out)
    print(json.dumps({"capture": str(out), **completion,
        "checks": 0 if result is None else len(result["checks"]),
        "failed_checks": [] if result is None else [r for r in result["checks"] if not r["passed"]]}), flush=True)
    return 0 if completion["accepted"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "public", "native-guard", "public-guard", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    return run(args.native, args.public, args.native_guard, args.public_guard, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
