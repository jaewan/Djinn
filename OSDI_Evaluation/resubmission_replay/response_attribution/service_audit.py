"""Seal the independent reader and saved-data verdict; never executes a model."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import traceback

from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import support
from OSDI_Evaluation.resubmission_continuation import evidence
from . import service_reduce


def audit(capture, guard, out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("audit must be CPU-only with hidden CUDA and -B")
    import torch
    torch.set_num_threads(1)
    package = Path(__file__).parent
    support.snapshot(out, extra=[package / name for name in ("service_audit.py", "service_reduce.py",
        "test_service_reduce.py", "reduce.py", "service_run.py", "service_tracing.py", "tracing.py")])
    out, capture, guard = Path(out).resolve(), Path(capture).resolve(), Path(guard).resolve()
    census = guard.with_name(guard.name.removesuffix(".status.json") + ".census.jsonl")
    for name, original in (("guard.status.json", guard), ("guard.census.jsonl", census)):
        sha = evidence.digest(original)
        shutil.copyfile(original, out / name)
        if evidence.digest(out / name) != sha or evidence.digest(original) != sha:
            raise RuntimeError("guard evidence changed while preserving")
    try:
        result = service_reduce.evaluate(capture, guard=out / "guard.status.json")
    except BaseException as exc:
        result = {"schema": "r9ah-service-reduction/1", "accepted": False,
            "failure": repr(exc), "traceback": traceback.format_exc()}
    boundary = support.source_boundary(out)
    support.write_json(out / "source_boundary.json", boundary)
    if not boundary["unchanged"]:
        result.update(accepted=False, source_changed_during_audit=True)
    support.write_json(out / "reduction.json", result)
    completion = {"schema": "r9ah-service-audit/1", "capture": str(capture),
        "capture_manifest_sha256": evidence.digest(capture / "manifest.json"),
        "reader_sha256": evidence.digest(package / "service_reduce.py"),
        "guard_original": str(guard), "guard_sha256": evidence.digest(out / "guard.status.json"),
        "accepted": result["accepted"], "source_unchanged": boundary["unchanged"]}
    support.write_json(out / "completion.json", completion)
    evidence.seal(out)
    print({**completion, "checks": len(result.get("checks", [])),
           "failed": [row for row in result.get("checks", []) if not row["passed"]],
           "failure": result.get("failure")}, flush=True)
    return 0 if result["accepted"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "guard", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    return audit(args.capture, args.guard, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
