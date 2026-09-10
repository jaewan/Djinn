"""Seal the existing independent functional reduction and its native binding."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from . import protocol, support


def audit(native, public, native_guard, public_guard, out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("saved-data audit requires hidden CUDA and -B")
    from . import reduce as reader
    from OSDI_Evaluation.resubmission_continuation.evidence import seal, verify

    native, public, native_guard, public_guard, out = map(
        lambda path: Path(path).resolve(), (native, public, native_guard, public_guard, out))
    extras = [root / name for root in (native, public)
              for name in ("manifest.json", "source_manifest.json")]
    extras += [native / "result.json", public / "report.json"]
    for guard in (native_guard, public_guard):
        extras += [guard, guard.with_name(guard.name.removesuffix(".status.json") + ".census.jsonl")]
    support.snapshot(out, extra=extras)
    completion = {"schema": "r9af-sealed-audit/1", "accepted": False, "gpu_executed": False,
                  "native_capture": str(native), "public_capture": str(public), "failure": None}
    result = None
    try:
        verify(native)
        verify(public)
        binding = {"native_manifest_sha256": protocol.digest(native / "manifest.json"),
                   "public_manifest_sha256": protocol.digest(public / "manifest.json"),
                   "scope_sha256": protocol.fingerprint(support.read_json(native / "result.json")["scope"])}
        result = reader.evaluate(native, public, native_guard=native_guard, public_guard=public_guard)
        for root, key in ((native, "native_manifest_sha256"), (public, "public_manifest_sha256")):
            verify(root)
            if protocol.digest(root / "manifest.json") != binding[key]:
                raise ValueError("functional capture changed during audit")
        support.write_json(out / "raw_summary.json", binding)
        completion["accepted"] = result["accepted"] is True
    except BaseException as exc:
        completion["failure"] = {"error": repr(exc), "traceback": traceback.format_exc()}
    boundary = support.source_boundary(out)
    support.write_json(out / "source_boundary.json", boundary)
    completion["source_unchanged"] = boundary["unchanged"]
    completion["accepted"] &= boundary["unchanged"]
    if result is not None:
        # Timing's reference reader consumes reduction.json directly as well as
        # the binding, so acquisition/source failures must fail that gate too.
        if not completion["accepted"]:
            result["accepted"] = False
        support.write_json(out / "reduction.json", result)
    support.write_json(out / "completion.json", completion)
    seal(out)
    verify(out)
    print(json.dumps(completion), flush=True)
    return 0 if completion["accepted"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "public", "native-guard", "public-guard", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    return audit(args.native, args.public, args.native_guard, args.public_guard, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
