"""New merged-source one-session gate; no historical campaign acceptance reuse."""
import argparse
import asyncio
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
REPO = FLEET.parents[1]
sys.path[:0] = [str(REPO), str(FLEET / "public_resource_gate"),
    str(FLEET / "service_projection"), str(FLEET / "quick_pilot"), str(FLEET)]
from public_resource_gate import public_gate as previous
from OSDI_Evaluation.resubmission_fleet.merged_replay.observer import DecodedCapture


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("run", "worker", "client"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--oracle", type=Path)
    a = p.parse_args()
    out = a.out.resolve()
    if a.role == "run":
        if a.reference is None or a.oracle is None:
            p.error("explicit sealed native and FP32 references required")
        with patch.object(previous, "__file__", str(Path(__file__).resolve())):
            return previous.driver(out, "small", a.reference.resolve(), a.oracle.resolve())
    if a.role == "client":
        with patch.object(previous, "DecodedCapture", DecodedCapture):
            asyncio.run(previous.client(out))
        return 0
    with patch.object(sys, "argv", [str(previous.__file__), "worker", "--out", str(out)]):
        return previous.main()


if __name__ == "__main__":
    raise SystemExit(main())
