"""Post-acquisition check: captured source bytes still match every live source.

Run before other agents resume source edits. This supplements the immutable
capture manifest; it does not prove that unlisted code never executed.
"""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, verify, write_json


def check(capture):
    capture = Path(capture)
    verify(capture)
    manifest = json.loads((capture / "source_manifest.json").read_text())
    rows = []
    for entry in manifest["files"]:
        source = Path(entry["original"])
        actual = digest(source) if source.is_file() else None
        rows.append({"source": str(source), "captured_sha256": entry["sha256"],
                     "live_sha256": actual, "same": actual == entry["sha256"]})
    return {"schema": "original-axis-source-boundary/1", "capture": str(capture),
            "manifest_sha256": digest(capture / "manifest.json"),
            "source_manifest_sha256": digest(capture / "source_manifest.json"),
            "checker_sha256": digest(__file__), "rows": rows,
            "qualified": bool(rows) and all(r["same"] for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.resolve().is_relative_to(args.capture.resolve()):
        ap.error("do not modify a sealed capture; choose a separate fresh output")
    result = check(args.capture)
    write_json(args.out, result)
    print(json.dumps({"qualified": result["qualified"], "sources": len(result["rows"]),
                      "changed": [r["source"] for r in result["rows"] if not r["same"]], "out": str(args.out)}))
    return 0 if result["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
