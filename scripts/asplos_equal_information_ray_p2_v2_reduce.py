#!/usr/bin/env python3
"""V2 direct-storage precondition checks plus the frozen v1 decision rule."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import asplos_equal_information_ray_p2_reduce as v1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(glob.glob(str(args.artifact / "raw" / "*.json")))
    if len(paths) != 10:
        raise SystemExit(f"expected 10 process runs, found {len(paths)}")
    for path in paths:
        run = json.loads(Path(path).read_text())
        expected = int(run["size"]) ** 2 * 4
        ray_rows = [row for row in run["client"]["raw"] if row["arm"] == "ray"]
        if not all(
            row["detail"].get("staging_primitive") == "direct_unique_storage_clone"
            and row["detail"].get("staged_unique_bytes") == expected
            and row["detail"].get("staged_unique_storages") == 1
            for row in ray_rows
        ):
            raise SystemExit("direct-storage staging plant failed")
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], str(args.artifact), "--output", str(args.output)]
        code = v1.main()
    finally:
        sys.argv = old_argv
    result = json.loads(args.output.read_text())
    result["schema"] = "djinn.equal-information-ray-p2/result-v2"
    result["baseline"] = "direct_unique_storage_clone"
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
