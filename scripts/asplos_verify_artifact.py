#!/usr/bin/env python3
"""Strictly verify a sealed ASPLOS artifact, including rejection of extras."""

import argparse
import json
from pathlib import Path

from asplos_experiment import verify_artifact_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact")
    args = parser.parse_args()
    print(json.dumps(verify_artifact_manifest(Path(args.artifact)), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
