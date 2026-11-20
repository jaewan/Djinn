"""Join process-local remote-tensor spans without comparing process clocks."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarize(rows):
    fields = sorted({key for row in rows for key in row if key.endswith("_ms")})
    return {
        field: {
            "median_ms": percentile([row[field] for row in rows if field in row], .5),
            "p99_ms": percentile([row[field] for row in rows if field in row], .99),
            "mean_ms": sum(row[field] for row in rows if field in row)
            / sum(field in row for row in rows),
        }
        for field in fields
    }


def reduce_profiles(profile_dirs, *, tag="measured"):
    """Join complete spans using durations computed on their originating hosts."""
    by_key = defaultdict(dict)
    counts = Counter()
    for directory in map(Path, profile_dirs):
        for path in sorted(directory.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                event = json.loads(line)
                if event.get("tag") != tag:
                    continue
                component = event["component"]
                key = (event.get("session_id"), event.get("sequence"), event.get("op"))
                if component in by_key[key]:
                    raise ValueError(f"duplicate {component} event for {key}")
                by_key[key][component] = event
                counts[component] += 1

    required = {"client", "supervisor", "worker"}
    rows, incomplete = [], []
    for key, components in by_key.items():
        if set(components) != required:
            incomplete.append(dict(session_id=key[0], sequence=key[1], op=key[2],
                                   components=sorted(components)))
            continue
        row = {"session_id": key[0], "sequence": key[1], "op": key[2]}
        for event in components.values():
            for name, value in event.items():
                if name.endswith("_ms"):
                    row[name] = value
        if {"supervisor_backend_response_ms", "worker_handle_ms"} <= row.keys():
            row["worker_to_supervisor_residual_ms"] = (
                row["supervisor_backend_response_ms"] - row["worker_handle_ms"]
            )
        if {"exchange_ms", "supervisor_total_ms"} <= row.keys():
            row["client_outside_supervisor_ms"] = (
                row["exchange_ms"] - row["supervisor_total_ms"]
            )
        rows.append(row)
    rows.sort(key=lambda row: (row["session_id"], row["sequence"], row["op"]))
    by_op = {
        op: summarize([row for row in rows if row["op"] == op])
        for op in sorted({row["op"] for row in rows})
    }
    return {
        "schema": "djinn.remote-tensor-profile-summary/2",
        "tag": tag,
        "component_events": dict(sorted(counts.items())),
        "complete_requests": len(rows),
        "incomplete_requests": incomplete,
        "summary": summarize(rows),
        "by_operation": by_op,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", type=int)
    args = parser.parse_args()
    result = reduce_profiles(args.profile_dirs)
    if args.require_complete is not None and (
            result["complete_requests"] != args.require_complete
            or result["incomplete_requests"]):
        raise ValueError(
            f"profile expected {args.require_complete} complete requests: "
            f"complete={result['complete_requests']} "
            f"incomplete={len(result['incomplete_requests'])}"
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(summary=result["summary"],
                          by_operation=result["by_operation"]), indent=2))


if __name__ == "__main__":
    main()
