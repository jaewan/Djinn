"""Summarise a registration/retirement phase trace.

  python phases.py <trace.jsonl> [--setup-only N]

Registrations and retirements are reported apart, because the setup comparison
mixes them and they have different bottlenecks: registration is dominated by the
full-content digest, retirement by page-locking the host destination.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
import sys


def load(path: Path):
    records, malformed = [], 0
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            malformed += 1
    return records, malformed


def main(argv):
    path = Path(argv[1]).resolve()
    limit = None
    if "--setup-only" in argv:
        limit = int(argv[argv.index("--setup-only") + 1])
    records, malformed = load(path)
    if malformed:
        print(f"WARNING: {malformed} malformed lines")

    regs = [r for r in records if r.get("operation") != "retire"]
    rets = [r for r in records if r.get("operation") == "retire"]
    if limit is not None:
        regs, rets = regs[:limit], rets[:limit]
    print(f"{len(records)} records: {len(regs)} registrations, {len(rets)} retirements"
          + (f"  (first {limit} of each = setup)" if limit else ""))

    for title, group in (("REGISTRATION", regs), ("RETIREMENT", rets)):
        if not group:
            continue
        print(f"\n=== {title} ===")
        totals = collections.OrderedDict()
        grand = 0.0
        for record in group:
            if record.get("incomplete"):
                print(f"  INCOMPLETE record {record.get('label')}; not summarised")
                continue
            if record.get("unterminated_phases"):
                print(f"  UNTERMINATED {record['unterminated_phases']} in {record.get('label')}")
            label = record.get("label", "?")
            total = record["total_ns"] / 1e9
            grand += total
            parts = []
            for entry in record["phases"]:
                name, secs = entry["phase"], entry["elapsed_ns"] / 1e9
                totals[name] = totals.get(name, 0.0) + secs
                extra = ""
                if entry.get("bytes"):
                    extra = f"[{entry['bytes'] / 1e9:.2f}GB {entry['bytes'] / entry['elapsed_ns']:.2f}GB/s]"
                if entry.get("host_destination_alloc_ns") is not None:
                    alloc = entry["host_destination_alloc_ns"] / 1e9
                    copy = (entry.get("device_copy_ns") or 0) / 1e9
                    byt = (entry.get("resident_d2h_bytes") or 0) / 1e9
                    extra = (f"[alloc {alloc:.3f}s {byt/alloc:.2f}GB/s | "
                             f"copy {copy:.3f}s {byt/copy:.2f}GB/s]" if alloc and copy else "")
                parts.append(f"{name}={secs:.3f}{extra}")
            residual = record["residual_ns"] / 1e9
            totals["unattributed"] = totals.get("unattributed", 0.0) + residual
            print(f"  {label:<28} {total:7.3f}s  " + "  ".join(parts) + f"  residual={residual:.3f}")
        print(f"  {'-'*26}")
        for name, secs in sorted(totals.items(), key=lambda kv: -kv[1]):
            print(f"  {name:<28} {secs:8.3f}s  {100*secs/grand:5.1f} % of {title.lower()}")
        print(f"  {'TOTAL':<28} {grand:8.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
