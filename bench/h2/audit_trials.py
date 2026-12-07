"""Independently check trace identity, every returned row and capture version, and sampled GPU owners."""
from collections import Counter
import json
from pathlib import Path

from h2.paths import BASE, recorded_trace
from h2.score import key, rows
from workload.trace import sha256


def audit(directory):
    if not (directory / "exit").is_file():
        return None
    records = rows(directory / "results.jsonl")
    header = records[0]
    trace = recorded_trace(header, BASE)
    digest = sha256(trace)
    issues = []
    if digest != header["trace_sha256"] or records[-1]["kind"] != "run_end":
        issues.append("trace digest or run footer differs")
    if (directory / "exit").read_text().strip() != "0":
        issues.append("nonzero exit")
    events = rows(directory / "events.jsonl")
    counts = Counter()
    if events:
        refs = rows(BASE / "oracle" / trace.name)
        if refs[0]["trace_sha256"] != digest:
            issues.append("reference has a different trace")
        reference = {key(r): r for r in refs if r["event"] == "visible"}
        inputs = {key(r): r for r in rows(trace) if r["kind"] == "step"}
        visible = Counter()
        terminal = {key(r): r for r in records if r["kind"] == "step"}
        for event in events:
            k = key(event)
            if event["event"] == "visible":
                visible[k] += 1
                r = reference.get(k, {})
                if any(field not in r or event.get(field) != r[field] for field in ("sha256", "dtype", "shape")):
                    issues.append(f"visible output differs at {k}")
                counts["visible_verified"] += 1
                if terminal.get(k, {}).get("status") != "ok":
                    counts["visible_after_unfinished_or_failed_offer"] += 1
            if event["event"] == "execute" and event["status"] == "success":
                unit = inputs[k]
                clean = unit["capture"] == "clean"
                layers = range(32) if clean else [(unit["hook_layer"] + i) % 32 for i in range(unit["span"])]
                expected = {(f"{k[0]}-clean-{layer}", 0) for layer in layers}
                receipts = event["metrics"].get("activation_captures" if clean else "activation_reads", [])
                observed = {(a.get("state_id"), a.get("version")) for a in receipts}
                if (expected != observed or len(receipts) != len(expected)
                        or any(a.get("session_id", k[0]) != k[0] for a in receipts)):
                    issues.append(f"capture receipt differs at {k}")
                counts["capture_receipts_checked"] += len(receipts)
        if any(n != 1 for n in visible.values()):
            issues.append("duplicate visible response")
        if any(visible[k] != 1 for k, r in terminal.items() if r["status"] == "ok"):
            issues.append("successful offer lacks one visible response")
    sampling = rows(directory / "gpu-owners.jsonl")
    if sampling:
        last = sampling[-1]
        if (last.get("event") != "end" or last.get("child_exit") != 0 or last.get("foreign") != []
                or any(not owner["study"] for e in sampling for owner in e.get("owners", {}).values())):
            issues.append("GPU owner check failed")
        counts["gpu_samples"] = last.get("samples", 0)
    return dict(run=directory.name, trace_sha256=digest, counts=dict(counts), issues=issues)


if __name__ == "__main__":
    results = [a for d in sorted((BASE / "runs").iterdir()) if (a := audit(d))]
    print(json.dumps(results, indent=2))
    raise SystemExit(int(any(a["issues"] for a in results)))
