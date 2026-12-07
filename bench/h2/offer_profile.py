"""Partition the client clock for verified H2 patches and summarize worker intervals separately."""
import json
from collections import defaultdict

from h2.score import BASE, REF, grade, key, latency, rows


def profile(path):
    measured = grade(path, BASE / "oracle")
    if not measured or measured["exit"] != "0" or not measured["instrumented"]:
        return None
    if measured["errors"] or measured["bad_output_keys"]:
        raise ValueError(f"cannot profile unverified results in {path}")
    run = rows(path / "results.jsonl")
    cutoff = run[0]["start"] + run[0]["trace_header"]["warmup_s"]
    execute = defaultdict(list)
    compute_phases = defaultdict(list)
    for event in rows(path / "events.jsonl"):
        if event["event"] == "execute":
            execute[key(event)].append(event)
        elif event["event"] == "phase" and event["phase"] == "COMPUTE":
            compute_phases[key(event)].append(event)
    results = defaultdict(lambda: defaultdict(list))
    for row in run:
        if row["kind"] != "step" or row["step"] < 1 or row["ready"] < cutoff or row["status"] != "ok":
            continue
        calls = execute[key(row)]
        if len(calls) != 1 or calls[0]["status"] != "success":
            raise ValueError(f"cannot partition a scored successful patch at {key(row)}")
        call = calls[0]
        elapsed = row["end"] - row["ready"]
        outcome = "on_time" if elapsed <= 2*REF else "late"
        values = results[(outcome, call["policy"])]
        values["total"].append(elapsed)
        # These three intervals share the client's monotonic clock and cover
        # the entire offer, including phase waits and host-side verification.
        values["ready_to_execute_send"].append(call["start"] - row["ready"])
        values["execute_rpc"].append(call["at"] - call["start"])
        values["reply_to_verified_finish"].append(row["end"] - call["at"])
        phases = [p for p in compute_phases[key(row)] if p["at"] <= call["start"]]
        if phases:
            values["compute_phase_rpc_sum"].append(sum(p["at"] - p["start"] for p in phases))
        metrics = call["metrics"]
        for field in ("duration_ms", "gpu_guard_queue_latency_ms"):
            if field in metrics:
                values["worker_" + field[:-3]].append(metrics[field] / 1000.)
        action = metrics.get("parked_probe") or {}
        if action.get("mode") == "parked_read":
            values["worker_pin_to_guard"].append(action["guard_acquired"] - action["sources_pinned"])
            values["worker_guard_to_forward_completion"].append(action["forward_complete"] - action["guard_acquired"])
    if sum(len(v["total"]) for v in results.values()) != measured["successful"]:
        raise ValueError(f"profile and independent grade disagree for {path}")
    return {"run": path.name, "offered": measured["offered"], "failures": measured["failures"],
            "successful": {f"{outcome}/{policy}": dict(n=len(fields["total"]),
                         intervals={name: latency(values) for name, values in fields.items()})
                           for (outcome, policy), fields in results.items()}}


if __name__ == "__main__":
    print(json.dumps([p for path in sorted((BASE / "runs").iterdir()) if (p := profile(path))], indent=2))
