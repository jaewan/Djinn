"""Relate the worker's joined-repark error receipts to the original offered steps."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path

from h2.score import BASE, REF, key, rows


def summarize(path):
    log = rows(path / "results.jsonl")
    if (path / "exit").read_text().strip() != "0" or log[-1]["kind"] != "run_end":
        raise ValueError("an exited run is required")
    threshold = log[0]["start"] + log[0]["trace_header"]["warmup_s"]
    steps = {key(row): row for row in log if row["kind"] == "step"}
    counts = Counter()
    receipts = []
    for event in rows(path / "events.jsonl"):
        if event["event"] != "execute" or event["metrics"].get("error_code") != "PARKED_PROBE_REPARK_FAILED":
            continue
        read = event["metrics"]["parked_probe"]
        # Historical workers only embedded the mover's result in their error message.
        response = read.get("repark") or ast.literal_eval(event["message"])
        progress = response["progress"]
        kv = progress["kv_placement"]
        captures = progress["persistent_state"]
        row = steps[key(event)]
        scored = row["step"] >= 1 and row["ready"] >= threshold
        before_deadline = read["answer_ready"] - row["ready"] <= 2 * REF
        failures = [failure["error"] for failure in captures["failures"]]
        counts["total"] += 1
        counts["scored"] += int(scored)
        counts["scored_answer_ready_by_deadline"] += int(scored and before_deadline)
        counts["delivered"] += int(row["status"] == "ok")
        receipts.append(dict(tenant=row["tenant"], step=row["step"], scored=scored,
                             answer_ready_ms=(read["answer_ready"]-row["ready"])*1000,
                             client_status=row["status"], phase_code=response["code"],
                             moved_kv_bytes=kv["moved_bytes"], ticket=kv["ticket"],
                             failed_captures=captures["failed_states"],
                             capture_errors=sorted(set(failures)),
                             moved_capture_bytes=captures["moved_bytes"],
                             resident_capture_bytes=captures["resident_bytes"]))
    return dict(run=path.name, strict_deadline_ms=2*REF*1000, counts=dict(counts), receipts=receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", type=Path, default=BASE / "before-gpu-sampling/joined-n32-s3-d150-main")
    result = summarize(parser.parse_args().run)
    print(json.dumps(result, indent=2))
