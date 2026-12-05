"""Fresh paired A40 test of the short-idle prediction at 1,050 MiB."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from study import releases
from run import EXP, STEPS, run_cell


def check(d, arm, block, edf):
    r = releases("short_idle", block)
    assert d["releases_ms"] == r and d["arm"] == arm and d["cap_mib"] == 1050
    assert d["expandable_segments"] and "A40" in d["gpu"] and d["workflow_priority"] == edf
    ref_path = EXP / "results/qualified_resident/oracle.json"
    assert sha256(ref_path.read_bytes()).hexdigest() == d["oracle_sha256"]
    refs = json.loads(ref_path.read_text())["references"]
    rows = d["offers"]
    first, replacement = d["generation_ids"]
    assert first != replacement and first and replacement
    assert rows[0]["operation"] == "reload" and rows[0]["user"] == "bob"
    assert len(rows) == 8 and all(x["status"] == "ok" and x["oom_count"] == 0 for x in rows)
    i = dict.fromkeys(STEPS, 0)
    due = r.copy()
    completed = {}
    for row in rows[1:]:
        u = row["user"]
        step, op, rev, _, names = STEPS[u][i[u]]
        assert row["operation"] == step and not row["retry"]
        assert row["revision"] == rev + int(op in ("edit", "track"))
        assert row["session_generation"] == (None if op == "close" else (first if u == "alice" else replacement))
        assert row["mask_sha256"] == [refs[u+"_single"][n]["mask_sha256"] for n in names]
        assert row["due_ms"] == due[u] and row["start_ms"] >= due[u]-0.1
        if edf:
            t = row["selected_ms"]
            assert t <= row["start_ms"]
            arrived = [k for k in due if due[k] <= t]
            choice = min(arrived,key=lambda k:(STEPS[k][i[k]][1]=="close",r[k])) if arrived else min(due,key=due.get)
        else:
            choice = min(due,key=due.get)
        assert choice == u
        due[u] = row["finish_ms"]
        i[u] += 1
        if op == "track":
            completed[u] = due[u] - r[u]
        if op == "close":
            del due[u]
    assert not due and not d["cleanup_sessions"]
    return completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("arm", choices=("native","djinn"))
    parser.add_argument("block", type=int, choices=(1,2))
    parser.add_argument("policy", choices=("fifo","edf"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    edf = args.policy == "edf"
    if args.verify:
        data = json.loads(args.file.read_text())
    else:
        data = run_cell(args.arm, "resident", "hold", "short_idle", args.block, "expandable",
                        checkpoint="cpu" if args.arm=="djinn" else None, cap_mib=1050,
                        releases=releases("short_idle",args.block), workflow_priority=edf)
        data["workflow_priority"] = edf
    result = check(data, args.arm, args.block, edf)
    if not args.verify:
        with args.file.open("x") as f:
            f.write(json.dumps(data,indent=2)+"\n")
    print(args.file.name, result)
