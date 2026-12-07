"""Read complete H2 runs, grade all offers against the isolated raw vocabulary row."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from h2.paths import BASE, recorded_trace

REF = 0.18187003955245018


def rows(path):
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def key(r):
    return (r["tenant"], r["step"])


def latency(v):
    if not v:
        return None
    v = sorted(v)
    return {"p50_ms": 1000 * statistics.median(v), "p95_ms": 1000 * v[round(.95 * (len(v)-1))],
            "p99_ms": 1000 * v[round(.99 * (len(v)-1))]}


def audit_offers(trace, steps, start, stop, fixed):
    """Recover every provable release from trace input and the prior terminal record."""
    if not trace.is_file():
        return [], [f"missing arrival trace: {trace}"]
    starts, units = {}, defaultdict(list)
    for line in rows(trace):
        if line["kind"] == "tenant":
            starts[line["tenant"]] = start + line["start_s"]
        if line["kind"] == "step":
            units[line["tenant"]].append(line)
    offered = {key(s):s for s in steps}
    expected, problems, missing = set(), [], []
    for tid, u in units.items():
        release = starts[tid]
        for row in u:
            release += row["think_before_s"]
            if release > stop + 1e-6:
                break
            k = tid,row["step"]
            expected.add(k)
            rec = offered.get(k)
            if rec is None:
                missing.append(dict(kind="step",tenant=tid,step=k[1],ready=release,end=None,status="unreported_offer"))
                if not fixed:
                    break
            else:
                if abs(rec["ready"] - release)>1e-6:
                    problems.append(f"changed release time {k}")
                if not fixed:
                    if rec.get("end") is None:
                        break
                    release = rec["end"]
    extra=sorted(offered.keys()-expected)
    if extra:
        problems.append(f"unscheduled offers: {extra}")
    if missing:
        problems.append(f"{len(missing)} scheduled offers absent from log")
    return missing,problems


def grade(path, oracle_dir):
    log = rows(path/"results.jsonl")
    if not log or log[-1]["kind"] != "run_end":
        return None
    h, footer = log[0], log[-1]
    t0, warm = h["start"], h["trace_header"]["warmup_s"]
    duration = h["duration_s"]
    trace = recorded_trace(h, oracle_dir.parent)
    structured = (path/"events.jsonl").exists()
    obs = rows(path/"events.jsonl")
    oracle = rows(oracle_dir/trace.name) if structured else []
    if oracle and oracle[0]["trace_sha256"] != h["trace_sha256"]:
        raise ValueError(f"oracle trace mismatch in {path.name}")
    reference = {key(r): r for r in oracle if r["event"] == "visible"}
    public = defaultdict(list)
    for e in obs:
        if e["event"] == "visible":
            public[key(e)].append(e)
    steps = [r for r in log if r["kind"] == "step"]
    if len(steps) != len(set(map(key, steps))):
        raise ValueError(f"duplicate completion in {path}")
    fixed = h.get("config",{}).get("arrival_clock") == "fixed_per_tenant"
    missing, offer_audit = audit_offers(trace,steps,t0,min(t0+duration,footer.get("stop",t0+duration)) if fixed else footer.get("stop",t0+duration),fixed)
    steps.extend(missing)
    expected_tokens = {"sha256", "shape", "dtype"}
    def output_status(r):
        if r["status"] != "ok" or not structured:
            return r["status"]
        got = public[key(r)]
        if not got or len(got) != 1:
            return "missing_or_duplicate_output"
        if key(r) not in reference:
            return "no_reference"
        return "ok" if all(got[0][k] == reference[key(r)][k] for k in expected_tokens) else "wrong_output"
    all_results = {key(r): output_status(r) for r in steps}
    offered = [r for r in steps if r["step"] >= 1 and r["ready"] >= t0 + warm]
    latency_ok = [r["end"]-r["ready"] for r in offered if all_results[key(r)] == "ok"]
    strict, relaxed = [sum(x <= m*REF for x in latency_ok) for m in (2,3)]
    phases, attempts = Counter(), Counter()
    stage_costs, scored_stages = defaultdict(list), defaultdict(list)
    offered_keys = {key(r) for r in offered}
    moved = defaultdict(int)
    scored_moved = defaultdict(int)
    def stage(e, name):
        elapsed = e["at"] - e["start"]
        stage_costs[name].append(elapsed)
        if key(e) in offered_keys:
            scored_stages[name].append(elapsed)
    for e in obs:
        if e["event"] == "phase":
            phase, rep = e["phase"], e["reply"]
            code = rep.get("code") or rep["status"]
            phases[phase+"/"+code] += 1
            p = rep.get("progress", rep)
            moved[phase+"/kv"] += p.get("kv_bytes") or 0
            moved[phase+"/activations"] += (p.get("persistent_state") or {}).get("moved_bytes") or 0
            if key(e) in offered_keys:
                scored_moved[phase+"/kv"] += p.get("kv_bytes") or 0
                scored_moved[phase+"/activations"] += (p.get("persistent_state") or {}).get("moved_bytes") or 0
            stage(e, phase+"/"+code)
        if e["event"] == "execute":
            pol, stat = e["policy"], e["metrics"].get("error_code") or e["status"]
            attempts[pol+"/"+stat] += 1
            stage(e, pol+"/"+stat)
            if key(e) in offered_keys:
                met = e["metrics"]
                parked = met.get("parked_probe") or {}
                if parked.get("mode") == "parked_read":
                    scored_moved["parked_read/host_kv_image_bytes"] += parked.get("kv_host_bytes") or 0
                for field in ("native_h2d_bytes","native_d2h_bytes"):
                    scored_moved[field] += met.get(field) or 0
    waits = [e for e in obs if e["event"]=="bounded_wait"]
    fail = Counter()
    failure_data = {key(e):e for e in obs if e["event"]=="failure"}
    for r in offered:
        if all_results[key(r)] != "ok":
            code = failure_data.get(key(r),{}).get("code")
            d = r.get("detail", "")
            code = code or next((c for c in ("PROBE_REQUIRES_RESIDENT_KV","RESOURCE_EXHAUSTED","STATE_NOT_FOUND","SESSION_BUSY","SESSION_STATE_LOST") if c in d), None)
            fail[code or all_results[key(r)]] += 1
    correctness = Counter(all_results.values())
    comparing = structured and bool(oracle)
    return dict(run=path.name, source=h.get("source_provenance"), harness=h["harness_sha256"],
                trace=trace.name, duration=duration, window=duration-warm, instrumented=structured,
                qualification="independent_last_logits" if comparing else ("unverified" if structured else "frozen_timing_only"),
                offered=len(offered), successful=len(latency_ok), strict=strict, relaxed=relaxed,
                strict_pct=round(100*strict/max(1,len(offered)),2), relaxed_pct=round(100*relaxed/max(1,len(offered)),2),
                strict_per_s=strict/(duration-warm), relaxed_per_s=relaxed/(duration-warm),
                clean_ok=sum(v=="ok" for (t,k),v in all_results.items() if k==0), all_status=dict(correctness),
                bad_output_keys=[list(k) for k,v in all_results.items() if v in ("no_reference","wrong_output","missing_or_duplicate_output")],
                failures=dict(fail), times=latency(latency_ok), execute_attempts=dict(attempts), phase_counts=dict(phases),
                stage_times={k:latency(v) for k,v in stage_costs.items()}, bytes_moved=dict(moved),
                scored_stage_times={k:dict(n=len(v),**latency(v)) for k,v in scored_stages.items()},
                scored_bytes=dict(scored_moved),
                bounded_waits=len(waits), arrival_clock="fixed" if fixed else "closed", offer_audit=offer_audit, errors=(footer.get("errors") or [])+offer_audit, exit=(path/"exit").read_text().strip() if (path/"exit").exists() else None)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",type=Path)
    p.add_argument("--runs",type=Path,nargs="*")
    a=p.parse_args()
    items = [m for d in (a.runs or sorted((BASE/"runs").iterdir())) if (m:=grade(d,BASE/"oracle")) is not None]
    if a.write:
        a.write.write_text(json.dumps(items,indent=2)+"\n")
    for s in items:
        print(f"{s['run']:43s} {s['offered']:4d} offers  {s['strict_pct']:6.2f}% strict  {s['relaxed_pct']:6.2f}% relaxed  {s['strict_per_s']:.3f}/s  {s['qualification']}  {s['failures']}")
