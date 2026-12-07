"""Join the immutable H2 client clock to worker handler and completed-placement records."""
from collections import Counter, defaultdict
import json
import statistics
from h2.paths import BASE, H2
from h2.score import REF, rows


def run():
    groups=defaultdict(list)
    for n in (12,16,24,32):
        for seed in range(1,6):
            path=H2/"runs_h2"/f"djinn-n{n}-s{seed}"
            repeat=path.with_name(path.name+"r")
            if (repeat/"exit.json").exists():
                path=repeat
            run=rows(path/"results.jsonl")
            calls=defaultdict(list)
            moves=defaultdict(list)
            for e in rows(path/"request-log.jsonl"):
                if e["k"]=="exec":
                    calls[e["session"]].append(e)
            for e in rows(path/"kv-digests.jsonl"):
                if e["op"]=="restore" or (e["op"]=="park" and e.get("outcome") in ("moved","already_parked")):
                    moves[e["session"]].append(e)
            for r in run:
                if r["kind"]!="step" or r["step"]<1 or r["ready"]<run[0]["start"]+60:
                    continue
                desc=r.get("detail","")
                status=next((s for s in ("PROBE_REQUIRES_RESIDENT_KV","RESOURCE_EXHAUSTED") if s in desc),r["status"])
                if status=="ok":
                    status="on_time" if r["end"]-r["ready"]<=2*REF else "late_success"
                start,finish=r["ready"]*1e9,(r.get("end") or run[-1]["stop"])*1e9
                h=[x for x in calls[r["tenant"]] if start<=x["t0"]<=x["t1"]<=finish]
                value=dict(seed=seed,tid=r["tenant"],step=r["step"],calls=len(h))
                groups[(n,status)].append(value)
                if len(h)!=1:
                    continue
                h=h[0]
                value.update(pre_ms=(h["t0"]-start)/1e6,handler_ms=(h["t1"]-h["t0"])/1e6,post_ms=(finish-h["t1"])/1e6)
                history=[x for x in moves[r["tenant"]] if x["t"]<=h["t1"]]
                during=[x["op"] for x in history if x["t"]>=start]
                value["restore_in_offer"]="restore" in during
                value["repark_after_restore"]=any("park" in during[i+1:] for i,op in enumerate(during) if op=="restore")
                value["last_known_op"]=history[-1]["op"] if history else "unknown"
    result=[]
    for (n,status),entries in sorted(groups.items()):
        paired=[e for e in entries if e["calls"]==1]
        result.append(dict(n=n,status=status,offers=len(entries),one_model_request=len(paired),
            stage_median_ms={s:statistics.median(x[s] for x in paired) for s in ("pre_ms","handler_ms","post_ms")} if paired else None,
            observed_restore=sum(x["restore_in_offer"] for x in paired),
            observed_repark_after_restore=sum(x["repark_after_restore"] for x in paired),
            last_known_op=dict(Counter(x["last_known_op"] for x in paired))))
    return result


if __name__=="__main__":
    result=run()
    (BASE/"historical-phase-trace.json").write_text(json.dumps(result,indent=2)+"\n")
    for d in result:
        if d["n"]>=24:
            print(d["n"],d["status"],d["offers"],d["one_model_request"],d["observed_restore"],d["observed_repark_after_restore"],
                  {k:round(v,2) for k,v in (d["stage_median_ms"] or {}).items()},d["last_known_op"])
