"""Describe cold backlog and decision paths from actual request and worker timestamps."""
from collections import Counter
import json
from pathlib import Path
import sys


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def quant(x, proportion):
    x=sorted(x)
    if not x: return None
    return round(x[round(proportion*(len(x)-1))],3)


def census(path):
    rows=read_lines(path/"results.jsonl")
    start=rows[0]["start"]
    seed=rows[0]["trace_header"]["seed"]
    end_of_setup=max(r["end"] for r in rows[1:-1] if r["step"]==0 and r["status"]=="ok")-start
    clean_failed=sum(r["step"]==0 and r["status"]!="ok" for r in rows[1:-1])
    return rows,start,seed,end_of_setup,clean_failed


def main(folder):
    cells={}
    for path in sorted((folder/"runs").glob("s*-*")):
        if (path/"grade.json").is_file(): cells[path.name]=census(path)
    data={}
    for case,(rows,start,seed,end_setup,clean_failed) in cells.items():
        grade=json.loads((folder/"runs"/case/"grade.json").read_text())
        if grade["wrong"]:
            raise ValueError("diagnostic assumes successful rows are exact")
        arm=grade["arm"]
        cutoff=max(record[3] for record in cells.values() if record[2]==seed)
        events_path=folder/"runs"/case/"events.jsonl"
        events=read_lines(events_path) if events_path.exists() else []
        done={(r["tenant"],r["step"]):r for r in events if r["event"]=="execute" and r["status"]=="success"}
        periods={}
        for label,a,b in (("full_score",60,150),("cold_tail",60,70),("after70",70,150),
                          ("after_common_last_capture",max(60,cutoff),150),("last_30_seconds",120,150)):
            items=[r for r in rows[1:-1] if r["step"] and a<=r["ready"]-start<b]
            ok=[r for r in items if r["status"]=="ok" and r["end"]<=start+rows[0]["duration_s"]]
            lat=[1000*(r["end"]-r["ready"]) for r in ok]
            wire=[(r,done[r["tenant"],r["step"]]) for r in ok if (r["tenant"],r["step"]) in done]
            def samples(name):
                return [e["metrics"][name] for _,e in wire if isinstance(e["metrics"].get(name),(float,int))]
            periods[label]=dict(n=len(items), finishes=len(lat), p50_ms=quant(lat,.5),p95_ms=quant(lat,.95),
                hits93=sum(t<=93 for t in lat),hits363=sum(t<=363.740 for t in lat),
                guard_p50_ms=quant(samples("gpu_guard_queue_latency_ms"),.5),
                guard_p95_ms=quant(samples("gpu_guard_queue_latency_ms"),.95),
                presend_p95_ms=quant([1000*(e["start"]-r["ready"]) for r,e in wire],.95),
                paths=dict(Counter(str(e["metrics"].get("probe_kv_mode") or (e["metrics"].get("parked_probe") or {}).get("mode"))
                                   for _,e in wire)))
            for interval in ("gpu_guard_prepare_ms", "gpu_guard_wait_ms", "gpu_guard_scope_ms"):
                values = samples(interval)
                if values:
                    periods[label][interval] = dict(n=len(values), p50=quant(values, .5), p95=quant(values, .95))
        folder_for_case=folder/"runs"/case
        report={}
        for filename in ("resource-report-worker.json","resource-report-final.json"):
            report_path=folder_for_case/filename
            if report_path.is_file():
                candidate=json.loads(report_path.read_bytes())
                if any(v is not None for v in candidate.values()):
                    report=candidate
                    break
        pressure=report.get("pressure_park") or {}
        prep=pressure.get("preparations")
        if prep is not None:
            assert max(prep[k] for k in ("active","waiting","charged_bytes","quarantined"))==0
            assert prep["peak_active"]<=prep["max_active"]
        native_work=(report.get("native") or {}).get("work",{})
        host_images=sum((rec["metrics"].get("parked_probe") or {}).get("kv_host_bytes",0) for rec in done.values())
        host_images+=native_work.get("host_kv_image_bytes_requested",0)
        data[case]=dict(arm=arm,seed=seed,last_clean_seconds=round(end_setup,4),clean_failed=clean_failed,
                        logical_host_image_gib=host_images/(1<<30) if events else None,
                        peak_native_prefix_bytes=report.get("peak_device_prefix_bytes"),
                        native_overtakes=report.get("ready_read_overtakes"),preparation=prep,
                        last_clean_across_arms_seconds=round(cutoff,4),periods=periods)
    return data


if __name__=="__main__": print(json.dumps(main(Path(sys.argv[1])),indent=2))
