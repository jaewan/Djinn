"""Summarize actual settled movement cost and per-request latency from the raw mixed runs."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

MS=1_000_000
MIB=1<<20


def percentile(rows,p):
    values=sorted(rows)
    return round(values[round((len(values)-1)*p)],3) if values else None


def summarize(root):
    records={}
    for file in sorted((root/"results").glob("*.json")):
        kind,block=file.stem.split("-")
        row=json.loads(file.read_bytes())
        config=json.loads((root/"manifests"/f"block-{block}.json").read_bytes())
        for arm,patterns in row["results"].items():
            for pattern,episode in patterns.items():
                group="heldout" if pattern in config["paper"]["heldout"] else "original"
                key=f"{kind}/{arm}/{group}"
                data=records.setdefault(key,dict(episodes=0,declined=Counter(),costs=defaultdict(list),
                    driver=defaultdict(list),latencies=defaultdict(list),waits=defaultdict(list),
                    elapsed_ms=defaultdict(list),first=Counter(),statuses=Counter()))
                data["episodes"]+=1
                if "setup_refusal" in episode:
                    metrics=episode["setup_refusal"]["metrics"]
                    data["declined"][metrics["phase"]]+=1
                    continue
                for event in episode["decisions"]:
                    if event["event"]=="reclaim":
                        label=(event["offer"],event["key"],event["destination"],"advance" if event["advance"] else "dispatch")
                        data["first"]["/".join(label)]+=1
                for event in episode["placement"]:
                    label="/".join([event["source"]["key"],event["source"]["placement"],event["destination"]["placement"]])
                    data["costs"][label].append((event["settled_ns"]-event["started_ns"])/MS)
                    data["driver"][label].append(event["driver_delta"]/MIB)
                for job,out in episode["outcomes"].items():
                    data["statuses"][f"{job}/{out['status']}"]+=1
                    if out["status"]=="ok":
                        data["latencies"][job].append((out["delivered_ns"]-out["offered_ns"])/MS)
                        data["waits"][job].append((out["dispatch_ns"]-out["offered_ns"])/MS)
                        data["elapsed_ms"][job].append((out["delivered_ns"]-out["dispatch_ns"])/MS)
    for data in records.values():
        for k in ("costs","driver","latencies","waits","elapsed_ms"):
            data[k]={label:dict(n=len(v),p50=percentile(v,.5),p95=percentile(v,.95)) for label,v in data[k].items()}
    return records


if __name__=="__main__": print(json.dumps(summarize(Path(sys.argv[1])),indent=2))
