"""Independently check both tenants' outputs, decision ownership and the pressure controls."""
import json
from pathlib import Path
import sys


def load(p): return json.loads(p.read_bytes())


def verify(root, trial):
    images = load(root/"wire/oracle.json")
    ll = next(r for r in map(json.loads,(root/"oracle/n2_qual.jsonl").open()) if r.get("tenant")=="t00" and r.get("step")==0)
    llama_reference = {k:ll[k] for k in ("sha256","dtype","shape")}
    result={}
    for mode,expected in (("roomy","roomy"),("off","refused"),("on","parked")):
        path=trial/mode
        rec=load(path/"result.json")
        stop=json.loads((path/"gpu.jsonl").read_text().splitlines()[-1])
        assert stop["event"]=="end" and not stop["foreign"] and stop["child_exit"]==0
        assert rec["mode"]==mode and rec["result"]==expected
        events=[json.loads(x) for x in (path/"public-events.jsonl").read_text().splitlines()]
        assert events==rec["chronology"] and [e["ns"] for e in events] == sorted(e["ns"] for e in events)
        assert rec["manifest"]["deployment_profile"]["serving_profile"]=="model-v1-placement"
        opens=[e for e in events if e["event"]=="llama_open"]
        reads=[e for e in events if e["event"]=="llama_read"]
        assert len(opens)==1 and len(reads)==2 and opens[0]["session"]=="t00" and opens[0]["tokens"]==7168
        assert all(r["proof"]==llama_reference and r["kv_read"]==dict(worker_epoch=opens[0]["worker_epoch"],version=1)
                   for r in reads)
        visions=[e for e in events if e["event"]=="vision"]
        successes=[v for v in visions if v["status"]=="success"]
        assert successes and all(v["proof"]==images["logits"] for v in successes)
        assert visions[0]["ns"]<opens[0]["ns"]<reads[0]["ns"]<visions[-1]["ns"]<reads[-1]["ns"]
        decisions=[v for v in successes if v["metrics"]["pressure_parked"]]
        charges=[e for e in events if e["event"]=="memory_level"]
        assert bool(charges)==(mode!="roomy")
        assert all(c["held"]>0 and 0 < c["free_after"] < c["target"] + rec["shortfall_mib"]*(1<<20)
                   for c in charges)
        failures=[v for v in visions if v["status"]!="success"]
        assert len(failures)==int(mode=="off") and all(v["metrics"]["error_code"]=="RESOURCE_EXHAUSTED"
                                                       and v["proof"] is None for v in failures)
        assert (len(decisions),rec["after"]["parks"]-rec["before"]["parks"])==(int(mode=="on"),)*2
        if decisions: assert decisions[0]["metrics"]["pressure_parked"]==["t00"]
        transferred=rec["after"]["bytes"]-rec["before"]["bytes"]
        assert transferred==((896<<20) if mode=="on" else 0)
        result[mode]=dict(vision_attempts=len(visions),vision_successes=len(successes),failures=len(failures),
                          llama_tokens=opens[0]["tokens"],llama_version=reads[-1]["kv_read"]["version"],
                          llama_route_before=reads[0]["route"],llama_route_after=reads[-1]["route"],
                          parks=len(decisions),parked_mib=transferred/(1<<20),holder=charges,
                          before=rec["before"]["refusals"],after=rec["after"]["refusals"],
                          vision_logits=images["logits"]["sha256"],llama_logits=llama_reference["sha256"])
    return result


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
