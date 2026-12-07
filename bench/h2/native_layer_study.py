"""Interleave the portable HF-layer native control with the same-budget stock-native runs."""
import datetime
import json
import os
import time
from h2.held_out import locked
from h2.paths import BASE, TOOLS
from h2.score import grade


def measure(n,seed,duration,label,trace=None):
    mode="native-layer"
    p=BASE/"runs"/f"{mode}-n{n}-s{seed}-d{duration}-{label}"
    if not (p/"exit").exists():
        env=os.environ.copy()
        if trace:
            env["H2_TRACE_OVERRIDE"]=str(trace)
        locked(["bash",str(TOOLS/"study_replay.sh"),mode,str(n),str(seed),str(duration),label],env)
    r=grade(p,BASE/"oracle")
    if not r or r["exit"]!="0" or r["errors"] or r["bad_output_keys"]:
        raise RuntimeError(f"publication or output failed for {p.name}: {r}")
    print(datetime.datetime.now(datetime.timezone.utc).isoformat(),p.name,r["strict"],r["offered"],r["strict_per_s"],flush=True)
    return r


def main():
    qual=measure(2,3,17,"qual",BASE/"traces/n2_qual.jsonl")
    if qual["clean_ok"]!=2 or qual["successful"]!=4:
        raise RuntimeError("native layer control did not qualify")
    data={}
    for n,seed in ((24,3),(12,4),(32,3)):
        parent=BASE/"runs"/f"native-retained-n{n}-s{seed}-d420-main"
        while not (parent/"exit").exists():
            time.sleep(8)
        if (parent/"exit").read_text().strip()!="0":
            raise RuntimeError(f"stock-native run failed: {parent}")
        r=measure(n,seed,420,"main")
        d=BASE/"runs"/r["run"]
        report=json.loads((d/"resource-report-final.json").read_text())["native"]
        data[n]=dict(run=r["run"],strict=r["strict"],offered=r["offered"],strict_per_s=r["strict_per_s"],work=report["work"])
        if not report["work"].get("host_layer_reads"):
            raise RuntimeError(f"N{n} did not exercise a host-backed read")
    (BASE/"native-layer-result.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()
