"""Run the five fixed-release, three-arm confirmation only after its recorded promotion gate passes."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import random
import statistics
import subprocess
import time
from h2.paths import BASE, BENCH, RUNTIME, TOOLS
from h2.score import grade

import sys
SEEDS=tuple(range(6,11))


def locked(command, env):
    while True:
        p=subprocess.run([str(TOOLS/"locked.sh"),*map(str,command)],env=env)
        if p.returncode != 3:
            if p.returncode:
                raise RuntimeError(f"failed command: {command}")
            return
        time.sleep(20)


def main():
    knee = "--knee" in sys.argv
    n = 24 if knee else 32
    while True:
        p=BASE/("knee-decision.json" if knee else "screen-decision.json")
        try:
            decision=json.loads(p.read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(12)
            continue
        if not knee and not decision.get("eligible"):
            print("No pressure screen promotion.", flush=True)
            return
        if "held_out_gate" in decision:
            break
        time.sleep(12)
    if not decision["held_out_gate"]:
        print("The full development gate did not pass.", flush=True)
        return
    selected=decision["policy" if knee else "selected"]
    env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (BENCH, RUNTIME))), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",DJINN_IMPORT_MODE="managed")
    manifest=json.loads((BASE/"traces"/("held-out-n24-manifest.json" if knee else "held-out-manifest.json")).read_text())
    missing=[]
    for seed in SEEDS:
        t=BASE/"traces"/f"n{n}_s{seed}.jsonl"
        if hashlib.sha256(t.read_bytes()).hexdigest()!=manifest[t.name]:
            raise ValueError("held-out trace changed")
        if not (BASE/"oracle"/t.name).is_file():
            missing.append(t)
    if missing:
        locked([sys.executable,"-B","-m","h2.reference","--output",BASE/"oracle","--traces",*missing],env)
    native_runs={}
    seed0=3
    for arm in ("native-retained","native-layer"):
        d=BASE/"runs"/f"{arm}-n{n}-s{seed0}-d420-main"
        while not (d/"exit").exists():
            time.sleep(8)
        r=grade(d,BASE/"oracle")
        if not r or r["exit"]!="0" or r["errors"] or r["bad_output_keys"]:
            raise RuntimeError(f"native comparator did not qualify at N{n}: {arm}")
        native_runs[arm]=r["strict_per_s"]
    native_ref=max(native_runs,key=native_runs.get)
    arms=[selected,"observe",native_ref]
    random.Random(20261207).shuffle(arms)
    observations=[]
    for i,seed in enumerate(SEEDS):
        order=arms[i%3:]+arms[:i%3]
        if i>=3:
            order=order[::-1]
        offered=None
        pair={}
        for arm in order:
            name=f"{arm}-n{n}-s{seed}-d420-fixed"
            p=BASE/"runs"/name
            if not (p/"exit").exists():
                locked(["bash",TOOLS/"study_replay.sh",arm,n,seed,420,"fixed"],
                       dict(env,H2_TRACE_OVERRIDE=str(BASE/"traces"/f"n{n}_s{seed}.jsonl")))
            r=grade(p,BASE/"oracle")
            if not r or r["exit"]!="0" or r["errors"] or r["arrival_clock"]!="fixed" or not r["offered"]:
                raise RuntimeError(f"invalid fixed release replay {name}")
            if offered is not None and r["offered"]!=offered:
                raise RuntimeError("the arms saw different offered counts")
            offered=r["offered"]
            pair[arm]=dict(strict=r["strict"],offered=offered,goodput=r["strict_per_s"],wrong=r["bad_output_keys"])
            print(datetime.datetime.now(datetime.timezone.utc).isoformat(),name,pair[arm],flush=True)
        observations.append(dict(seed=seed,arms=pair))
    summary={}
    for comparator in ("observe",native_ref):
        vals=[p["arms"][selected]["goodput"]-p["arms"][comparator]["goodput"] for p in observations]
        mean=statistics.mean(vals)
        width=2.77645*statistics.stdev(vals)/(len(vals)**.5)
        summary[comparator]=dict(differences=vals,paired_mean=mean,t95=[mean-width,mean+width])
    (BASE/("held-out-result-n24.json" if knee else "held-out-result.json")).write_text(json.dumps(dict(selected=selected,native_ref=native_ref,native_selection=native_runs,seeds=observations,summary=summary),indent=2)+"\n")


if __name__=="__main__":
    main()
