"""Continue in independent GPU windows after the frozen revision replays."""
import collections
import datetime
import json
import random
from pathlib import Path
import subprocess
import sys
import time
from h2.paths import BASE, TOOLS
from h2.score import grade

CONTROL = "observe"
CANDIDATES = ["wait", "joined", "parked_read", "on_refusal"]


def log(text):
    print(datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), text, flush=True)


def wait_for(path):
    while not path.exists():
        time.sleep(8)
    if path.read_text().strip() != "0":
        raise RuntimeError(f"failed upstream job: {path}")


def qualified(mode):
    path = BASE/"runs"/f"{mode}-n2-s3-d17-qual"
    r = grade(path, BASE/"oracle")
    return bool(r and r["exit"] == "0" and r["clean_ok"] == 2 and r["successful"] == 4 and r["offered"] == 4
                and not r["bad_output_keys"] and not r["errors"])


def run(mode, n, seed, duration=420, label="main"):
    name = f"{mode}-n{n}-s{seed}-d{duration}-{label}"
    path = BASE/"runs"/name
    if not (path/"exit").exists():
        log("starting " + name)
        while True:
            cmd = [str(TOOLS/"locked.sh"), "bash", str(TOOLS/"study_replay.sh"), mode, str(n), str(seed), str(duration), label]
            p = subprocess.run(cmd)
            if p.returncode != 3 or (path/"started.txt").exists():
                break
            log("another GPU owner holds the window; retrying")
            time.sleep(20)
        if p.returncode:
            raise RuntimeError(f"run failed: {name} ({p.returncode})")
    wait_for(path/"exit")
    r = grade(path, BASE/"oracle")
    if not r or r["errors"]:
        raise RuntimeError(f"invalid run: {name}")
    log(f"{name} strict={r['strict']}/{r['offered']} goodput={r['strict_per_s']:.3f}, wrong/unverified={len(r['bad_output_keys'])}")
    return r


def main():
    modes = [m for m in [CONTROL, *CANDIDATES, "native-retained"] if qualified(m)]
    log("qualified modes " + str(modes))
    if CONTROL not in modes or "native-retained" not in modes:
        raise RuntimeError("recover qualification before collecting more comparative evidence")
    order = [m for m in [CONTROL,*CANDIDATES] if m in modes]
    random.Random(20261207).shuffle(order)
    # The full native cells and the screen interleave so the native baseline
    # does not inherit a single contiguous characteristic host-load period.
    queue = [(m,32,3,150) for m in order]
    for at, n, s in [(1,24,3),(4,12,4),(7,32,3)]:
        queue.insert(at,("native-retained",n,s,420))
    scores = {}
    for mode,n,seed,duration in queue:
        r = run(mode,n,seed,duration)
        if duration==150:
            scores[mode]=r
    control = scores[CONTROL]
    gains = sorted((m for m,r in scores.items() if m!=CONTROL and not r["bad_output_keys"] and
                      r["strict_per_s"] > control["strict_per_s"]), key=lambda m: scores[m]["strict_per_s"], reverse=True)
    if control["bad_output_keys"]:
        raise RuntimeError("control failed output qualification at pressure")
    decision = {"screen_order":order,"eligible":gains,"screen":{m:r["strict_per_s"] for m,r in scores.items()}}
    (BASE/"screen-decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    if not gains:
        log("no treatment increased verified strict goodput on the pressure screen")
        # Still measure all three matched 420 s Djinn/native controls.
        for n,seed in ((32,3),(24,3),(12,4)):
            run(CONTROL,n,seed)
        return
    m=gains[0]
    log("confirming " + m)
    pairs={}
    for n,seed,arms in [(32,3,[m,CONTROL]),(12,4,[CONTROL,m]),(24,3,[m,CONTROL])]:
        x={arm:run(arm,n,seed) for arm in arms}
        pairs[n] = {"candidate": x[m], "control": x[CONTROL]}
    def safe(r):
        return not r["bad_output_keys"] and not r["errors"]
    # One-seed screening: held-out testing determines uncertainty and whether a
    # small lower-load difference is genuine. Allow one fewer strict offer in
    # 360 seconds at N12; require both strict fraction and absolute work at N32.
    pass_gate = (all(safe(r) for p in pairs.values() for r in p.values())
                 and pairs[32]["candidate"]["strict"] > pairs[32]["control"]["strict"]
                 and pairs[32]["candidate"]["strict_pct"] > pairs[32]["control"]["strict_pct"]
                 and pairs[12]["candidate"]["strict"] + 1 >= pairs[12]["control"]["strict"])
    decision.update(selected=m, full={n:{k:[r["strict"],r["offered"]] for k,r in p.items()} for n,p in pairs.items()}, held_out_gate=pass_gate)
    (BASE/"screen-decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    log("held-out gate " + str(pass_gate))


if __name__ == "__main__":
    main()
