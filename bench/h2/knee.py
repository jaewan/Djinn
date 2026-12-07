"""N24 tests latency under active but feasible residency; reuse existing matched runs."""
import json
import time
from h2.score import BASE
from h2.h2_campaign import run, wait_for


def main():
    while True:
        try:
            d=json.loads((BASE/"screen-decision.json").read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(12)
            continue
        if "held_out_gate" in d or not d.get("eligible"):
            break
        time.sleep(12)
    if not d.get("eligible"):
        wait_for(BASE/"runs/observe-n12-s4-d420-main/exit")
    m="parked_read"
    candidate,control=[run(arm,24,3) for arm in (m,"observe")]
    result={"policy":m,"n24":{k:[r["strict"],r["offered"]] for k,r in (("read",candidate),("observe",control))}}
    possible=(candidate["strict"]>control["strict"] and candidate["strict_pct"]>control["strict_pct"]
              and not candidate["bad_output_keys"] and not control["bad_output_keys"])
    if possible and not d.get("held_out_gate"):
        a,b=[run(arm,12,4) for arm in (m,"observe")]
        result["n12"]={"read":[a["strict"],a["offered"]],"observe":[b["strict"],b["offered"]]}
        result["held_out_gate"]=a["strict"]+1>=b["strict"] and not a["bad_output_keys"] and not b["bad_output_keys"]
    else:
        result["held_out_gate"]=False
    (BASE/"knee-decision.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
