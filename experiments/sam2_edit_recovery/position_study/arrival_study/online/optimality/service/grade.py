"""Grade every paired workflow from the returned per-step evidence and isolated mask references."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from study import releases
from run import EXP, STEPS

MODES = ("fifo_cold","edf_cold","edf_prepared")


def grade(folder, *, delivery=False):
    if not __debug__:
        raise RuntimeError("receipt verification requires assertions")
    oracle = (EXP/"results/qualified_resident/oracle.json").read_bytes()
    refs = json.loads(oracle)["references"]
    source = None
    cells = []
    cases = list(product(("resuming","short_idle","long_idle"), (860,1050), (1,2), MODES))
    if delivery:
        cases.extend(("resuming",1050,b,"edf_unflushed") for b in (1,2))
    assert {p.stem for p in folder.glob("*.json")} == {"-".join(map(str,c)) for c in cases}
    for pattern, cap, block, mode in cases:
        name = f"{pattern}-{cap}-{block}-{mode}.json"
        d = json.loads((folder/name).read_text())
        assert (d["pattern"],d["cap_mib"],d["block"],d["mode"]) == (pattern,cap,block,mode)
        assert d["oracle_sha256"] == sha256(oracle).hexdigest() and "A40" in d["gpu"]
        assert d.get("separate_client_process", False) == delivery
        assert d["prepared"] == (cap >= 1000 and mode in ("edf_prepared", "edf_unflushed"))
        assert d["ooms"] == 0 and 0 < d["peak_reserved_mib"] <= cap
        if source is None:
            source = d["source"]
        assert d["source"] == source
        due = releases(pattern,block)
        assert d["releases_ms"] == due and d["old_generation"] != d["new_generation"]
        assert d["open_bindings"] == {"alice":d["old_generation"],"bob":d["new_generation"]}
        ordered = d["dispatches"]
        assert all(prev["finish_ms"] <= cur["start_ms"] for prev,cur in zip(ordered,ordered[1:]))
        if cap < 1000:
            close = next(r for r in ordered if r["user"] == "alice" and r["op"] == "close")
            opening = next(r for r in ordered if r["user"] == "bob" and r["op"] == "open")
            assert close["finish_ms"] <= opening["start_ms"]
        track = {}
        for u, steps in STEPS.items():
            rows = d["users"][u]["replies"]
            dispatch = [item for item in ordered if item["user"] == u]
            assert len(rows) == len(dispatch) == len(steps)
            begin = d["users"][u]["offered_ms"]
            assert begin >= due[u]-0.1
            for r, executed, (label,op,base,_,names) in zip(rows,dispatch,steps):
                assert r["op"] == executed["attempt"] == label and executed["op"] == op
                assert executed["scope"] == (None if op == "close" else d["open_bindings"][u])
                assert r["finish_ms"] >= executed["finish_ms"] >= executed["start_ms"] >= d["users"][u]["offered_ms"]
                assert r["finish_ms"] >= begin and r["revision"] == base + int(op in ("edit","track"))
                assert r["masks"] == [refs[u+"_single"][n]["mask_sha256"] for n in names]
                begin = r["finish_ms"]
                if label == "track":
                    track[u] = begin - due[u]
        if cap >= 1000 and mode.startswith("edf"):
            track_order = [r["user"] for r in ordered if r["op"] == "track"]
            assert track_order == sorted(due,key=due.get)
        cells.append(dict(pattern=pattern,cap=cap,block=block,mode=mode,track_ms=track,
                          worst_ms=max(track.values()),preparation_ms=d["preparation_ms"],
                          ooms=d["ooms"],peak_reserved_mib=d["peak_reserved_mib"]))
    result = []
    for cap,mode in list(product((860,1050),MODES)) + ([(1050,"edf_unflushed")] if delivery else []):
        group = [c for c in cells if (c["cap"],c["mode"])==(cap,mode)]
        result.append(dict(cap=cap,mode=mode,workers=len(group),both_1500=sum(c["worst_ms"]<=1500 for c in group),
                           median_worst_ms=median(c["worst_ms"] for c in group),
                           median_prep_ms=median(c["preparation_ms"] for c in group),
                           peak_reserved_mib=max(c["peak_reserved_mib"] for c in group)))
    return dict(results=result, cells=cells)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("campaign",type=Path)
    ap.add_argument("--delivery", action="store_true", help="verify the separate-process experiment and its controls")
    args=ap.parse_args()
    print(json.dumps(grade(args.campaign,delivery=args.delivery),indent=2))
