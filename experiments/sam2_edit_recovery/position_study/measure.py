"""Per-offer client timing, exact masks and allocator results for two live SAM annotators."""
import argparse
from contextlib import ExitStack
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns
from types import SimpleNamespace
from uuid import uuid4

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
from benchmark import check_mask
from reproduce import DEFAULT_ASSETS, sha, source_identity
from run_comparison import ALICE_INITIAL, ALICE_CORRECTION, BOB_INITIAL, Trial


def episode(trial, idx, oracle):
    rows, revisions = [], {"alice": None, "bob": None}
    sids = {u:f"{u}-{idx}" for u in revisions}
    start = monotonic_ns()

    def offer(user, label, op, attempt, base, payload, revision, refs=(), replay=False):
        row = dict(user=user, label=label, op=op, start_ns=monotonic_ns()-start)
        rows.append(row)
        if op != "open" and (revisions[user] is None or
                (revisions[user] != base if not replay else revisions[user] < revision)):
            row["status"] = "missing_predecessor"
            return
        oid = str(uuid4())
        req = trial.envelope(op, sids[user], attempt, base, payload, offer_id=oid)
        begin = monotonic_ns()
        result = trial.rpc(req)
        row.update(offer_id=oid, ms=(monotonic_ns()-begin)/1e6, status=result["status"])
        if result["status"] != "ok":
            row["error"] = result
            return
        assert result["revision"] == revision
        if not replay:
            revisions[user] = revision
        if refs:
            outputs = result["frames"] if op in ("track","observe") else [result]
            assert len(outputs) == len(refs)
            for i, (out, key) in enumerate(zip(outputs, refs)):
                check_mask(out, oracle[user+"_single"][key], i, 2 if user == "alice" else 1)

    frames = ("tracked_frame_0","tracked_frame_1")
    for u in sids:
        offer(u, u+"_open", "open","open",0,{"video":u},0)
    offer("alice","alice_initial","edit","initial",0,ALICE_INITIAL,1,["edit_1_preview"])
    offer("bob","bob_initial","edit","initial",0,BOB_INITIAL,1,["edit_1_preview"])
    offer("bob","bob_track","track","track",1,{"start_frame":0},2,frames)
    offer("alice","alice_replay","edit","initial",0,ALICE_INITIAL,1,["edit_1_preview"],True)
    offer("alice","alice_correction","edit","correct",1,ALICE_CORRECTION,2,["edit_2_preview"])
    offer("alice","alice_track","track","track",2,{"start_frame":0},3,frames)
    offer("bob","bob_replay","track","track",1,{"start_frame":0},2,frames,True)
    for u in sids:
        rev = revisions[u] or 0
        offer(u,u+"_close","close","close",rev,{},rev)
    return dict(offers=rows, whole_ms=(monotonic_ns()-start)/1e6,
                joint=all(r["status"]=="ok" for r in rows))


def measure(out, placement, block, name, cap):
    arm, policy = name.split("-")
    qual = EXP/"results"/("qualified_"+placement)
    args = SimpleNamespace(out=out, inputs=qual/"inputs", device="cuda:0", assets=DEFAULT_ASSETS,
                           benchmark=True, model_positions=policy!="baseline", inline_model_positions=policy=="inline",
                           omit_model_positions=policy=="omission", allocator_mib=cap, offload_video_to_cpu=placement=="offloaded",
                           offload_state_to_cpu=placement=="offloaded")
    oracle = json.loads((qual/"oracle.json").read_text())
    trial = Trial(arm,block,args)
    try:
        start = monotonic_ns()
        trial.start()
        startup_ms = (monotonic_ns() - start) / 1e6
        ready = json.loads(trial.ready.read_text())
        assert ready["allocator_mib"]==cap and ready["model_positions"]==args.model_positions
        assert ready["inline_model_positions"]==args.inline_model_positions
        assert ready["omit_model_positions"] == args.omit_model_positions
        if cap:
            assert ready["startup_gpu"]["reserved_bytes.all.peak"] <= cap * 2**20
        episodes = [episode(trial, i, oracle["references"]) for i in range(3 if cap is None else 1)]
    finally:
        trial.stop()
    events = [json.loads(x) for x in trial.events.read_text().splitlines()]
    gpu = {e["offer_id"]:e for e in events}
    for ep in episodes:
        for r in ep["offers"]:
            if r["status"] == "missing_predecessor":
                continue
            e = gpu.pop(r["offer_id"])
            assert e["event"] == "benchmark_gpu_allocation" and e["op"]==r["op"]
            r.update({k:e[k] for k in ("allocator_ooms","peak_allocated_bytes","peak_reserved_bytes",
                                       "allocated_after_bytes")})
            if cap:
                assert r["peak_reserved_bytes"] <= cap * 2**20
            if r["status"] != "ok":
                assert cap and r["allocator_ooms"] > 0, r
        if cap is None:
            assert ep["joint"]
    assert not gpu
    return dict(placement=placement, policy=name, cap_mib=cap, block=block,
                startup_ms=startup_ms, startup_gpu=ready["startup_gpu"],
                warmups=int(cap is None), oracle_sha256=sha(qual/"oracle.json"), episodes=episodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--qualification",type=Path,required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=False, parents=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", PYTHONHASHSEED="0")
    for key in ("PYTORCH_ALLOC_CONF","PYTORCH_CUDA_ALLOC_CONF","CUDA_LAUNCH_BLOCKING"):
        os.environ.pop(key,None)
    starts = ["djinn-baseline","djinn-shared","native-shared","native-baseline"]
    schedule=[]
    for placement in ("resident","offloaded"):
        assert json.loads((args.qualification/placement/"audit.json").read_text())["passed"]
        for i in range(4):
            for name in starts[i:]+starts[:i]:
                schedule.append((placement,i+1,name,None))
        schedule.append((placement,1,"djinn-inline",None))
        for cap in (800,900):
            for block, order in enumerate((starts,starts[::-1]),1):
                schedule.extend((placement,block,name,cap) for name in order)
    (args.out/"manifest.json").write_text(json.dumps(dict(schedule=schedule,source=source_identity(),
        runner=sha(Path(__file__)), gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,memory.total,driver_version","--format=csv"],text=True)),indent=2)+"\n")
    with ExitStack() as locks:
        for lock in ("host-performance","gpu0"):
            handle=locks.enter_context(open(f"/tmp/djinn-resource-locks/{lock}.lock","a"))
            fcntl.flock(handle,fcntl.LOCK_EX)
        for placement,block,name,cap in schedule:
            key=f"{placement}-{cap or 'roomy'}-{name}-{block}"
            print(key,flush=True)
            data=measure(args.out/"workers"/key, placement,block,name,cap)
            (args.out/(key+".json.gz")).write_bytes(gzip.compress(json.dumps(data).encode(),mtime=0))


if __name__=="__main__":
    main()
