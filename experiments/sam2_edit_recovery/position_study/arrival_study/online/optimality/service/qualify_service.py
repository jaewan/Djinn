"""Exercise the scheduled service through its CLI and recover a dropped edit reply."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from run import ALICE_CORRECTION, ALICE_INITIAL, DEFAULT_ASSETS, EXP, Trial, check_mask


def qualify():
    if not __debug__:
        raise RuntimeError("qualification requires assertions")
    qual = EXP/"results/qualified_resident"
    oracle = json.loads((qual/"oracle.json").read_text())["references"]["alice_single"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        cmd = [sys.executable, "-B", str(EXP/"serve.py"), "--scheduled-workflows", "--arm", "djinn",
               "--device", "cuda:0", "--allocator-mib", "1050", "--inputs", str(qual/"inputs"),
               "--assets", str(DEFAULT_ASSETS), "--events", str(path/"events.jsonl"), "--ready", str(path/"ready")]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                   DJINN_IMPORT_MODE="managed", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", TQDM_DISABLE="1")
        env.pop("PYTORCH_ALLOC_CONF", None)
        with (path/"worker.log").open("w") as log:
            proc = subprocess.Popen(cmd,env=env,stderr=log,stdout=log)
            try:
                deadline = monotonic()+90
                while not (path/"ready").is_file():
                    if proc.poll() is not None or monotonic()>=deadline:
                        raise RuntimeError((path/"worker.log").read_text()[-2048:])
                    sleep(.1)
                ready=json.loads((path/"ready").read_text())
                assert ready["scheduled_workflows"] and ready["host_continuations"] and ready["omit_model_positions"]
                client=SimpleNamespace(incarnation=ready["worker_incarnation"],port=ready["port"])
                def request(op,name,rev,payload):
                    return Trial.envelope(client,op,"alice",name,rev,payload,offer_id=str(uuid4()))
                def rpc(req):
                    return Trial.rpc(client,req)
                assert rpc(request("open","open",0,{"video":"alice"}))["revision"]==0
                initial=rpc(request("edit","initial",0,ALICE_INITIAL))
                initial_hash=check_mask(initial,oracle["edit_1_preview"],0,2)
                corr=request("edit","correction",1,ALICE_CORRECTION)
                lost=rpc(dict(corr,drop_reply=True))
                assert lost is None
                replay=rpc(dict(corr,offer_id=str(uuid4())))
                assert replay["revision"]==2
                corrected=check_mask(replay,oracle["edit_2_preview"],0,2)
                track=request("track","track",2,{"start_frame":0})
                close=request("close","close",3,{})
                with socket.create_connection(("127.0.0.1",client.port),timeout=30) as sock:
                    sock.sendall(json.dumps({"op":"workflow","steps":[track,close]}).encode()+b"\n")
                    with sock.makefile("rb") as stream:
                        frames=json.loads(stream.readline())
                        hashes=[check_mask(item,oracle[f"tracked_frame_{i}"],i,2) for i,item in enumerate(frames["frames"])]
                        assert len(hashes)==2 and frames["revision"]==3
                        done=json.loads(stream.readline())
                        assert done=={"status":"ok","revision":3} and not stream.read(1)
                events=[json.loads(l) for l in (path/"events.jsonl").read_text().splitlines()]
                commits=[e for e in events if e["event"]=="commit" and e.get("attempt")=="correction"]
                assert len(commits)==1
                assert sum(e["event"]=="transport_drop_after_commit" for e in events)==1
                return dict(correction_commits=len(commits),initial=initial_hash,corrected=corrected,
                            track=hashes,close=done,scheduled_workflows=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    result=qualify()
    with args.out.open("x") as f:
        f.write(json.dumps(result,indent=2)+"\n")
