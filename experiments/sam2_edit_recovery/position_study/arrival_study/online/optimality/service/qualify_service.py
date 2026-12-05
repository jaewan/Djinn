"""Qualify scheduled edit and track replay, including a track lost before session close."""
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


def qualify(*, single_slot=False):
    if not __debug__:
        raise RuntimeError("qualification requires assertions")
    qual = EXP/"results/qualified_resident"
    oracle = json.loads((qual/"oracle.json").read_text())["references"]["alice_single"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        cmd = [sys.executable, "-B", str(EXP/"serve.py"), "--scheduled-workflows", "--arm", "djinn",
               "--device", "cuda:0", "--allocator-mib", "860" if single_slot else "1050",
               "--inputs", str(qual/"inputs"),
               "--assets", str(DEFAULT_ASSETS), "--events", str(path/"events.jsonl"), "--ready", str(path/"ready")]
        if single_slot:
            cmd.append("--single-predictor-slot")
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
                assert ready["single_predictor_slot"] == single_slot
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
                with socket.create_connection(("127.0.0.1", client.port), timeout=30) as sock:
                    steps = [dict(track, drop_reply=True), close]
                    sock.sendall(json.dumps({"op": "workflow", "steps": steps}).encode() + b"\n")
                    assert not sock.recv(1)

                # The scope's queued close precedes this duplicate. Its exact
                # close receipt confirms cleanup before retrying the lost track.
                done = rpc(dict(close, offer_id=str(uuid4())))
                assert done == {"status": "ok", "revision": 3}
                frames = rpc(dict(track, offer_id=str(uuid4())))
                assert frames["status"] == "ok" and frames["revision"] == 3
                hashes = [check_mask(item, oracle[f"tracked_frame_{i}"], i, 2)
                          for i, item in enumerate(frames["frames"])]
                assert len(hashes) == 2

                events = [json.loads(line) for line in (path/"events.jsonl").read_text().splitlines()]
                commits = [e for e in events if e["event"] == "commit"]
                correction = [e for e in commits if e.get("attempt") == "correction"]
                tracks = [e for e in commits if e.get("attempt") == "track"]
                closes = [e for e in commits if e.get("attempt") == "close"]
                assert len(correction) == len(tracks) == len(closes) == 1
                drops = [e for e in events if e["event"] == "transport_drop_after_commit"]
                assert [e["attempt"] for e in drops] == ["correction", "track"]
                terminal = [e for e in events if e["event"] == "replay" and e.get("terminal")]
                assert len(terminal) == 1 and terminal[0]["attempt"] == "track"
                assert tracks[0]["sequence"] < drops[-1]["sequence"]
                assert tracks[0]["sequence"] < closes[0]["sequence"]
                assert closes[0]["sequence"] < terminal[0]["sequence"]
                return dict(correction_commits=1, track_commits=1, initial=initial_hash,
                            corrected=corrected, track=hashes, close=done,
                            terminal_replay_after_close=True, single_predictor_slot=single_slot,
                            scheduled_workflows=True)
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
    ap.add_argument("--single-slot", action="store_true")
    args=ap.parse_args()
    result=qualify(single_slot=args.single_slot)
    with args.out.open("x") as f:
        f.write(json.dumps(result,indent=2)+"\n")
