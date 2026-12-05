"""Run the two TCP clients in an interpreter separate from the GPU service."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from benchmark import check_mask


def offer(sid, config):
    def now():
        return (monotonic()-config["start"])*1000
    steps = config["steps"][sid]
    requests = [dict(step["request"]) for step in steps]
    sleep(max(0,(config["release"][sid]-now())/1000))
    offered = now()
    if sid == "bob":
        print("reload",flush=True)
        arm, ticket = sys.stdin.readline().strip().split()
        assert arm == "armed" and requests[0]["op"] == "open"
        requests[0]["activation_ticket"] = ticket
    encoded = json.dumps(dict(op="workflow", steps=requests), separators=(",",":")).encode()+b"\n"
    replies = []
    with socket.create_connection(("127.0.0.1",config["port"]),timeout=30) as sock:
        sock.sendall(encoded)
        with sock.makefile("rb") as stream:
            for step in steps:
                answer = json.loads(stream.readline(16*1024*1024))
                req = step["request"]
                assert answer["status"] == "ok", answer
                assert answer["revision"] == req["base_revision"] + int(req["op"] in ("edit","track"))
                outputs = answer["frames"] if req["op"]=="track" else [answer] if step["refs"] else []
                assert len(outputs)==len(step["refs"])
                digests = [check_mask(x,ref,i,2 if sid=="alice" else 1)
                           for i,(x,ref) in enumerate(zip(outputs,step["refs"]))]
                replies.append(dict(op=req["attempt"],finish_ms=now(),revision=answer["revision"],masks=digests))
            assert not stream.read(1)
    return dict(offered_ms=offered,replies=replies)


if __name__=="__main__":
    print("ready",flush=True)
    config=json.loads(sys.stdin.readline())
    with ThreadPoolExecutor(max_workers=2) as pool:
        work={sid:pool.submit(offer,sid,config) for sid in config["steps"]}
        print(json.dumps({sid:f.result() for sid,f in work.items()}),flush=True)
