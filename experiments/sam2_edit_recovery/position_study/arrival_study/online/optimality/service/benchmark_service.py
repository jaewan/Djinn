"""Two independent TCP clients submit known SAM workflows and validate streamed replies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from study import releases
from run import (ALICE_INITIAL, DEFAULT_ASSETS, EXP, Handler, Hooks, STEPS, Server, Trial,
                 build_predictor_generation, build_worker, check_mask, source_identity, torch)


def run(pattern, cap, block, mode):
    assert __debug__ and "A40" in torch.cuda.get_device_name()
    sys.path.insert(0, str(DEFAULT_ASSETS / "sam2"))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(cap * 2**20/torch.cuda.get_device_properties(0).total_memory)
    qual = EXP/"results/qualified_resident"
    oracle_bytes = (qual/"oracle.json").read_bytes()
    refs = json.loads(oracle_bytes)["references"]
    args = SimpleNamespace(arm="djinn", assets=DEFAULT_ASSETS, inputs=qual/"inputs", device="cuda:0",
                           benchmark=True, model_positions=True, omit_model_positions=True, inline_model_positions=False,
                           offload_video_to_cpu=False, offload_state_to_cpu=False, host_continuations=True)
    hooks = Hooks("/dev/null", enabled=False)
    worker = build_worker(args, hooks, "workflows")
    release = releases(pattern,block)
    with Server(("127.0.0.1",0), Handler) as server:
        server.worker, server.hooks, server.device, server.benchmark = worker, hooks, "cuda:0", False
        service = server.enable_workflows(cap, deadline_order=mode != "fifo_cold")
        assert service.allow_overlap == (cap >= 1000)
        listener = Thread(target=server.serve_forever, daemon=True)
        listener.start()
        client = SimpleNamespace(incarnation="workflows", port=server.server_address[1])
        for label, op, payload in (("open","open",{"video":"alice"}), ("initial","edit",ALICE_INITIAL)):
            ans = Trial.rpc(client, Trial.envelope(client,op,"alice",label,0,payload))
            assert ans["status"] == "ok"
            if op=="edit":
                check_mask(ans,refs["alice_single"]["edit_1_preview"],0,2)
        old_scope = worker.generation_status()["current"]
        bindings = {}
        # Capture actual open-time leases even if a client is closed before a reply is read.
        pin = worker.generations.pin_open
        def logged_pin(sid):
            generation = pin(sid)
            bindings[sid] = generation.scope
            return generation
        worker.generations.pin_open = logged_pin
        bindings["alice"] = worker.generation_status()["session_generations"]["alice"]
        factory = lambda: build_predictor_generation(args,hooks)
        prep_start = monotonic()
        ticket = service.prepare(factory) if mode=="edf_prepared" else None
        prep_ms = (monotonic()-prep_start)*1000
        assert bool(ticket) == (mode=="edf_prepared" and cap >= 1000)
        assert worker.generation_status()["current"] == old_scope
        torch.cuda.synchronize()
        start = monotonic()+0.05
        dispatches = []
        execute = service.execute
        def record(req):
            row = dict(user=req["session_id"], op=req["op"], attempt=req["attempt"], start_ms=ms())
            answer = execute(req)
            row.update(finish_ms=ms(), scope=worker.generation_status()["session_generations"].get(req["session_id"]))
            dispatches.append(row)
            return answer
        service.execute = record
        reload = []
        def ms():
            return (monotonic()-start)*1000
        def user(sid):
            steps = STEPS[sid]
            requests = [Trial.envelope(client,op,sid,label,base,payload) for label,op,base,payload,_ in steps]
            encoded = json.dumps(dict(op="workflow",steps=requests),separators=(",",":")).encode()+b"\n"
            sleep(max(0,(release[sid]-ms())/1000))
            offered = ms()
            if sid=="bob":
                reload.append(service.request_reload(prepared=ticket) if ticket else service.request_reload(factory=factory))
            out = []
            with socket.create_connection(("127.0.0.1",client.port),timeout=30) as sock:
                sock.sendall(encoded)
                with sock.makefile("rb") as stream:
                    for label,op,base,_,names in steps:
                        answer = json.loads(stream.readline(16*1024*1024))
                        assert answer["status"]=="ok",answer
                        assert answer["revision"] == base+int(op in ("edit","track"))
                        outputs = answer["frames"] if op=="track" else [answer] if names else []
                        assert len(outputs)==len(names)
                        digests = [check_mask(x,refs[sid+"_single"][n],i,2 if sid=="alice" else 1)
                                   for i,(x,n) in enumerate(zip(outputs,names))]
                        out.append(dict(op=label, finish_ms=ms(), revision=answer["revision"], masks=digests))
                    assert not stream.read(1)
            return dict(offered_ms=offered, replies=out)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = {sid:pool.submit(user,sid) for sid in STEPS}
                receipts = {sid:f.result() for sid,f in futures.items()}
            new = reload[0].result(timeout=2)
            assert old_scope != new and bindings=={"alice":old_scope,"bob":new}
            assert not worker.generation_status()["session_generations"]
            torch.cuda.synchronize()
            stats = torch.cuda.memory_stats()
            assert stats["num_ooms"] == 0 and stats["reserved_bytes.all.peak"] <= cap*2**20
            return dict(pattern=pattern, mode=mode, cap_mib=cap, block=block, releases_ms=release, users=receipts,
                        prepared=bool(ticket), preparation_ms=prep_ms, gpu=torch.cuda.get_device_name(),
                        peak_reserved_mib=stats["reserved_bytes.all.peak"]/2**20, ooms=stats["num_ooms"],
                        dispatches=dispatches, old_generation=old_scope, new_generation=new, open_bindings=bindings,
                        oracle_sha256=sha256(oracle_bytes).hexdigest(), source=source_identity()["source_sha256"])
        finally:
            server.shutdown()
            listener.join()


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("pattern",choices=("resuming","short_idle","long_idle"))
    ap.add_argument("cap",type=int)
    ap.add_argument("block",type=int)
    ap.add_argument("mode",choices=("fifo_cold","edf_cold","edf_prepared"))
    a=ap.parse_args()
    result=run(a.pattern,a.cap,a.block,a.mode)
    with a.out.open("x") as f:
        f.write(json.dumps(result,indent=2)+"\n")
