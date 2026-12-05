"""Two independent TCP clients submit known SAM workflows and validate streamed replies."""
import argparse
import os
import resource
import subprocess
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import Thread
from time import monotonic
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from study import releases
from run import (ALICE_INITIAL, DEFAULT_ASSETS, EXP, Handler, Hooks, STEPS, Server, Trial,
                 build_predictor_generation, build_worker, check_mask, source_identity, torch)


def run(pattern, cap, block, mode, *, distinct_assets=None, arm="djinn"):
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
    next_checkpoint = None
    slot_mode = mode in ("single_slot", "single_slot_cold")
    if distinct_assets is not None:
        oracle_bytes = (distinct_assets/"oracle.json").read_bytes()
        expected = json.loads(oracle_bytes)
        initial_checkpoint = DEFAULT_ASSETS/"checkpoints/sam2.1_hiera_tiny.pt"
        next_checkpoint = distinct_assets/"changed.pt"
        assert expected["checkpoints"] == [sha256(p.read_bytes()).hexdigest() for p in (initial_checkpoint,next_checkpoint)]
        refs = {"alice_single":expected["old"]["alice"],"bob_single":expected["new"]["bob"]}
    args = SimpleNamespace(arm=arm, assets=DEFAULT_ASSETS, inputs=qual/"inputs", device="cuda:0",
                           benchmark=True, model_positions=True, omit_model_positions=True, inline_model_positions=False,
                           offload_video_to_cpu=False, offload_state_to_cpu=False, host_continuations=arm=="djinn")
    hooks = Hooks("/dev/null", enabled=False)
    worker = build_worker(args, hooks, "workflows")
    switch_ms = []
    pinned_weight_mib = 0
    if slot_mode:
        assert distinct_assets is not None
        worker.generations.enable_single_slot(torch.load(initial_checkpoint, map_location="cpu", weights_only=True)["model"])
        pinned_weight_mib = 2 * sum(t.numel() * t.element_size() for t in worker.generations.current.weights)/2**20
        activate = worker.generations._activate
        def timed_activate(generation):
            previous = worker.generations._resident
            begin = monotonic()
            activate(generation)
            if previous != generation.scope:
                switch_ms.append((generation.scope, (monotonic()-begin)*1000))
        worker.generations._activate = timed_activate
    release = releases(pattern,block)
    with Server(("127.0.0.1",0), Handler) as server:
        server.worker, server.hooks, server.device, server.benchmark = worker, hooks, "cuda:0", False
        service = server.enable_workflows(cap, deadline_order=mode != "fifo_cold")
        service.defer_cleanup_until_written = mode != "edf_unflushed"
        assert service.allow_overlap == (cap >= (860 if slot_mode else 1000))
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
        def logged_pin(sid, **selection):
            generation = pin(sid, **selection)
            bindings[sid] = generation.scope
            return generation
        worker.generations.pin_open = logged_pin
        bindings["alice"] = worker.generation_status()["session_generations"]["alice"]
        def factory():
            return build_predictor_generation(SimpleNamespace(**vars(args), checkpoint=next_checkpoint),hooks)
        def stage():
            weights = torch.load(next_checkpoint, map_location="cpu", weights_only=True)["model"]
            return worker.generations.stage_slot_weights(weights)
        prep_start = monotonic()
        if mode == "single_slot":
            ticket = stage()
        else:
            ticket = service.prepare(factory) if mode in ("edf_prepared","edf_unflushed") else None
        prep_ms = (monotonic()-prep_start)*1000
        assert bool(ticket) == (mode == "single_slot" or mode in ("edf_prepared","edf_unflushed") and cap >= 1000)
        assert worker.generation_status()["current"] == old_scope
        torch.cuda.synchronize()
        steps = {sid:[dict(request=Trial.envelope(client,op,sid,label,base,payload),
                           refs=[refs[sid+"_single"][n] for n in names])
                      for label, op, base, payload, names in chain] for sid,chain in STEPS.items()}
        dispatches = []
        execute = service.execute
        def record(req):
            row = dict(user=req["session_id"], op=req["op"], attempt=req["attempt"], start_ms=ms())
            if "activation_ticket" in req:
                row.update(activation_ticket=req["activation_ticket"], required_scope=req["_required_generation"])
            answer = execute(req)
            row.update(finish_ms=ms(), scope=worker.generation_status()["session_generations"].get(req["session_id"]))
            dispatches.append(row)
            return answer
        service.execute = record
        def ms():
            return (monotonic()-start)*1000
        try:
            with subprocess.Popen([sys.executable,"-B",str(HERE/"clients.py")],
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
                                  env=dict(os.environ,CUDA_VISIBLE_DEVICES="")) as clients:
                try:
                    assert clients.stdout.readline().strip() == "ready"
                    start = monotonic()+0.05
                    clients.stdin.write(json.dumps(dict(start=start,port=client.port,steps=steps,release=release))+"\n")
                    clients.stdin.flush()
                    assert clients.stdout.readline().strip() == "reload"
                    cold_staging_ms = 0
                    if mode == "single_slot_cold":
                        started = monotonic()
                        ticket = stage()
                        cold_staging_ms = (monotonic()-started)*1000
                    future = service.request_reload(prepared=ticket) if ticket else service.request_reload(factory=factory)
                    clients.stdin.write(f"armed {future.ticket}\n")
                    clients.stdin.flush()
                    receipts = json.loads(clients.stdout.readline())
                    assert clients.wait(timeout=10) == 0
                    new = future.result(timeout=2)
                finally:
                    if clients.poll() is None:
                        clients.kill()
            assert old_scope != new and bindings=={"alice":old_scope,"bob":new}
            assert any(row.get("activation_ticket") == future.ticket and row["required_scope"] == new
                       for row in dispatches if row["op"] == "open" and row["user"] == "bob")
            assert not worker.generation_status()["session_generations"]
            torch.cuda.synchronize()
            stats = torch.cuda.memory_stats()
            assert stats["num_ooms"] == 0 and stats["reserved_bytes.all.peak"] <= cap*2**20
            return dict(arm=arm, pattern=pattern, mode=mode, cap_mib=cap, block=block, releases_ms=release, users=receipts,
                        switch_ms=switch_ms, pinned_weight_mib=pinned_weight_mib,
                        rss_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                        peak_allocated_mib=stats["allocated_bytes.all.peak"]/2**20,
                        cold_staging_ms=cold_staging_ms, distinct_weights=distinct_assets is not None,
                        prepared=bool(ticket), preparation_ms=prep_ms, gpu=torch.cuda.get_device_name(),
                        peak_reserved_mib=stats["reserved_bytes.all.peak"]/2**20, ooms=stats["num_ooms"],
                        separate_client_process=True, dispatches=dispatches, old_generation=old_scope, new_generation=new,
                        open_bindings=bindings, activation_ticket=future.ticket,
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
    ap.add_argument("mode",choices=("fifo_cold","edf_cold","edf_prepared","edf_unflushed","single_slot","single_slot_cold"))
    ap.add_argument("--distinct-assets",type=Path)
    ap.add_argument("--arm",choices=("native","djinn"),default="djinn")
    a=ap.parse_args()
    result=run(a.pattern,a.cap,a.block,a.mode,distinct_assets=a.distinct_assets,arm=a.arm)
    with a.out.open("x") as f:
        f.write(json.dumps(result,indent=2)+"\n")
